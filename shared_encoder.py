"""Frozen-encoder output computed once per clip-step and reused by every head of a multi-head run.

The first head of a group runs the encoder exactly as its own forward would (same clip view, autocast object and
grad mode); later heads get that tensor, so every value stays bit-identical. A clip-step is kept on the GPU while
the measured headroom allows, else in pinned host memory (async copies on a side stream), else the next head
recomputes it. Heads still run one after another, so their RNG draws keep the original order.
"""
from __future__ import annotations

import inspect
import weakref

import torch

PREFETCH = 2  # host-kept clip-steps copied to the GPU ahead of use
GPU_MARGIN = 0.10  # fraction of device memory the GPU tier always leaves free
HOST_FRACTION = 0.25  # default host budget: fraction of MemAvailable
PROBE = 256  # elements sampled to catch in-place changes the version counter cannot see
_INT = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
_IN_PLACE = "a head modified the shared encoder output in place"


def _mem_available():
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) * 1024
    except OSError:
        pass
    try:
        import psutil

        return psutil.virtual_memory().available
    except Exception:  # noqa: BLE001
        return 0


def _pinned_bytes(n):
    # the host caching allocator rounds pinned blocks up to a power of two
    return 1 << (max(n, 1) - 1).bit_length()


class _HostBudget:
    """Pinned bytes shared by every SharedEncoder of the process (the train pass and each eval pass)."""

    def __init__(self, cap):
        self.cap, self.users = cap, weakref.WeakSet()

    def left(self):
        return self.cap - sum(s._host_held() for s in self.users)


_BUDGETS = {}  # encoder_cache_host_gb (None = auto) -> its budget, sized once per process


def _host_budget(host_gb):
    if host_gb not in _BUDGETS:
        cap = HOST_FRACTION * _mem_available() if host_gb is None else float(host_gb) * 2**30
        _BUDGETS[host_gb] = _HostBudget(cap)
    return _BUDGETS[host_gb]


def release_host_cache(device=None):
    """Raise any deferred in-place error, then return cached pinned blocks to the OS (no-op without CUDA)."""
    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return
    torch.cuda.synchronize(device)  # blocks with pending copies are not freed; deferred flags are now ready
    for b in list(_BUDGETS.values()):
        for s in list(b.users):
            s._settle()
    if hasattr(torch._C, "_host_emptyCache"):
        torch._C._host_emptyCache()


class _Entry:
    __slots__ = ("z", "host", "event", "left", "nbytes", "ver", "probe")

    def __init__(self, z, host, left, nbytes, ver=None, probe=None):
        self.z, self.host, self.event, self.left, self.nbytes = z, host, None, left, nbytes
        self.ver, self.probe = ver, probe


class SharedEncoder:
    """Per-batch encoder-output cache; ``reader(name)`` gives a head its ``step -> encoder output`` callable.

    Heads must treat the encoder output as read-only: later heads get the same tensor or a copy of it.
    """

    @classmethod
    def create(cls, model, names, ctx_of, cfg):
        """None unless two or more heads share a frozen encoder and the same autocast context object."""
        enc = getattr(model, "encoder", None)
        if (not cfg.get("share_encoder", True) or enc is None or getattr(model, "train_encoder", False)
                or any(p.requires_grad for p in enc.parameters())):
            return None
        groups = {}
        for n in names:
            head = model.heads[n]
            if getattr(head, "encoder", None) is None or "enc_out" not in inspect.signature(head.forward).parameters:
                continue
            groups.setdefault((id(head.encoder), id(ctx_of.get(n))), []).append(n)
        groups = {k: v for k, v in groups.items() if len(v) > 1}
        if not groups:
            return None
        return cls(model, groups, cfg)

    def __init__(self, model, groups, cfg):
        self.device = torch.device(cfg.device)
        self.cuda = self.device.type == "cuda"
        self.group_of = {n: k for k, ns in groups.items() for n in ns}
        self.size = {k: len(ns) for k, ns in groups.items()}
        self.encoder = {k: model.heads[ns[0]].encoder for k, ns in groups.items()}
        gpu_gb = cfg.get("encoder_cache_gpu_gb")
        self.gpu_cap = None if gpu_gb is None else float(gpu_gb) * 2**30
        self.host = _host_budget(cfg.get("encoder_cache_host_gb"))
        self.host_used, self.draining, self.pin_ok, self.bin = 0, [], True, None
        self.host.users.add(self)
        self.stream = torch.cuda.Stream(self.device) if self.cuda else None
        self.need = None  # GPU memory one batch needs beyond its start, measured on the first batch
        self.video = self.entries = self.bad = None
        self.flags = []  # training in-place flags being copied to the host: (pinned bool, event)
        self.z_host = 0
        self._idx = {}

    # -- per batch ------------------------------------------------------------
    def start_batch(self, video, fb):
        self._settle()
        self._drop()
        self.video, self.fb, self.entries, self.bad = video, fb, {}, None
        self.pending = dict(self.size)
        self.prefetch = 0 if self.need is None else PREFETCH  # nothing extra on the GPU while measuring
        if not self.cuda:  # CPU: everything kept lives in host memory
            self.dev_left = self.host.cap if self.gpu_cap is None else self.gpu_cap
            return
        if self.need is None:
            self.dev_left = 0
            self.a0 = torch.cuda.memory_allocated(self.device)
            return
        free, total = torch.cuda.mem_get_info(self.device)
        usable = free + torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        b = usable - self.need - GPU_MARGIN * total
        self.dev_left = max(0.0, b if self.gpu_cap is None else min(b, self.gpu_cap))

    def end_batch(self):
        if self.cuda and self.need is None and self.video is not None:
            # process-wide peak, so this over- rather than under-estimates; later batches also prefetch
            self.need = torch.cuda.max_memory_allocated(self.device) - self.a0 + (PREFETCH + 1) * self.z_host
        bad = self.bad
        self.video = self.bad = None
        self._drop()
        self._settle()
        if bad is None:
            return
        if self.cuda and not torch.is_inference_mode_enabled():
            # training: copied without a stall, read at a later batch or by release_host_cache
            flag = torch.empty((), dtype=torch.bool, pin_memory=True).copy_(bad, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            self.flags.append((flag, ev))
        elif bool(bad):  # eval reads it at once (it syncs per batch anyway)
            raise RuntimeError(_IN_PLACE)

    def reader(self, name):
        """``i -> encoder output`` for this head's clip-step ``i``, or None (the head runs its own encoder)."""
        k = self.group_of.get(name)
        if k is None or self.video is None or self.encoder[k].training:
            return None
        self.pending[k] -= 1
        later = self.pending[k]
        return lambda i: self._get(k, i, later)

    # -- internals ------------------------------------------------------------
    def _get(self, k, i, later):
        e = self.entries.get((k, i))
        if e is None:
            z = self.encoder[k](self.video[:, :, i - self.fb:i, :, :], return_patches=True)
            if later > 0 and not z.requires_grad:
                self._store(k, i, z, later)
            return z
        if e.host is None:
            z = e.z
            if e.ver is not None and z._version != e.ver:
                raise RuntimeError(_IN_PLACE)
        else:
            if e.z is None:
                self._fetch(e)
            torch.cuda.current_stream(self.device).wait_event(e.event)
            z, e.z, e.event = e.z, None, None
        if e.probe is not None:
            self._check(z, e.probe)
        e.left -= 1
        if e.left == 0:
            del self.entries[(k, i)]
            if e.host is None:
                self.dev_left += e.nbytes
            else:
                self._unpin(e)
            e.z = e.host = None
        for j in range(i + 1, i + 1 + self.prefetch):
            n = self.entries.get((k, j))
            if n is not None and n.host is not None and n.z is None:
                self._fetch(n)
        return z

    def _store(self, k, i, z, left):
        nbytes = z.untyped_storage().nbytes()
        if nbytes <= self.dev_left:
            self.dev_left -= nbytes
            inf = z.is_inference()  # inference tensors have no version counter
            self.entries[(k, i)] = _Entry(z, None, left, nbytes, None if inf else z._version,
                                          self._sample(z) if inf else None)
            return
        nb = _pinned_bytes(nbytes)
        if not (self.cuda and self.pin_ok and z.is_contiguous() and z.storage_offset() == 0
                and nb <= self.host.left()):
            return
        if self.bin not in (None, nb):
            release_host_cache(self.device)  # cached blocks of another size are never reused
        self.bin = nb
        try:
            h = torch.empty(z.shape, dtype=z.dtype, pin_memory=True)
        except RuntimeError:
            self.pin_ok = False  # pinning failed: recompute from now on
            return
        self.host_used += nb
        if self.need is None:
            h.copy_(z, non_blocking=True)  # in stream order while measuring: z is freed as without sharing
            self.z_host = max(self.z_host, nbytes)
        else:
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.stream):
                h.copy_(z, non_blocking=True)
            z.record_stream(self.stream)
        self.entries[(k, i)] = _Entry(None, h, left, nbytes, probe=self._sample(z))

    def _fetch(self, e):
        # allocated on the compute stream; the copy waits for queued work that may still use the reused block
        d = torch.empty_like(e.host, device=self.device)
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            d.copy_(e.host, non_blocking=True)
        e.event = torch.cuda.Event()
        e.event.record(self.stream)
        e.z = d

    def _drop(self):
        for e in (self.entries or {}).values():  # only left over when a batch stopped early
            if e.host is not None:
                self._unpin(e)
        self.entries = None

    def _unpin(self, e):
        # the block counts against the budget until the side stream's copies of it are done
        ev = torch.cuda.Event()
        ev.record(self.stream)
        self.draining.append((ev, _pinned_bytes(e.nbytes)))

    def _host_held(self):
        while self.draining and self.draining[0][0].query():
            self.host_used -= self.draining.pop(0)[1]
        return self.host_used

    def _sample(self, z):
        # a few strided elements, bit-cast to integers so the comparison is exact (NaN-safe)
        n = z.numel()
        idx = self._idx.get((n, z.device))
        if idx is None:
            idx = self._idx[(n, z.device)] = torch.arange(0, n, max(1, n // PROBE) | 1, device=z.device)
        return torch.take(z, idx).view(_INT[z.element_size()])

    def _check(self, z, probe):
        # compared on the GPU; end_batch handles one flag per batch, so no sync per step
        bad = (self._sample(z) != probe).any()
        self.bad = bad if self.bad is None else self.bad | bad

    def _settle(self):
        # deferred training flags whose copy is done (all of them after a device sync)
        bad = False
        while self.flags and self.flags[0][1].query():
            bad |= bool(self.flags.pop(0)[0])
        if bad:
            self.flags.clear()  # report once, never in a later run
            raise RuntimeError(_IN_PLACE)

    def check(self):
        """Wait for pending training flags and raise if any is set (before a checkpoint)."""
        for _, ev in self.flags:
            ev.synchronize()
        self._settle()
