"""I/O overlap for main.train; none of these changes a value, a batch or an RNG draw.

SideCopy: the next batch's H2D copy on a side stream. make_early_iter / take_early_iter: the next epoch's
DataLoader iterator a few batches early. AsyncSaver: checkpoint written by a background thread from a CPU
snapshot, giving the same file bytes as a direct torch.save; a failed write is raised by the next check().
"""
from __future__ import annotations

import sys
import threading
import types
from collections import OrderedDict

import torch

# Batches before the epoch end at which the next epoch's iterator is created.
EARLY_BATCHES = 4


# ---------------------------------------------------------------------------
# Next-batch H2D copy on a side stream
# ---------------------------------------------------------------------------
class SideCopy:
    """Destinations allocated now on the current stream (as Tensor.to would); the copy is issued later."""

    def __init__(self, stream, src, device):
        self.stream, self.src, self.event = stream, src, None
        self.dst = tuple(torch.empty_strided(s.size(), s.stride(), dtype=s.dtype, device=device) for s in src)

    @staticmethod
    def usable(stream, src):
        return stream is not None and all(s.is_pinned() and s.is_contiguous() for s in src)

    def issue(self):
        if self.event is not None:
            return
        # The reused blocks may still be read by queued work on the current stream.
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for d, s in zip(self.dst, self.src):
                d.copy_(s, non_blocking=True)
        self.event = torch.cuda.Event()
        self.event.record(self.stream)
        self.src = None

    def wait(self):
        self.issue()
        torch.cuda.current_stream().wait_event(self.event)
        return self.dst


# ---------------------------------------------------------------------------
# Next epoch's iterator created early
# ---------------------------------------------------------------------------
def early_iter_ok(loader):
    return (getattr(loader, "num_workers", 0) > 0 and not getattr(loader, "persistent_workers", False)
            and getattr(loader, "generator", None) is None)


def cpu_draws_per_step(model):
    """CPU torch.rand(1) draws per training clip-step: one per sparse block with eps_random > 0."""
    return sum(1 for m in model.modules()
               if m.training and getattr(m, "top_k", None) is not None and getattr(m, "eps_random", 0) > 0)


def make_early_iter(loader, n_draws):
    """iter(loader) as it would run after n_draws more CPU torch.rand(1); the global RNG is left unchanged."""
    s_now = torch.get_rng_state()
    g = torch.Generator()
    g.set_state(s_now)
    for _ in range(n_draws):
        torch.rand(1, generator=g)
    s_end = g.get_state()
    torch.set_rng_state(s_end)
    try:
        it = iter(loader)
        s_after = torch.get_rng_state()
    finally:
        torch.set_rng_state(s_now)
    return it, s_end, s_after


def take_early_iter(pending):
    """The early iterator if the CPU RNG is in the predicted state (then set as iter() left it), else None."""
    if pending is None:
        return None
    it, s_end, s_after = pending
    if not torch.equal(torch.get_rng_state(), s_end):
        print("  [loader] early iterator dropped: CPU RNG differs from the prediction")
        return None
    torch.set_rng_state(s_after)
    return it


# ---------------------------------------------------------------------------
# Background checkpoint writes
# ---------------------------------------------------------------------------
_LEAVES = (str, bytes, int, float, bool, complex, type(None), torch.dtype, torch.device, torch.Size)
_tls = threading.local()


def _tag_for(device):
    """location_tag of a storage on `device`, a fresh string per call as in a direct save (pickle memo)."""
    proxy = types.SimpleNamespace(device=device)
    for _, tagger, _ in torch.serialization._package_registry:
        if tagger is not _source_tag:
            loc = tagger(proxy)
            if loc:
                return loc
    return None


def _source_tag(storage):
    # Snapshot storages are tagged like their source device, so data.pkl matches a direct save.
    dev = getattr(_tls, "devices", {}).get(getattr(storage, "_cdata", None))
    return None if dev is None else _tag_for(dev)


try:
    torch.serialization.register_package(
        min(p for p, _, _ in torch.serialization._package_registry) - 1, _source_tag, lambda s, loc: None)
    _TAGS_OK = True
except Exception:  # noqa: BLE001
    _TAGS_OK = False


def _snapshot(obj):
    """CPU copy of obj (object identity, storage sharing and views kept) and source devices; None if unsupported."""
    memo, storages, devices = {}, {}, {}

    def cp(o):
        if id(o) in memo:
            return memo[id(o)]
        if type(o) is torch.Tensor:
            if (o.layout != torch.strided or o.is_quantized or o.device.type not in ("cpu", "cuda")
                    or o.requires_grad or torch._utils.get_tensor_metadata(o)):
                raise TypeError
            st = o.untyped_storage()
            cst = storages.get(st._cdata)
            if cst is None:
                cst = torch.UntypedStorage(st.nbytes())
                cst.copy_(st)
                storages[st._cdata] = cst
                if o.device.type != "cpu":
                    if _tag_for(o.device) != torch.serialization.location_tag(st):
                        raise TypeError
                    devices[cst._cdata] = o.device
            new = torch.empty(0, dtype=o.dtype).set_(cst, o.storage_offset(), o.size(), o.stride())
        elif type(o) in (dict, OrderedDict):
            new = memo[id(o)] = type(o)()
            for k, v in o.items():
                if type(k) not in _LEAVES:
                    raise TypeError
                new[k] = cp(v)
            if type(o) is OrderedDict:
                new.__dict__.update(o.__dict__)
            return new
        elif type(o) is list:
            new = memo[id(o)] = []
            new.extend(cp(v) for v in o)
            return new
        elif type(o) is tuple:
            new = tuple(cp(v) for v in o)
        elif type(o) in _LEAVES:
            return o
        else:
            raise TypeError
        memo[id(o)] = new
        return new

    try:
        return cp(obj), devices
    except Exception:  # noqa: BLE001
        return None


_SYNC_NOTED = False


def _note_sync_save():
    global _SYNC_NOTED
    if not _SYNC_NOTED:
        _SYNC_NOTED = True
        print("  [ckpt] background checkpoint writes unavailable here; saving synchronously", flush=True)


class AsyncSaver:
    """save() snapshots to CPU now and writes in a thread; check() reports finished writes and raises a failed
    one, wait() joins all."""

    def __init__(self):
        self._threads, self._errors, self._done = [], [], []

    def save(self, obj, path):
        """True if the write was queued in the background, False if it was written synchronously."""
        snap = _snapshot(obj) if _TAGS_OK else None
        if snap is None:
            _note_sync_save()
            torch.save(obj, path)
            return False
        t = threading.Thread(target=self._write, args=(snap, path), name="ckpt-writer")
        t.start()
        self._threads.append(t)
        return True

    def _write(self, snap, path):
        _tls.devices = snap[1]
        try:
            torch.save(snap[0], path)
        except BaseException as e:  # noqa: BLE001
            self._errors.append((path, e))
            # one write, so it cannot split a line printed by the main thread
            sys.stdout.write(f"  [ckpt] background save of {path} failed: {e!r}\n")
            sys.stdout.flush()
        else:
            self._done.append(path)
        finally:
            _tls.devices = {}

    def _report(self):
        # Printed from the caller's thread, so it never splits another print.
        while self._done:
            print(f"    checkpoint written: {self._done.pop(0)}")

    def join(self):
        """Wait for every queued write, without raising."""
        for t in self._threads:
            t.join()
        self._threads.clear()
        self._report()

    def check(self):
        """Raise the first failed write (after the other queued writes finish); else only reports finished ones."""
        if self._errors:
            self.join()
            path, err = self._errors[0]
            self._errors.clear()
            raise RuntimeError(f"background checkpoint save of {path} failed") from err
        if self._done:
            self._report()

    def wait(self):
        self.join()
        self.check()
