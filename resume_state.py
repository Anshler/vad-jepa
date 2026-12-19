"""Random state across a stop, so `--epoch N` continues a run as if it had not been interrupted.

Every checkpoint stores the state the next epoch starts from (capture / restore). For checkpoints without it,
recalculate() repeats the draws of the finished epochs, assuming the same settings as now.

Streams: CPU (loader worker seeds, shuffling, sparse eps_random), CUDA (dropout, random routing), Python, and the
generator of --cell_hide.
"""
from __future__ import annotations

import copy
import random

import torch


def _loader_draw():
    """The int64 a DataLoader iterator (worker seed) or a RandomSampler (shuffle seed) takes from the CPU stream."""
    torch.empty((), dtype=torch.int64).random_()


def capture(seed, device, hide_rng, before_validation) -> dict:
    """State at the start of the next epoch; a validation still to come takes one draw for its loader."""
    with torch.random.fork_rng(devices=[]):
        if before_validation:
            _loader_draw()
        cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None
    return {"seed": seed, "python": random.getstate(), "cpu": cpu, "cuda": cuda, "hide": hide_rng.get_state()}


def restore(state, device, hide_rng):
    """Set every stream to ``state`` (its tensors may have been loaded onto the GPU)."""
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)
    hide_rng.set_state(state["hide"].cpu())


# ---------------------------------------------------------------------------
# Checkpoints without a saved state
# ---------------------------------------------------------------------------
def _random_blocks(head):
    """Sparse blocks that take one CPU torch.rand(1) per clip-step (as train_overlap.cpu_draws_per_step)."""
    return [m for m in head.modules()
            if m.training and getattr(m, "top_k", None) is not None and getattr(m, "eps_random", 0) > 0]


def _dry_batch(head, patches, steps, bptt, ctx):
    """Forward of one training batch on given encoder outputs, with the calls of main.train's two loops."""
    def enc():
        return patches

    state = None
    with torch.no_grad(), ctx:
        if bptt > 1 and head.supports_window():
            for c0 in range(0, steps, bptt):
                feats = torch.stack([head.encode(None, enc) for _ in range(min(bptt, steps - c0))], dim=1)
                _, state = head.forward_window(feats, state)
        else:
            for _ in range(steps):
                _, state = head(None, state, enc_out=enc)


def _batch_use(head, cfg, steps, bptt, ctx, gen):
    """CUDA stream use of one batch of this head: (without random routing, extra per randomly routed block and step)."""
    probe = copy.deepcopy(head, {id(head.encoder): head.encoder})   # the run's own head stays untouched
    H, W = cfg.input_shape
    with torch.no_grad(), ctx:
        patches = probe.encoder(torch.zeros(1, 3, cfg.NF, H, W, device=cfg.device), return_patches=True)
    patches = patches.expand(cfg.batch_size, *patches.shape[1:])
    blocks = _random_blocks(probe)

    def use(eps):
        for m in blocks:
            m.eps_random = eps
        start = gen.get_offset()
        _dry_batch(probe, patches, steps, bptt, ctx)
        return gen.get_offset() - start

    base = use(1e-30)                                               # > 0, but never drawn
    extra = use(2.0) - base if blocks else 0                        # always drawn
    assert extra % max(steps * len(blocks), 1) == 0
    with torch.no_grad(), ctx:
        cells = probe.encode(None, lambda: patches).shape[1]
    return base, extra // max(steps * len(blocks), 1), cells


def recalculate(cfg, heads, head_cfgs, autocast_ctx, n_batches, epochs, val_step, hide_rng) -> bool:
    """Advance every stream from the start of a run to the end of ``epochs`` epochs.

    ``val_step``: validation every that many epochs, None without validation. False (nothing changed) when the draws
    depend on the videos themselves: no loader workers, no fixed VCL, or CPU training.
    """
    if torch.device(cfg.device).type != "cuda" or not cfg.num_workers or cfg.get("VCL") is None:
        return False
    gen = torch.cuda.default_generators[torch.cuda.current_device()]
    steps = cfg.VCL - cfg.NF
    plan, hide_use = [], 0
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(0)
        for name, head in heads.items():
            hc = head_cfgs[name]
            bptt = hc.get("bptt_horizon", 1)
            bptt = steps if bptt in (None, "window", "full", float("inf")) else max(int(bptt), 1)
            blocks = _random_blocks(head)
            base, extra, cells = _batch_use(head, cfg, steps, bptt, autocast_ctx[name], gen)
            plan.append((base, extra, steps * len(blocks), blocks[0].eps_random if blocks else 0.0))
            if hc.get("cell_hide", 0.0):
                probe = torch.Generator(device=cfg.device).manual_seed(0)
                torch.rand(cfg.batch_size, cells, device=cfg.device, generator=probe)
                hide_use += probe.get_offset() * -(-steps // bptt)
    used = 0
    for e in range(epochs):
        _loader_draw()
        _loader_draw()
        for _ in range(n_batches):
            for base, extra, draws, eps in plan:
                used += base + extra * sum(torch.rand(1).item() < eps for _ in range(draws))
        if val_step and (e + 1) % val_step == 0:
            _loader_draw()
    gen.set_offset(gen.get_offset() + used)
    if hide_use:
        hide_rng.set_offset(hide_rng.get_offset() + hide_use * n_batches * epochs)
    return True
