"""
Entry point: V-JEPA 2.1 + MOVAD training / evaluation.

Supports five temporal model variants via config key ``temporal_model``:
  - ``lstm`` (default)
  - ``mamba``
  - ``mamba3``
  - ``slotssm``
  - ``sparse_slotssm``

Usage
-----
Train:
    python main.py --config cfgs/vjepa_v1.yaml --phase train --epochs 200

Test:
    python main.py --config cfgs/vjepa_v1.yaml --phase test --epoch 190

Resume:
    python main.py --config cfgs/vjepa_v1.yaml --phase train --epoch 50
"""
from __future__ import annotations

import argparse
import copy
import functools

import gc
import os
import random
import sys
from contextlib import nullcontext

import numpy as np
import torch
import yaml
from easydict import EasyDict
from movad_core.wandb_utils import init_wandb_for_head
from tqdm import tqdm

# Ensure the repo root is on sys.path for sibling imports
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

# Compatibility: torchvision >=0.20 moved functional_tensor to _functional_tensor
# pytorchvideo 0.1.5 still imports the old path.
try:
    import torchvision.transforms._functional_tensor as _ft
    sys.modules.setdefault("torchvision.transforms.functional_tensor", _ft)
except ImportError:
    pass

from movad_core.dota import Dota, gt_cls_target, setup_dota
from movad_core.losses import build_loss
from movad_core.metrics import evaluation, print_results
from movad_core.optim import build_optimizer
from movad_core import utils as movad_utils
from model import build_multi_head_vjepa
import resume_state
import shared_encoder
from slot_pred import AHEAD as SLOT_PRED_AHEAD, SlotPredictor, grid_goal
import train_overlap


# ---------------------------------------------------------------------------
# CLI
#
# Single-model (backward-compatible):
#   python main.py --config cfgs/vjepa_v1.yaml --phase train
#
# Multi-head (one encoder → multiple temporal models):
#   python main.py --config cfgs/vjepa_v1.yaml cfgs/vjepa_mamba.yaml cfgs/vjepa_slotssm.yaml --phase train
#
# The first config is the *master* — its encoder, data, training, augmentation,
# and output sections are shared.  Each config contributes its temporal-model
# variant as an independent head.  Head name = config basename minus ``.yaml``.
# ---------------------------------------------------------------------------
def _parse_bptt(v):
    """``bptt_horizon`` as an int >= 1 or ``"window"`` (None: the whole window, as the training loop reads it)."""
    if v is None:
        return "window"
    if isinstance(v, str) and v.strip().lower() in ("window", "full", "inf"):
        return "window"
    if isinstance(v, float) and v == float("inf"):
        return "window"
    n = int(v)
    if n < 1:
        raise ValueError(f"bptt_horizon must be >= 1 or 'window', got {v!r}")
    return n


def parse_configs():
    parser = argparse.ArgumentParser(description="V-JEPA 2.1 + MOVAD anomaly detection")
    _DEFAULT_CONFIGS = [
        "cfgs/vjepa_slotssm.yaml",
        "cfgs/vjepa_sparse_slotssm.yaml",
        "cfgs/vjepa_mamba.yaml",
    ]
    parser.add_argument("--config", nargs="+", default=_DEFAULT_CONFIGS,
                        help="YAML config(s). First = master (encoder/data/training/...); "
                             "rest = temporal-model heads reusing the master's shared settings.")
    parser.add_argument("--phase", default="train", choices=["train", "test"], help="train or test")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--lr", type=float, nargs="+", default=None,
                        help="Learning rate (overrides config): one value for every head, or one per --config. "
                             "A head whose value differs from the first gets an '_lr<LR>' suffix")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size (overrides config)")
    parser.add_argument("--snapshot_interval", type=int, default=10)
    parser.add_argument("--epoch", type=int, default=-1, help="Resume from (train) or eval (test)")
    parser.add_argument("--enable_validation", action="store_true", default=None,
                        help="Run validation during training (overrides config)")
    parser.add_argument("--no-enable_validation", action="store_false", dest="enable_validation",
                        help="Disable validation during training")
    parser.add_argument("--validation_epoch_step", type=int, default=None,
                        help="Validate every N epochs (overrides config)")
    parser.add_argument("--num_frames", type=int, default=None, help="Frames per encoder clip / NF (overrides config)")
    parser.add_argument("--VCL", type=int, default=None, help="Video clip length in frames (overrides config)")
    parser.add_argument("--checkpoint_path", default=None, help="Pretrained encoder checkpoint (overrides config)")
    parser.add_argument("--data_path", default=None, help="Dataset root directory (overrides config)")
    parser.add_argument("--output", default=None, help="Output directory (default: from first config)")
    parser.add_argument("--val_batch_size", type=int, default=2, help="Batch size for validation/test (default: 2)")
    parser.add_argument("--train_encoder", action="store_true", default=False,
                        help="Unfreeze the V-JEPA encoder and train it jointly with the temporal head(s)")
    parser.add_argument("--mamba_step_grad", action="store_true", default=None,
                        help="Differentiable Mamba2 step (model._mamba2_step_grad) for Mamba2-based "
                             "heads; adds a '_stepgrad' suffix to their run names (overrides config)")
    parser.add_argument("--bptt_horizon", default=None,
                        help="Clip-steps per backward/optimizer step: an integer, or 'window' for the whole "
                             "training window (1 = per clip-step). Mamba2 heads need --mamba_step_grad. "
                             "Adds a '_bptt<N>' suffix to run names when not 1 (overrides config)")
    parser.add_argument("--slot_timescale_spread", type=float, default=None,
                        help="Slot k's Mamba dt is scaled by spread ** (2k/(K-1) - 1), slow to fast slots; "
                             "1 = off. Slot heads with --mamba_step_grad. Adds a '_tspread<S>' suffix "
                             "to run names when not 1 (overrides config)")
    parser.add_argument("--slot_pred_weight", type=float, default=None,
                        help="Slot heads with --bptt_horizon > 1 also learn to predict how the 6x6 image cells change "
                             "4 clip-steps ahead (training only, slot_pred.py); weight of that loss, 0 = off. "
                             "Adds a '_pred<W>' suffix to run names when not 0 (overrides config)")
    parser.add_argument("--slot_pred_goal", choices=["change", "grid"], default=None,
                        help="What --slot_pred_weight predicts: 'change' of the 6x6 cells (default) or the whole 'grid' "
                             "the slots read, 4 clip-steps ahead ('_predgrid<W>' suffix) (overrides config)")
    parser.add_argument("--train_zoom", type=float, default=None,
                        help="Training clips are random crops of this..1 of the frame's width and height (e.g. 0.6), "
                             "one crop per clip; 1 = off. Adds a '_zoom<Z>' suffix to run names, 0.6 -> 0p6 (overrides config)")
    parser.add_argument("--cell_hide", type=float, default=None,
                        help="Share of the image cells hidden from all slots in training, redrawn per window (e.g. 0.5); "
                             "0 = off. Slot heads with --bptt_horizon > 1. Adds a '_hide<P>' suffix (overrides config)")
    args = parser.parse_args()

    # Load all configs
    all_cfgs = []
    for path in args.config:
        with open(path, "r") as f:
            all_cfgs.append(EasyDict(yaml.safe_load(f)))

    # Master config = first one
    cfg = all_cfgs[0]

    # Derive output from master config before CLI args clobber it
    _yaml_output = cfg.get("output", "./output")
    _yaml_workers = cfg.get("num_workers", 0)
    _yaml_enable_val = cfg.get("enable_validation", True)
    _yaml_val_step = cfg.get("validation_epoch_step", 10)
    _yaml_ckpt = cfg.get("checkpoint_path", None)
    _yaml_data = cfg.get("data_path", "./data/dota")
    _yaml_vcl = cfg.get("VCL", 16)
    _yaml_nf = cfg.get("num_frames", cfg.get("NF", 16))
    _yaml_batch = cfg.get("batch_size", 8)
    _yaml_lr = cfg.get("lr", 0.0001)
    _yaml_step_grad = cfg.get("mamba_step_grad", False)
    # Per head, read before the CLI defaults (None) overwrite the master config.
    _yaml_bptt = [hc.get("bptt_horizon", 1) for hc in all_cfgs]
    _yaml_spread = [hc.get("slot_timescale_spread", 1.0) for hc in all_cfgs]
    _yaml_pred = [hc.get("slot_pred_weight", 0.0) for hc in all_cfgs]
    _yaml_goal = [hc.get("slot_pred_goal", "change") for hc in all_cfgs]
    _yaml_hide = [hc.get("cell_hide", 0.0) for hc in all_cfgs]
    _yaml_zoom = cfg.get("train_zoom", 1.0)

    cfg.update(vars(args))

    if cfg.output is None:
        cfg.output = _yaml_output
    # Keep YAML num_workers unless explicitly overridden via CLI
    if args.num_workers == 0 and _yaml_workers > 0:
        cfg.num_workers = _yaml_workers
    # Keep YAML validation settings unless explicitly overridden via CLI
    if args.enable_validation is None:
        cfg.enable_validation = _yaml_enable_val
    if args.validation_epoch_step is None:
        cfg.validation_epoch_step = _yaml_val_step
    if args.checkpoint_path is None:
        cfg.checkpoint_path = _yaml_ckpt
    if args.data_path is None:
        cfg.data_path = _yaml_data
    if args.VCL is None:
        cfg.VCL = _yaml_vcl
    if args.batch_size is None:
        cfg.batch_size = _yaml_batch
    # One value for every head, or one per head; the first is the run's lr (cfg.lr).
    head_lr = args.lr or [_yaml_lr]
    if len(head_lr) not in (1, len(args.config)):
        raise ValueError(f"--lr takes one value or one per --config ({len(args.config)}), got {len(head_lr)}")
    head_lr = head_lr * len(args.config) if len(head_lr) == 1 else head_lr
    cfg.lr = head_lr[0]
    if args.num_frames is None:
        cfg.num_frames = _yaml_nf
    if args.mamba_step_grad is None:
        cfg.mamba_step_grad = bool(_yaml_step_grad)

    # NF and num_frames are the same thing — keep them in sync
    cfg.NF = cfg.num_frames

    cfg.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build head configs — always, even for 1 head
    import pathlib

    encoder_status = "finetuned" if cfg.get("train_encoder", False) else "frozen"

    # `mamba_step_grad` only affects Mamba2-based heads; the suffix keeps those
    # runs from overwriting runs trained without it.
    def _uses_mamba2(hc):
        return (hc.get("temporal_model", "lstm") in ("slotssm", "sparse_slotssm", "mamba")
                and hc.get("mamba_version", "mamba2") == "mamba2")

    # CLI flag forces every Mamba2 head; otherwise each head follows its own YAML.
    step_grad = [bool(args.mamba_step_grad or hc.get("mamba_step_grad", False))
                 and _uses_mamba2(hc) for hc in all_cfgs]
    # The CLI value applies to every head (spread: every slot head); else each head's YAML.
    bptt = [_parse_bptt(args.bptt_horizon if args.bptt_horizon is not None else yb) for yb in _yaml_bptt]
    is_slot = [hc.get("temporal_model", "lstm") in ("slotssm", "sparse_slotssm") for hc in all_cfgs]
    spread = [float(args.slot_timescale_spread if args.slot_timescale_spread is not None and sl else ys)
              for ys, sl in zip(_yaml_spread, is_slot)]
    pred_w = [float(args.slot_pred_weight if args.slot_pred_weight is not None and sl else yp)
              for yp, sl in zip(_yaml_pred, is_slot)]
    goal = [args.slot_pred_goal or yg for yg in _yaml_goal]
    hide = [float(args.cell_hide if args.cell_hide is not None and sl else yh) for yh, sl in zip(_yaml_hide, is_slot)]
    cfg.train_zoom = float(args.train_zoom if args.train_zoom is not None else _yaml_zoom)   # one loader for all heads
    if not 0 < cfg.train_zoom <= 1 or not all(0 <= p < 1 for p in hide):
        raise ValueError(f"need 0 < train_zoom <= 1 and 0 <= cell_hide < 1, got {cfg.train_zoom}, {hide}")
    if args.cell_hide and not any(is_slot):
        raise ValueError("--cell_hide needs a slot head")
    if args.slot_pred_goal and not any(pred_w):
        raise ValueError("--slot_pred_goal needs slot_pred_weight > 0")
    cfg.bptt_horizon, cfg.slot_timescale_spread, cfg.slot_pred_weight = bptt[0], spread[0], pred_w[0]
    cfg.cell_hide, cfg.slot_pred_goal = hide[0], goal[0]
    num = lambda v: f"{v:g}".replace(".", "p")   # run names are module names: no "." allowed
    cfg._head_names = [
        f"{pathlib.Path(p).stem}_VCL_{cfg.VCL}_NF_{cfg.NF}_{encoder_status}"
        + ("_stepgrad" if sg else "")
        + (f"_bptt{b}" if b != 1 else "")
        + (f"_tspread{num(s)}" if s != 1.0 else "")
        + (f"_pred{'grid' if g == 'grid' else ''}{num(w)}" if w else "")
        + (f"_zoom{num(cfg.train_zoom)}" if cfg.train_zoom != 1.0 else "")
        + (f"_hide{num(q)}" if q else "")
        + (f"_lr{num(lr)}" if lr != cfg.lr else "")
        for p, sg, b, s, w, g, q, lr in zip(args.config, step_grad, bptt, spread, pred_w, goal, hide, head_lr)
    ]
    head_cfgs_flat = []
    for name, hc, sg, b, s, w, g, q, lr in zip(cfg._head_names, all_cfgs, step_grad, bptt, spread, pred_w, goal, hide,
                                               head_lr):
        entry = dict(hc)
        entry["name"] = name
        entry["lr"] = lr
        entry["mamba_step_grad"] = sg
        entry["bptt_horizon"] = b
        entry["slot_timescale_spread"] = s
        entry["slot_pred_weight"], entry["slot_pred_goal"] = w, g
        entry["cell_hide"] = q
        head_cfgs_flat.append(entry)
    cfg._head_cfgs_flat = head_cfgs_flat

    return cfg


def set_deterministic(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True


def _train_video_dtype(cfg):
    """bf16 train batches when their only consumer is the eager V-JEPA patch embed under CUDA bf16 autocast."""
    amps = {hc.get("amp_dtype", cfg.get("amp_dtype", "fp32")) for hc in cfg.get("_head_cfgs_flat") or [cfg]}
    if (amps == {"bf16"} and torch.device(cfg.device).type == "cuda"
            and not cfg.get("compile", True) and not cfg.get("model_name", "vit_base").startswith("swin")):
        return torch.bfloat16
    return None


# ---------------------------------------------------------------------------
# Checkpoint helpers — strip frozen encoder weights (saves ~600MB per ckpt)
# ---------------------------------------------------------------------------
def _head_state_dict_without_encoder(head, train_encoder: bool = False):
    """Return ``head.state_dict()``, excluding encoder weights unless training them."""
    if train_encoder:
        return head.state_dict()
    return {k: v for k, v in head.state_dict().items() if not k.startswith("encoder.")}


def _load_head_state_dict(head, state_dict, strict=False):
    """Load state dict into a head.

    When ``strict=False`` (default), encoder keys are silently skipped (frozen
    encoder loaded separately).  When ``strict=True`` (``--train_encoder``),
    every key must match — the checkpoint should contain the full model.
    """
    head.load_state_dict(state_dict, strict=strict)


def _autocast_for(amp_cfg, per_dtype):
    """One autocast context object per dtype; heads holding the same object can share encoder outputs."""
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(amp_cfg)
    if dt not in per_dtype:
        per_dtype[dt] = torch.amp.autocast("cuda", dtype=dt) if dt else nullcontext()
    return per_dtype[dt]


def _head_step_grad(model, name) -> bool:
    return bool(model.head_configs[name].get("mamba_step_grad", False))


def _check_step_grad(model, name, ckpt):
    """A checkpoint must run with the Mamba2 step it was trained with."""
    if bool(ckpt.get("mamba_step_grad", False)) != _head_step_grad(model, name):
        raise ValueError(f"[{name}] checkpoint mamba_step_grad="
                         f"{ckpt.get('mamba_step_grad', False)} but the model has "
                         f"{_head_step_grad(model, name)}; pass/omit --mamba_step_grad")


# Head flags that change the forward without adding parameters, with their defaults.
_ARCH_DEFAULTS = {"slot_readout": "pool", "slot_readout_tau": 1.0,
                  "always_active_slots": 0, "slot_carry": 0.0,
                  "cross_attn_sinkhorn_iters": 0, "cross_attn_scale": 1.0,
                  "slot_self_attn_center": False, "slot_timescale_spread": 1.0,
                  "inverted_attn_heads": None}


def _arch_flags(model, name) -> dict:
    hc = model.head_configs[name]
    return {k: hc.get(k, v) for k, v in _ARCH_DEFAULTS.items()}


def _saved_arch_flags(model, name) -> dict:
    """The flags a checkpoint stores: only those off their defaults, so code that predates a flag still reads it."""
    return {k: v for k, v in _arch_flags(model, name).items() if v != _ARCH_DEFAULTS[k]}


def _hide_cells(feats, share, rng):
    """Drop the same random ``share`` of the cells from all ``T`` steps of each window.

    ``[B, T, N, D]`` -> ``[B, T, n, D]`` and the indices of the kept cells ``[B, n]``."""
    B, T, N, D = feats.shape
    keep = max(1, round(N * (1 - share)))
    idx = torch.rand(B, N, device=feats.device, generator=rng).argsort(dim=1)[:, :keep].sort(dim=1).values
    return feats.gather(2, idx[:, None, :, None].expand(B, T, keep, D)), idx


def _saved_predictor(slot_preds, name) -> dict:
    if name not in slot_preds:
        return {}
    sp, sp_opt = slot_preds[name]
    return {"slot_predictor": {"model": sp.state_dict(), "optimizer": sp_opt.state_dict()}}


def _validated(cfg, name, epoch) -> bool:
    """Validation results of ``epoch`` exist and are not left over from an earlier run in the same folder."""
    run = os.path.join(cfg.output, name)
    results = os.path.join(run, "eval", f"results-{epoch:02d}.pkl")
    ckpt = os.path.join(run, "checkpoints", f"model-{epoch:02d}.pt")
    return os.path.exists(results) and os.path.getmtime(results) >= os.path.getmtime(ckpt)


def _check_arch_flags(model, name, ckpt, strict):
    """Error on a flag mismatch when evaluating; warn (warm start) when training."""
    saved = {**_ARCH_DEFAULTS, **ckpt.get("arch_flags", {})}
    current = _arch_flags(model, name)
    if saved != current:
        msg = f"[{name}] checkpoint arch flags {saved} != config {current}"
        if strict:
            raise ValueError(msg)
        print(f"  {msg}: warm start")


# ---------------------------------------------------------------------------
# Training loop — one encode → N independent temporal trainings
#
# Works for 1 head or N heads — same code path either way.
# Each head has its own optimizer, checkpoint directory, and wandb
# writer.  Losses are never summed — ``.backward()`` flows only through that
# head's temporal + classifier parameters.  The shared encoder is frozen;
# each clip-step is encoded once and reused by every head (shared_encoder.py).
# ---------------------------------------------------------------------------
def train(cfg, model, traindata_loader, begin_epoch,
          testdata_loader=None, validation_epoch_step=10,
          opt_state_dicts=None, wandb_resume_id=None, pred_state_dicts=None, random_state=None):
    """Train a MultiHeadVJEPA: encode each clip-step once (frozen encoder), then loop heads sequentially.

    Heads are trained **independently** — different losses, different
    optimizers, different checkpoints.  Each head's ``.backward()`` only
    touches that head's parameters.

    If ``testdata_loader`` is provided, validation runs every
    ``validation_epoch_step`` epochs and metrics are logged to wandb.
    """
    head_names = list(model.heads.keys())

    # -------------------------------------------------------------------
    # Per-head infrastructure
    # -------------------------------------------------------------------
    head_cfgs: dict[str, dict] = {}
    criterion: dict[str, torch.nn.Module] = {}
    optimizer: dict[str, torch.optim.Optimizer] = {}
    output_dirs: dict[str, str] = {}
    autocast_ctx: dict[str, object] = {}
    amp_ctx: dict = {}
    slot_preds: dict[str, tuple] = {}   # name -> (predictor, its optimizer), see slot_pred.py
    pred_err: dict[str, list] = {}
    goal_stats: dict[str, list] = {}    # per batch: grid variance, error of copying the current grid[, error on the hidden cells]
    # Own random stream for hidden cells.
    hide_rng = torch.Generator(device=cfg.device).manual_seed(cfg.seed + 7919)

    for name in head_names:
        hc = model.head_configs.get(name, {})
        head_cfgs[name] = dict(cfg)
        for k in ("dim_latent", "dropout", "rnn_state_size", "rnn_cell_num",
                   "mamba_d_state", "mamba_d_conv", "mamba_expand", "mamba_version",
                   "num_slots", "slot_dim", "num_ssm_blocks", "top_k", "eps_random",
                   "use_inverted_attention", "balance_weight",
                   "recency_lambda", "recency_rho", "gumbel_sigma", "mamba_step_grad", "amp_dtype",
                   "slot_init_std", "bptt_horizon", "slot_pred_weight", "slot_pred_goal", "cell_hide", "lr",
                   *_ARCH_DEFAULTS):
            if k in hc:
                head_cfgs[name][k] = hc[k]

        output_dir = os.path.join(cfg.output, name)
        output_dirs[name] = output_dir
        os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=True)
        with open(os.path.join(output_dir, "cfg.yml"), "w") as f:
            yaml.dump(head_cfgs[name], f, default_flow_style=False)

        # Build head-specific loss
        head_easy = EasyDict(head_cfgs[name])
        head_easy.device = cfg.device
        criterion[name] = build_loss(head_easy)

        # Build head-specific optimizer (only head params, not shared encoder)
        opt, _ = build_optimizer(
            EasyDict({"lr": head_cfgs[name]["lr"]}),
            model.heads[name],
            None,
        )
        optimizer[name] = opt
        if head_cfgs[name]["lr"] != cfg.lr:
            print(f"  [{name}] lr {head_cfgs[name]['lr']:g} (run lr {cfg.lr:g})")
        if head_cfgs[name].get("cell_hide", 0.0):
            head = model.heads[name]
            if head_cfgs[name].get("bptt_horizon", 1) == 1 or head.temporal_type not in ("slotssm", "sparse_slotssm"):
                raise ValueError(f"[{name}] cell_hide needs a slot head and bptt_horizon > 1")
        if head_cfgs[name].get("slot_pred_weight", 0.0):
            head = model.heads[name]
            if head_cfgs[name].get("bptt_horizon", 1) == 1 or head.temporal_type not in ("slotssm", "sparse_slotssm"):
                raise ValueError(f"[{name}] slot_pred_weight needs a slot head and bptt_horizon > 1")
            on_grid = head_cfgs[name].get("slot_pred_goal", "change") == "grid"
            sp = SlotPredictor(head_cfgs[name]["slot_dim"], head.encoder.embed_dim, cfg.device, cfg.seed,
                               **({"cells": head._grid_size} if on_grid else {}))
            sp_opt = torch.optim.Adam(sp.parameters(), lr=1e-3)
            sd = (pred_state_dicts or {}).get(name)
            if sd:
                sp.load_state_dict(sd["model"])
                sp_opt.load_state_dict(sd["optimizer"])
            slot_preds[name], pred_err[name] = (sp, sp_opt), []
            print(f"  [{name}] slots also predict the next frames, weight {head_cfgs[name]['slot_pred_weight']:g} "
                  f"(training only, {sum(p.numel() for p in sp.parameters()) / 1e6:.2f}M)")
        if head_cfgs[name].get("bptt_horizon", 1) != 1:
            why = model.heads[name].window_unsupported()
            if why and model.heads[name].temporal_type in ("slotssm", "sparse_slotssm", "mamba"):
                # The per-step path would keep every step's graph but pass no gradient through the Mamba state.
                raise ValueError(f"[{name}] bptt_horizon > 1 on a Mamba head: {why}")
            mode = "per-step forward" if why else "parallel window forward"
            print(f"  [{name}] bptt_horizon={head_cfgs[name]['bptt_horizon']} ({mode})")

        # Restore optimizer state when resuming from a checkpoint
        opt_sd = (opt_state_dicts or {}).get(name)
        if opt_sd is not None:
            opt.load_state_dict(opt_sd)
            if opt.param_groups[0]["lr"] != head_cfgs[name]["lr"]:
                print(f"  [{name}] WARNING: keeps the checkpoint's lr {opt.param_groups[0]['lr']:g}, "
                      f"not --lr {head_cfgs[name]['lr']:g}")

        autocast_ctx[name] = _autocast_for(head_cfgs[name].get("amp_dtype", "fp32"), amp_ctx)

    # Frozen encoder with 2+ heads: each clip-step is encoded once per batch (None otherwise).
    shared = shared_encoder.SharedEncoder.create(model, head_names, autocast_ctx, cfg)

    # -------------------------------------------------------------------
    # Shared wandb writer — ONE run for all heads with metric names
    # prefixed by head.  wandb.init(reinit=True) finishes the previous
    # run, so per-head writers silently killed each other (head 2's init
    # would finish head 1's run → "Run is finished" on next log).
    # -------------------------------------------------------------------
    merged_cfg = dict(cfg)
    merged_cfg["heads"] = list(head_names)
    shared_writer = init_wandb_for_head(
        "-".join(head_names) if len(head_names) > 1 else head_names[0],
        merged_cfg, cfg.output, begin_epoch,
        resume_id=wandb_resume_id,
    )
    _wandb_run_id = shared_writer.id  # stored once, used for all head checkpoints

    # I/O overlap (see train_overlap): side-stream H2D, early next-epoch iterator, background checkpoint writes.
    copy_stream = torch.cuda.Stream() if torch.device(cfg.device).type == "cuda" else None
    ckpt_saver = train_overlap.AsyncSaver()
    early_iter = None

    # -------------------------------------------------------------------
    # Per-video temporal loop — MOVAD-style: each clip passes through
    # the full model (encoder → projection → temporal → classifier).
    # -------------------------------------------------------------------
    def _run_temporal_loop(head, video_data, data_info, fb, v_len, head_name, opt, after_first_step=None,
                           enc=None):
        """MOVAD-style temporal training loop.

        Each clip ``[B, C, NF, H, W]`` passes through the full model:
        ``head(clip, state)`` handles Swin→pool→proj→LSTM→classifier
        (or equivalent ViT path) in one call.  ``enc`` (shared frozen encoder)
        maps a clip-step to its encoder output, passed as ``enc_out``.

        Backprop cadence is controlled by the ``bptt_horizon`` head config:
          * ``1`` (default)          — per-frame truncated BPTT, hidden state
                                       detached every clip-step (original MOVAD
                                       behavior; starves a recurrent model of
                                       temporal gradient).
          * ``window`` / ``VCL - NF``— full-window BPTT: unroll the whole
                                       window and backprop through all clip-
                                       positions at once, detaching the hidden
                                       state only at the window boundary.  This
                                       is what lets an LSTM actually learn.
          * integer N                — chunked BPTT: backward every N clip-steps.
        """
        toa_batch = data_info[:, 2]
        tea_batch = data_info[:, 3]
        video_len_orig = data_info[:, 0]

        hc = head_cfgs[head_name]
        bptt = hc.get("bptt_horizon", 1)
        grad_clip = hc.get("grad_clip", None)
        n_clip_steps = v_len - fb
        if bptt in (None, "window", float("inf"), "full"):
            bptt = n_clip_steps
        bptt = max(int(bptt), 1)
        window = bptt > 1 and head.supports_window()
        if bptt > 1 and not window and any(getattr(m, "mamba_step_grad", False) for m in head.modules()):
            raise ValueError("bptt_horizon > 1 under mamba_step_grad needs a head with forward_window (Mamba2)")
        # bptt > 1 keeps every step's graph until the backward: a trained encoder recomputes its activations instead.
        head._ckpt_encoder = bptt > 1 and enc is None and bool(cfg.get("train_encoder", False))
        if window:
            return _run_window_loop(head, video_data, data_info, fb, v_len, head_name, opt, bptt, grad_clip,
                                    after_first_step, enc)

        # Recurrent models keep (h, c) on the autograd graph between clip-steps
        # so backward can unroll through time; detachment happens at chunk
        # boundaries below instead of inside the model every frame.
        if bptt > 1 and getattr(head.temporal, "detach_every_step", None) is not None:
            head.temporal.detach_every_step = False

        state = None
        slot_diag = {}
        total_loss_val = 0.0
        loss_hist = []  # per-step losses on device; read once per batch (no per-step sync)
        frame_count = 0

        acc_loss = None
        steps_since_bwd = 0

        for i in range(fb, v_len):
            target = gt_cls_target(i, toa_batch, tea_batch).long()
            clip = video_data[:, :, i - fb:i, :, :]   # [B, C, NF, H, W]

            with autocast_ctx[head_name]:
                if enc is None:
                    output, state = head(clip, state)
                else:
                    output, state = head(clip, state, enc_out=functools.partial(enc, i))

            flt = i >= video_len_orig
            target[flt] = -100
            output[flt] = -100

            if head_cfgs[head_name].get("apply_softmax", False):
                output = output.softmax(dim=1)

            loss = criterion[head_name](output, target)

            # MoE-style load balancing: keeps every slot in use.  Without it the
            # gate starves slots (coverage 0.46 at top_k=4), which is what made
            # the sparse gate worse than random routing.
            balance_weight = head_cfgs[head_name].get("balance_weight", 0.0)
            if balance_weight > 0 and hasattr(head, "temporal") and hasattr(head.temporal, "_balance"):
                bal = head.temporal._balance
                if isinstance(bal, torch.Tensor) and bal.item() > 0:
                    loss = loss + balance_weight * bal

            # Inverted-attention slot usage.  Sharpening that softmax starves
            # slots -- measured at init, the fraction of slots above 15% of fair
            # share is 1.00 / 0.99 / 0.73 / 0.52 / 0.45 at logit_scale
            # 1 / 2 / 4 / 8 / 16, with the worst slot at exactly 0.000 by scale
            # 8 -- and training drives it to ~0.  Nothing else pushes back: the
            # classifier pools over slots, so a dead slot is free, and there is
            # no reconstruction objective to make it expensive.
            #
            # `_attn_usage` is the mean squared deviation of the per-frame slot
            # mass from fair share, summed over blocks. 0 when the patches are
            # spread evenly. Unlike `_balance` above (which acts on the GATE's
            # routing) this acts on the patch-to-slot assignment itself.
            # CLAMPED. The weight sits ~5x below the measured divergence
            # threshold (the penalty alone is stable at lr 5e-05 and diverges at
            # 5e-04), so normal operation never reaches the cap -- it is a safety
            # net for a numerical spike, which is the one failure mode that would
            # lose the whole run. Beyond the cap the gradient is zero, which is
            # the right behaviour for a net that only engages in a regime you
            # would otherwise lose the run in.
            #
            # Default cap 10.0 against a measured 2.3 at logit_scale 16, i.e.
            # several times the initial value.
            attn_usage_weight = head_cfgs[head_name].get("attn_usage_weight", 0.0)
            attn_usage_cap = head_cfgs[head_name].get("attn_usage_cap", 10.0)
            if attn_usage_weight > 0 and hasattr(head, "temporal") \
                    and hasattr(head.temporal, "_attn_usage"):
                use = head.temporal._attn_usage
                if isinstance(use, torch.Tensor) and use.requires_grad:
                    loss = loss + attn_usage_weight * torch.clamp(
                        use, max=attn_usage_cap)

            if hasattr(head, "temporal") and hasattr(head.temporal, "_slot_mass_min"):
                _mass_min = head.temporal._slot_mass_min
                if not (isinstance(_mass_min, torch.Tensor) and torch.isnan(_mass_min)):
                    slot_diag["mass_min"] = min(slot_diag.get("mass_min", 999.0), float(_mass_min))
                    slot_diag["mass_mean"] = slot_diag.get("mass_mean", 0.0) + float(head.temporal._slot_mass_mean)
                    slot_diag["usage_frac"] = min(slot_diag.get("usage_frac", 999.0), float(head.temporal._slot_usage_frac))
                    slot_diag["_count"] = slot_diag.get("_count", 0) + 1
                    # The penalty the loss is being charged, so it is watchable
                    # alongside the diagnostic it is meant to reduce.
                    _use = getattr(head.temporal, "_attn_usage", None)
                    if isinstance(_use, torch.Tensor):
                        slot_diag["usage_penalty"] = (slot_diag.get("usage_penalty", 0.0)
                                                      + float(_use.detach()))

            # Accumulate the loss across clip-steps; backprop through time
            # (chunked BPTT) only at boundaries.
            acc_loss = loss if acc_loss is None else acc_loss + loss
            loss_hist.append(loss.detach())
            if i == v_len - 1:
                # Read before the last backward so it still overlaps the next batch fetch.
                for v in torch.stack(loss_hist).tolist():
                    total_loss_val += v
            frame_count += 1
            steps_since_bwd += 1

            boundary = (steps_since_bwd >= bptt) or (i == v_len - 1)
            if boundary:
                opt.zero_grad()
                acc_loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in head.parameters() if p.requires_grad], grad_clip)
                opt.step()
                # Detach the recurrent state at the chunk boundary (LSTM: (h, c)).
                # SSMs like Mamba/Slot carry their own cache and need no detach.
                if isinstance(state, tuple):
                    state = (state[0].detach(), state[1].detach())
                acc_loss = None
                steps_since_bwd = 0
                # Once per batch, after the first optimizer step (starts the next batch's H2D copy).
                if after_first_step is not None:
                    after_first_step()
                    after_first_step = None

        return total_loss_val, frame_count, slot_diag

    def _run_window_loop(head, video_data, data_info, fb, v_len, head_name, opt, bptt, grad_clip,
                         after_first_step=None, enc=None):
        """``bptt_horizon`` > 1 for heads with ``forward_window``.

        Each chunk of ``bptt`` clip-steps is encoded step by step, run through the
        temporal model in one pass and backpropagated as one summed loss, with the
        recurrent state carried (detached) into the next chunk.
        """
        hcfg = head_cfgs[head_name]
        if hcfg.get("attn_usage_weight", 0.0) > 0:
            raise NotImplementedError("attn_usage_weight is not supported with bptt_horizon > 1")
        toa_batch = data_info[:, 2]
        tea_batch = data_info[:, 3]
        video_len_orig = data_info[:, 0]
        balance_weight = hcfg.get("balance_weight", 0.0)
        state = None
        total_loss_val = 0.0
        loss_hist = []
        frame_count = 0
        slot_diag = {}
        for c0 in range(fb, v_len, bptt):
            steps = range(c0, min(c0 + bptt, v_len))
            sp, sp_opt = slot_preds.get(head_name, (None, None))
            on_grid = hcfg.get("slot_pred_goal", "change") == "grid"
            head._pred_log = ({} if on_grid else {"cells": []}) if sp is not None else None
            with autocast_ctx[head_name]:
                feats = torch.stack([head.encode(video_data[:, :, i - fb:i, :, :],
                                                 None if enc is None else functools.partial(enc, i))
                                     for i in steps], dim=1)
                grid, cells = feats, None
                if hcfg.get("cell_hide", 0.0):
                    feats, idx = _hide_cells(feats, hcfg["cell_hide"], hide_rng)
                    cells = (idx, grid.shape[2])
                logits, state = head.forward_window(feats, state, cells)   # [B, T, 2]
                aux = None
                if (sp is not None or on_grid) and len(steps) > SLOT_PRED_AHEAD:
                    valid = torch.stack([i < video_len_orig for i in steps], dim=1)
                    if sp is None:          # prediction off: only log the grid's variance and copy error
                        goal_stats.setdefault(head_name, []).append(torch.stack(grid_goal(grid, valid)[-2:]))
                if sp is not None:
                    log, head._pred_log = head._pred_log, None
                    if len(steps) > SLOT_PRED_AHEAD:
                        if on_grid:
                            aux, *stats = sp.grid_loss(log["slots"], grid, valid, None if cells is None else cells[0])
                            goal_stats.setdefault(head_name, []).append(torch.stack(stats))
                        else:
                            aux = sp.loss(log["slots"], torch.stack(log["cells"], dim=1), valid)
                        pred_err[head_name].append(aux.detach() / (len(steps) - SLOT_PRED_AHEAD))
                    del log
            tmp = getattr(head, "temporal", None)
            mm = getattr(tmp, "_slot_mass_min", None)
            if mm is not None and not (isinstance(mm, torch.Tensor) and torch.isnan(mm)):
                # Inverted-attention usage, as the per-step loop logs it (these are means over the chunk).
                n = len(steps)
                slot_diag["mass_min"] = min(slot_diag.get("mass_min", 999.0), float(mm))
                slot_diag["mass_mean"] = slot_diag.get("mass_mean", 0.0) + n * float(tmp._slot_mass_mean)
                slot_diag["usage_frac"] = min(slot_diag.get("usage_frac", 999.0), float(tmp._slot_usage_frac))
                slot_diag["_count"] = slot_diag.get("_count", 0) + n
                use = getattr(tmp, "_attn_usage", None)
                if isinstance(use, torch.Tensor):
                    slot_diag["usage_penalty"] = slot_diag.get("usage_penalty", 0.0) + n * float(use.detach())
            bal = getattr(tmp, "_balance", None)                           # [T] for sparse heads
            acc_loss = None
            for j, i in enumerate(steps):
                target = gt_cls_target(i, toa_batch, tea_batch).long()
                flt = i >= video_len_orig
                target[flt] = -100
                output = logits[:, j].masked_fill(flt.unsqueeze(1), -100)
                if hcfg.get("apply_softmax", False):
                    output = output.softmax(dim=1)
                loss = criterion[head_name](output, target)
                if balance_weight > 0 and isinstance(bal, torch.Tensor) and bal.dim() == 1:
                    loss = loss + balance_weight * bal[j].clamp(min=0)   # the per-step loop adds it only when > 0
                acc_loss = loss if acc_loss is None else acc_loss + loss
                loss_hist.append(loss.detach())
                frame_count += 1
            if steps[-1] == v_len - 1:
                # Read before the last backward so it still overlaps the next batch fetch.
                for v in torch.stack(loss_hist).tolist():
                    total_loss_val += v
            opt.zero_grad()
            if aux is not None:
                sp_opt.zero_grad()
                acc_loss = acc_loss + hcfg["slot_pred_weight"] * aux
            acc_loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in head.parameters() if p.requires_grad], grad_clip)
            opt.step()
            if aux is not None:
                sp_opt.step()
            if after_first_step is not None:
                after_first_step()
                after_first_step = None
        return total_loss_val, frame_count, slot_diag

    # -------------------------------------------------------------------
    # Epoch loop
    # -------------------------------------------------------------------
    model.train(True)
    if begin_epoch > 0:
        val_step = validation_epoch_step if testdata_loader is not None else None
        # A validation that the stop cut off (its checkpoint is written before it).
        if (val_step and begin_epoch % val_step == 0 and all(n in (opt_state_dicts or {}) for n in head_names)
                and not all(_validated(cfg, n, begin_epoch) for n in head_names)):
            print(f"\n  === Validation at epoch {begin_epoch} (missing) ===")
            with torch.random.fork_rng(devices=[]):   # its loader's draw is counted below
                _evaluate_model(cfg, model, testdata_loader, begin_epoch, writer=shared_writer,
                                autocast_ctx=autocast_ctx)
            torch.cuda.empty_cache()
            gc.collect()
            model.train(True)
        if random_state is not None and random_state["seed"] != cfg.seed:
            print(f"  [resume] seed changed from {random_state['seed']} to {cfg.seed}: new data order and augmentations")
        elif random_state is not None:
            resume_state.restore(random_state, cfg.device, hide_rng)
            print("  [resume] random state restored: data order, augmentations and dropout continue")
        elif resume_state.recalculate(cfg, model.heads, head_cfgs, autocast_ctx, len(traindata_loader), begin_epoch,
                                      val_step, hide_rng):
            print(f"  [resume] random state after epoch {begin_epoch} recalculated (not in the checkpoint; assumes the same "
                  "settings): data order, augmentations and dropout continue")
        else:
            print("  [resume] random state not in the checkpoint and not recalculable without loader workers, a fixed VCL "
                  "and a GPU: data order and augmentations restart from the seed")

    for e in range(begin_epoch, cfg.epochs):
        epoch_losses = {n: 0.0 for n in head_names}
        epoch_frames = {n: 0 for n in head_names}

        # Iterator made near the end of the previous epoch, used only if its RNG prediction held.
        early = train_overlap.take_early_iter(early_iter)
        early_iter = None
        loader_iter = early if early is not None else iter(traindata_loader)
        early = None

        video_data, data_info = next(loader_iter)
        video_data = video_data.to(cfg.device, non_blocking=True)
        data_info = data_info.to(cfg.device, non_blocking=True)

        n_batches = len(traindata_loader)
        pbar = tqdm(range(n_batches), desc=f"Epoch {e+1}/{cfg.epochs}")
        for j in pbar:
            ckpt_saver.check()  # a failed background checkpoint write stops training here
            video_data = torch.swapaxes(video_data, 1, 2)
            v_len = video_data.shape[2]

            # Next epoch's iterator (and its workers) a few batches early; not before validation.
            if (j == max(n_batches - train_overlap.EARLY_BATCHES, 0) and e + 1 < cfg.epochs
                    and not (testdata_loader is not None and (e + 1) % validation_epoch_step == 0)
                    and train_overlap.early_iter_ok(traindata_loader)):
                n_draws = train_overlap.cpu_draws_per_step(model) * (v_len - cfg.NF) * (n_batches - j)
                early_iter = train_overlap.make_early_iter(traindata_loader, n_draws)

            side = None
            if j < n_batches - 1:
                next_video, next_info = next(loader_iter)
                if train_overlap.SideCopy.usable(copy_stream, (next_video, next_info)):
                    side = train_overlap.SideCopy(copy_stream, (next_video, next_info), cfg.device)
                    next_video = next_info = None
                else:
                    next_video = next_video.to(cfg.device, non_blocking=True)
                    next_info = next_info.to(cfg.device, non_blocking=True)

            # Train each head sequentially — MOVAD-style per-frame full forward
            postfix_parts = []
            if shared is not None:
                shared.start_batch(video_data, cfg.NF)
            for hi, name in enumerate(head_names):
                head = model.heads[name]

                total_loss, f_count, slot_diag = _run_temporal_loop(
                    head, video_data, data_info, cfg.NF, v_len, name, optimizer[name],
                    after_first_step=side.issue if side is not None and hi == 0 else None,
                    enc=shared.reader(name) if shared is not None else None,
                )

                epoch_losses[name] += total_loss
                epoch_frames[name] += max(f_count, 1)

                avg_loss = total_loss / max(f_count, 1)
                shared_writer.log({f"{name}/train/loss_step": avg_loss},
                                  step=e * 1000 + int(j * 1000 / n_batches))
                postfix_parts.append(f"{name}:{avg_loss:.3f}")

                if slot_diag:
                    n = slot_diag.pop("_count", 1)
                    shared_writer.log({
                        f"{name}/slots/mass_min": slot_diag["mass_min"],
                        f"{name}/slots/mass_mean": slot_diag["mass_mean"] / n,
                        f"{name}/slots/usage_frac": slot_diag["usage_frac"],
                        f"{name}/slots/usage_penalty":
                            slot_diag.get("usage_penalty", 0.0) / n,
                    }, step=e * 1000 + int(j * 1000 / n_batches))
                    # Also to stdout, so a run is observable without wandb.
                    # usage_frac is the MIN over blocks (worst block) and the
                    # penalty is the SUM over blocks -- different aggregations,
                    # so they need not move together.
                    postfix_parts.append(
                        f"uf:{slot_diag['usage_frac']:.3f}"
                        f" pen:{slot_diag.get('usage_penalty', 0.0) / n:.2f}")
            if shared is not None:
                shared.end_batch()

            pbar.set_postfix_str(" ".join(postfix_parts))

            if j < n_batches - 1:
                if side is not None:
                    next_video, next_info = side.wait()
                video_data = next_video
                data_info = next_info

        # End-of-epoch logging
        print(f"  Epoch {e+1}/{cfg.epochs}")
        for name in head_names:
            e_loss = epoch_losses[name] / max(epoch_frames[name], 1)
            shared_writer.log({f"{name}/train/epoch_loss": e_loss}, step=e * 1000 + 999)
            print(f"    {name}: avg_loss={e_loss:.4f}  ({epoch_frames[name]} frames)")
            if pred_err.get(name):
                e_pred = torch.stack(pred_err[name]).mean().item()
                pred_err[name].clear()
                shared_writer.log({f"{name}/train/pred_error": e_pred}, step=e * 1000 + 999)
                base = "the average cell everywhere" if goal_stats.get(name) else "nothing changes"
                print(f"    {name}: prediction error {e_pred:.4f} (1 = no better than '{base}')")
            if goal_stats.get(name):
                v, c, *hid = torch.stack(goal_stats[name]).mean(dim=0).tolist()
                goal_stats[name].clear()
                shared_writer.log({f"{name}/train/grid_variance": v, f"{name}/train/grid_copy_error": c},
                                  step=e * 1000 + 999)
                print(f"    {name}: grid variance {v:.4f} (towards 0 = bland), "
                      f"error of copying the current grid {c:.4f} (towards 0 = static)")
                if hid:
                    shared_writer.log({f"{name}/train/pred_error_hidden": hid[0]}, step=e * 1000 + 999)
                    print(f"    {name}: prediction error on the cells hidden from the slots {hid[0]:.4f}")

        # Checkpoint
        if (e + 1) % cfg.snapshot_interval == 0:
            if shared is not None:
                shared.check()  # no checkpoint after an in-place change to the shared encoder output
            # Earlier writes finish first; an earlier failure is raised only after this checkpoint is queued.
            ckpt_saver.join()
            rnd_state = resume_state.capture(
                cfg.seed, cfg.device, hide_rng, testdata_loader is not None and (e + 1) % validation_epoch_step == 0)
            for name in head_names:
                ckpt_path = os.path.join(output_dirs[name], "checkpoints", f"model-{e+1:02d}.pt")
                queued = ckpt_saver.save(
                    {
                        "epoch": e,
                        "model_state_dict": _head_state_dict_without_encoder(
                            model.heads[name], train_encoder=cfg.train_encoder
                        ),
                        "optimizer_state_dict": optimizer[name].state_dict(),
                        "wandb_run_id": _wandb_run_id,
                        "mamba_step_grad": _head_step_grad(model, name),
                        "arch_flags": _saved_arch_flags(model, name),
                        "random_state": rnd_state,
                        **_saved_predictor(slot_preds, name),
                    },
                    ckpt_path,
                )
                print(f"    {name} checkpoint → {ckpt_path}" + (" (queued, written in background)" if queued else ""))
            ckpt_saver.check()

        # Validation — free training tensors first to avoid stacking
        if testdata_loader is not None and (e + 1) % validation_epoch_step == 0:
            # Shut down training DataLoader workers to reclaim CPU RAM.
            # torch.cuda.empty_cache() only frees GPU VRAM — the worker pool
            # (num_workers=4) still holds prefetched video batches in system RAM.
            # Deleting the iterator triggers worker-shutdown; gc.collect() forces
            # immediate reclamation before eval loads its own data.
            del loader_iter
            gc.collect()
            torch.cuda.empty_cache()

            ckpt_saver.wait()  # surface a failed checkpoint write before the long validation pass
            print(f"\n  === Validation at epoch {e+1} ===")
            _evaluate_model(cfg, model, testdata_loader, e + 1, writer=shared_writer, autocast_ctx=autocast_ctx)

            # After eval: reclaim eval tensors, then recreate training iterator
            # for the next epoch.
            torch.cuda.empty_cache()
            gc.collect()
            model.train(True)
            # Training iterator is recreated at the top of the next epoch

    if shared is not None:
        shared_encoder.release_host_cache(cfg.device)
    ckpt_saver.wait()  # a failed write must raise before the wandb run is closed
    shared_writer.finish()

    # Save final checkpoint if not already saved at the last epoch
    if cfg.epochs % cfg.snapshot_interval != 0:
        ckpt_saver.join()
        rnd_state = resume_state.capture(cfg.seed, cfg.device, hide_rng, False)
        for name in head_names:
            ckpt_path = os.path.join(output_dirs[name], "checkpoints", f"model-{cfg.epochs:02d}.pt")
            queued = ckpt_saver.save(
                {
                    "epoch": cfg.epochs - 1,
                    "model_state_dict": _head_state_dict_without_encoder(
                        model.heads[name], train_encoder=cfg.train_encoder
                    ),
                    "optimizer_state_dict": optimizer[name].state_dict(),
                    "wandb_run_id": _wandb_run_id,
                    "mamba_step_grad": _head_step_grad(model, name),
                    "arch_flags": _saved_arch_flags(model, name),
                    "random_state": rnd_state,
                    **_saved_predictor(slot_preds, name),
                },
                ckpt_path,
            )
            print(f"    {name} final checkpoint → {ckpt_path}"
                  + (" (queued, written in background)" if queued else ""))
    ckpt_saver.wait()


# ---------------------------------------------------------------------------
# Shared evaluation helper — one encode → evaluate all heads sequentially
# Used by both train-time validation and standalone testing.
# ---------------------------------------------------------------------------
@torch.inference_mode()
def _evaluate_model(cfg, model, testdata_loader, epoch, writer=None, autocast_ctx=None):
    """Run validation/test inference and compute metrics for all heads.

    Each clip passes through the full model (encoder → temporal → classifier)
    matching the original MOVAD evaluation pattern exactly.  A frozen
    encoder's output is computed once per clip and shared by the heads.

    Parameters
    ----------
    cfg : EasyDict
    model : MultiHeadVJEPA
    testdata_loader : DataLoader
    epoch : int — current epoch number (used for result filenames and logging step)
    writer : wandb.Run | None — if provided, metrics are logged to wandb
             under ``<head>/val/<metric>`` for each head.

    Returns
    -------
    dict[str, dict] — per-head metrics dict as returned by ``evaluation()``.
    """
    fb = cfg.NF
    head_names = list(model.heads.keys())

    per_head = {
        n: {
            "targets_all": [], "outputs_all": [], "toas_all": [],
            "teas_all": [], "idxs_all": [], "info_all": [], "frames_counter": [],
        }
        for n in head_names
    }

    model.eval()
    shared = shared_encoder.SharedEncoder.create(model, head_names, autocast_ctx or {}, cfg)
    if shared is not None:
        shared_encoder.release_host_cache(cfg.device)  # pinned blocks cached by the train pass

    for batch_idx, (video_data, data_info) in enumerate(tqdm(testdata_loader, desc=f"Val epoch {epoch}")):
        video_data = video_data.to(cfg.device, non_blocking=True)
        data_info = data_info.to(cfg.device, non_blocking=True)
        video_data = torch.swapaxes(video_data, 1, 2)
        B = video_data.shape[0]
        v_len_max = video_data.shape[2]         # already padded to max in bucket

        video_len_orig = data_info[:, 0]            # [B] — truth for masking
        idx_batch = data_info[:, 1]
        toa_batch = data_info[:, 2]
        tea_batch = data_info[:, 3]
        info_batch = data_info[:, 7:11]

        if shared is not None:
            shared.start_batch(video_data, fb)
        for name in head_names:
            head = model.heads[name]
            enc = shared.reader(name) if shared is not None else None

            t_shape = (B, v_len_max - fb)
            targets = torch.full(t_shape, -100).to(cfg.device)
            outputs = torch.full(t_shape, -100, dtype=torch.float).to(cfg.device)

            state = None
            for i in range(fb, v_len_max):
                target = gt_cls_target(i, toa_batch, tea_batch).long()
                clip = video_data[:, :, i - fb:i, :, :]   # [B, C, NF, H, W]
                _ac = autocast_ctx.get(name, nullcontext()) if autocast_ctx else nullcontext()
                with _ac:
                    if enc is None:
                        output, state = head(clip, state)   # full forward: encoder → temporal → classifier
                    else:
                        output, state = head(clip, state, enc_out=functools.partial(enc, i))

                # Mask padded positions — identical pattern to training loop
                flt = i >= video_len_orig
                target[flt] = -100
                output[flt] = -100

                # fp32 softmax: bf16 probabilities round to 1.0 above logit ~6
                if cfg.get("apply_softmax", False):
                    output = output.float().softmax(dim=1)

                targets[:, i - fb] = target.clone()
                # Store class-1 probability (not raw logit) so threshold 0.5 is meaningful
                prob = output if cfg.get("apply_softmax", False) else output.float().softmax(dim=1)
                outputs[:, i - fb] = prob[:, 1].clone()

            res = per_head[name]
            # Append per-video results, filtering out padded frames
            for b in range(B):
                vl = int(video_len_orig[b].item())
                valid_frames = vl - fb
                if valid_frames <= 0:
                    continue
                res["targets_all"].append(targets[b, :valid_frames].tolist())
                res["outputs_all"].append(outputs[b, :valid_frames].tolist())
                res["toas_all"].append(toa_batch[b].item())
                res["teas_all"].append(tea_batch[b].item())
                res["idxs_all"].append(idx_batch[b].item())
                res["info_all"].append(info_batch[b].tolist())
                res["frames_counter"].append(vl)
        if shared is not None:
            shared.end_batch()

        # Periodically flush the CUDA caching allocator to release any
        # cached-but-unusable blocks back to the OS.
        if batch_idx % 50 == 0:
            torch.cuda.empty_cache()
    if shared is not None:
        shared_encoder.release_host_cache(cfg.device)

    # Save and evaluate per-head
    import pickle

    all_metrics = {}
    for name in head_names:
        res = per_head[name]
        head_output = os.path.join(cfg.output, name)
        eval_dir = os.path.join(head_output, "eval")
        os.makedirs(eval_dir, exist_ok=True)
        filename = os.path.join(eval_dir, f"results-{epoch:02d}.pkl")

        with open(filename + ".tmp", "wb") as f:
            pickle.dump(
                {
                    "targets": res["targets_all"],
                    "outputs": res["outputs_all"],
                    "toas": np.array(res["toas_all"]).reshape(-1),
                    "teas": np.array(res["teas_all"]).reshape(-1),
                    "idxs": np.array(res["idxs_all"]).reshape(-1),
                    "info": np.array(res["info_all"]).reshape(-1, 4),
                    "frames_counter": np.array(res["frames_counter"]).reshape(-1),
                },
                f,
            )
        os.replace(filename + ".tmp", filename)   # never a half-written results file

        content = movad_utils.load_results(filename)
        (auc_roc, auc_pr, f1_one, f1_mean, accuracy,
         report, eval_per_class, eval_per_class_ego) = evaluation(FPS=cfg.FPS, **content)
        all_metrics[name] = {
            "auc_roc": auc_roc, "auc_pr": auc_pr, "f1": f1_one,
            "f1_mean": f1_mean, "accuracy": accuracy,
        }

        # Log to wandb if writer provided (train-time validation)
        if writer is not None:
            try:
                writer.log({
                    f"{name}/val/auc_roc": auc_roc,
                    f"{name}/val/auc_pr": auc_pr,
                    f"{name}/val/f1": f1_one,
                    f"{name}/val/f1_mean": f1_mean,
                    f"{name}/val/accuracy": accuracy,
                }, step=max(epoch * 1000 - 1, writer.step))   # a validation redone on resume logs at the next step
            except Exception:
                pass

        print(f"  [{name}] validation results (epoch {epoch}):")
        print_results(cfg, auc_roc, auc_pr, f1_one, f1_mean, accuracy,
                      report, eval_per_class, eval_per_class_ego)

    return all_metrics


# ---------------------------------------------------------------------------
# Standalone testing — load checkpoints and evaluate
# ---------------------------------------------------------------------------
@torch.inference_mode()
def test(cfg, model, testdata_loader, epoch):
    head_names = list(model.heads.keys())
    autocast_ctx: dict[str, object] = {}
    amp_ctx: dict = {}
    for name in head_names:
        hc = model.head_configs.get(name, {})
        autocast_ctx[name] = _autocast_for(hc.get("amp_dtype", cfg.get("amp_dtype", "fp32")), amp_ctx)
    return _evaluate_model(cfg, model, testdata_loader, epoch, writer=None, autocast_ctx=autocast_ctx)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cfg = parse_configs()
    set_deterministic(cfg.seed)

    # NF already synced to num_frames in parse_configs

    # --- Data --------------------------------------------------------------
    if cfg.phase == "train":
        # Training loader — always raw video
        traindata_loader, _ = setup_dota(
            Dota, cfg, num_workers=cfg.num_workers,
            VCL=cfg.get("VCL", None), phase="train",
            video_dtype=_train_video_dtype(cfg),
        )

        # Validation loader — always raw video (per-clip full-model forward)
        testdata_loader = None
        if cfg.get("enable_validation", False):
            test_cfg = copy.deepcopy(cfg)
            test_cfg.batch_size = cfg.val_batch_size
            _, testdata_loader = setup_dota(
                Dota, test_cfg, num_workers=cfg.num_workers,
                VCL=None, phase="test",
            )

    elif cfg.phase == "test":
        traindata_loader = None
        test_cfg = copy.deepcopy(cfg)
        test_cfg.batch_size = cfg.val_batch_size
        _, testdata_loader = setup_dota(
            Dota, test_cfg, num_workers=cfg.num_workers,
            VCL=None, phase="test",
        )

    # --- Model -------------------------------------------------------------
    epoch_val = 0
    model = build_multi_head_vjepa(cfg)

    # Resume / load checkpoints per head
    opt_state_dicts = {}
    pred_state_dicts = {}
    wandb_resume_id = None
    random_state = None
    if cfg.epoch != -1:
        for name, head in model.heads.items():
            head_output = os.path.join(cfg.output, name)
            try:
                ckpt_cfg = EasyDict({
                    "output": head_output,
                    "epoch": cfg.epoch,
                    "device": cfg.device,
                })
                ckpt = movad_utils.load_checkpoint(ckpt_cfg)
                _check_step_grad(model, name, ckpt)
                _check_arch_flags(model, name, ckpt, strict=False)
                _load_head_state_dict(head, ckpt["model_state_dict"],
                                      strict=cfg.train_encoder)
                opt_state_dicts[name] = ckpt.get("optimizer_state_dict")
                pred_state_dicts[name] = ckpt.get("slot_predictor")
                if wandb_resume_id is None:
                    wandb_resume_id = ckpt.get("wandb_run_id")
                if random_state is None:
                    random_state = ckpt.get("random_state")
                ep = ckpt["epoch"] + 1
                print(f"  [{name}] resumed from epoch {ep}")
            except FileNotFoundError:
                print(f"  [{name}] no checkpoint at epoch {cfg.epoch} — starting fresh")
        epoch_val = cfg.epoch if cfg.epoch > 0 else 0

    if cfg.phase == "train":
        val_step = cfg.get("validation_epoch_step", 10)
        if testdata_loader is not None:
            val_step = min(val_step, cfg.epochs)
        train(cfg, model, traindata_loader, epoch_val,
              testdata_loader=testdata_loader,
              validation_epoch_step=val_step,
              opt_state_dicts=opt_state_dicts, pred_state_dicts=pred_state_dicts,
              wandb_resume_id=wandb_resume_id, random_state=random_state)

    elif cfg.phase == "test":
        if cfg.epoch == -1:
            cfg.epoch = 0
        # Load each head's checkpoint
        for name, head in model.heads.items():
            head_output = os.path.join(cfg.output, name)
            try:
                ckpt_cfg = EasyDict({
                    "output": head_output,
                    "epoch": cfg.epoch,
                    "device": cfg.device,
                })
                ckpt = movad_utils.load_checkpoint(ckpt_cfg)
                _check_step_grad(model, name, ckpt)
                _check_arch_flags(model, name, ckpt, strict=True)
                _load_head_state_dict(head, ckpt["model_state_dict"])
                ep = ckpt["epoch"] + 1
                print(f"  [{name}] loaded checkpoint epoch {ep}")
            except FileNotFoundError:
                print(f"  [{name}] WARNING: no checkpoint at epoch {cfg.epoch}")
        test(cfg, model, testdata_loader, cfg.epoch)
