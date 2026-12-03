"""
Check that the training speed-ups are bit-identical on this GPU / torch build (run once per new machine, e.g. Colab).

Usage, from the repo root (../vjepa2 must exist, as for training):
    python tests/check_speedups.py                                   # data from the config's data_path, if present
    python tests/check_speedups.py --data_path /content/DoTA_dataset
    python tests/check_speedups.py --checkpoint_path /path/vjepa2_1_vitb_dist_vitG_384.pt --skip data

Each check prints PASS / FAIL / WARN / SKIP; the exit code is 1 if any check FAILs.
  env   GPU name and compute capability; torch, CUDA, cuDNN, triton versions.
  enc   fused RoPE (fast_rope) + fast_encoder vs the original V-JEPA 2.1 encoder at the config's training geometry
        (img_size, num_frames, tubelet, bf16 autocast, B=2), fed like main.train (swapaxes'd clip slices), with the
        fp32 batch and with the bf16 batch of the new data path. Deterministic mode (child process): output, loss
        and every grad bitwise over 2 SGD steps. Default mode (child process): outputs bitwise. Both: eval forward.
  sgd   the fused-SGD self-probe (movad_core.optim) and 20 build_optimizer steps vs torch's foreach SGD, bitwise.
  alloc LD_PRELOAD / malloc replacement (tcmalloc, jemalloc), and whether mallopt is active in a train worker.
  data  a few real train samples through the letterboxed (bf16) read path vs the original pipeline (equal after a
        bf16 cast), plus one val sample (bitwise); uses a temporary subset of --videos videos, never the full split.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import warnings

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CFG = "cfgs/vjepa_sparse_slotssm_topk_4_VCL_64_NF_4_finetuned.yaml"
STATUSES = []


def report(status, name, msg):
    STATUSES.append(status)
    print(f"{status:<5} {name:<10} {msg}", flush=True)


def same_bits(a, b):
    if a is None or b is None:
        return a is None and b is None
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    import torch

    return torch.equal(a.detach().reshape(-1).view(torch.uint8), b.detach().reshape(-1).view(torch.uint8))


def load_cfg(path):
    import yaml
    from easydict import EasyDict

    with open(path) as f:
        return EasyDict(yaml.safe_load(f))


# ---------------------------------------------------------------------------- enc (child process per mode)
def check_encoder(args, det):
    import torch

    if det:
        torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = True  # as main.set_deterministic
    torch.backends.cudnn.deterministic = True
    from easydict import EasyDict

    import vjepa_encoder as VE

    name = "enc/det" if det else "enc/default"
    cfg = load_cfg(args.config)
    ckpt = args.checkpoint_path or cfg.get("checkpoint_path")
    if not (ckpt and os.path.exists(ckpt)):
        report("WARN", name, f"encoder checkpoint {ckpt!r} not found; using random init (still a bitwise test)")
        ckpt = None
    geo = dict(model_name=cfg.get("model_name", "vit_base"), img_size=cfg.get("img_size", 384),
               num_frames=cfg.get("num_frames", 4), tubelet_size=cfg.get("tubelet_size", 2),
               patch_size=cfg.get("patch_size", 16), checkpoint_key=cfg.get("checkpoint_key", "ema_encoder"),
               device="cuda")
    ref = VE.build_vjepa2_encoder(EasyDict(geo, checkpoint_path=ckpt, compile=True))  # original modules
    fast = VE.build_vjepa2_encoder(EasyDict(geo, checkpoint_path=None, compile=False))  # the training build
    if type(ref.encoder).__name__ != "VisionTransformer" or any(
            type(m).__name__ == "FastRoPEAttention" for m in ref.modules()):
        report("FAIL", name, "reference encoder is patched, so the comparison would test nothing")
        return
    fast.encoder.load_state_dict(ref.encoder.state_dict(), strict=True)
    FR = sys.modules.get("fast_rope")
    n_fr = sum(type(m).__name__ == "FastRoPEAttention" for m in fast.modules())
    fe = type(fast.encoder).__name__ == "FastVisionTransformer"
    if FR is None or n_fr == 0:
        report("WARN", name, "fused RoPE not installed (no triton?): no RoPE speed-up, outputs unaffected")
    if not fe:
        report("WARN", name, "fast_encoder not installed (vjepa2 forward source changed?)")
    calls = [0]
    if FR is not None:
        _apply = FR._RopeQKV.apply

        def counted(*a):
            calls[0] += 1
            return _apply(*a)

        FR._RopeQKV.apply = counted

    B, NF, S = args.batch, geo["num_frames"], geo["img_size"]
    N = (NF // geo["tubelet_size"]) * (S // geo["patch_size"]) ** 2
    g = torch.Generator().manual_seed(0)
    video = torch.randn(B, NF + 2, 3, S, S, generator=g)  # [B, T, C, H, W] as the loader yields it
    W = torch.randn(1, N, ref.embed_dim, generator=g).cuda()
    batches = {"orig": video, "fast": video, "fast_bf16": video.to(torch.bfloat16)}
    models = {"orig": ref, "fast": fast, "fast_bf16": fast}
    if not det:  # a rerun of the original shows the run-to-run grad noise of default mode
        batches["orig_rerun"], models["orig_rerun"] = video, ref
    vids = {k: v.cuda().swapaxes(1, 2) for k, v in batches.items()}  # main.train: H2D, then swapaxes
    models = {k: copy.deepcopy(m).cuda().train().requires_grad_(True) for k, m in models.items()}
    opts = {k: torch.optim.SGD(m.parameters(), lr=5e-5, momentum=0.9) for k, m in models.items()}
    diffs = {"fast": [], "fast_bf16": []}
    n_grads, n_fast_fwd = 0, 0
    for step in range(2 if det else 1):
        rec = {}
        for k, m in models.items():
            x = vids[k][:, :, step:step + NF]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = m(x, return_patches=True)
                loss = (z.float() * W).mean()
            opts[k].zero_grad(set_to_none=True)
            loss.backward()
            rec[k] = (z.detach(), loss.detach(), {n: p.grad for n, p in m.named_parameters()})
            n_fast_fwd += k.startswith("fast")
        z0, l0, g0 = rec["orig"]
        n_grads = len(g0)
        n_gd = {}
        for k in rec:
            z1, l1, g1 = rec[k]
            gd = [f"step{step}:grad:{n}" for n in g0 if not same_bits(g0[n], g1[n])]
            n_gd[k] = len(gd)
            if k in diffs:
                diffs[k] += [f"step{step}:output"] * (not same_bits(z0, z1))
                diffs[k] += [f"step{step}:loss"] * (not same_bits(l0, l1))
                diffs[k] += gd if det else []
        if not det:
            report("INFO", name, f"grads differing from the original run (of {n_grads}): rerun of the original "
                                 f"{n_gd['orig_rerun']}, fast {n_gd['fast']}, fast+bf16 batch {n_gd['fast_bf16']} "
                                 "(attention backward is not deterministic in default mode)")
        if det:
            for o in opts.values():
                o.step()
        del rec
    what = (f"B={B} {S}px NF={NF} tubelet={geo['tubelet_size']} bf16 autocast: "
            + ("output, loss and all {} grads over 2 SGD steps".format(n_grads) if det else "output and loss"))
    for k, d in diffs.items():
        batch = "bf16 batch (new data path)" if k == "fast_bf16" else "fp32 batch"
        report("FAIL" if d else "PASS", name, f"train fwd+bwd, {batch}, {what}: "
               + (f"{len(d)} differ, first {d[:4]}" if d else "bitwise equal"))
    for m in models.values():
        m.eval()
    ok = True
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for rp in (True, False):
            ok &= same_bits(models["orig"](vids["orig"][:, :, 1:1 + NF], return_patches=rp),
                            models["fast"](vids["fast"][:, :, 1:1 + NF], return_patches=rp))
            n_fast_fwd += 1
    report("PASS" if ok else "FAIL", name, "eval forward (inference_mode, bf16, return_patches True/False) "
           + ("bitwise equal" if ok else "DIFFERS"))
    if FR is not None and n_fr:
        depth = len(fast.encoder.blocks)
        active = calls[0] == depth * n_fast_fwd
        report("PASS" if active else "WARN", name,
               f"fused RoPE ran {calls[0]} of {depth * n_fast_fwd} attention calls"
               + ("" if active else " (fell back to the original attention; see the [fast_rope] line)"))
    report("INFO", name, f"fast_encoder {'on' if fe else 'off'}; peak GPU memory "
                         f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


def run_child(args, mode):
    """Runs check_encoder in a fresh process (deterministic mode must be set before CUDA starts)."""
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    if mode == "det":
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    cmd = [sys.executable, "-u", os.path.abspath(__file__), "--_child", mode, "--config", args.config,
           "--batch", str(args.batch)] + (["--checkpoint_path", args.checkpoint_path] if args.checkpoint_path else [])
    p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    seen_fail = False
    for line in p.stdout:
        print(line, end="", flush=True)
        word = line.split(" ", 1)[0]
        if word in ("PASS", "FAIL", "WARN", "SKIP"):
            STATUSES.append(word)
            seen_fail |= word == "FAIL"
    if p.wait() != 0 and not seen_fail:
        report("FAIL", f"enc/{mode}", f"child process exited with {p.returncode}")


# ---------------------------------------------------------------------------- sgd
def check_sgd(cfg):
    import torch
    from easydict import EasyDict

    import movad_core.optim as MO

    dev = torch.device("cuda", torch.cuda.current_device())
    lr = float(cfg.get("lr", 5e-5))
    probe = MO._fused_matches_foreach(dev, lr, 0.9)
    report("PASS" if probe else "WARN", "sgd", f"fused-SGD self-probe on {dev} (lr {lr:g}): "
           + ("bitwise equal to foreach, fused path enabled" if probe
              else "differs from foreach, so training keeps foreach (no speed-up, still identical)"))
    calls = [0]
    _fused = torch._fused_sgd_

    def spy(*a, **k):
        calls[0] += 1
        return _fused(*a, **k)

    shapes = [(2304, 768), (2304,), (768, 768), (3072, 768), (768, 3072), (768,), (512, 1024), (4, 512, 4), (12,)]
    g = torch.Generator(device=dev).manual_seed(0)
    p0 = [torch.randn(s, device=dev, generator=g) * 0.02 for s in shapes]
    holder = torch.nn.ParameterList([torch.nn.Parameter(x.clone()) for x in p0])
    ref = [torch.nn.Parameter(x.clone()) for x in p0]
    opt_repo = MO.build_optimizer(EasyDict(lr=lr), holder, None)[0]
    opt_ref = torch.optim.SGD(ref, lr=lr, momentum=0.9)
    torch._fused_sgd_ = spy
    ok, late, steps = True, len(shapes) - 1, 20
    try:
        for step in range(steps):
            for i, s in enumerate(shapes):
                gr = torch.randn(s, device=dev, generator=g) * 10.0 ** -(step % 5)
                gr = None if (i == late and step < 3) else gr  # a late first grad: mixed momentum state
                holder[i].grad = None if gr is None else gr.clone()
                ref[i].grad = gr
            opt_repo.step()
            opt_ref.step()
            for a, b in zip(holder, ref):
                ba = opt_repo.state.get(a, {}).get("momentum_buffer")
                bb = opt_ref.state.get(b, {}).get("momentum_buffer")
                ok &= same_bits(a, b) and same_bits(ba, bb)
    finally:
        torch._fused_sgd_ = _fused
    ok &= all(gr["fused"] is None for gr in opt_repo.param_groups)  # state_dict unchanged
    report("PASS" if ok else "FAIL", "sgd", f"build_optimizer vs torch SGD (foreach), {steps} steps incl. a late "
           f"first grad: params and momentum {'bitwise equal' if ok else 'DIFFER'}; fused kernel on {calls[0]} steps")


# ---------------------------------------------------------------------------- alloc
def _malloc_owner():
    """(replaced, name): whether malloc resolves outside glibc, and which allocator library is mapped."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        replaced = (ctypes.cast(ctypes.CDLL(None).malloc, ctypes.c_void_p).value
                    != ctypes.cast(libc.malloc, ctypes.c_void_p).value)
    except (OSError, AttributeError):
        return None, None
    name = None
    try:
        with open("/proc/self/maps") as f:
            libs = {ln.rsplit("/", 1)[-1].strip() for ln in f if "malloc" in ln.rsplit("/", 1)[-1]}
        name = ", ".join(sorted(libs)) or None
    except OSError:
        pass
    return replaced, name


class _WorkerProbe:
    def __len__(self):
        return 1

    def __getitem__(self, i):
        import movad_core.dota as dota

        replaced, _ = _malloc_owner()
        return {"mallopt": int(dota._worker_libc is not None), "replaced": int(bool(replaced))}


def check_alloc():
    import torch

    import main  # noqa: F401  (installs the torchvision shim that movad_core.dota needs)
    import movad_core.dota as dota

    pre = os.environ.get("LD_PRELOAD", "")
    replaced, name = _malloc_owner()
    if replaced is None:
        report("SKIP", "alloc", "not a glibc system")
        return
    report("INFO", "alloc", f"LD_PRELOAD={pre or '(unset)'}; malloc replaced in this process: {replaced}"
                            + (f" ({name})" if name else ""))
    dl = torch.utils.data.DataLoader(_WorkerProbe(), batch_size=1, num_workers=1,
                                     worker_init_fn=dota._train_worker_init, collate_fn=dota._train_collate)
    r = next(iter(dl))
    if r["mallopt"].item() and not r["replaced"].item():
        report("PASS", "alloc", "train worker: mallopt + per-batch malloc_trim active (glibc malloc)")
    elif r["replaced"].item():
        report("WARN", "alloc", "train worker: malloc is replaced (LD_PRELOAD), so mallopt/malloc_trim do nothing; "
                                "harmless, but the worker memory settings are off")
    else:
        report("WARN", "alloc", "train worker: mallopt not applied (libc.so.6 without mallopt/malloc_trim)")


# ---------------------------------------------------------------------------- data
def _usable(root, key, n_frames):
    # Dota drops videos whose annotation / frame counts disagree with the metadata
    try:
        with open(os.path.join(root, "annotations", f"{key}.json")) as f:
            n_ann = len(json.load(f)["labels"])
        return n_ann == n_frames == len(os.listdir(os.path.join(root, "frames", key, "images")))
    except (OSError, KeyError, ValueError):
        return False


def _subset(root, n_train, out):
    """A temporary dataset dir: n_train train videos (the two shortest, the rest spread up to the longest) and the
    shortest val video; symlinks to the real frames and annotations."""
    os.makedirs(os.path.join(out, "metadata"))
    for sub in ("frames", "annotations"):
        os.symlink(os.path.join(os.path.abspath(root), sub), os.path.join(out, sub))
    n_val = 0
    for phase, n in (("train", n_train), ("val", 1)):
        src = os.path.join(root, "metadata", f"metadata_{phase}.json")
        if not os.path.exists(src):
            continue
        with open(src) as f:
            meta = json.load(f)
        keys = sorted(meta, key=lambda k: (meta[k]["num_frames"], k))
        targets = [0, 1] + [round(j * (len(keys) - 1) / (n - 2)) for j in range(1, n - 1)] if n > 2 else range(n)
        pick = []
        for t in targets:  # nearest usable video at or after (else before) each target position
            for i in list(range(t, len(keys))) + list(range(t - 1, -1, -1)):
                if keys[i] not in pick and _usable(root, keys[i], meta[keys[i]]["num_frames"]):
                    pick.append(keys[i])
                    break
        with open(os.path.join(out, "metadata", f"metadata_{phase}.json"), "w") as f:
            json.dump({k: meta[k] for k in pick}, f)
        n_val += phase == "val" and len(pick) > 0
    return n_val > 0


def check_data(cfg, data_path, n_videos):
    import numpy as np
    import torch
    from torchvision import transforms

    import main as M  # first: installs the torchvision shim pytorchvideo needs
    from movad_core.data_transform import pad_frames
    from pytorchvideo import transforms as T

    with tempfile.TemporaryDirectory(prefix="speedups_data_") as sub:
        root = os.path.join(sub, "dota")
        has_val = _subset(data_path, n_videos, root)
        cfg = copy.deepcopy(cfg)
        cfg.update(data_path=root, batch_size=1, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        vdtype = M._train_video_dtype(cfg)
        mean, std = cfg.get("data_mean", [0.218, 0.220, 0.209]), cfg.get("data_std", [0.277, 0.280, 0.277])
        new_train = M.setup_dota(M.Dota, cfg, num_workers=0, VCL=cfg.VCL, phase="train", video_dtype=vdtype)[0].dataset

        def exact_uint8(x):  # pad_frames output holds integers 0..255
            u8 = x.to(torch.uint8)
            assert torch.equal(u8.to(torch.float32), x), "letterboxed float32 frames are not integers 0..255"
            return u8

        def orig_tf(augmix):  # the pre-speed-up transform: letterbox on the float32 full-size frames
            scale = ([transforms.Lambda(exact_uint8), T.AugMix(), transforms.Lambda(lambda x: x.float() / 255.0)]
                     if augmix else [transforms.Lambda(lambda x: x / 255.0)])  # AugMix on uint8 0..255
            return {"image": transforms.Compose(
                [pad_frames(cfg.input_shape), transforms.Lambda(lambda x: torch.tensor(x)),
                 transforms.Lambda(lambda x: x.permute(0, 3, 1, 2))] + scale + [transforms.Normalize(mean, std)])}

        # The flips are Dota's own (whole video, one draw after AugMix), so both paths share them.
        old_train = M.Dota(root, "train", transforms=orig_tf(True), VCL=cfg.VCL,
                           vertical_flip_prob=cfg.get("vertical_flip_prob", 0.0),
                           horizontal_flip_prob=cfg.get("horizontal_flip_prob", 0.0))
        pairs = [("train", new_train, old_train, vdtype)]
        if has_val:
            new_val = M.setup_dota(M.Dota, cfg, num_workers=0, VCL=None, phase="test")[1].dataset
            old_val = M.Dota(root, "val", transforms=orig_tf(False))
            old_val.keys.sort(key=lambda k: old_val.metadata[k]["num_frames"], reverse=True)
            pairs.append(("val", new_val, old_val, None))
        for phase, new, old, cast in pairs:
            bad, lens = [], []
            for i in range(len(new)):
                out = []
                for ds in (new, old):  # same RNG state for both, so the window, AugMix and flips match
                    random.seed(i)
                    np.random.seed(i)
                    torch.manual_seed(i)
                    out.append(ds[i])
                (va, ia), (vb, ib) = out
                lens.append(int(ia[0]))
                want = vb if cast is None else vb.to(cast)
                if not (same_bits(va, want) and np.array_equal(ia, ib)):
                    bad.append(new.keys[i])
            dt = str(cast or torch.float32).replace("torch.", "")
            vcl = f", VCL {cfg.VCL}, {sum(n < cfg.VCL for n in lens)} padded" if phase == "train" else ""
            report("FAIL" if bad else "PASS", "data", f"{phase}: real samples {len(new)} ({dt}, frames read {lens}"
                   f"{vcl}), new path vs original pipeline"
                   + (f": DIFFER for {bad}" if bad else ": bitwise equal" + (" after the bf16 cast" if cast else "")))


# ---------------------------------------------------------------------------- env + main
def env_info():
    import torch

    report("INFO", "env", f"python {platform.python_version()}, torch {torch.__version__}, CUDA {torch.version.cuda}, "
                          f"cuDNN {torch.backends.cudnn.version()}")
    try:
        import triton

        report("INFO", "env", f"triton {triton.__version__}")
    except ImportError:
        report("INFO", "env", "triton not installed (fused RoPE off)")
    if not torch.cuda.is_available():
        report("INFO", "env", "no CUDA GPU")
        return False
    cap = torch.cuda.get_device_capability()
    flash = getattr(torch.backends.cuda, "is_flash_attention_available", lambda: True)()
    report("INFO", "env", f"GPU {torch.cuda.get_device_name()}, capability {cap[0]}.{cap[1]}, flash SDPA built: "
                          f"{flash}; fused RoPE eligible: {cap >= (8, 0)}")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CFG)
    ap.add_argument("--checkpoint_path", default=None, help="V-JEPA 2.1 encoder checkpoint (default: the config's)")
    ap.add_argument("--data_path", default=None, help="DoTA root (default: the config's data_path, if it exists)")
    ap.add_argument("--videos", type=int, default=4, help="train videos in the data check")
    ap.add_argument("--batch", type=int, default=2, help="batch size of the encoder check")
    ap.add_argument("--skip", default="", help="comma list of checks to skip: enc,sgd,alloc,data")
    ap.add_argument("--_child", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    for k in ("checkpoint_path", "data_path"):  # user paths are relative to the caller's directory
        if getattr(args, k):
            setattr(args, k, os.path.abspath(getattr(args, k)))
    if args.config != DEFAULT_CFG:
        args.config = os.path.abspath(args.config)
    os.chdir(REPO)
    sys.path.insert(0, REPO)
    warnings.filterwarnings("ignore")
    if args._child:
        check_encoder(args, det=args._child == "det")
        return 1 if "FAIL" in STATUSES else 0

    def run(key, title, why_skip, fn, *a):
        print(f"== {title}", flush=True)
        if key in skip or why_skip:
            report("SKIP", key, "skipped" if key in skip else why_skip)
            return
        try:
            fn(*a)
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            report("FAIL", key, f"crashed: {e!r}"[:300])

    skip = set(filter(None, args.skip.split(",")))
    cfg = load_cfg(args.config)
    print("== env", flush=True)
    no_gpu = None if env_info() else "needs a CUDA GPU"
    for mode in ("det", "default"):
        run("enc", f"enc ({mode} mode)", no_gpu, run_child, args, mode)
    run("sgd", "sgd", no_gpu, check_sgd, cfg)
    run("alloc", "alloc", None if platform.system() == "Linux" else "Linux only", check_alloc)
    data_path = args.data_path or cfg.get("data_path")
    has_data = data_path and os.path.isdir(os.path.join(data_path, "metadata"))
    run("data", "data", None if has_data else f"no dataset at {data_path!r} (pass --data_path)",
        check_data, cfg, data_path, args.videos)
    counts = {s: STATUSES.count(s) for s in ("PASS", "FAIL", "WARN", "SKIP")}
    print("== summary: " + ", ".join(f"{n} {s}" for s, n in counts.items()), flush=True)
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
