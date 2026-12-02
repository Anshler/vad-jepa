import torch

_FUSED_OK = {}


def _fused_matches_foreach(device, lr, momentum):
    """One-time probe that fused SGD reproduces the default foreach path bit for bit on this build and GPU."""
    key = (str(device), lr, momentum)
    if key not in _FUSED_OK:
        gen = torch.Generator(device=device).manual_seed(0)

        def rand():
            x = torch.randn(1 << 20, device=device, generator=gen)
            return x * torch.exp(3 * torch.randn(1 << 20, device=device, generator=gen))

        p0, grads = rand(), (rand(), rand())
        res = []
        for kw in ({}, {"fused": True}):
            p = torch.nn.Parameter(p0.clone())
            opt = torch.optim.SGD([p], lr=lr, momentum=momentum, **kw)
            for g in grads:  # buffer init, then a momentum step
                p.grad = g.clone()
                opt.step()
            res.append(torch.cat([p.detach(), opt.state[p]["momentum_buffer"]]).view(torch.int32))
        _FUSED_OK[key] = torch.equal(*res)
        if not _FUSED_OK[key]:
            print(f"[optim] fused SGD is not bitwise equal to foreach on {device}; keeping foreach")
    return _FUSED_OK[key]


def _use_fused_sgd_step(opt):
    """Run default-flag fp32 CUDA groups through the fused kernel; flags are restored after each step,
    so state_dict and checkpoints stay unchanged."""
    flipped = []

    def pre_hook(o, args, kwargs):
        for g in flipped:
            g["fused"] = None
        flipped.clear()
        for g in o.param_groups:
            if g.get("fused", False) is not None or g.get("foreach") is not None or g.get("differentiable"):
                continue
            n_grad = n_buf = 0
            for p in g["params"]:
                gr = p.grad
                if gr is None:
                    continue
                if not gr.is_cuda or gr.is_sparse or p.dtype != torch.float32:
                    break
                n_grad += 1
                s = o.state.get(p)
                if s is not None and s.get("momentum_buffer") is not None:
                    n_buf += 1
            else:
                # Fused needs all or none of the stepped params to have momentum; else keep foreach.
                if n_grad and n_buf in (0, n_grad):
                    g["fused"] = True
                    flipped.append(g)

    def post_hook(o, args, kwargs):
        for g in flipped:
            g["fused"] = None
        flipped.clear()

    opt.register_step_pre_hook(pre_hook)
    opt.register_step_post_hook(post_hook)


def build_optimizer(cfg, model, checkpoint):
    lr_scheduler = None
    lr = cfg.lr
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    dev = next((p.device for p in model.parameters() if p.is_cuda), None)
    if dev is not None and _fused_matches_foreach(dev, lr, 0.9):
        _use_fused_sgd_step(optimizer)
    return optimizer, lr_scheduler
