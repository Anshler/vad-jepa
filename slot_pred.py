"""Training-only job for slot models: predict the image cells a few frames ahead from the slots.

Goal "change": how the plain mean patch of every 6x6 cell changes. Goal "grid": the whole grid the slots read
(same encoder and pooling), as it will be.

The predictor lives outside the head, so checkpoints' model weights and inference are those of the plain model.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

AHEAD = 4   # clip-steps; clips closer than NF=4 share frames
GRID = 6


def cell_means(patches, n_temp):
    """Encoder patches ``[B, t*h*h, D]`` -> mean patch of each GRID x GRID image cell ``[B, GRID**2, D]``."""
    B, N, D = patches.shape
    h = int((N / n_temp) ** 0.5)
    x = patches.float().reshape(B, n_temp, h, h, D).mean(dim=1).permute(0, 3, 1, 2)
    return F.avg_pool2d(x, h // GRID).flatten(2).transpose(1, 2)


def grid_goal(grid, valid):
    """The grid ``[B, T, N, E]`` AHEAD steps later, normalised and without gradient, as goal of ``grid_loss``.

    Returns (goal, its valid steps, its average cell, its variance, error of copying the current grid). The last two
    show a grid that is made easy: towards 0 it is bland / static.
    """
    c = F.layer_norm(grid.detach().float(), grid.shape[-1:])
    g = c[:, AHEAD:]
    ok = valid[:, AHEAD:].float()
    n = ok.sum().clamp_min(1)
    mean = (g.mean(dim=2) * ok[..., None]).sum(dim=(0, 1)) / n
    var = (((g - mean) ** 2).mean(dim=(2, 3)) * ok).sum() / n
    copy = (((g - c[:, :-AHEAD]) ** 2).mean(dim=(2, 3)) * ok).sum() / n / var.clamp_min(1e-6)
    return g, ok, mean, var, copy


class SlotPredictor(nn.Module):
    def __init__(self, slot_dim, out_dim, device, seed, cells=GRID ** 2):
        super().__init__()
        from model import _sincos_2d_pos_embed

        # Own random stream: the model's init and the data order stay those of a run without it.
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.register_buffer("pos", _sincos_2d_pos_embed(cells, slot_dim, "cpu", torch.float32), persistent=False)
            self.norm_q, self.norm_s = nn.LayerNorm(slot_dim), nn.LayerNorm(slot_dim)
            self.attn = nn.MultiheadAttention(slot_dim, 8, batch_first=True)
            self.mlp = nn.Sequential(nn.LayerNorm(slot_dim), nn.Linear(slot_dim, 2 * slot_dim), nn.GELU(),
                                     nn.Linear(2 * slot_dim, out_dim))
        # Start at "nothing changes" / "every cell is average", so the first steps do not push on the slots.
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.to(device)

    def forward(self, slots):
        """``[M, K, slot_dim]`` -> one output per cell ``[M, cells, out_dim]``."""
        q, s = self.norm_q(self.pos.expand(len(slots), -1, -1)), self.norm_s(slots)
        return self.mlp(q + self.attn(q, s, s, need_weights=False)[0])

    def loss(self, slots, cells, valid):
        """Squared error relative to predicting "no change" (= 1), summed over the window's steps.

        slots ``[B, T, K, D]``, cells ``[B, T, GRID**2, E]`` (no gradient), valid ``[B, T]`` bool.
        """
        c = F.layer_norm(cells.detach().float(), cells.shape[-1:])
        target = c[:, AHEAD:] - c[:, :-AHEAD]
        ok = valid[:, AHEAD:].float()
        pred = self(slots[:, :-AHEAD].flatten(0, 1)).float().view_as(target)
        err, ref = ((pred - target) ** 2).mean(dim=(2, 3)), (target ** 2).mean(dim=(2, 3))
        ref = ((ref * ok).sum() / ok.sum().clamp_min(1)).clamp_min(1e-6)
        return ((err * ok).sum(dim=0) / ok.sum(dim=0).clamp_min(1)).sum() / ref

    def grid_loss(self, slots, grid, valid, seen=None):
        """Squared error relative to predicting the batch's average cell everywhere (= 1), summed over the steps.

        grid ``[B, T, N, E]``: all cells, hidden ones included. Also returns the goal's variance and copy error.
        With ``seen`` ``[B, n]``, the cells the slots could read, also the mean error per step on the others.
        """
        g, ok, mean, var, copy = grid_goal(grid, valid)
        pred = self(slots[:, :-AHEAD].flatten(0, 1)).float().view_as(g) + mean
        sq = (pred - g) ** 2
        err = sq.mean(dim=(2, 3))
        loss = ((err * ok).sum(dim=0) / ok.sum(dim=0).clamp_min(1)).sum() / var.clamp_min(1e-6)
        if seen is None:
            return loss, var, copy
        hid = torch.ones(g.shape[0], 1, g.shape[2], device=g.device).scatter_(2, seen[:, None], 0.)
        e_hid = (sq.detach().mean(dim=3) * hid).sum(dim=2) / max(g.shape[2] - seen.shape[1], 1)
        e_hid = ((e_hid * ok).sum(dim=0) / ok.sum(dim=0).clamp_min(1)).mean() / var.clamp_min(1e-6)
        return loss, var, copy, e_hid
