"""Fused RoPE q/k/v for the V-JEPA 2.1 encoder, bit-identical to the eager RoPEAttention under bf16 autocast.

install(encoder) swaps each RoPEAttention instance to FastRoPEAttention (no new params or buffers).
Import vjepa_encoder first: it puts app.vjepa_2_1 in sys.modules.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from app.vjepa_2_1.models.utils.modules import RoPEAttention

# Store q/k as [B,N,H,D] so the post-SDPA transpose+reshape is a view (used only when SDPA runs flash).
BNHD_QK = True
_FLASH_BUILT = getattr(torch.backends.cuda, "is_flash_attention_available", lambda: True)()

_TABLES = {}
_SM80 = {}  # device index -> compute capability >= (8, 0)
_FALLBACK_NOTED = set()


def _sm80(device):
    ok = _SM80.get(device.index)
    if ok is None:
        ok = _SM80[device.index] = torch.cuda.get_device_capability(device) >= (8, 0)
    return ok


def _note_fallback(why):
    if why not in _FALLBACK_NOTED:  # once per reason
        _FALLBACK_NOTED.add(why)
        print(f"[fast_rope] fused RoPE not used ({why}); running the original attention", flush=True)


def _sincos(pos, D, dtype, device):
    # modules.py:28-37 verbatim
    omega = torch.arange(D // 2, dtype=dtype, device=device)
    omega /= D / 2.0
    omega = 1.0 / 10000**omega
    freq = torch.einsum("..., f -> ... f", pos, omega)
    emb_sin = freq.sin()
    emb_cos = freq.cos()
    emb_sin = emb_sin.repeat_interleave(2, dim=-1)
    emb_cos = emb_cos.repeat_interleave(2, dim=-1)
    return emb_sin, emb_cos


def rope_tables(attn, dtype, device, N, T, H_patches, W_patches):
    """Cached (cos, ss) [N, d+h+w] tables, built by the eager ops under the caller's autocast state."""
    ac = torch.is_autocast_enabled(device.type)
    key = (str(device), dtype, torch.get_default_dtype(), ac, torch.get_autocast_dtype(device.type) if ac else None,
           N, T, H_patches, W_patches, attn.grid_size, attn.pretrained_grid_size, attn.interpolate_rope,
           attn.n_registers, attn.has_cls_first, attn.d_dim, attn.h_dim, attn.w_dim)
    hit = _TABLES.get(key)
    if hit is not None:
        return hit
    with torch.inference_mode(False), torch.no_grad():
        # modules.py:209-233 verbatim (mask=None)
        N_ctx = N - attn.n_registers
        grid_depth = int(N_ctx // (attn.grid_size * attn.grid_size))
        if T is None or H_patches is None or W_patches is None:
            mask = torch.arange(int(grid_depth * attn.grid_size * attn.grid_size), device=device)
        else:
            mask = torch.arange(int(T * H_patches * W_patches), device=device)
        d_mask, h_mask, w_mask = attn.separate_positions(mask, H_patches, W_patches)
        if attn.interpolate_rope:
            if H_patches is None:
                H_patches = int(attn.grid_size)
            if W_patches is None:
                W_patches = int(attn.grid_size)
            h_mask = h_mask * (attn.pretrained_grid_size - 1) / (H_patches - 1)
            w_mask = w_mask * (attn.pretrained_grid_size - 1) / (W_patches - 1)
        axes = ((d_mask, attn.d_dim), (h_mask, attn.h_dim), (w_mask, attn.w_dim))
        tabs = [_sincos(p, dd, dtype, device) for p, dd in axes]
        cos = torch.cat([c for _, c in tabs], dim=-1).contiguous()
        sin = torch.cat([s for s, _ in tabs], dim=-1)
        sign = torch.ones(sin.shape[-1], dtype=sin.dtype, device=device)
        sign[0::2] = -1
        ss = (sin * sign).contiguous()  # exact sign flip: y = (-x_odd, x_even)
        hit = (cos, ss)
    _TABLES[key] = hit
    return hit


@triton.jit
def _rne(x):
    # fp32 -> nearest-even bf16 value kept in fp32; bit ops because Triton folds .to(bf16).to(fp32)
    b = x.to(tl.uint32, bitcast=True)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return tl.where(x == x, b.to(tl.float32, bitcast=True), x)


@triton.jit
def _rope_fwd_kernel(QKV, COS, SS, QO, KO, N, H: tl.constexpr, HD: tl.constexpr, ROT: tl.constexpr,
                     BLOCK_H: tl.constexpr, BNHD: tl.constexpr):
    r = tl.program_id(0)  # token row in [0, B*N)
    n = r % N
    b = r // N
    hh = tl.arange(0, BLOCK_H)[:, None]
    c = tl.arange(0, HD)[None, :]
    hm = hh < H
    rot = c < ROT
    pc = c ^ 1
    cos = tl.load(COS + n * ROT + c, mask=rot, other=0.0).to(tl.float32)
    ss = tl.load(SS + n * ROT + c, mask=rot, other=0.0).to(tl.float32)
    if BNHD:
        off = r * (H * HD) + hh * HD + c
    else:
        off = ((b * H + hh) * N + n) * HD + c
    for part in tl.static_range(2):
        src = QKV + r * (3 * H * HD) + part * (H * HD) + hh * HD
        x = tl.load(src + c, mask=hm, other=0.0).to(tl.float32)
        xp = tl.load(src + pc, mask=hm & rot, other=0.0).to(tl.float32)
        t1 = _rne(x * cos)  # eager bf16 mul: exact fp32 product, one RNE
        t2 = _rne(xp * ss)
        o = _rne(tl.where(rot, t1 + t2, x)).to(tl.bfloat16)
        if part == 0:
            tl.store(QO + off, o, mask=hm)
        else:
            tl.store(KO + off, o, mask=hm)


@triton.jit
def _rope_bwd_kernel(GQ, GK, GV, sq_b, sq_h, sq_n, sk_b, sk_h, sk_n, sv_b, sv_h, sv_n,
                     COS, SS, D, N, H: tl.constexpr, HD: tl.constexpr, ROT: tl.constexpr, BLOCK_H: tl.constexpr):
    r = tl.program_id(0)
    n = r % N
    b = r // N
    hh = tl.arange(0, BLOCK_H)[:, None]
    c = tl.arange(0, HD)[None, :]
    hm = hh < H
    rot = c < ROT
    pc = c ^ 1
    cos = tl.load(COS + n * ROT + c, mask=rot, other=0.0).to(tl.float32)
    ssp = tl.load(SS + n * ROT + pc, mask=rot, other=0.0).to(tl.float32)
    dbase = D + r * (3 * H * HD) + hh * HD + c
    for part in tl.static_range(2):
        if part == 0:
            gp_ = GQ + b * sq_b + hh * sq_h + n * sq_n
        else:
            gp_ = GK + b * sk_b + hh * sk_h + n * sk_n
        g = tl.load(gp_ + c, mask=hm, other=0.0).to(tl.float32)
        gpart = tl.load(gp_ + pc, mask=hm & rot, other=0.0).to(tl.float32)
        a = _rne(g * cos)
        u = _rne(gpart * ssp)
        s = _rne(tl.where(rot, a + u, g))
        s = tl.where(s == 0.0, 0.0, s)  # -0 -> +0, as eager's zero-padded slice/select grads do
        tl.store(dbase + part * (H * HD), s.to(tl.bfloat16), mask=hm)
    gvv = tl.load(GV + b * sv_b + hh * sv_h + n * sv_n + c, mask=hm, other=0.0).to(tl.float32)
    gvv = tl.where(gvv == 0.0, 0.0, gvv)
    tl.store(dbase + 2 * (H * HD), gvv.to(tl.bfloat16), mask=hm)


class _RopeQKV(torch.autograd.Function):
    """qkv-linear output [B,N,3*H*HD] -> (q_rot, k_rot, v), each [B,H,N,HD]."""

    @staticmethod
    def forward(ctx, qkv, cos, ss, H, ROT, bnhd=None):
        B, N, C3 = qkv.shape
        HD = C3 // (3 * H)
        bnhd = BNHD_QK if bnhd is None else bnhd
        if bnhd:
            qs = torch.empty(B, N, H, HD, dtype=qkv.dtype, device=qkv.device)
            ks = torch.empty_like(qs)
            qo, ko = qs.transpose(1, 2), ks.transpose(1, 2)
        else:
            qs = qo = torch.empty(B, H, N, HD, dtype=qkv.dtype, device=qkv.device)
            ks = ko = torch.empty_like(qs)
        _rope_fwd_kernel[(B * N,)](qkv, cos, ss, qs, ks, N, H=H, HD=HD, ROT=ROT,
                                   BLOCK_H=triton.next_power_of_2(H), BNHD=bnhd)
        v = qkv.view(B, N, 3, H, HD).permute(2, 0, 3, 1, 4)[2]
        ctx.save_for_backward(cos, ss)
        ctx.H, ctx.ROT = H, ROT
        return qo, ko, v

    @staticmethod
    def backward(ctx, gq, gk, gv):
        cos, ss = ctx.saved_tensors
        H, ROT = ctx.H, ctx.ROT
        B, _, N, HD = gq.shape
        gq, gk, gv = (g if g.stride(-1) == 1 else g.contiguous() for g in (gq, gk, gv))
        d = torch.empty(B, N, 3 * H * HD, dtype=gq.dtype, device=gq.device)
        _rope_bwd_kernel[(B * N,)](gq, gk, gv, *gq.stride()[:3], *gk.stride()[:3], *gv.stride()[:3],
                                   cos, ss, d, N, H=H, HD=HD, ROT=ROT, BLOCK_H=triton.next_power_of_2(H))
        return d, None, None, None, None, None


class FastRoPEAttention(RoPEAttention):
    """RoPEAttention with cached tables and the fused q/k/v kernel; other cases run the original forward."""

    def _orig(self, x, mask, T, H_patches, W_patches, return_attn):
        return super().forward(x, mask=mask, T=T, H_patches=H_patches, W_patches=W_patches, return_attn=return_attn)

    def forward(self, x, mask=None, T=None, H_patches=None, W_patches=None, return_attn=False):
        args = (x, mask, T, H_patches, W_patches, return_attn)
        # fp32 / fp16 / CPU / compile run the original by design
        if not (x.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
                and not torch.compiler.is_compiling()):
            return self._orig(*args)
        hd = self.head_dim
        if not (x.dim() == 3 and mask is None and not return_attn and self.use_sdpa
                and self.n_registers == 0 and not self.has_cls_first and self.d_dim == self.h_dim == self.w_dim
                and hd & (hd - 1) == 0 and 3 * self.d_dim <= hd and x.size(-1) == self.num_heads * hd):
            _note_fallback("unsupported attention call")
            return self._orig(*args)
        if not _sm80(x.device):
            _note_fallback("GPU compute capability below 8.0")
            return self._orig(*args)
        B, N, C = x.size()
        ROT = 3 * self.d_dim
        qkv = self.qkv(x)
        cos, ss = rope_tables(self, qkv.dtype, x.device, N, T, H_patches, W_patches)
        if not (qkv.dtype == torch.bfloat16 and qkv.is_contiguous() and qkv.numel() < 2**31
                and cos.dtype == torch.bfloat16 and ss.dtype == torch.bfloat16 and tuple(cos.shape) == (N, ROT)):
            _note_fallback("unexpected qkv or table dtype/shape")
            return self._orig(*args)
        # The sdp_kernel() context below enables flash, which sm80+ bf16 attention selects.
        q, k, v = _RopeQKV.apply(qkv, cos, ss, self.num_heads, ROT, BNHD_QK and _FLASH_BUILT)
        # modules.py:285-302 verbatim (use_sdpa branch)
        with torch.backends.cuda.sdp_kernel():
            x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.proj_drop_prob, is_causal=self.is_causal)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, None


def install(encoder):
    """Swap every RoPEAttention in `encoder` to FastRoPEAttention; returns the count."""
    n = 0
    for m in encoder.modules():
        if type(m) is RoPEAttention:
            m.__class__ = FastRoPEAttention
            n += 1
    return n
