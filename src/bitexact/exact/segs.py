"""Element-wise segments of the exact-bf16 engine between its matrix products.

Each stage is a pure function of integer tensors (shifts, exact int64 sums and products, floor division,
table lookups, and float64 frexp / sqrt results corrected to exact integers). Segs can wrap the stages in
torch.compile; fused and eager versions compute the same integers (checked by the determinism runs).
Stages are cut so that heavy element-wise work (int64 division, exp, the linear epilogue) is a parallel
kernel of its own and is not fused into a row reduction (one program per row is slow for a decode row).

A linear output is produced from C (the exact dense products, [split, M, N], summed here) and the sparse
residual: rs = (B,) with B precomputed (index_add, eager / CPU), or rs = (q, ell_c, ell_v) in padded
per-row (ELL) form, gathered inside the stage so a compiled stage never materializes it.
"""

import torch

from bitexact.exact import ops
from bitexact.exact.consts import FR, FT, LIM3
from bitexact.exact.wmm import epilogue
from bitexact.llama import HD, HKV, H

FK, FV, FP = 17, 19, 22                                     # k, v, attention weights (fractional bits)


# ---- stages ----
def lin_y(C, rs, d, g, sh, checked=False):
    T = C.sum(0) if C.dim() == 3 else C
    if len(rs) == 1:
        B = rs[0]
    else:
        q, ec, ev = rs
        B = (q[:, ec].long() * ev).sum(-1) if ec.shape[1] else torch.zeros_like(T)
    return epilogue(T, B, d, g, sh, FR, checked=checked)


def lin_add(C, rs, d, g, sh, x):
    y, flag = lin_y(C, rs, d, g, sh, checked=True)
    return x + y.view(x.shape), flag


def add_y(y, x):
    return x + y.view(x.shape)


def rms(x, err, eps60=ops.EPS60, allow_general=False):
    r, er = ops.rms(x, eps60, allow_general=allow_general)
    return r, er, err | (x.abs().amax() >= 1 << 40)


def ndiv(x, gm, ge, r, er):
    """x * gamma / rms at FN (one rounding per element)."""
    return ops.div_round(x * gm, ge - FR - er[:, None] + ops.FN, r[:, None])


def qk_norm(x, gm, ge, err, eps60=ops.EPS60, qk_shift=0):
    """Per-head RMSNorm at FR [N, HD] -> normed at FR [N, HD] + updated overflow flag."""
    flat = x.reshape(-1, x.shape[-1])
    r, er = ops.rms(flat, eps60)
    y = ops.div_round(flat * gm, ge - er[:, None], r[:, None]).view(x.shape)
    return y, err | (flat.abs().amax() >= 1 << 40) | (y.abs().amax() >= 1 << (31 + qk_shift))


def quant(P, eps):
    q, sh = ops.quant(P, eps)
    return q.to(torch.int32), sh


def norm_quant(x, gm, ge, err, eps60=ops.EPS60, allow_general=False):
    """rms + ndiv + quant as one region (what Segs.norm_q runs as three stages)."""
    r, er = ops.rms(x, eps60, allow_general=allow_general)
    q, sh = ops.quant(ops.div_round(x * gm, ge - FR - er[:, None] + ops.FN, r[:, None]), -ops.FN)
    return q.to(torch.int32), sh, err | (x.abs().amax() >= 1 << 40)


def _rope_full(x, c, s):
    hd = x.shape[-1]
    x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)


def lin_rope(C, rs, d, g, sh, pos, cos, sin, B, T, dm):
    """qkv linear + RoPE -> q at FR + FT [B, T, H, HD], k at FK, v at FV [B, T, HKV, HD], y (for the check).
    dm = (H, HKV, HD)."""
    return rope_y(lin_y(C, rs, d, g, sh), pos, cos, sin, B, T, dm)


def rope_y(y, pos, cos, sin, B, T, dm, gq=None, gk=None, eps60=ops.EPS60, err=None, bqkv=None,
           fk=FK, fv=FV, qk_shift=0):
    """lin_rope from the qkv linear's output y [B * T, (H + 2 HKV) HD] at FR (optional bias & QK-Norm)."""
    h, hkv, hd = dm
    if bqkv is not None:
        y = y + bqkv.long()
    y = y.view(B, T, -1)
    q = y[..., :h * hd].reshape(B, T, h, hd)
    k = y[..., h * hd:(h + hkv) * hd].reshape(B, T, hkv, hd)
    v = y[..., (h + hkv) * hd:].reshape(B, T, hkv, hd)
    if gq is not None and gk is not None:
        q, err = qk_norm(q, gq[0], gq[1], err, eps60, qk_shift)
        k, err = qk_norm(k, gk[0], gk[1], err, eps60, qk_shift)
    if qk_shift:
        q = ops.rshc(q, qk_shift)
        k = ops.rshc(k, qk_shift)
    c, s = cos[pos][:, :, None], sin[pos][:, :, None]
    Pq = _rope_full(q, c, s)
    k_out = ops.rshc(_rope_full(k, c, s), FR - qk_shift + FT - fk)
    v_out = ops.rshc(v, FR - fv)
    if err is None:
        return Pq, k_out, v_out, y
    return Pq, k_out, v_out, y, err


def q_group(Pq, k, v, y, err, fk=FK, qk_shift=0, check_y=True):
    """Quantize q per (token, head) and group by KV head: [B*HKV, gT, HD] int32 and exponents [.., 1]."""
    B, T, h, hd = Pq.shape
    hkv = k.shape[2]
    qi, shq = ops.quant(Pq, -(FR - qk_shift + FT))
    g = h // hkv
    qg = qi.view(B, T, hkv, g, hd).permute(0, 2, 3, 1, 4).reshape(B * hkv, g * T, hd).to(torch.int32)
    shg = shq.view(B, T, hkv, g).permute(0, 2, 3, 1).reshape(B * hkv, g * T, 1)
    y_lim = 1 << (31 + qk_shift) if check_y else 1 << 40
    err = err | (y.abs().amax() >= y_lim) | (k.abs().amax() > LIM3) | (v.abs().amax() > LIM3) \
        | (shq.amax() > fk + 3 - ops.FZ)                       # rope products < 2^62, cache limbs
    return qg, shg, err


def softmax(raw, qpos, shg, lut, l2e, fk=FK):
    ok = torch.arange(raw.shape[-1], device=raw.device) <= qpos
    p, den = ops.softmax_w(raw, ok, shg, fk, lut, FP, l2e)
    return p.to(torch.int32), den


def attn_div(num, den, T, hkv, fv=FV):
    """num [B*HKV, gT, HD] at fv + FP, den [B*HKV, gT, 1] -> o at FR [B*T, H*HD] (one rounding)."""
    Z, gT, hd = num.shape
    B, g = Z // hkv, gT // T
    o = ops.div_round(num, FR - fv, den)
    return o.view(B, hkv, g, T, hd).permute(0, 3, 1, 2, 4).reshape(B * T, hkv * g * hd)


def lin_silu(C, rs, d, g, sh, lut, silu_shift=0):
    return silu_y(lin_y(C, rs, d, g, sh), lut, silu_shift)


def silu_y(gu, lut, silu_shift=0):
    ff = gu.shape[1] // 2
    P, _, ok = ops.silu_mul(gu[:, :ff], gu[:, ff:], lut, silu_shift)
    return P, ok


def quant_silu(P, ok, err, silu_shift=0):
    q, sh = ops.quant(P, -2 * (FR - silu_shift))
    return q.to(torch.int32), sh, err | ~ok


STAGES = ("lin_y", "lin_add", "rms", "ndiv", "qk_norm", "quant", "lin_rope", "q_group", "softmax", "attn_div",
          "lin_silu", "quant_silu", "rope_y", "add_y", "silu_y", "norm_quant")


class Segs:
    def __init__(self, compiled=False, dm=(H, HKV, HD), one_region=False, eps60=ops.EPS60,
                 allow_general_rms=False, fk=FK, fv=FV, qk_shift=0, silu_shift=0):
        self.dm = dm
        self.one_region = one_region                             # norm_q as a single compiled region
        self.eps60 = eps60
        self.allow_general_rms = allow_general_rms
        self.fk = fk
        self.fv = fv
        self.qk_shift = qk_shift
        self.silu_shift = silu_shift
        self.l2e = ops.L2E28_HD[dm[2]]                           # KeyError: unsupported head_dim
        if compiled:
            import torch._dynamo
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        wrap = (lambda f: torch.compile(f, dynamic=None)) if compiled else (lambda f: f)
        self.s = type("S", (), {n: staticmethod(wrap(globals()[n])) for n in STAGES})

    def norm_q(self, x, gm, ge, err):
        if self.one_region:
            return self.s.norm_quant(x, gm, ge, err, self.eps60, self.allow_general_rms)
        r, er, err = self.s.rms(x, err, self.eps60, self.allow_general_rms)
        q, sh = self.s.quant(self.s.ndiv(x, gm, ge, r, er), -ops.FN)
        return q, sh, err

    def pre_norm(self, x, gm, ge):
        return self.norm_q(x, gm, ge, torch.zeros((), dtype=torch.bool, device=x.device))[:2]

    def lin_out(self, C, rs, d, g, sh):
        return self.s.lin_y(C, rs, d, g, sh, True)

    def add_norm(self, C, rs, d, g, sh, x, gm, ge, err):
        x, flag = self.s.lin_add(C, rs, d, g, sh, x)
        q, s, err = self.norm_q(x.view(-1, x.shape[-1]), gm, ge, err | flag)
        return x, q, s, err

    def qkv(self, C, rs, d, g, sh, pos, cos, sin, B, T, err, gq=None, gk=None, bqkv=None):
        if gq is not None and gk is not None or bqkv is not None:
            y = self.s.lin_y(C, rs, d, g, sh)
            Pq, k, v, y, err = self.s.rope_y(
                y, pos, cos, sin, B, T, self.dm, gq, gk, self.eps60, err, bqkv,
                self.fk, self.fv, self.qk_shift,
            )
        else:
            Pq, k, v, y = self.s.lin_rope(C, rs, d, g, sh, pos, cos, sin, B, T, self.dm)
        qg, shg, err = self.s.q_group(
            Pq, k, v, y, err, self.fk, self.qk_shift, gq is None or gk is None,
        )
        return qg, shg, k, v, err

    # variants taking the linear's output y (exact_gemm.FusedLin) instead of (C, rs, d, g)
    def qkv_y(self, y, pos, cos, sin, B, T, err):
        Pq, k, v, y = self.s.rope_y(y, pos, cos, sin, B, T, self.dm)
        qg, shg, err = self.s.q_group(Pq, k, v, y, err)
        return qg, shg, k, v, err

    def add_norm_y(self, y, x, gm, ge, err):
        x = self.s.add_y(y, x)
        q, s, err = self.norm_q(x.view(-1, x.shape[-1]), gm, ge, err)
        return x, q, s, err

    def gu_silu_y(self, y, lut, err):
        P, ok = self.s.silu_y(y, lut, self.silu_shift)
        return self.s.quant_silu(P, ok, err, self.silu_shift)

    def softmax(self, raw, qpos, shg, lut):
        return self.s.softmax(raw, qpos, shg, lut, self.l2e, self.fk)

    def attn_out(self, num, den, T):
        return self.s.quant(self.s.attn_div(num, den, T, self.dm[1], self.fv), -FR)

    def gu_silu(self, C, rs, d, g, sh, lut, err):
        P, gu = self.s.lin_silu(C, rs, d, g, sh, lut, self.silu_shift)
        return self.s.quant_silu(P, gu, err, self.silu_shift)
