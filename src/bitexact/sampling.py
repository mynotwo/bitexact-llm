"""Integer sampling: greedy first-argmax, or Gumbel-max with optional integer top_k / top_p.

The noise for generated token t of a request with seed s is a pure function of (SEED_BASE, s, t): the raw
64-bit words of numpy's PCG64 stream np.random.default_rng([SEED_BASE, s, t]) (one word per vocabulary
entry), turned into -ln(-ln u) with integer arithmetic only (ln from a table plus linear interpolation,
absolute error ~2^-35 before the final rounding). Same key, same noise, on any device and in any batch.
Temperature is a rational T = tn / td; top_p is a rational top_p_num / top_p_den.
"""

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import torch

from bitexact.intops import bitlen, first_argmax, rdiv, rsh
from bitexact.llama import V

SEED_BASE = 20261022
FL = 40                      # fractional bits of the ln table
LN2Q = 762123384786          # round(ln 2 * 2^40)
UMIN = 9008                  # u is clipped to [1e-12, 1 - 1e-12]: 1e-12 * 2^53 ~ 9007.2
TOP_P_MAX_DEN = 10000
MASK_SCORE = -(1 << 62)

_POOL = None


def _raw(key, n=V):
    return np.random.default_rng([SEED_BASE, int(key[0]), int(key[1])]).bit_generator.random_raw(n)


def raw_rows(keys, n=V):
    """[(seed, t)] -> int64 tensor [len(keys), n] of PCG64 raw words (CPU). A smaller vocabulary n takes the
    first n words of the same stream."""
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(16)
    rows = list(_POOL.map(lambda k: _raw(k, n), keys))
    return torch.from_numpy(np.stack(rows).view(np.int64)) if rows else torch.zeros(0, n, dtype=torch.long)


def ln_q(n, lnt):
    """ln(n) at FL bits for int64 n >= 1 (table + linear interpolation)."""
    k = bitlen(n) - 1
    m = torch.where(k <= 52, n << (52 - k).clamp(min=0), n >> (k - 52).clamp(min=0))   # [2^52, 2^53)
    idx = (m >> 36) - (1 << 16)
    r = (m >> 16) & ((1 << 20) - 1)
    a = lnt[idx]
    return k * LN2Q + a + (((lnt[idx + 1] - a) * r) >> 20)


def gumbel(raw, lnt, bits):
    """-ln(-ln u) at `bits` fractional bits, u = (raw >> 11) / 2^53 clipped to [UMIN, 2^53 - UMIN] / 2^53."""
    U = ((raw >> 11) & ((1 << 53) - 1)).clamp(UMIN, (1 << 53) - UMIN)
    Dd = (1 << 53) - U                                      # 1 - u = Dd / 2^53
    A = 53 * LN2Q - ln_q(U, lnt)                            # a = -ln u at FL
    lna_main = ln_q(A.clamp(min=1), lnt) - FL * LN2Q
    dq = Dd >> 13                                           # d = 1 - u at FL (< 2^32 when used)
    lna_ser = ln_q(Dd, lnt) - 53 * LN2Q + (dq >> 1) + (5 * (dq >> 8) ** 2) // (24 << 24)
    lna = torch.where(Dd < (1 << 45), lna_ser, lna_main)    # a = d (1 + d/2 + d^2/3 ...) for small d
    return rsh(-lna, FL - bits)


def _allowed_mask(logits, tn, td, top_k, top_p_num, top_p_den, exp2_lut, fr, allowed_mask=None):
    """Exact deterministic candidate mask [M, V] (bool) for top_k and/or nucleus top_p."""
    vocab = logits.shape[-1]
    if vocab > (1 << 20):
        raise ValueError("vocabulary exceeds 2^20 deterministic sort bound")
    active = (
        torch.where(allowed_mask, logits.long(), torch.zeros_like(logits, dtype=torch.long))
        if allowed_mask is not None
        else logits
    )
    if active.numel() and int(active.abs().amax()) >= (1 << 42):
        raise ValueError("logit magnitude exceeds deterministic sort bound")
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    if not (1 <= top_p_den <= TOP_P_MAX_DEN and 1 <= top_p_num <= top_p_den):
        raise ValueError("invalid rational top_p")

    idx = torch.arange(vocab, device=logits.device, dtype=torch.long)
    key = (logits.long() << 20) - idx
    if allowed_mask is not None:
        key = torch.where(allowed_mask, key, torch.full_like(key, torch.iinfo(torch.int64).min))
    order = torch.argsort(key, dim=-1, descending=True)
    k = min(top_k, vocab) if top_k > 0 else vocab
    top_order = order[:, :k]
    sorted_allowed = torch.gather(allowed_mask, -1, top_order) if allowed_mask is not None else None

    if top_p_num < top_p_den:
        if exp2_lut is None:
            raise ValueError("top_p < 1 requires exp2 lookup table")
        from bitexact.exact.ops import FT2, L2E30, exp2neg_lut, rshc

        ls = torch.gather(logits.long(), -1, top_order)
        diff = ls[:, :1] - ls
        scaled_diff = rdiv(diff * td, torch.full_like(diff, tn))
        t = rshc(scaled_diff * L2E30, fr + 30 - FT2).clamp(max=48 << FT2)
        w = exp2neg_lut(t, exp2_lut.to(logits.device), 22)
        if sorted_allowed is not None:
            w = w * sorted_allowed.long()
        cum = torch.cumsum(w, dim=-1)
        total = cum[:, -1:]
        cum_prev = cum - w
        ranks = torch.arange(k, device=logits.device, dtype=torch.long)[None, :]
        keep_sorted = (ranks == 0) | (cum_prev * top_p_den < total * top_p_num)
    else:
        keep_sorted = torch.ones_like(top_order, dtype=torch.bool)

    if sorted_allowed is not None:
        keep_sorted = keep_sorted & sorted_allowed
    return torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, top_order, keep_sorted)


def sample(logits, tn, td, g=None, top_k=0, top_p_num=1, top_p_den=1, exp2_lut=None, fr=24, allowed_mask=None):
    """Greedy (tn = 0) or Gumbel-max at T = tn / td: first argmax of round(l * td / tn) + g, with optional
    deterministic integer top_k, top_p = top_p_num / top_p_den, and grammar `allowed_mask` filtering."""
    if allowed_mask is not None and not bool(allowed_mask.any(-1).all()):
        raise ValueError("constraint left no allowed tokens")
    if tn == 0:
        masked = (
            torch.where(allowed_mask, logits, torch.full_like(logits, MASK_SCORE))
            if allowed_mask is not None
            else logits
        )
        return first_argmax(masked)
    scores = rdiv(logits * td, torch.full_like(logits[:, :1], tn)) + g
    if top_k > 0 or top_p_num < top_p_den:
        allowed = _allowed_mask(logits, tn, td, top_k, top_p_num, top_p_den, exp2_lut, fr, allowed_mask=allowed_mask)
        scores = torch.where(allowed, scores, torch.full_like(scores, MASK_SCORE))
    elif allowed_mask is not None:
        scores = torch.where(allowed_mask, scores, torch.full_like(scores, MASK_SCORE))
    return first_argmax(scores)


def temp_ratio(t):
    """Float temperature -> (tn, td) with td <= 100; T < 1e-5 is greedy (0, 1)."""
    if t is None or t < 1e-5:
        return 0, 1
    f = Fraction(t).limit_denominator(100)
    return f.numerator, f.denominator


def prob_ratio(p):
    """Float top_p in (0, 1] -> (top_p_num, top_p_den) with top_p_den <= TOP_P_MAX_DEN."""
    if p is None or p >= 1.0 - 1e-9:
        return 1, 1
    if p <= 0.0 or p > 1.0:
        raise ValueError("top_p must be in (0, 1]")
    f = Fraction(p).limit_denominator(TOP_P_MAX_DEN)
    if f.numerator == 0:
        return 1, TOP_P_MAX_DEN
    return f.numerator, f.denominator
