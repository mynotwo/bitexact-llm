#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "numpy"]
# ///
"""Checks of the SHIPPED BitExact code (CPU paths) against Python big-integer / Fraction references.

Imports the package read-only from the worktree given by BITEXACT_SRC (default: the p19 worktree, commit 4d0b080)
without writing bytecode. Triton is absent on this machine, so the Triton kernels are not executed here; what runs
is exact/consts.decompose, exact/wmm.{wmm_cpu,residual,epilogue}, exact/ops.{rms,div_round,quant,combine,
shift_round_hl}, exact/segs.{lin_y,norm_quant}, intops.*, bmm (float64 path). The Triton epilogue
(vllm_plugin/exact_gemm._round_shift) is a line-by-line transliteration of ops.combine + ops.shift_round_hl.

Run: uv run scripts/bitexact_repo.py
"""
import math
import os
import random
import sys
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
SRC = os.environ.get("BITEXACT_SRC", str(Path(__file__).resolve().parents[3] / "src"))
sys.path.insert(0, SRC)

import torch  # noqa: E402

from bitexact import bmm as bmm_mod  # noqa: E402
from bitexact import intops  # noqa: E402
from bitexact.exact import consts, ops, segs, wmm  # noqa: E402

torch.manual_seed(20261118)
rng = random.Random(20261118)
FR = consts.FR


def bf16_fraction(bits):
    """Independent decoder: bf16 bit pattern -> exact Fraction."""
    s = -1 if bits >> 15 else 1
    e, m = (bits >> 7) & 0xFF, bits & 0x7F
    assert e != 255
    if e == 0:
        return s * Fraction(m, 1 << 133)
    return s * Fraction(128 + m) * Fraction(2) ** (e - 134)


def round_half_up(x):
    return (2 * x.numerator + x.denominator) // (2 * x.denominator)


def rand_bf16(n, k, elo=96, ehi=132, zero_frac=0.02):
    e = torch.randint(elo, ehi + 1, (n, k))
    m = torch.randint(0, 128, (n, k))
    s = torch.randint(0, 2, (n, k))
    bits = (s << 15) | (e << 7) | m
    bits = torch.where(torch.rand(n, k) < zero_frac, torch.zeros_like(bits), bits)
    return bits


def to_bf16(bits):
    return torch.tensor(bits.numpy().astype("uint16").view("int16")).view(torch.bfloat16)


def dense(dec):
    """The dense 3-limb part of a decomposition as int64 [N, K]."""
    L = dec["limbs"].long()
    return L[0] + (L[1] << 8) + (L[2] << 16)


def check_decompose():
    n_checked = 0
    # (a) random rows wide enough to need the sparse residual
    for bits in (rand_bf16(48, 64), rand_bf16(48, 64, 118, 126, 0.0), rand_bf16(16, 256, 100, 130, 0.3)):
        dec = consts.decompose(to_bf16(bits))
        W = dense(dec)
        assert int(W.abs().max()) <= consts.LIM3 and dec["limbs"].dtype == torch.int8
        res = dict(zip(zip(dec["rr"].tolist(), dec["rc"].tolist()), dec["rv"].tolist()))
        g, d = dec["g"].tolist(), dec["d"].tolist()
        for i in range(bits.shape[0]):
            for j in range(bits.shape[1]):
                val = Fraction(int(W[i, j])) * Fraction(2) ** g[i] + Fraction(res.get((i, j), 0)) * Fraction(2) ** (g[i] - d[i])
                assert val == bf16_fraction(int(bits[i, j])), (i, j)
                n_checked += 1
    # (b) every finite bf16 bit pattern, one per row
    for e in range(255):
        bits = torch.tensor([(s << 15) | (e << 7) | m for s in (0, 1) for m in range(128)])
        dec = consts.decompose(to_bf16(bits.view(-1, 1)))
        assert len(dec["rr"]) == 0
        for b, wi, gi in zip(bits.tolist(), dense(dec)[:, 0].tolist(), dec["g"].tolist()):
            assert Fraction(wi) * Fraction(2) ** gi == bf16_fraction(b)
            n_checked += 1
    print(f"PASS R1 consts.decompose: dense 3-limb part + sparse residual == bf16 value as exact rationals, "
          f"{n_checked} entries incl. every finite bf16 bit pattern; |W| <= LIM3")


def lin_reference(q, bits, sh):
    """Exact rational linear output rounded once (half up): round((sum_k q[m,k] w[n,k]) 2^(sh[m] + FR))."""
    M, K = q.shape
    N = bits.shape[0]
    wf = [[bf16_fraction(int(bits[n, k])) for k in range(K)] for n in range(N)]
    out = [[0] * N for _ in range(M)]
    ql = q.tolist()
    for m in range(M):
        sc = Fraction(2) ** (int(sh[m]) + FR)
        for n in range(N):
            out[m][n] = round_half_up(sum(Fraction(ql[m][k]) * wf[n][k] for k in range(K)) * sc)
    return out


def lin_shipped(q, dec, sh, rows=None):
    """exact/model.Lin.__call__ (cpu) + segs.lin_y(checked=True): the shipped CPU linear."""
    W = dense(dec)
    qq = q if rows is None else q[rows]
    C = wmm.wmm_cpu(qq, W.double().t().contiguous())
    B = wmm.residual(qq, dec["rr"], dec["rc"], dec["rv"], W.shape[0])
    return segs.lin_y(C, (B,), dec["d"], dec["g"], sh if rows is None else sh[rows], checked=True)


def check_linear():
    total = bad = 0
    for trial in range(6):
        N, K, M = 20, 96, 7
        bits = rand_bf16(N, K, 110, 128)
        dec = consts.decompose(to_bf16(bits))
        q = torch.randint(-2 ** 22, 2 ** 22 + 1, (M, K), dtype=torch.int32)
        q[0] = 2 ** 22
        q[1] = -2 ** 22
        gd = (dec["g"] - dec["d"])
        sh = torch.tensor([int(-FR - gd.float().median()) + rng.randint(-45, 6) for _ in range(M)])
        y, flag = lin_shipped(q, dec, sh)
        ref = lin_reference(q, bits, sh)
        p = sh[:, None] + gd[None, :] + FR
        for m in range(M):
            for n in range(N):
                r = ref[m][n]
                if abs(r) >= 2 ** 62 or int(p[m, n]) > 30:
                    bad += 1
                    continue
                assert int(y[m, n]) == r, (trial, m, n, int(y[m, n]), r, int(p[m, n]))
                total += 1
        # batch invariance: each row alone, in a different order, and inside a larger batch
        for m in range(M):
            ym, _ = lin_shipped(q, dec, sh, rows=torch.tensor([m]))
            assert torch.equal(ym[0], y[m])
        permr = torch.randperm(M)
        yp, _ = lin_shipped(q, dec, sh, rows=permr)
        assert torch.equal(yp, y[permr])
        # reduction-order invariance: permuting K (weights and activations together) changes nothing
        pk = torch.randperm(K)
        dec2 = consts.decompose(to_bf16(bits[:, pk]))
        y2, _ = lin_shipped(q[:, pk].contiguous(), dec2, sh)
        assert torch.equal(y2, y)
    assert total > 500
    print(f"PASS R2 shipped CPU linear (wmm_cpu + residual + epilogue) == round_half_up of the exact rational "
          f"q @ W_bf16 * 2^(sh+FR): {total} outputs ({bad} skipped as out of the documented range); identical "
          f"alone / permuted rows / permuted K")


def check_epilogue_paths():
    """ops.combine + ops.shift_round_hl over the three shift regimes (p >= 0, 1 <= -p < 32, -p >= 32)."""
    n = 0
    for _ in range(4000):
        d = rng.randint(0, 30)
        T = rng.randint(-2 ** 58, 2 ** 58)
        B = rng.randint(-2 ** 40, 2 ** 40)
        p = rng.choice([rng.randint(-94, -32), rng.randint(-31, -1), rng.randint(0, 30)])
        v = Fraction(T * 2 ** d + B) * Fraction(2) ** p
        r = round_half_up(v)
        if abs(r) >= 2 ** 62:
            continue
        H, Lw = ops.combine(torch.tensor([T]), torch.tensor([d]), torch.tensor([B]))
        assert int(H) * 2 ** 32 + int(Lw) == T * 2 ** d + B and 0 <= int(Lw) < 2 ** 32
        y = ops.shift_round_hl(H, Lw, torch.tensor([p]))
        assert int(y) == r, (T, d, B, p)
        n += 1
    print(f"PASS R3 ops.combine / shift_round_hl == round_half_up((T 2^d + B) 2^p) on {n} random cases, all regimes")


def check_norm():
    """ops.rms / div_round / quant at their extremes against integer references; row locality of norm_quant."""
    n = 0
    for D in (2048, 4096):
        rows = [torch.randint(-2 ** 39, 2 ** 39, (D,)), torch.full((D,), 2 ** 40 - 1), torch.zeros(D, dtype=torch.long),
                torch.randint(-5, 6, (D,)), torch.randint(-2 ** 20, 2 ** 20, (D,))]
        rows[1][::2] = -(2 ** 40 - 1)
        x = torch.stack(rows)
        r, er = ops.rms(x)
        lg = D.bit_length() - 1
        for i in range(x.shape[0]):
            xi = x[i].tolist()
            amax = max(1, max(abs(v) for v in xi))
            shx = max(amax.bit_length() - 25, -6)
            xs = [((v + (1 << (shx - 1))) >> shx) if shx > 0 else v << (-shx) for v in xi]
            assert max(abs(v) for v in xs) <= 2 ** 25
            S = sum(v * v for v in xs)
            assert S <= 2 ** (50 + lg) <= 2 ** 62
            s_eps = 60 - 2 * (FR - shx)
            e = ops.EPS60 * D
            T = S + (((e + (1 << (s_eps - 1))) >> s_eps) if s_eps > 0 else e << (-s_eps))
            assert T < 2 ** 63
            m = (62 + lg - T.bit_length()) // 2
            s = 2 * m - lg
            V = T << s if s >= 0 else T >> (-s)
            assert 2 ** 60 <= V < 2 ** 62
            assert int(r[i]) == math.isqrt(V) and int(er[i]) == shx - FR - m and 2 ** 30 <= int(r[i]) < 2 ** 31
            n += 1
    # div_round against Fractions
    for _ in range(3000):
        a = rng.randint(-2 ** 61, 2 ** 61)
        rr = rng.randint(2 ** 11, 2 ** 34 - 1)
        p = rng.randint(-70, 84)
        ref = round_half_up(Fraction(a) * Fraction(2) ** p / rr)
        if abs(ref) >= 2 ** 62:
            continue
        got = ops.div_round(torch.tensor([a]), torch.tensor([p]), torch.tensor([rr]))
        assert int(got) == ref, (a, rr, p)
    # row locality of the fused stage: each row alone == the row inside a batch of unrelated rows
    D = 2048
    x = torch.randint(-2 ** 30, 2 ** 30, (9, D))
    gm = torch.randint(128, 256, (D,))
    ge = torch.full((D,), -7)
    err = torch.zeros((), dtype=torch.bool)
    qb, shb, _ = segs.norm_quant(x, gm, ge, err)
    for i in range(x.shape[0]):
        qi, shi, _ = segs.norm_quant(x[i:i + 1], gm, ge, err)
        assert torch.equal(qi[0], qb[i]) and int(shi[0]) == int(shb[i])
    assert int(qb.abs().max()) <= 2 ** 22
    print(f"PASS R4 ops.rms == integer reference incl. |x| = 2^40-1 at D = 4096 ({n} rows, all intermediates < 2^63); "
          f"div_round == Fraction rounding; norm_quant row-local, |q| <= 2^22")


def check_bmm_cpu():
    """bmm's CPU path is a float64 GEMM; exact iff sum |a||b| <= 2^53. Worst case of the model: HD = 128."""
    hd = 128
    assert hd * 2 ** 22 * consts.LIM3 < 2 ** 53
    a = torch.full((1, 3, hd), 2 ** 22)
    a[0, 1] = -2 ** 22
    a[0, 2] = torch.randint(-2 ** 22, 2 ** 22 + 1, (hd,))
    b = torch.full((1, hd, 5), consts.LIM3)
    b[0, :, 1] = -consts.LIM3
    b[0, :, 2:] = torch.randint(-consts.LIM3, consts.LIM3 + 1, (hd, 3))
    got = bmm_mod.bmm(a, b)
    al, bl = a[0].tolist(), b[0].tolist()
    for i in range(3):
        for j in range(5):
            assert int(got[0, i, j]) == sum(al[i][k] * bl[k][j] for k in range(hd))
    print("PASS R5 bmm float64 path exact at the q.k worst case (HD = 128, |q| = 2^22, |k| = LIM3): 128*2^22*LIM3 < 2^53")


def check_bitlen_isqrt():
    xs = torch.tensor([0, 1, 2, 3, 2 ** 52, 2 ** 53 - 1, 2 ** 53, 2 ** 53 + 1, 2 ** 61 - 1, 2 ** 61, 2 ** 62 - 1, 2 ** 62]
                      + [rng.randrange(2 ** 62) for _ in range(20000)]
                      + [(1 << k) - 1 for k in range(1, 63)] + [1 << k for k in range(62)])
    bl = intops.bitlen(xs)
    assert bl.tolist() == [int(v).bit_length() for v in xs.tolist()]
    sq = intops.isqrt(xs)
    assert sq.tolist() == [math.isqrt(int(v)) for v in xs.tolist()]
    s = torch.tensor([rng.randrange(2 ** 30, 2 ** 31) for _ in range(20000)])
    for delta in (-1, 0, 1):
        v = s * s + delta
        assert intops.isqrt(v).tolist() == [math.isqrt(int(t)) for t in v.tolist()]
    print(f"PASS R6 intops.bitlen / isqrt (torch frexp, sqrt on this CPU) == Python integers on {len(xs) + 60000} values")


if __name__ == "__main__":
    print(f"torch {torch.__version__}; bitexact from {SRC}; triton available: {wmm.HAVE_TRITON}")
    check_decompose()
    check_linear()
    check_epilogue_paths()
    check_norm()
    check_bmm_cpu()
    check_bitlen_isqrt()
    print("ALL PASS bitexact_repo")
