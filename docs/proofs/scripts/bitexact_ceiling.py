#!/usr/bin/env python3
"""The arithmetic-ceiling argument of proof_bitexact.md section A.6, recomputed from the recorded measurements.

Inputs are copied from the repository reports (bitexact-llm, experiments/perf):
  p14_verify/RESULTS.md                   throughput (128 in / 128 out, T = 0, median of 5, one session, host 141)
  p14_verify/results/profile_buckets.md   decode and prefill kernel times per step at B = 128, rows repo_1b / repo_8b
Model (assumption M1): GEMM time is proportional to the number P of int8 products per bf16 multiply-accumulate,
everything else is unchanged. Run: python3 scripts/bitexact_ceiling.py
"""
from fractions import Fraction as F

P_NOW = 9
TOK = {     # tok/s at B = 128
    "1B": dict(exact=F("14183.2"), bi=F("34560.1"), stock=F("33387.0"), int8=F("33251.6")),
    "8B": dict(exact=F("3773.2"), bi=F("10677.4"), stock=F("14054.3"), int8=F("10775.3")),
}


def ms(*parts):
    return sum(map(F, parts))


# ms per step. gemm = limb GEMM kernels with their epilogue and limb stacking, LM head included; attn = _xacc_kernel,
# whose q.k and p.v are limb products too (kept apart: the limb studies p17 / p18 are about the linears)
PROF = {
    "1B": dict(dec=F("7.908"), dec_gemm=ms("4.728", "1.037"), dec_attn=F("0.740"), dec_wall=F("8.135"),
               pre=F("666.482"), pre_gemm=ms("538.754", "1.039"), pre_attn=F("36.497")),
    "8B": dict(dec=F("29.864"), dec_gemm=ms("2.314", "16.190", "3.879", "0.389", "1.138", "0.383"),
               dec_attn=F("2.878"), dec_wall=F("30.793"),
               pre=F("3371.345"), pre_gemm=ms("2814.296", "1.172", "0.384"), pre_attn=F("157.028")),
}


def shares(m):
    """GEMM share of the GPU kernel time: (decode step, prefill step)."""
    p = PROF[m]
    return p["dec_gemm"] / p["dec"], p["pre_gemm"] / p["pre"]


def ratio(r0, f, P):
    """Throughput relative to the baseline when the GEMM share f shrinks by P / 9 (Amdahl)."""
    return r0 / (1 - f + f * F(P) / P_NOW)


def p_star(f, r0):
    """Largest P at which exact mode reaches the baseline: 1 - f + f P / 9 <= r0."""
    return P_NOW * (r0 - (1 - f)) / f


def main():
    r0 = {(m, b): TOK[m]["exact"] / TOK[m][b] for m in TOK for b in ("bi", "stock")}
    print("== measured at B = 128 ==")
    for m in TOK:
        dec, pre = shares(m)
        print(f"{m}: exact/BI = {float(r0[m, 'bi']):.3f} (parity needs {float(1 / r0[m, 'bi']):.2f}x end to end), "
              f"exact/stock = {float(r0[m, 'stock']):.3f} ({float(1 / r0[m, 'stock']):.2f}x); GEMM share of kernel "
              f"time: decode {float(dec):.3f}, prefill {float(pre):.3f}; of decode wall time "
              f"{float(PROF[m]['dec_gemm'] / PROF[m]['dec_wall']):.3f}")
    assert abs(float(1 / r0["1B", "bi"]) - 2.44) < 0.01 and abs(float(1 / r0["8B", "bi"]) - 2.83) < 0.01

    print("\n== (a) for any share: parity needs P <= P*(1) = 9 r0 ==")
    for key, v in r0.items():
        print(f"{key[0]} vs {key[1]:5s}: 9 r0 = {float(9 * v):.2f}")
        assert 9 * v < 4, "a 2 x 2 limb layout (P = 4) would reach parity at f = 1"

    print("\n== (b) parity threshold P*(f) = 9 (r0 - (1 - f)) / f at the measured shares; P* < 3 iff f < 1.5 (1 - r0) ==")
    for m in TOK:
        p = PROF[m]
        with_attn = ((p["dec_gemm"] + p["dec_attn"]) / p["dec"], (p["pre_gemm"] + p["pre_attn"]) / p["pre"])
        for base in ("bi", "stock"):
            ps = [float(p_star(f, r0[m, base])) for f in shares(m) + with_attn]
            print(f"{m} vs {base:5s}: P* = {ps[0]:.2f} (decode) .. {ps[1]:.2f} (prefill); counting attention's limb "
                  f"products as GEMM {ps[2]:.2f} .. {ps[3]:.2f}; P* reaches 3 at f = {float(F(3, 2) * (1 - r0[m, base])):.3f}")
            # below the counting bound P >= 3 everywhere against BI; against stock the 1B prefill share with
            # attention counted sits at the bound (3.01)
            assert max(ps) < 3 if base == "bi" else max(ps[:3]) < 3 and ps[3] < 3.02
        print(f"{m}: GEMM must get {float(P_NOW / p_star(shares(m)[1], r0[m, 'bi'])):.1f}x .. "
              f"{float(P_NOW / p_star(shares(m)[0], r0[m, 'bi'])):.1f}x faster for BI parity")

    print("\n== (c) predicted exact/BI for a layout with P products, at the decode share .. at the prefill share ==")
    layouts = ("9", "6.63", "6", "4.42", "4", "3", "2")
    pred = {(m, P): [float(ratio(r0[m, "bi"], f, F(P))) for f in shares(m)] for m in TOK for P in layouts}
    for P in layouts:
        print(f"P = {P:>4}: 1B {pred['1B', P][0]:.3f} .. {pred['1B', P][1]:.3f}   8B {pred['8B', P][0]:.3f} .. {pred['8B', P][1]:.3f}")
    assert all(max(pred[m, P]) < 1 for m in TOK for P in layouts[:-1])
    # the session's table: 20,000 tok/s (58 %) for the 1B and 6,800 tok/s (64 %, quoted as 65 %) for the 8B at P = 4.42
    for m, claimed in (("1B", F(20000)), ("8B", F(6800))):
        f_implied = (1 - TOK[m]["exact"] / claimed) / (1 - F("4.42") / 9)
        print(f"{m}: the session's {int(claimed)} tok/s = {float(claimed / TOK[m]['bi']):.3f} of BI implies f = "
              f"{float(f_implied):.3f}; recomputed {pred[m, '4.42'][0]:.3f} .. {pred[m, '4.42'][1]:.3f}")

    print("\n== check of M1 against int8 mode (1 weight limb x 2 activation limbs: P = 2) ==")
    for m in TOK:
        lo, hi = (float(TOK[m]["exact"] * ratio(1, f, 2)) for f in shares(m))
        meas = float(TOK[m]["int8"])
        print(f"{m}: predicted {lo:,.0f} .. {hi:,.0f} tok/s, measured {meas:,.0f} "
              f"({(lo / meas - 1) * 100:+.1f} % .. {(hi / meas - 1) * 100:+.1f} %); measured int8 / BI = "
              f"{float(TOK[m]['int8'] / TOK[m]['bi']):.3f}")
        assert abs(lo / meas - 1) < 0.05              # the benchmark is mostly decode steps (prefix cache on)

    print("\n== hardware form: int8 tensor-core peak = 2 x bf16 peak (H100 datasheet: 3,958 TOPS vs 1,979 TFLOPS) ==")
    print("exact GEMM time / bf16 GEMM time at equal utilisation = P / 2: "
          + ", ".join(f"P = {P}: {P / 2:.1f}" for P in (9, 6, 4, 3, 2)))
    print("ALL PASS bitexact_ceiling")


if __name__ == "__main__":
    main()
