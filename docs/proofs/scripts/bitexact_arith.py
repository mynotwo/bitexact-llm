#!/usr/bin/env python3
"""Exact-arithmetic checks behind proof_bitexact.md (pure Python, big integers / Fractions, no dependencies).

Each check prints one line `PASS <id> ...`; any failure raises. Section labels match proof_bitexact.md.
Run: python3 scripts/bitexact_arith.py
"""
import itertools
import math
import random

rng = random.Random(20261118)
LIM = {1: 127, 2: 32639, 3: 8355711}


def split_limbs(x, n):
    """bitexact.intops.split_limbs, transliterated: signed base-256 digits, least significant first."""
    out, r = [], x
    for _ in range(n):
        lo = ((r + 128) & 255) - 128
        out.append(lo)
        r = (r - lo) >> 8
    return out, r


def wrap(x, bits):
    """Two's-complement wrap of an integer to `bits` bits (what an intN register holds)."""
    m = 1 << bits
    x &= m - 1
    return x - m if x >> (bits - 1) else x


def sat(x, bits):
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return max(lo, min(hi, x))


# ---------------------------------------------------------------- L1: digit range --------------------------
def check_limbs():
    for n in (1, 2, 3):
        assert LIM[n] == 127 * (256 ** n - 1) // 255
        lo, hi = -128 * (256 ** n - 1) // 255, LIM[n]
        xs = range(lo - 300, hi + 300) if n < 3 else itertools.chain(
            range(lo - 300, lo + 300), range(hi - 300, hi + 300), (rng.randint(lo, hi) for _ in range(200000)))
        for x in xs:
            d, r = split_limbs(x, n)
            assert all(-128 <= v <= 127 for v in d)
            assert (r == 0) == (lo <= x <= hi), (n, x)
            if r == 0:
                assert sum(v << (8 * i) for i, v in enumerate(d)) == x
    # consequence used by p17/p18: "n limbs hold 8n-1 bits" is false for n >= 2 on the positive side
    assert LIM[2] < 2 ** 15 - 1 and LIM[3] < 2 ** 23 - 1 and LIM[1] == 2 ** 7 - 1
    assert split_limbs(255 << 7, 2)[1] != 0 and split_limbs(-(255 << 7), 2)[1] == 0
    assert 2 ** 22 <= LIM[3]                      # |q| <= 2^22 always fits 3 limbs
    print(f"PASS L1 signed base-256 digits: n limbs represent exactly [-128(256^n-1)/255, 127(256^n-1)/255]; "
          f"LIM={LIM}; 2^15-1-LIM2={2**15-1-LIM[2]}, 2^23-1-LIM3={2**23-1-LIM[3]}")


# ---------------------------------------------------------------- T1: order independence -------------------
def limb_dot(q, W, order, splits, acc_bits=32, mode="wrap"):
    """The kernel of exact/wmm.py and vllm_plugin/exact_gemm.py: 9 limb products into 5 accumulators, visited in
    `order`, cut into `splits` independent accumulator sets (split-K / tiles), joined in unbounded integers."""
    reduce_ = wrap if mode == "wrap" else sat
    total = 0
    for part in splits:
        c = [0] * 5
        for k in part:
            a, ra = split_limbs(q[k], 3)
            b, rb = split_limbs(W[k], 3)
            assert ra == 0 and rb == 0
            for i in range(3):
                for j in range(3):
                    c[i + j] = reduce_(c[i + j] + a[i] * b[j], acc_bits)
        total += sum(v << (8 * s) for s, v in enumerate(c))
    return total


def random_splits(order):
    cuts = sorted(rng.sample(range(1, len(order)), rng.randint(0, min(5, len(order) - 1))))
    return [order[a:b] for a, b in zip([0] + cuts, cuts + [len(order)])]


def check_order_independence():
    n = 0
    for _ in range(300):
        K = rng.choice([1, 2, 7, 64, 257])
        q = [rng.choice([rng.randint(-2 ** 22, 2 ** 22), 2 ** 22, -2 ** 22]) for _ in range(K)]
        W = [rng.choice([rng.randint(-LIM[3], LIM[3]), LIM[3], -LIM[3]]) for _ in range(K)]
        exact = sum(a * b for a, b in zip(q, W))
        for _ in range(4):
            order = list(range(K))
            rng.shuffle(order)
            assert limb_dot(q, W, order, random_splits(order) if K > 1 else [order]) == exact
            n += 1
    print(f"PASS T1a 9-product / 5-accumulator int32 limb dot == exact integer dot for {n} random (order, split-K) "
          f"choices, K <= 257, extremes included")
    # The code's bound: three digit pairs of at most 2^14 each, 3 K 2^14 <= 2^31 - 1 iff K <= 43690. Under the
    # kernel's hypotheses it is not attained: |q| <= 2^22 keeps the top activation digit within [-64, 64] and
    # |W| <= LIM3 the top weight digit within [-127, 127], so |c_2| <= 128*127 + 128*128 + 64*128 per element.
    assert (2 ** 31 - 1) // (3 * 2 ** 14) == 43690
    assert (2 ** 31 - 1) // 2 ** 14 == 131071          # one digit pair per accumulator (stacked _int_mm / wgmma)
    assert split_limbs(2 ** 22, 3)[0] == [0, 0, 64] and split_limbs(-LIM[3], 3)[0] == [-127] * 3
    per_k = 128 * 127 + 128 * 128 + 64 * 128
    a, b = (-128, -128, 64), (-128, 127, 127)          # digits of q = 4,161,408 and W = 8,355,456, both legal
    assert abs(sum(v << (8 * i) for i, v in enumerate(a))) <= 2 ** 22 and sum(v << (8 * i) for i, v in enumerate(b)) <= LIM[3]
    witness = abs(a[0] * b[2] + a[1] * b[1] + a[2] * b[0])
    assert (per_k, witness, (2 ** 31 - 1) // per_k) == (40832, 40704, 52593)
    print(f"PASS T1b int32 bounds: code's 3*K*2^14 holds for K <= 43690; under |q| <= 2^22, |W| <= LIM3 the largest "
          f"accumulator is at most {per_k} K (witness {witness} K), safe for K <= 52593; single-pair bound K <= 131071")
    # (i) with wrap-around arithmetic the result is order independent even past the bound (Z/2^32 is a ring),
    #     but it is no longer the true product; (ii) with saturation it is order dependent. Tiny model: 8-bit acc.
    q8, W8 = [100, 100, -100], [1, 1, 1]
    vals_wrap, vals_sat = set(), set()
    for perm in itertools.permutations(range(3)):
        acc_w = acc_s = 0
        for k in perm:
            acc_w = wrap(acc_w + q8[k] * W8[k], 8)
            acc_s = sat(acc_s + q8[k] * W8[k], 8)
        vals_wrap.add(acc_w)
        vals_sat.add(acc_s)
    assert vals_wrap == {100} and vals_sat == {100, 27}
    print(f"PASS T1c overflow semantics (8-bit model, terms 100,100,-100): wrap -> {sorted(vals_wrap)} for every "
          f"order; saturate -> {sorted(vals_sat)} depending on order")
    # (iii) wrap past the bound gives a wrong value: the witness above repeated 52,759 times
    true_c2 = 52759 * witness
    assert wrap(true_c2, 32) != true_c2
    print(f"PASS T1d K=52759 copies of the witness give c2={true_c2}, which wraps to {wrap(true_c2, 32)}: "
          f"correctness (not order independence) is what the bound buys under wrap semantics")


# ---------------------------------------------------------------- T1 contrast: floats ----------------------
def check_float_contrast():
    a, b, c = 1e16, -1e16, 1.0
    assert (a + b) + c == 1.0 and a + (b + c) == 0.0
    print("PASS T1e float64 counterexample: (1e16 + -1e16) + 1 = 1 but 1e16 + (-1e16 + 1) = 0")


def tree_sum(xs):
    """Sum floats in a random binary tree order."""
    xs = list(xs)
    while len(xs) > 1:
        i = rng.randrange(len(xs) - 1)
        xs[i:i + 2] = [xs[i] + xs[i + 1]]
    return xs[0]


def check_float64_exact():
    """T2: integer terms with sum |t_i| <= 2^53 are summed exactly by float64 in any order or tree (with or
    without FMA, since every product and partial sum is an integer of magnitude <= 2^53)."""
    n = 0
    for _ in range(400):
        K = rng.choice([3, 17, 256])
        limb = [rng.choice([-128, 127, rng.randint(-128, 127)]) for _ in range(K)]
        W = [rng.choice([-LIM[3], LIM[3], rng.randint(-LIM[3], LIM[3])]) for _ in range(K)]
        terms = [float(a) * float(b) for a, b in zip(limb, W)]
        exact = sum(a * b for a, b in zip(limb, W))
        assert sum(abs(a * b) for a, b in zip(limb, W)) <= 2 ** 53
        for _ in range(4):
            rng.shuffle(terms)
            assert tree_sum(terms) == exact
            n += 1
    # wmm_cpu bound: K * 128 * LIM3 <= 2^53  <=>  K <= 8,421,440
    kmax = 2 ** 53 // (128 * LIM[3])
    assert 14336 * 128 * LIM[3] < 2 ** 44 and kmax > 8_000_000
    assert float(2 ** 53) + 1.0 == float(2 ** 53)           # past 2^53 the statement fails
    print(f"PASS T2 float64 limb GEMM exact in {n} random summation trees; wmm_cpu partial sums <= K*128*LIM3, "
          f"exact for K <= {kmax} (K=14336 gives < 2^44)")


# ---------------------------------------------------------------- T3: float-assisted integer rules ---------
def to_double(x, mode):
    """Integer x >= 0 converted to a 53-bit float under rounding mode in {RN, RZ, RU, RD}; returned as an int."""
    L = x.bit_length()
    if L <= 53:
        return x
    sh = L - 53
    q, rem = x >> sh, x & ((1 << sh) - 1)
    half = 1 << (sh - 1)
    up = {"RN": rem > half or (rem == half and q & 1), "RZ": False, "RD": False, "RU": rem > 0}[mode]
    return (q + (1 if up else 0)) << sh


def bitlen_rule(x, mode):
    """intops.bitlen: frexp exponent of double(x), minus one if 2^(b-1) > x."""
    if x <= 0:
        return 0
    b = to_double(x, mode).bit_length()        # frexp exponent of a positive float = bit length of its integer value
    up = (1 << (b - 1)) > x
    return b - (1 if up else 0)


def check_bitlen():
    n = 0
    for L in range(1, 63):
        for x in {1 << (L - 1), (1 << L) - 1, (1 << L) - 2, (1 << (L - 1)) + 1,
                  (1 << L) - (1 << max(0, L - 54)), *(rng.randrange(1 << (L - 1), 1 << L) for _ in range(200))}:
            for mode in ("RN", "RZ", "RU", "RD"):
                assert bitlen_rule(x, mode) == x.bit_length(), (x, mode)
                n += 1
    print(f"PASS T3a bitlen(frexp + integer correction) == exact bit length under RN/RZ/RU/RD, {n} cases < 2^62")


def isqrt_rule(x, s):
    for _ in range(2):
        if s * s > x:
            s -= 1
        if (s + 1) * (s + 1) <= x:
            s += 1
    return s


def check_isqrt():
    n = 0
    worst = 0
    for _ in range(200000):
        x = rng.choice([rng.randrange(2 ** 62), rng.randrange(2 ** 60, 2 ** 62), rng.randrange(1 << rng.randint(1, 61))])
        t = math.isqrt(x)
        # any estimate within +-2 of the true root is repaired by the two correction rounds
        for e in (-2, -1, 0, 1, 2):
            if t + e >= 0:
                assert isqrt_rule(x, t + e) == t
        # the float estimate itself: floor(sqrt(double(x))) under each conversion rounding, sqrt off by <= 1 ulp
        for mode in ("RN", "RZ", "RU", "RD"):
            d = float(to_double(x, mode))
            for est in (math.sqrt(d), math.nextafter(math.sqrt(d), 0.0), math.nextafter(math.sqrt(d), math.inf)):
                worst = max(worst, abs(math.floor(est) - t))
                assert isqrt_rule(x, math.floor(est)) == t
        n += 1
    # perfect squares and neighbours near 2^62
    for s in list(range(2 ** 31 - 2000, 2 ** 31)) + [rng.randrange(2 ** 30, 2 ** 31) for _ in range(20000)]:
        for x in (s * s - 1, s * s, s * s + 1):
            for mode in ("RN", "RZ", "RU", "RD"):
                est = math.floor(math.sqrt(float(to_double(x, mode))))
                worst = max(worst, abs(est - math.isqrt(x)))
                assert isqrt_rule(x, est) == math.isqrt(x)
    assert worst <= 1
    print(f"PASS T3b isqrt: float64 estimate within {worst} of floor(sqrt(x)) for x < 2^62 under every rounding "
          f"mode and +-1 ulp sqrt error; two correction rounds repair any estimate within +-2 ({n} random x)")


def check_recip_division():
    """exact_fuse._unsigned_qr: q = mulhi(x, floor((2^w - 1) / d)), one fix-up. Exhaustive at w = 10, random at 64."""
    w = 10
    for d in range(1, 1 << w):
        inv = ((1 << w) - 1) // d
        for x in range(1 << w):
            q = (x * inv) >> w
            r = x - q * d
            assert 0 <= r < 2 * d                       # at most one correction is ever needed
            if r >= d:
                q, r = q + 1, r - d
            assert (q, r) == divmod(x, d)
    w = 64
    for _ in range(300000):
        d = rng.choice([rng.randrange(2 ** 30, 2 ** 31), rng.randrange(1, 2 ** 34), rng.randrange(2 ** 11, 2 ** 40)])
        x = rng.choice([rng.randrange(2 ** 63), rng.randrange(2 ** 62), 2 ** 63 - 1,
                        min(2 ** 63 - 1, d * rng.randrange(2 ** 23) + d - 1)])   # x < 2^63 as in the kernels
        inv = ((1 << w) - 1) // d
        q = (x * inv) >> w
        r = x - q * d
        assert 0 <= r < 2 * d
        if r >= d:
            q, r = q + 1, r - d
        assert (q, r) == divmod(x, d)
    # signed wrapper (_signed_qr): floor division from the unsigned one
    for _ in range(100000):
        d = rng.randrange(2 ** 11, 2 ** 34)
        a = rng.randrange(-2 ** 62, 2 ** 62)
        q, r = divmod(abs(a), d)
        Q = -q - (1 if r else 0) if a < 0 else q
        R = d - r if (a < 0 and r) else r
        assert (Q, R) == divmod(a, d)
    print("PASS T3c reciprocal division (mulhi by floor((2^w-1)/d) + one fix-up) == floor division: exhaustive "
          "w=10, 300k random w=64; signed wrapper == Python floor divmod")


def check_float32_quotient():
    """int8-mode tri_fuse._quant2: floor(float32(n) / float32(d)) with two integer corrections. The estimate's
    relative error is <= 3 ulp-relative units (two conversions, one division), absolute < 1 for q <= 2^15."""
    import struct
    rnd = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]
    worst = 0
    for _ in range(200000):
        as_ = rng.randrange(2 ** 29, 2 ** 30)
        zs = rng.randrange(-as_, as_ + 1)
        n, d = 2 * zs * 32639 + as_, 2 * as_
        est = math.floor(rnd(rnd(float(n)) / rnd(float(d))))
        q = est
        if q * d > n:
            q -= 1
        if (q + 1) * d <= n:
            q += 1
        worst = max(worst, abs(est - n // d))
        assert q == n // d
    assert worst <= 1
    print(f"PASS T3d float32 quotient estimate (int8 mode) within {worst} of the floor quotient; corrections exact")


# ---------------------------------------------------------------- C1: one limb cannot hold a bf16 block ----
def bf16_values():
    """All finite nonzero bf16 values as (sign, integer significand m, exponent e): value = s * m * 2^e."""
    out = []
    for b in range(1 << 16):
        e, m = (b >> 7) & 0xFF, b & 0x7F
        if e == 255:
            continue
        mag = (m | 0x80) if e > 0 else m
        if mag == 0:
            continue
        out.append((-1 if b >> 15 else 1, mag, (e if e > 0 else 1) - 134))
    return out


def check_one_limb():
    vals = bf16_values()
    fit = 0
    normal = normal_fit = 0
    for s, m, e in vals:
        odd = m >> ((m & -m).bit_length() - 1)
        ok = odd <= 127                                   # s * odd * 2^t with |odd| <= 127 (or -128 = -1 * 2^7)
        # brute force over grids g = e + t, t = 0..7: digit = s * m / 2^t must be an integer in [-128, 127]
        brute = any(m % (1 << t) == 0 and -128 <= s * (m >> t) <= 127 for t in range(9))
        assert ok == brute
        fit += ok
        if m >= 128:
            normal += 1
            normal_fit += ok
    assert normal_fit * 2 == normal
    print(f"PASS C1a of {len(vals)} finite nonzero bf16 values {fit} fit one signed int8 digit on some grid; among "
          f"normal values exactly {normal_fit}/{normal} = 1/2 (those with an even 8-bit significand)")


# ---------------------------------------------------------------- C2: Karatsuba with radix-128 digits ------
def split_r128(x, n):
    """Signed radix-128 digits in [-64, 63], least significant first; remainder 0 iff representable."""
    out, r = [], x
    for _ in range(n):
        lo = ((r + 64) & 127) - 64
        out.append(lo)
        r = (r - lo) >> 7
    return out, r


def check_karatsuba():
    """Fewer int8 products than digit pairs: 2 x 2 signed radix-128 digits with 3 int8 x int8 products per element
    (schoolbook: 4), 3 x 3 with 6 (schoolbook: 9); every operand stays in [-128, 127], the combine is linear."""
    lo2, hi2 = -64 * 129, 63 * 129
    n = 0
    for _ in range(3000):
        K = rng.choice([1, 5, 64])
        q = [rng.randint(lo2, hi2) for _ in range(K)]
        W = [rng.randint(lo2, hi2) for _ in range(K)]
        c00 = c11 = cs = 0
        for a, b in zip(q, W):
            (a0, a1), ra = split_r128(a, 2)
            (b0, b1), rb = split_r128(b, 2)
            assert ra == 0 and rb == 0 and -128 <= a0 + a1 <= 127 and -128 <= b0 + b1 <= 127
            c00 += a0 * b0
            c11 += a1 * b1
            cs += (a0 + a1) * (b0 + b1)                   # third int8 x int8 product
        T = c00 + ((cs - c00 - c11) << 7) + (c11 << 14)
        assert T == sum(a * b for a, b in zip(q, W))
        n += 1
    lo3, hi3 = -64 * (128 * 128 + 128 + 1), 63 * (128 * 128 + 128 + 1)
    for _ in range(3000):
        a, b = rng.randint(lo3, hi3), rng.randint(lo3, hi3)
        (a0, a1, a2), ra = split_r128(a, 3)
        (b0, b1, b2), rb = split_r128(b, 3)
        sums = (a0 + a1, a0 + a2, a1 + a2, b0 + b1, b0 + b2, b1 + b2)
        assert ra == 0 and rb == 0 and all(-128 <= v <= 127 for v in sums)
        p0, p1, p2 = a0 * b0, a1 * b1, a2 * b2
        p01, p02, p12 = sums[0] * sums[3], sums[1] * sums[4], sums[2] * sums[5]
        T = p0 + ((p01 - p0 - p1) << 7) + ((p02 - p0 - p2 + p1) << 14) + ((p12 - p1 - p2) << 21) + (p2 << 28)
        assert T == a * b
    assert (hi2.bit_length(), hi3.bit_length(), LIM[2].bit_length(), LIM[3].bit_length()) == (13, 20, 15, 23)
    assert split_r128(2 ** 22, 3)[1] != 0              # the engine's 22-bit activations do not fit 3 such digits
    print(f"PASS C2 Karatsuba on signed radix-128 digits: 2x2 digits (|x| <= {hi2}, 13 bits) with 3 int8 products "
          f"({n} dots), 3x3 digits (|x| <= {hi3}, 20 bits) with 6; all operands within int8; radix-256 digits "
          f"hold 15 and 23 bits")


def check_counting_bound():
    """Any scheme that feeds P int8 operands derived from q alone into the tensor core must map q injectively:
    256^P >= #values of q. For |q| <= 2^22 that is P >= 3; for an 8-bit-significand weight block with a sign, P >= 2."""
    nq = 2 * 2 ** 22 + 1
    assert 256 ** 2 < nq <= 256 ** 3
    assert 256 ** 1 < 2 * 255 + 1                         # signed 8-bit significands: 511 values on one grid
    print(f"PASS C3 counting bound: {nq} activation values need >= 3 int8 operands per element; 511 signed "
          f"significand values need >= 2")


if __name__ == "__main__":
    check_limbs()
    check_order_independence()
    check_float_contrast()
    check_float64_exact()
    check_bitlen()
    check_isqrt()
    check_recip_division()
    check_float32_quotient()
    check_one_limb()
    check_karatsuba()
    check_counting_bound()
    print("ALL PASS bitexact_arith")
