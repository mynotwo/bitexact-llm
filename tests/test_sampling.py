"""Integer Gumbel noise against the float64 formula, and deterministic top_k / top_p sampling (CPU)."""

from fractions import Fraction

import numpy as np
import pytest
import torch

from bitexact import sampling
from bitexact.exact.consts import EXP2_BITS, EXP2_ONE, FR
from bitexact.exact.ops import FT2, L2E30, exp2neg_lut, rshc
from bitexact.intops import rdiv
from bitexact.llama import V, ln_table


def _exp2_lut():
    f = torch.arange((1 << EXP2_BITS) + 1, dtype=torch.float64) / (1 << EXP2_BITS)
    return torch.round(torch.pow(2.0, -f) * 2.0 ** EXP2_ONE).long()


def test_gumbel_matches_float():
    lnt = ln_table()
    for seed, t in [(0, 0), (3, 17), (99, 511)]:
        raw = sampling.raw_rows([(seed, t)])
        g = sampling.gumbel(raw, lnt, 16).double()[0] / 65536
        u = np.clip(np.random.default_rng([sampling.SEED_BASE, seed, t]).random(V), 1e-12, 1 - 1e-12)
        assert float((g - torch.from_numpy(-np.log(-np.log(u)))).abs().max()) < 2e-5
    # extreme u: near 0 and near 1
    w = np.array([[0, 1 << 11, ((1 << 53) - 1) << 11, ((1 << 53) - (1 << 45)) << 11, (1 << 63) - 1,
                   ((1 << 53) - (1 << 45) - 1) << 11, 12345 << 11]], dtype=np.uint64)
    raw = torch.from_numpy(w.view(np.int64))
    g = sampling.gumbel(raw, lnt, 16).double()[0] / 65536
    u = ((raw >> 11) & ((1 << 53) - 1)).double()[0].clamp(sampling.UMIN, 2.0 ** 53 - sampling.UMIN) / 2.0 ** 53
    assert float((g - (-torch.log(-torch.log(u)))).abs().max()) < 2e-5


def test_gumbel_bits_consistent():
    lnt = ln_table()
    raw = sampling.raw_rows([(7, 3)])
    g16, g24 = sampling.gumbel(raw, lnt, 16), sampling.gumbel(raw, lnt, 24)
    assert int((g24 - (g16 << 8)).abs().max()) <= 1 << 7


def test_sample_rule():
    li = torch.tensor([[10, 30, 30, 20]])
    assert sampling.sample(li, 0, 1).tolist() == [1]
    g = torch.tensor([[0, 0, 0, 100]])
    assert sampling.sample(li, 1, 1, g).tolist() == [3]
    assert sampling.temp_ratio(0.7) == (7, 10) and sampling.temp_ratio(0) == (0, 1)
    assert sampling.prob_ratio(0.9) == (9, 10) and sampling.prob_ratio(1.0) == (1, 1)


def test_topk_tie_breaking_and_filtering():
    # Ties at value 30: index 1 precedes index 2, index 2 precedes index 4.
    li = torch.tensor([[10, 30, 30, 20, 30]])
    g = torch.tensor([[999, 0, 50, 999, 500]])
    # top_k=1 must keep only index 1 (first-argmax), overriding huge Gumbel noise elsewhere.
    assert sampling.sample(li, 1, 1, g, top_k=1).tolist() == [1]
    # top_k=2 keeps {1, 2}; g[2]=50 > g[1]=0 selects 2, ignoring 0 and 4.
    assert sampling.sample(li, 1, 1, g, top_k=2).tolist() == [2]
    # top_k=3 keeps {1, 2, 4}; g[4]=500 selects 4.
    assert sampling.sample(li, 1, 1, g, top_k=3).tolist() == [4]


def test_topp_matches_fraction_oracle_and_batch_invariant():
    lut = _exp2_lut()
    lnt = ln_table()
    li = torch.tensor([
        [5 << FR, 5 << FR, 4 << FR, 2 << FR, -3 << FR, 0],
        [-1 << FR, 7 << FR, 6 << FR, 6 << FR, 5 << FR, 1 << FR],
    ])
    raw = sampling.raw_rows([(11, 0), (11, 1)], n=li.shape[1])
    g = sampling.gumbel(raw, lnt, FR)

    for pn, pd in [(1, 10000), (1, 2), (9, 10), (1, 1)]:
        got = sampling.sample(li, 7, 10, g, top_k=0, top_p_num=pn, top_p_den=pd, exp2_lut=lut, fr=FR)
        # Oracle check per row using Python Fraction on the exact integer weights.
        for row_idx in range(li.shape[0]):
            row = li[row_idx]
            ranked = sorted(range(len(row)), key=lambda i: (-int(row[i]), i))
            if pn < pd:
                lmax = int(row[ranked[0]])
                ws = []
                for idx in ranked:
                    diff = torch.tensor([[lmax - int(row[idx])]], dtype=torch.long)
                    sdiff = rdiv(diff * 10, torch.tensor([[7]], dtype=torch.long))
                    t = rshc(sdiff * L2E30, FR + 30 - FT2).clamp(max=48 << FT2)
                    ws.append(int(exp2neg_lut(t, lut, 22)[0, 0]))
                total = sum(ws)
                cum = 0
                kept = set()
                for rank_i, (idx, w) in enumerate(zip(ranked, ws)):
                    if rank_i == 0 or Fraction(cum, total) < Fraction(pn, pd):
                        kept.add(idx)
                    cum += w
            else:
                kept = set(ranked)
            best_idx = max(
                sorted(kept),
                key=lambda i: (
                    int(rdiv(row[i:i + 1] * 10, torch.tensor([7]))[0] + g[row_idx, i]),
                    -i,
                ),
            )
            assert int(got[row_idx]) == best_idx

        # Batch invariance: row 1 alone == row 1 inside batch of 2.
        got_single = sampling.sample(
            li[1:2], 7, 10, g[1:2], top_k=0, top_p_num=pn, top_p_den=pd, exp2_lut=lut, fr=FR
        )
        assert int(got_single[0]) == int(got[1])


def test_topp_requires_lut_when_below_one():
    li = torch.tensor([[10, 20, 30]])
    g = torch.tensor([[0, 0, 0]])
    with pytest.raises(ValueError, match="exp2"):
        sampling.sample(li, 1, 1, g, top_p_num=9, top_p_den=10, exp2_lut=None)
