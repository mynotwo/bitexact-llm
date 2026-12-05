"""Qwen3 exact-mode support: non-pow2 RMSNorm, QK-Norm, FP64 reference agreement, and receipt replay."""

import math
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F

from bitexact import generate, load, synthetic
from bitexact.exact.consts import FR
from bitexact.exact.ops import rms, silu_mul
from bitexact.repro import _batch_verify
from bitexact.verify import Verdict, generate_with_receipt, verify_receipt


def _fp64_qwen3_logits(sd, cfg, ids):
    """Independent float64 Qwen3 forward pass over tokens `ids` [B, T] -> logits [B, T, V]."""
    H = cfg["num_attention_heads"]
    HKV = cfg["num_key_value_heads"]
    HD = cfg["head_dim"]
    eps = float(cfg["rms_norm_eps"])
    theta = float(cfg["rope_theta"])
    B, T = ids.shape
    inv = 1.0 / (theta ** (torch.arange(0, HD, 2, dtype=torch.float64) / float(HD)))
    ang = torch.arange(T, dtype=torch.float64)[:, None] * inv[None, :]
    cos, sin = torch.cos(ang)[None, :, None, :], torch.sin(ang)[None, :, None, :]

    def norm(x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.double()

    def rope(x):
        x1, x2 = x[..., : HD // 2], x[..., HD // 2 :]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)

    x = sd["model.embed_tokens.weight"].double()[ids]
    mask = torch.triu(torch.full((T, T), float("-inf"), dtype=torch.float64), diagonal=1)
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        h = norm(x, sd[p + "input_layernorm.weight"])
        q = rope(norm((h @ sd[p + "self_attn.q_proj.weight"].double().t()).view(B, T, H, HD),
                      sd[p + "self_attn.q_norm.weight"]))
        k = rope(norm((h @ sd[p + "self_attn.k_proj.weight"].double().t()).view(B, T, HKV, HD),
                      sd[p + "self_attn.k_norm.weight"]))
        v = (h @ sd[p + "self_attn.v_proj.weight"].double().t()).view(B, T, HKV, HD)
        g = H // HKV
        k = k.repeat_interleave(g, dim=2).permute(0, 2, 1, 3)
        v = v.repeat_interleave(g, dim=2).permute(0, 2, 1, 3)
        q = q.permute(0, 2, 1, 3)
        att = F.softmax((q @ k.transpose(-1, -2)) / math.sqrt(HD) + mask, dim=-1)
        o = (att @ v).permute(0, 2, 1, 3).reshape(B, T, H * HD)
        x = x + o @ sd[p + "self_attn.o_proj.weight"].double().t()
        h2 = norm(x, sd[p + "post_attention_layernorm.weight"])
        gate = F.silu(h2 @ sd[p + "mlp.gate_proj.weight"].double().t())
        up = h2 @ sd[p + "mlp.up_proj.weight"].double().t()
        x = x + (gate * up) @ sd[p + "mlp.down_proj.weight"].double().t()
    return norm(x, sd["model.norm.weight"]) @ sd["lm_head.weight"].double().t()


@pytest.mark.parametrize("width", [384, 2560])
def test_non_pow2_rms_matches_fraction_reference(width):
    torch.manual_seed(0)
    x = torch.randint(-(1 << 28), 1 << 28, (3, width), dtype=torch.long)
    eps60 = round(1e-6 * (2.0 ** 60))
    r, er = rms(x, eps60=eps60, allow_general=True)
    assert ((r >= (1 << 29)) & (r < (1 << 31))).all()
    for row_idx in range(x.shape[0]):
        mean_sq = Fraction(sum(int(v) * int(v) for v in x[row_idx]), width * (1 << (2 * FR)))
        exact_val = float(mean_sq) + 1e-6
        got_val = float(int(r[row_idx])) * (2.0 ** int(er[row_idx]))
        assert abs(got_val - math.sqrt(exact_val)) / math.sqrt(exact_val) < 1e-8


def test_qwen3_fp64_agreement_schedule_invariance_and_receipt():
    consts = synthetic.qwen3_constants()
    sd = synthetic.qwen3_state_dict()
    model = load(consts, "cpu")
    assert model.arch == "qwen3"

    # 1. FP64 accuracy check on synthetic Qwen3
    p = torch.tensor([synthetic.PROMPTS[0]], dtype=torch.long)
    ref_logits = _fp64_qwen3_logits(sd, synthetic.QWEN3_CONFIG, p)
    hidden = model.forward(p, torch.arange(p.shape[1])[None], model.new_cache(1, p.shape[1]))
    model.check()
    got_logits = model.logits(hidden[0]).double() / float(1 << FR)
    model.check()
    mean_diff = float((got_logits - ref_logits[0]).abs().mean())
    assert mean_diff < 5e-4
    assert torch.equal(got_logits.argmax(-1), ref_logits[0].argmax(-1))

    # 2. Schedule invariance (incremental vs batched full forward)
    rows, tokens = {}, []
    for i, pr in enumerate(synthetic.PROMPTS):
        seq, hashes = generate(model, pr, 8, 7, 10, seed=i)
        tokens.append(seq)
        rows.update({f"{i}:{t}": [h, y] for t, (h, y) in enumerate(zip(hashes, seq))})
    for bs in (1, 3, 4):
        _batch_verify(model, synthetic.PROMPTS, tokens, rows, bs)

    # 3. Receipt generation & fast prefill verification
    _, receipt = generate_with_receipt(
        model,
        synthetic.PROMPTS[0],
        8,
        model_id="synthetic-qwen3",
        arch="qwen3",
        mode="exact",
        weights_sha256=consts["weights_sha256"],
        constants_sha256=consts["sha256"],
        constants_schema="bitexact.constants.v1",
        tn=7,
        td=10,
        top_k=16,
        top_p_num=9,
        top_p_den=10,
        seed=0,
    )
    res = verify_receipt(receipt, const_dict=consts)
    assert res["verdict"] == Verdict.VERIFIED.value


def test_silu_mul_shift_headroom_matches_fp64():
    lut = synthetic.qwen3_constants()["exp2"]
    g_val, u_val = 200.0, 250.0
    g = torch.tensor([[round(g_val * (1 << FR)), round(-162.5 * (1 << FR))]], dtype=torch.long)
    u = torch.tensor([[round(u_val * (1 << FR)), round(200.0 * (1 << FR))]], dtype=torch.long)

    _, _, ok_default = silu_mul(g, u, lut)
    assert not bool(ok_default)

    p, eps, ok_shifted = silu_mul(g, u, lut, silu_shift=4)
    assert bool(ok_shifted)
    got = p.double() * (2.0 ** eps)
    ref = F.silu(g.double() / (1 << FR)) * (u.double() / (1 << FR))
    assert float((got - ref).abs().max()) < 1e-3
