"""Qwen2.5 exact-mode support: non-pow2 width, QKV bias, FP64 reference agreement, and receipt replay."""

import math

import torch
import torch.nn.functional as F

from bitexact import generate, load, synthetic
from bitexact.exact.consts import FR
from bitexact.repro import _batch_verify
from bitexact.verify import Verdict, generate_with_receipt, verify_receipt


def _fp64_qwen2_logits(sd, cfg, ids):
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
        q = rope((h @ sd[p + "self_attn.q_proj.weight"].double().t() +
                  sd[p + "self_attn.q_proj.bias"].double()).view(B, T, H, HD))
        k = rope((h @ sd[p + "self_attn.k_proj.weight"].double().t() +
                  sd[p + "self_attn.k_proj.bias"].double()).view(B, T, HKV, HD))
        v = (h @ sd[p + "self_attn.v_proj.weight"].double().t() +
             sd[p + "self_attn.v_proj.bias"].double()).view(B, T, HKV, HD)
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


def test_qwen2_fp64_agreement_schedule_invariance_and_receipt():
    consts = synthetic.qwen2_constants()
    sd = synthetic.qwen2_state_dict()
    model = load(consts, "cpu")
    assert model.arch == "qwen2"

    p = torch.tensor([synthetic.PROMPTS[0]], dtype=torch.long)
    ref_logits = _fp64_qwen2_logits(sd, synthetic.QWEN2_CONFIG, p)
    hidden = model.forward(p, torch.arange(p.shape[1])[None], model.new_cache(1, p.shape[1]))
    model.check()
    got_logits = model.logits(hidden[0]).double() / float(1 << FR)
    model.check()
    mean_diff = float((got_logits - ref_logits[0]).abs().mean())
    assert mean_diff < 5e-4
    assert torch.equal(got_logits.argmax(-1), ref_logits[0].argmax(-1))

    rows, tokens = {}, []
    for i, pr in enumerate(synthetic.PROMPTS):
        seq, hashes = generate(model, pr, 8, 7, 10, seed=i)
        tokens.append(seq)
        rows.update({f"{i}:{t}": [h, y] for t, (h, y) in enumerate(zip(hashes, seq))})
    for bs in (1, 3, 4):
        _batch_verify(model, synthetic.PROMPTS, tokens, rows, bs)

    _, receipt = generate_with_receipt(
        model,
        synthetic.PROMPTS[0],
        8,
        model_id="synthetic-qwen2",
        arch="qwen2",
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
