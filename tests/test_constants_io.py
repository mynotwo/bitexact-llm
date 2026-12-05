"""Tests for safe Safetensors + JSON constants I/O (bitexact.constants.v1)."""

import pytest
import torch

from bitexact import generate, load, synthetic
from bitexact.constants_io import (
    SCHEMA,
    convert_pt_to_safetensors,
    load_constants,
    read_constants_manifest,
    save_constants,
)


def test_safetensors_constants_roundtrip_and_manifest(tmp_path):
    c = synthetic.constants()
    # Confirm an empty residual tensor case is also preserved cleanly.
    c_zero = {**c, "0.wo.rr": torch.empty(0, dtype=torch.long),
              "0.wo.rc": torch.empty(0, dtype=torch.long),
              "0.wo.rv": torch.empty(0, dtype=torch.long)}
    from bitexact.exact.consts import sha256
    c_zero["sha256"] = sha256(c_zero)

    st_path = tmp_path / "synth.safetensors"
    save_constants(c, st_path)

    manifest = read_constants_manifest(st_path)
    assert manifest["constants_schema"] == SCHEMA
    assert manifest["sha256"] == c["sha256"]
    assert manifest["n_layers"] == c["n_layers"]

    reloaded, schema = load_constants(st_path, allow_legacy_pickle=False)
    assert schema == SCHEMA
    assert reloaded["sha256"] == c["sha256"]
    assert reloaded["cfg"] == c["cfg"]
    for k, v in c.items():
        if torch.is_tensor(v):
            assert torch.equal(v, reloaded[k])

    m_orig = load(c, "cpu")
    m_st = load(st_path, "cpu")
    t1, h1 = generate(m_orig, synthetic.PROMPTS[0], 4, 7, 10, seed=0)
    t2, h2 = generate(m_st, synthetic.PROMPTS[0], 4, 7, 10, seed=0)
    assert t1 == t2 and h1 == h2

    st_zero = tmp_path / "zero_res.safetensors"
    save_constants(c_zero, st_zero)
    reloaded_zero, _ = load_constants(st_zero, allow_legacy_pickle=False)
    assert reloaded_zero["0.wo.rr"].numel() == 0
    assert reloaded_zero["sha256"] == c_zero["sha256"]


def test_tampered_safetensors_rejected(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file

    c = synthetic.constants()
    st_path = tmp_path / "synth.safetensors"
    save_constants(c, st_path)

    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        md = f.metadata()
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    tensors["emb"] = tensors["emb"].clone()
    tensors["emb"][0, 0] += 1
    bad_path = tmp_path / "tampered.safetensors"
    save_file(tensors, str(bad_path), metadata=md)

    with pytest.raises(ValueError, match="digest"):
        load_constants(bad_path, allow_legacy_pickle=False)


def test_legacy_pt_conversion_and_disallow(tmp_path):
    c = synthetic.constants()
    pt_path = tmp_path / "legacy.pt"
    torch.save(c, pt_path)

    with pytest.raises(ValueError, match="legacy pickle"):
        load_constants(pt_path, allow_legacy_pickle=False)

    st_path = tmp_path / "converted.safetensors"
    digest = convert_pt_to_safetensors(pt_path, st_path)
    assert digest == c["sha256"]
    reloaded, schema = load_constants(st_path, allow_legacy_pickle=False)
    assert schema == SCHEMA
    assert reloaded["sha256"] == c["sha256"]


def test_cli_build_safetensors_from_hf_checkpoint(tmp_path):
    from safetensors.torch import save_file

    from bitexact import synthetic
    from bitexact.cli import main

    hf_dir = tmp_path / "hf_qwen3"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(
        __import__("json").dumps(synthetic.QWEN3_CONFIG), encoding="utf-8"
    )
    save_file(synthetic.qwen3_state_dict(), str(hf_dir / "model.safetensors"))

    out_path = tmp_path / "built.safetensors"
    assert main(["build", "--model", str(hf_dir), "--out", str(out_path), "--device", "cpu"]) == 0
    manifest = read_constants_manifest(out_path)
    assert manifest["constants_schema"] == SCHEMA
    assert manifest["sha256"] == synthetic.qwen3_constants()["sha256"]
