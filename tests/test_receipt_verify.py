"""Tests for zero-torch cryptographic receipts, single-pass prefill verification, and `bitexact` CLI."""

import copy
import json
import subprocess
import sys

import pytest

from bitexact import load, synthetic
from bitexact.receipt import (
    SCHEMA,
    canonical_json,
    generate_keypair,
    merkle_root,
    read_receipt,
    sign_receipt,
    write_receipt,
)
from bitexact.verify import Verdict, generate_with_receipt, verify_receipt


def test_receipt_module_has_zero_torch_dependency():
    script = """
import sys
sys.modules["torch"] = None
sys.modules["numpy"] = None
from bitexact.receipt import (
    build_receipt_body, generate_keypair, sign_receipt, validate_receipt, verify_signature,
)
priv, pub = generate_keypair()
body = build_receipt_body(
    model_id="test", arch="llama", mode="exact",
    weights_sha256="a"*64, constants_sha256="b"*64, constants_schema="bitexact.constants.v1",
    prompt_token_ids=[1, 2, 3], max_new_tokens=4,
    temperature_num=7, temperature_den=10, top_k=0, top_p_num=1, top_p_den=1, seed=0,
    token_ids=[4, 5], logits_row_hashes=["c"*64, "d"*64],
    engine_version="0.1.0", include_row_hashes=True,
)
signed = sign_receipt(body, priv)
validate_receipt(signed)
assert verify_signature(signed)
signed["execution"]["token_ids"][0] = 99
assert not verify_signature(signed)
print("ZERO_TORCH_OK")
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert "ZERO_TORCH_OK" in proc.stdout


def test_receipt_rejects_floats_and_duplicate_keys(tmp_path):
    priv, _ = generate_keypair()
    with pytest.raises(ValueError, match="floats"):
        canonical_json({"a": 1.5})
    bad_file = tmp_path / "dup.json"
    bad_file.write_text('{"schema":"x","schema":"y"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        read_receipt(bad_file)


def test_merkle_root_rfc6962_shape():
    h1 = "1" * 64
    h2 = "2" * 64
    h3 = "3" * 64
    r1 = merkle_root([h1])
    r3 = merkle_root([h1, h2, h3])
    assert len(r1) == 64 and len(r3) == 64 and r1 != r3


def test_end_to_end_generate_and_fast_prefill_verify(tmp_path):
    consts = synthetic.constants()
    model = load(consts, "cpu")
    priv, pub = generate_keypair()

    tokens, receipt = generate_with_receipt(
        model,
        synthetic.PROMPTS[0],
        6,
        model_id="synthetic-llama",
        arch="llama",
        mode="exact",
        weights_sha256=consts["weights_sha256"],
        constants_sha256=consts["sha256"],
        constants_schema="bitexact.constants.v1",
        tn=7,
        td=10,
        top_k=16,
        top_p_num=9,
        top_p_den=10,
        seed=5,
        include_row_hashes=True,
        priv_hex=priv,
    )
    assert receipt["schema"] == SCHEMA
    assert receipt["attestation"]["signer_pubkey_hex"] == pub
    assert len(tokens) == 6

    res = verify_receipt(receipt, const_dict=consts, require_signature=True)
    assert res["verdict"] == Verdict.VERIFIED.value
    assert res["signature_verified"] is True
    assert res["positions"] == 6

    # 1. Tamper signature -> INVALID_SIGNATURE
    bad_sig = copy.deepcopy(receipt)
    bad_sig["attestation"]["signature_hex"] = ("f" if bad_sig["attestation"]["signature_hex"][0] != "f" else "0") + \
        bad_sig["attestation"]["signature_hex"][1:]
    assert verify_receipt(bad_sig, const_dict=consts)["verdict"] == Verdict.INVALID_SIGNATURE.value

    # 2a. Tamper last token (re-signed by attacker) -> logits match, sampler catches TOKEN_MISMATCH
    bad_tok = copy.deepcopy(receipt)
    bad_tok["execution"]["token_ids"][-1] = (bad_tok["execution"]["token_ids"][-1] + 1) % 512
    bad_tok = sign_receipt(bad_tok, priv)
    res_tok = verify_receipt(bad_tok, const_dict=consts, require_signature=True)
    assert res_tok["verdict"] == Verdict.TOKEN_MISMATCH.value
    assert res_tok["first_diff_step"] == 5

    # 2b. Tamper interior token (re-signed) -> downstream prefill logits diverge at step 3
    bad_mid = copy.deepcopy(receipt)
    bad_mid["execution"]["token_ids"][2] = (bad_mid["execution"]["token_ids"][2] + 1) % 512
    bad_mid = sign_receipt(bad_mid, priv)
    res_mid = verify_receipt(bad_mid, const_dict=consts, require_signature=True)
    assert res_mid["verdict"] == Verdict.LOGITS_MISMATCH.value
    assert res_mid["first_diff_step"] == 3

    # 3. Tamper logits hash + merkle root (re-signed) -> LOGITS_MISMATCH
    bad_lg = copy.deepcopy(receipt)
    bad_lg["execution"]["logits_row_hashes"][3] = "e" * 64
    bad_lg["execution"]["logits_merkle_root"] = merkle_root(bad_lg["execution"]["logits_row_hashes"])
    bad_lg = sign_receipt(bad_lg, priv)
    res_lg = verify_receipt(bad_lg, const_dict=consts, require_signature=True)
    assert res_lg["verdict"] == Verdict.LOGITS_MISMATCH.value
    assert res_lg["first_diff_step"] == 3

    # 4. Wrong constants -> CONSTANTS_MISMATCH
    wrong_c = {**consts, "sha256": "f" * 64}
    assert verify_receipt(receipt, const_dict=wrong_c)["verdict"] == Verdict.CONSTANTS_MISMATCH.value

    # 5. Redacted prompt flow
    _, redacted = generate_with_receipt(
        model,
        synthetic.PROMPTS[1],
        4,
        model_id="synthetic-llama",
        arch="llama",
        mode="exact",
        weights_sha256=consts["weights_sha256"],
        constants_sha256=consts["sha256"],
        constants_schema="bitexact.constants.v1",
        redact_prompt=True,
        priv_hex=priv,
    )
    assert verify_receipt(redacted, const_dict=consts)["verdict"] == Verdict.PROMPT_MISSING.value
    assert verify_receipt(
        redacted, const_dict=consts, prompt_token_ids=synthetic.PROMPTS[1], require_signature=True
    )["verdict"] == Verdict.VERIFIED.value


def test_cli_keygen_and_verify(tmp_path):
    from bitexact.cli import main

    key_path = tmp_path / "signing.json"
    assert main(["keygen", "--out", str(key_path)]) == 0
    key_data = json.loads(key_path.read_text(encoding="utf-8"))

    consts = synthetic.constants()
    model = load(consts, "cpu")
    _, receipt = generate_with_receipt(
        model,
        synthetic.PROMPTS[0],
        4,
        model_id="synthetic-llama",
        arch="llama",
        mode="exact",
        weights_sha256=consts["weights_sha256"],
        constants_sha256=consts["sha256"],
        constants_schema="bitexact.constants.v1",
        priv_hex=key_data["private_key_hex"],
    )
    rec_path = tmp_path / "out.bxreceipt"
    write_receipt(rec_path, receipt)
    assert main(["verify", str(rec_path), "--synthetic", "--require-signature"]) == 0

    receipt["execution"]["token_ids"][0] = (receipt["execution"]["token_ids"][0] + 1) % 512
    receipt = sign_receipt(receipt, key_data["private_key_hex"])
    bad_path = tmp_path / "bad.bxreceipt"
    write_receipt(bad_path, receipt)
    assert main(["verify", str(bad_path), "--synthetic", "--require-signature"]) == 1
    assert main(["verify", str(rec_path), "--synthetic", "--pubkey", "0" * 64]) == 1
    assert main(["verify", str(rec_path), "--synthetic", "--pubkey", key_data["public_key_hex"]]) == 0


def test_top_level_sdk_and_sig_only_cli_zero_torch(tmp_path):
    from bitexact import generate_keypair, sign_receipt, verify_receipt_crypto, write_receipt
    from bitexact.receipt import build_receipt_body

    priv, pub = generate_keypair()
    body = build_receipt_body(
        model_id="sdk-test", arch="llama", mode="exact",
        weights_sha256="a" * 64, constants_sha256="b" * 64, constants_schema="bitexact.constants.v1",
        prompt_token_ids=[1, 2, 3], max_new_tokens=4,
        temperature_num=7, temperature_den=10, top_k=0, top_p_num=1, top_p_den=1, seed=0,
        token_ids=[4, 5], logits_row_hashes=["c" * 64, "d" * 64],
        engine_version="0.1.0", include_row_hashes=True,
    )
    signed = sign_receipt(body, priv)
    assert verify_receipt_crypto(signed, expected_pubkey_hex=pub)["verdict"] == "SIGNATURE_VALID"
    assert verify_receipt_crypto(signed, expected_pubkey_hex="f" * 64)["verdict"] == "PUBKEY_MISMATCH"

    bad_merkle = copy.deepcopy(signed)
    bad_merkle["execution"]["logits_row_hashes"][0] = "e" * 64
    assert verify_receipt_crypto(bad_merkle)["verdict"] == "MERKLE_MISMATCH"

    rec_path = tmp_path / "sdk.bxreceipt"
    write_receipt(rec_path, signed)
    script = f"""
import sys
sys.modules["torch"] = None
sys.modules["numpy"] = None
import bitexact
from bitexact.cli import main
rec = bitexact.read_receipt({str(rec_path)!r})
assert bitexact.verify_receipt_crypto(rec, expected_pubkey_hex={pub!r})["verdict"] == "SIGNATURE_VALID"
assert main(["verify", {str(rec_path)!r}, "--sig-only", "--pubkey", {pub!r}]) == 0
assert main(["verify", {str(rec_path)!r}, "--sig-only", "--pubkey", {"0"*64!r}]) == 1
print("CLI_ZERO_TORCH_OK")
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert "CLI_ZERO_TORCH_OK" in proc.stdout
