"""Tests for OpenAI-compatible verifiable HTTP server (`bitexact.serve`)."""

import copy
import json

import pytest
from fastapi.testclient import TestClient

from bitexact import load, synthetic
from bitexact.receipt import generate_keypair, receipt_hash, verify_signature
from bitexact.serve import create_app
from bitexact.verify import Verdict


def _make_client(qwen3=False, api_keys=None, usage_log=None, cors_origins=None):
    consts = synthetic.qwen3_constants() if qwen3 else synthetic.constants()
    engine = load(consts, "cpu")
    priv, pub = generate_keypair()
    meta = {
        "cfg": consts.get("cfg") or {},
        "arch": getattr(engine, "arch", "llama"),
        "mode": "exact",
        "weights_sha256": consts.get("weights_sha256") or ("0" * 64),
        "constants_sha256": consts["sha256"],
        "constants_schema": "bitexact.constants.v1",
    }
    app = create_app(
        engine,
        const_meta=meta,
        model_id="synthetic-qwen3" if qwen3 else "synthetic-llama",
        priv_hex=priv,
        pub_hex=pub,
        api_keys=api_keys,
        usage_log=usage_log,
        cors_origins=cors_origins,
    )
    return TestClient(app), pub


@pytest.mark.parametrize("qwen3", [False, True])
def test_serve_health_models_pubkey_and_completions_verify(qwen3):
    client, pub = _make_client(qwen3=qwen3)

    h = client.get("/health")
    assert h.status_code == 200 and h.json()["status"] == "ok"
    assert h.json()["arch"] == ("qwen3" if qwen3 else "llama")

    ms = client.get("/v1/models")
    assert ms.status_code == 200 and len(ms.json()["data"]) == 1

    pk = client.get("/v1/attestation/pubkey")
    assert pk.status_code == 200 and pk.json()["pubkey_ed25519"] == pub

    # Non-streaming completion
    r = client.post(
        "/v1/completions",
        json={
            "prompt": synthetic.PROMPTS[0],
            "max_tokens": 5,
            "temperature": 0.7,
            "top_k": 16,
            "top_p": 0.9,
            "seed": 3,
            "include_row_hashes": True,
        },
    )
    assert r.status_code == 200
    data = r.json()
    receipt = data["bitexact_receipt"]
    assert r.headers["X-BitExact-Receipt-Hash"] == receipt_hash(receipt)
    assert receipt["attestation"]["signer_pubkey_hex"] == pub
    assert verify_signature(receipt)

    # Verify via /v1/verify
    vr = client.post("/v1/verify", json={"receipt": receipt, "require_signature": True})
    assert vr.status_code == 200
    assert vr.json()["verdict"] == Verdict.VERIFIED.value

    # Tampered receipt fails verification
    tampered = copy.deepcopy(receipt)
    tampered["execution"]["token_ids"][-1] = (tampered["execution"]["token_ids"][-1] + 1) % 512
    vr_bad = client.post("/v1/verify", json={"receipt": tampered, "require_signature": True})
    assert vr_bad.json()["verdict"] == Verdict.INVALID_SIGNATURE.value


def test_serve_streaming_and_chat_completions():
    client, pub = _make_client(qwen3=False)

    # Streaming completions
    with client.stream(
        "POST",
        "/v1/completions",
        json={"prompt": synthetic.PROMPTS[1], "max_tokens": 4, "temperature": 0.0, "stream": True},
    ) as resp:
        assert resp.status_code == 200
        events = [line[6:] for line in resp.iter_lines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert len(chunks) >= 2
    receipt = chunks[-1]["bitexact_receipt"]
    assert verify_signature(receipt)
    assert receipt["attestation"]["signer_pubkey_hex"] == pub
    vr = client.post("/v1/verify", json={"receipt": receipt, "require_signature": True})
    assert vr.json()["verdict"] == "VERIFIED"

    # Chat completions (non-stream + stream)
    cr = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}], "max_tokens": 3, "temperature": 0.7, "seed": 1},
    )
    assert cr.status_code == 200
    c_receipt = cr.json()["bitexact_receipt"]
    assert verify_signature(c_receipt)
    cvr = client.post("/v1/verify", json={"receipt": c_receipt, "require_signature": True})
    assert cvr.json()["verdict"] == "VERIFIED"

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 3,
            "temperature": 0.7,
            "seed": 1,
            "stream": True,
        },
    ) as sresp:
        assert sresp.status_code == 200
        sevents = [line[6:] for line in sresp.iter_lines() if line.startswith("data: ")]
    schunks = [json.loads(e) for e in sevents[:-1]]
    s_receipt = schunks[-1]["bitexact_receipt"]
    # Same prompt + seed + temperature -> identical token_ids and logits_merkle_root!
    assert s_receipt["execution"]["token_ids"] == c_receipt["execution"]["token_ids"]
    assert s_receipt["execution"]["logits_merkle_root"] == c_receipt["execution"]["logits_merkle_root"]


def test_serve_bearer_auth_and_usage_metering(tmp_path):
    usage_file = tmp_path / "usage.jsonl"
    client, _ = _make_client(
        qwen3=False,
        api_keys="partner_a:secret_a,partner_b:secret_b",
        usage_log=usage_file,
        cors_origins="*",
    )
    # Public endpoints stay accessible
    assert client.get("/health").status_code == 200
    assert client.get("/v1/attestation/pubkey").status_code == 200

    # Protected endpoints require Bearer auth
    assert client.get("/v1/models").status_code == 401
    assert client.post("/v1/completions", json={"prompt": synthetic.PROMPTS[0], "max_tokens": 2}).status_code == 401
    assert client.post(
        "/v1/completions",
        headers={"Authorization": "Bearer wrong"},
        json={"prompt": synthetic.PROMPTS[0], "max_tokens": 2},
    ).status_code == 401

    resp = client.post(
        "/v1/completions",
        headers={"Authorization": "Bearer secret_a"},
        json={"prompt": synthetic.PROMPTS[0], "max_tokens": 3, "temperature": 0.0},
    )
    assert resp.status_code == 200
    receipt = resp.json()["bitexact_receipt"]

    vresp = client.post(
        "/v1/verify",
        headers={"Authorization": "Bearer secret_b"},
        json={"receipt": receipt, "require_signature": True},
    )
    assert vresp.status_code == 200 and vresp.json()["verdict"] == "VERIFIED"

    lines = [json.loads(line) for line in usage_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["key_id"] == "partner_a" and lines[0]["completion_tokens"] == 3
    assert lines[1]["key_id"] == "partner_b" and lines[1]["verdict"] == "VERIFIED"


def test_serve_base_tokenizer_without_chat_template():
    class _BaseTokNoTemplate:
        eos_token_id = None
        chat_template = None

        def encode(self, text):
            return [1] + [(b % 500) + 3 for b in text.encode("utf-8")]

        def decode(self, ids, skip_special_tokens=True):
            return "".join(f"<{t}>" for t in ids)

        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
            raise ValueError("Cannot use chat template functions because tokenizer.chat_template is not set")

    consts = synthetic.constants()
    engine = load(consts, "cpu")
    priv, pub = generate_keypair()
    app = create_app(
        engine,
        const_meta={
            "cfg": consts.get("cfg") or {},
            "arch": engine.arch,
            "mode": "exact",
            "weights_sha256": consts["weights_sha256"],
            "constants_sha256": consts["sha256"],
            "constants_schema": "bitexact.constants.v1",
        },
        model_id="base-llama-no-template",
        tokenizer=_BaseTokNoTemplate(),
        priv_hex=priv,
        pub_hex=pub,
    )
    client = TestClient(app)
    r = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3, "temperature": 0.0},
    )
    assert r.status_code == 200
    receipt = r.json()["bitexact_receipt"]
    assert verify_signature(receipt)
    vr = client.post("/v1/verify", json={"receipt": receipt, "require_signature": True})
    assert vr.status_code == 200 and vr.json()["verdict"] == Verdict.VERIFIED.value
