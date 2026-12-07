"""Tests for deterministic JSON / JSON-Schema / OpenAI tool-call constraints & verification replay."""

import json
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from bitexact import load, synthetic
from bitexact.grammar import JsonConstraint, ToolCallConstraint, parse_tool_call
from bitexact.receipt import generate_keypair
from bitexact.serve import create_app
from bitexact.verify import Verdict, generate_with_receipt, verify_receipt


class _AsciiJsonTokenizer:
    """Minimal byte/ASCII tokenizer over synthetic vocab IDs [0..511] supporting full UTF-8/JSON."""

    eos_token_id = 2
    bos_token_id = 1
    chat_template = None

    def encode(self, text):
        return [1] + [3 + (b % 256) for b in text.encode("utf-8")]

    def decode(self, ids, skip_special_tokens=True):
        out = bytearray()
        for tid in ids:
            if skip_special_tokens and tid in (0, 1, 2):
                continue
            if 3 <= tid < 259:
                out.append(tid - 3)
        return out.decode("utf-8", errors="replace")


def _ascii_decode_one(tid):
    if 3 <= tid < 259:
        ch = tid - 3
        if 0x20 <= ch <= 0x7E:
            return chr(ch)
    return ""


def test_grammar_module_zero_torch():
    script = """
import sys
sys.modules["torch"] = None
sys.modules["numpy"] = None
import bitexact
from bitexact.grammar import JsonConstraint, ToolCallConstraint, json_prefix_info
c = bitexact.JsonConstraint({"type": "object", "required": ["ok"]})
t = bitexact.ToolCallConstraint([{"type": "function", "function": {"name": "approve", "parameters": {}}}])
assert json_prefix_info('{"ok": true}')["status"] == "complete"
assert len(c.constraint_sha256) == 64 and len(t.constraint_sha256) == 64
print("GRAMMAR_ZERO_TORCH_OK")
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert "GRAMMAR_ZERO_TORCH_OK" in proc.stdout


@pytest.mark.parametrize("qwen3", [False, True])
def test_json_schema_constrained_generate_and_prefill_verify(qwen3):
    consts = synthetic.qwen3_constants() if qwen3 else synthetic.constants()
    model = load(consts, "cpu")
    priv, pub = generate_keypair()

    schema = {
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
            "n": {"type": "integer"},
        },
        "required": ["ok", "n"],
        "additionalProperties": False,
    }
    constraint = JsonConstraint(schema=schema, eos_token_id=2)

    # Test both greedy (T=0) and sampled (T=0.7, top_k=32, top_p=0.9)
    for tn, td, seed in [(0, 1, 0), (7, 10, 4)]:
        toks, rec = generate_with_receipt(
            model,
            synthetic.PROMPTS[0],
            64,
            model_id="synth-json",
            arch=model.arch,
            mode="exact",
            weights_sha256=consts["weights_sha256"],
            constants_sha256=consts["sha256"],
            constants_schema="bitexact.constants.v1",
            tn=tn,
            td=td,
            top_k=32,
            top_p_num=9,
            top_p_den=10,
            seed=seed,
            eos_id=2,
            constraint=constraint,
            decode_token=_ascii_decode_one,
            priv_hex=priv,
        )
        raw_text = "".join(_ascii_decode_one(t) for t in toks)
        parsed = json.loads(raw_text)
        assert set(parsed) == {"ok", "n"}
        assert isinstance(parsed["ok"], bool) and type(parsed["n"]) is int

        assert rec["request"]["constraint_sha256"] == constraint.constraint_sha256
        res = verify_receipt(
            rec,
            const_dict=consts,
            require_signature=True,
            expected_pubkey_hex=pub,
            constraint=JsonConstraint(schema=schema, eos_token_id=2),
            decode_token=_ascii_decode_one,
        )
        assert res["verdict"] == Verdict.VERIFIED.value

        # Omitting or changing constraint must fail verification cleanly
        assert verify_receipt(rec, const_dict=consts)["verdict"] == Verdict.INVALID_SCHEMA.value
        wrong_c = JsonConstraint(schema=None, eos_token_id=2)
        assert (
            verify_receipt(rec, const_dict=consts, constraint=wrong_c, decode_token=_ascii_decode_one)["verdict"]
            == Verdict.INVALID_SCHEMA.value
        )


def test_serve_response_format_and_tool_calls():
    consts = synthetic.constants()
    engine = load(consts, "cpu")
    priv, pub = generate_keypair()
    tok = _AsciiJsonTokenizer()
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
        tokenizer=tok,
        model_id="synth-ascii",
        priv_hex=priv,
        pub_hex=pub,
    )
    client = TestClient(app)

    # 1. response_format = json_schema
    rf_schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "decision",
            "schema": {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}, "n": {"type": "integer"}},
                "required": ["ok", "n"],
                "additionalProperties": False,
            },
        },
    }
    rj = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "emit json"}],
            "max_tokens": 48,
            "temperature": 0.0,
            "response_format": rf_schema,
        },
    )
    assert rj.status_code == 200
    content = rj.json()["choices"][0]["message"]["content"]
    assert isinstance(json.loads(content), dict)
    rec_json = rj.json()["bitexact_receipt"]
    vj = client.post(
        "/v1/verify",
        json={"receipt": rec_json, "require_signature": True, "response_format": rf_schema},
    )
    assert vj.status_code == 200 and vj.json()["verdict"] == Verdict.VERIFIED.value

    # 2. tools + tool_choice
    tools = [
        {
            "type": "function",
            "function": {
                "name": "approve_loan",
                "description": "Record credit approval decision",
                "parameters": {"type": "object", "properties": {"id": {"type": "string"}}},
            },
        }
    ]
    rt = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "check loan"}],
            "max_tokens": 96,
            "temperature": 0.7,
            "seed": 3,
            "tools": tools,
            "tool_choice": "required",
        },
    )
    assert rt.status_code == 200
    msg = rt.json()["choices"][0]["message"]
    assert rt.json()["choices"][0]["finish_reason"] == "tool_calls"
    assert msg["tool_calls"][0]["function"]["name"] == "approve_loan"
    assert isinstance(json.loads(msg["tool_calls"][0]["function"]["arguments"]), dict)
    vt = client.post(
        "/v1/verify",
        json={
            "receipt": rt.json()["bitexact_receipt"],
            "require_signature": True,
            "tools": tools,
            "tool_choice": "required",
        },
    )
    assert vt.status_code == 200 and vt.json()["verdict"] == Verdict.VERIFIED.value
    assert parse_tool_call('{"name":"approve_loan","arguments":{"x":1}}')["function"]["name"] == "approve_loan"
    assert ToolCallConstraint(tools).constraint_sha256 == rt.json()["bitexact_receipt"]["request"]["constraint_sha256"]
