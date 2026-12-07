"""Tests for tamper-evident SQLite WORM compliance ledger & signed regulatory audit bundles."""

import copy
import json
import sqlite3
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from bitexact import load, synthetic
from bitexact.cli import main
from bitexact.ledger import (
    BUNDLE_DOMAIN_PREFIX,
    BUNDLE_SCHEMA,
    ReceiptLedger,
    read_audit_bundle,
    verify_audit_bundle,
    write_audit_bundle,
)
from bitexact.receipt import attest_object, generate_keypair
from bitexact.serve import create_app
from bitexact.verify import generate_with_receipt


def _sample_receipt(model, consts, prompt, priv_hex, seed=0):
    _, rec = generate_with_receipt(
        model,
        prompt,
        4,
        model_id="synthetic-llama",
        arch="llama",
        mode="exact",
        weights_sha256=consts["weights_sha256"],
        constants_sha256=consts["sha256"],
        constants_schema="bitexact.constants.v1",
        tn=7,
        td=10,
        seed=seed,
        include_row_hashes=True,
        priv_hex=priv_hex,
    )
    return rec


def test_worm_ledger_triggers_and_hash_chain_tamper_detection(tmp_path):
    consts = synthetic.constants()
    model = load(consts, "cpu")
    priv, pub = generate_keypair()

    db_path = tmp_path / "worm.db"
    ledger = ReceiptLedger(db_path)
    r1 = _sample_receipt(model, consts, synthetic.PROMPTS[0], priv, seed=1)
    r2 = _sample_receipt(model, consts, synthetic.PROMPTS[1], priv, seed=2)
    r3 = _sample_receipt(model, consts, synthetic.PROMPTS[2], priv, seed=3)

    m1 = ledger.append(r1, key_id="partner_a")
    m2 = ledger.append(r2, key_id="partner_b")
    m3 = ledger.append(r3, key_id="partner_a")
    assert (m1["seq"], m2["seq"], m3["seq"]) == (1, 2, 3)
    assert ledger.head()["count"] == 3
    assert ledger.verify_chain(require_signatures=True, expected_pubkey_hex=pub)["verdict"] == "CHAIN_VALID"

    # WORM triggers must abort UPDATE and DELETE on live SQLite table
    with pytest.raises(sqlite3.DatabaseError, match="WORM"):
        ledger._conn.execute("UPDATE ledger_entries SET key_id = 'evil' WHERE seq = 2")
    with pytest.raises(sqlite3.DatabaseError, match="WORM"):
        ledger._conn.execute("DELETE FROM ledger_entries WHERE seq = 2")

    # Export signed regulatory bundle & verify all tamper modes
    bundle = ledger.export_audit_bundle(priv_hex=priv, profile="eu-ai-act-art12")
    assert bundle["schema"] == BUNDLE_SCHEMA
    assert verify_audit_bundle(bundle, expected_pubkey_hex=pub, require_signature=True)["verdict"] == "BUNDLE_VALID"

    bad_sig = copy.deepcopy(bundle)
    s0 = bad_sig["attestation"]["signature_hex"]
    bad_sig["attestation"]["signature_hex"] = ("f" if s0[0] != "f" else "0") + s0[1:]
    assert verify_audit_bundle(bad_sig)["verdict"] == "INVALID_SIGNATURE"

    assert verify_audit_bundle(bundle, expected_pubkey_hex="0" * 64)["verdict"] == "PUBKEY_MISMATCH"

    bad_chain = copy.deepcopy(bundle)
    bad_chain["entries"].pop(1)
    bad_chain["chain"]["entry_count"] = 2
    bad_chain = attest_object(bad_chain, BUNDLE_DOMAIN_PREFIX, priv)
    assert verify_audit_bundle(bad_chain)["verdict"] == "CHAIN_BROKEN"

    bad_rec = copy.deepcopy(bundle)
    bad_rec["entries"][0]["receipt"]["execution"]["token_ids"][0] += 1
    bad_rec = attest_object(bad_rec, BUNDLE_DOMAIN_PREFIX, priv)
    assert verify_audit_bundle(bad_rec)["verdict"] == "RECEIPT_INVALID"
    ledger.close()

    # Bypass triggers on raw DB to verify verify_chain catches physical DB deletion
    conn = sqlite3.connect(str(db_path))
    conn.execute("DROP TRIGGER ledger_no_delete")
    conn.execute("DELETE FROM ledger_entries WHERE seq = 2")
    conn.commit()
    conn.close()

    reopened = ReceiptLedger(db_path)
    broken = reopened.verify_chain()
    reopened.close()
    assert broken["verdict"] == "CHAIN_BROKEN" and broken["broken_seq"] == 3


def test_ledger_zero_torch_and_audit_cli(tmp_path):
    consts = synthetic.constants()
    model = load(consts, "cpu")
    priv, pub = generate_keypair()

    db_path = tmp_path / "cli_worm.db"
    ledger = ReceiptLedger(db_path)
    ledger.append(_sample_receipt(model, consts, synthetic.PROMPTS[0], priv, seed=1), key_id="fin")
    ledger.append(_sample_receipt(model, consts, synthetic.PROMPTS[1], priv, seed=2), key_id="med")
    ledger.close()

    key_path = tmp_path / "signing.json"
    key_path.write_text(json.dumps({"private_key_hex": priv, "public_key_hex": pub}), encoding="utf-8")
    bundle_path = tmp_path / "bundle.json"

    assert main([
        "audit", "export", "--ledger", str(db_path), "--out", str(bundle_path),
        "--signing-key", str(key_path), "--profile", "sr-26-2",
    ]) == 0
    assert read_audit_bundle(bundle_path)["profile"] == "sr-26-2"
    assert main(["audit", "verify", str(bundle_path), "--synthetic", "--pubkey", pub, "--sample", "1"]) == 0

    script = f"""
import sys
sys.modules["torch"] = None
sys.modules["numpy"] = None
import bitexact
from bitexact.cli import main
assert bitexact.verify_audit_bundle(
    bitexact.read_audit_bundle({str(bundle_path)!r}), expected_pubkey_hex={pub!r}, require_signature=True
)["verdict"] == "BUNDLE_VALID"
assert main(["audit", "verify", {str(bundle_path)!r}, "--sig-only", "--pubkey", {pub!r}]) == 0
assert main(["audit", "verify", {str(bundle_path)!r}, "--sig-only", "--pubkey", {"0"*64!r}]) == 1
print("LEDGER_ZERO_TORCH_OK")
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert "LEDGER_ZERO_TORCH_OK" in proc.stdout


def test_serve_worm_ledger_endpoints(tmp_path):
    consts = synthetic.constants()
    engine = load(consts, "cpu")
    priv, pub = generate_keypair()
    db_path = tmp_path / "serve_worm.db"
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
        model_id="synthetic-llama",
        priv_hex=priv,
        pub_hex=pub,
        api_keys="bank_prod:sk-bank,auditor:sk-audit",
        ledger_path=db_path,
    )
    client = TestClient(app)
    assert client.get("/health").json()["ledger_enabled"] is True

    r1 = client.post(
        "/v1/completions",
        headers={"Authorization": "Bearer sk-bank"},
        json={"prompt": synthetic.PROMPTS[0], "max_tokens": 3, "temperature": 0.0},
    )
    assert r1.status_code == 200 and r1.headers["X-BitExact-Ledger-Seq"] == "1"
    rid1 = r1.json()["bitexact_receipt"]["receipt_id"]

    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={"Authorization": "Bearer sk-bank"},
        json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3, "stream": True},
    ) as sresp:
        events = [ln[6:] for ln in sresp.iter_lines() if ln.startswith("data: ")]
    final_chunk = json.loads(events[-2])
    assert final_chunk["ledger_seq"] == 2

    listing = client.get("/v1/receipts", headers={"Authorization": "Bearer sk-audit"})
    assert listing.status_code == 200 and listing.json()["head"]["count"] == 2

    fetched = client.get(f"/v1/receipts/{rid1}", headers={"Authorization": "Bearer sk-audit"})
    assert fetched.status_code == 200 and fetched.json()["seq"] == 1

    exported = client.post(
        "/v1/audit/export",
        headers={"Authorization": "Bearer sk-audit"},
        json={"profile": "hipaa"},
    )
    assert exported.status_code == 200
    bundle = exported.json()
    assert verify_audit_bundle(bundle, expected_pubkey_hex=pub, require_signature=True)["verdict"] == "BUNDLE_VALID"

    tmp_bundle = tmp_path / "srv_bundle.json"
    write_audit_bundle(tmp_bundle, bundle)
    assert main(["audit", "verify", str(tmp_bundle), "--synthetic", "--pubkey", pub]) == 0


def test_agent_session_trace_metrics_and_schema_migration(tmp_path):
    consts = synthetic.constants()
    engine = load(consts, "cpu")
    priv, pub = generate_keypair()

    # Simulate an older WORM DB lacking session_id / parent_receipt_hash columns to verify smooth migration.
    legacy_db = tmp_path / "legacy_worm.db"
    conn = sqlite3.connect(str(legacy_db))
    conn.executescript(
        """
        CREATE TABLE ledger_entries (
            seq INTEGER PRIMARY KEY,
            receipt_id TEXT NOT NULL UNIQUE,
            receipt_hash TEXT NOT NULL,
            prev_entry_hash TEXT NOT NULL,
            entry_hash TEXT NOT NULL,
            recorded_at TEXT NOT NULL,
            key_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            arch TEXT NOT NULL,
            receipt_json TEXT NOT NULL
        );
        """
    )
    conn.close()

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
        model_id="synthetic-llama",
        priv_hex=priv,
        pub_hex=pub,
        api_keys="agent:sk-agent,auditor:sk-audit",
        ledger_path=legacy_db,
    )
    client = TestClient(app)
    sid = "loan-workflow-42"

    s1 = client.post(
        "/v1/completions",
        headers={"Authorization": "Bearer sk-agent", "X-BitExact-Session-Id": sid},
        json={"prompt": synthetic.PROMPTS[0], "max_tokens": 3, "temperature": 0.0},
    )
    assert s1.status_code == 200 and s1.headers["X-BitExact-Session-Id"] == sid
    h1 = s1.headers["X-BitExact-Receipt-Hash"]

    s2 = client.post(
        "/v1/completions",
        headers={
            "Authorization": "Bearer sk-agent",
            "X-BitExact-Session-Id": sid,
            "X-BitExact-Parent-Receipt-Hash": h1,
        },
        json={"prompt": synthetic.PROMPTS[1], "max_tokens": 3, "temperature": 0.0},
    )
    assert s2.status_code == 200
    h2 = s2.headers["X-BitExact-Receipt-Hash"]

    s3 = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer sk-agent"},
        json={
            "messages": [{"role": "user", "content": "final decision"}],
            "max_tokens": 3,
            "session_id": sid,
            "parent_receipt_hash": h2,
        },
    )
    assert s3.status_code == 200

    # Unknown parent_receipt_hash must fail closed with HTTP 400
    bad_parent = client.post(
        "/v1/completions",
        headers={"Authorization": "Bearer sk-agent"},
        json={
            "prompt": synthetic.PROMPTS[0],
            "max_tokens": 2,
            "session_id": sid,
            "parent_receipt_hash": "f" * 64,
        },
    )
    assert bad_parent.status_code == 400

    trace = client.get(f"/v1/sessions/{sid}/trace", headers={"Authorization": "Bearer sk-audit"})
    assert trace.status_code == 200
    tr = trace.json()
    assert tr["step_count"] == 3 and tr["chain_intact"] is True
    assert tr["entries"][1]["parent_receipt_hash"] == h1
    assert tr["entries"][2]["parent_receipt_hash"] == h2

    # Session-scoped audit bundle export & zero-torch verification
    exp = client.post(
        "/v1/audit/export",
        headers={"Authorization": "Bearer sk-audit"},
        json={"profile": "eu-ai-act-art12", "session_id": sid},
    )
    assert exp.status_code == 200
    bundle = exp.json()
    assert bundle["chain"]["entry_count"] == 3 and bundle["chain"]["complete_chain"] is False
    assert verify_audit_bundle(bundle, expected_pubkey_hex=pub, require_signature=True)["verdict"] == "BUNDLE_VALID"

    # Prometheus /metrics endpoint
    met = client.get("/metrics")
    assert met.status_code == 200 and "bitexact_ledger_entries_total 3" in met.text
    assert 'bitexact_requests_total{endpoint="/v1/completions"}' in met.text
