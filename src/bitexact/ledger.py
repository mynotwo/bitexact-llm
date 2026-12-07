"""Tamper-evident hash-chained SQLite WORM ledger & signed regulatory audit bundles (zero torch)."""

import hashlib
import json
import sqlite3
import threading
from pathlib import Path

from bitexact.receipt import (
    HEX64,
    _unique_keys,
    attest_object,
    canonical_json,
    receipt_hash,
    utc_now_rfc3339,
    validate_receipt,
    verify_object_attestation,
    verify_receipt_crypto,
)

BUNDLE_SCHEMA = "bitexact.audit_bundle.v1"
BUNDLE_DOMAIN_PREFIX = b"bitexact.audit_bundle.v1\x00"
GENESIS_HASH = "0" * 64
PROFILES = ("eu-ai-act-art12", "sr-26-2", "hipaa", "general")


def _compute_entry_hash(
    *, seq, receipt_id, r_hash, prev_entry_hash, recorded_at, key_id, model_id, arch,
    session_id=None, parent_receipt_hash=None,
):
    payload = {
        "arch": arch,
        "key_id": key_id,
        "model_id": model_id,
        "prev_entry_hash": prev_entry_hash,
        "receipt_hash": r_hash,
        "receipt_id": receipt_id,
        "recorded_at": recorded_at,
        "seq": seq,
    }
    if session_id is not None:
        payload["session_id"] = session_id
    if parent_receipt_hash is not None:
        payload["parent_receipt_hash"] = parent_receipt_hash
    return hashlib.sha256(canonical_json(payload)).hexdigest()


class ReceiptLedger:
    """Append-only SQLite WORM ledger with SHA-256 hash chaining over .bxreceipt records."""

    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._init_schema()

    def _init_schema(self):
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ledger_entries (
                    seq INTEGER PRIMARY KEY,
                    receipt_id TEXT NOT NULL UNIQUE,
                    receipt_hash TEXT NOT NULL,
                    prev_entry_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    key_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    arch TEXT NOT NULL,
                    session_id TEXT,
                    parent_receipt_hash TEXT,
                    receipt_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_ledger_model ON ledger_entries(model_id, seq);
                CREATE INDEX IF NOT EXISTS idx_ledger_key ON ledger_entries(key_id, seq);
                CREATE TRIGGER IF NOT EXISTS ledger_no_update
                BEFORE UPDATE ON ledger_entries
                BEGIN
                    SELECT RAISE(ABORT, 'WORM ledger entries cannot be modified');
                END;
                CREATE TRIGGER IF NOT EXISTS ledger_no_delete
                BEFORE DELETE ON ledger_entries
                BEGIN
                    SELECT RAISE(ABORT, 'WORM ledger entries cannot be deleted');
                END;
                """
            )
            cols = {row[1] for row in self._conn.execute("PRAGMA table_info(ledger_entries)").fetchall()}
            if "session_id" not in cols:
                self._conn.execute("ALTER TABLE ledger_entries ADD COLUMN session_id TEXT")
            if "parent_receipt_hash" not in cols:
                self._conn.execute("ALTER TABLE ledger_entries ADD COLUMN parent_receipt_hash TEXT")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ledger_session ON ledger_entries(session_id, seq)"
            )

    def close(self):
        with self._lock:
            self._conn.close()

    def append(self, receipt, *, key_id="anonymous", session_id=None, parent_receipt_hash=None):
        validate_receipt(receipt)
        if parent_receipt_hash is not None and (
            not isinstance(parent_receipt_hash, str) or not HEX64.fullmatch(parent_receipt_hash)
        ):
            raise ValueError("invalid parent_receipt_hash")
        r_id = receipt["receipt_id"]
        r_hash = receipt_hash(receipt)
        recorded_at = utc_now_rfc3339()
        model_id = receipt["model"]["model_id"]
        arch = receipt["model"]["arch"]
        r_json = canonical_json(receipt).decode("utf-8")

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if parent_receipt_hash is not None:
                    parent_row = self._conn.execute(
                        "SELECT 1 FROM ledger_entries WHERE receipt_hash = ? LIMIT 1",
                        (parent_receipt_hash,),
                    ).fetchone()
                    if parent_row is None:
                        raise ValueError(f"unknown parent_receipt_hash: {parent_receipt_hash}")
                row = self._conn.execute(
                    "SELECT seq, entry_hash FROM ledger_entries ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                next_seq = (row[0] + 1) if row else 1
                prev_hash = row[1] if row else GENESIS_HASH
                entry_hash = _compute_entry_hash(
                    seq=next_seq,
                    receipt_id=r_id,
                    r_hash=r_hash,
                    prev_entry_hash=prev_hash,
                    recorded_at=recorded_at,
                    key_id=key_id,
                    model_id=model_id,
                    arch=arch,
                    session_id=session_id,
                    parent_receipt_hash=parent_receipt_hash,
                )
                self._conn.execute(
                    """
                    INSERT INTO ledger_entries(
                        seq, receipt_id, receipt_hash, prev_entry_hash, entry_hash,
                        recorded_at, key_id, model_id, arch, session_id, parent_receipt_hash, receipt_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        next_seq, r_id, r_hash, prev_hash, entry_hash,
                        recorded_at, key_id, model_id, arch, session_id, parent_receipt_hash, r_json,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

        out = {
            "seq": next_seq,
            "receipt_id": r_id,
            "receipt_hash": r_hash,
            "prev_entry_hash": prev_hash,
            "entry_hash": entry_hash,
            "recorded_at": recorded_at,
            "key_id": key_id,
            "model_id": model_id,
            "arch": arch,
        }
        if session_id is not None:
            out["session_id"] = session_id
        if parent_receipt_hash is not None:
            out["parent_receipt_hash"] = parent_receipt_hash
        return out

    def head(self):
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*), MAX(seq) FROM ledger_entries"
            ).fetchone()
            count = int(row[0])
            head_seq = int(row[1]) if row[1] is not None else 0
            head_hash = GENESIS_HASH
            if head_seq:
                hrow = self._conn.execute(
                    "SELECT entry_hash FROM ledger_entries WHERE seq = ?", (head_seq,)
                ).fetchone()
                head_hash = hrow[0]
        return {"count": count, "head_seq": head_seq, "head_entry_hash": head_hash}

    def get(self, receipt_id):
        with self._lock:
            row = self._conn.execute(
                """
                SELECT seq, recorded_at, key_id, model_id, arch, receipt_hash,
                       prev_entry_hash, entry_hash, session_id, parent_receipt_hash, receipt_json
                FROM ledger_entries WHERE receipt_id = ?
                """,
                (receipt_id,),
            ).fetchone()
        if row is None:
            return None
        out = {
            "seq": row[0],
            "recorded_at": row[1],
            "key_id": row[2],
            "model_id": row[3],
            "arch": row[4],
            "receipt_hash": row[5],
            "prev_entry_hash": row[6],
            "entry_hash": row[7],
            "receipt": json.loads(row[10], object_pairs_hook=_unique_keys),
        }
        if row[8] is not None:
            out["session_id"] = row[8]
        if row[9] is not None:
            out["parent_receipt_hash"] = row[9]
        return out

    def _query_rows(
        self, *, model_id=None, key_id=None, session_id=None, since=None, until=None, limit=None, offset=0
    ):
        clauses, params = [], []
        if model_id is not None:
            clauses.append("model_id = ?")
            params.append(model_id)
        if key_id is not None:
            clauses.append("key_id = ?")
            params.append(key_id)
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if since is not None:
            clauses.append("recorded_at >= ?")
            params.append(since)
        if until is not None:
            clauses.append("recorded_at <= ?")
            params.append(until)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT seq, receipt_id, receipt_hash, prev_entry_hash, entry_hash, "
            "recorded_at, key_id, model_id, arch, session_id, parent_receipt_hash, receipt_json "
            f"FROM ledger_entries {where} ORDER BY seq ASC"
        )
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([int(limit), int(offset)])
        with self._lock:
            return self._conn.execute(sql, tuple(params)).fetchall()

    def list(self, *, model_id=None, key_id=None, session_id=None, since=None, until=None, limit=100, offset=0):
        rows = self._query_rows(
            model_id=model_id, key_id=key_id, session_id=session_id,
            since=since, until=until, limit=limit, offset=offset,
        )
        items = []
        for r in rows:
            item = {
                "seq": r[0],
                "receipt_id": r[1],
                "receipt_hash": r[2],
                "prev_entry_hash": r[3],
                "entry_hash": r[4],
                "recorded_at": r[5],
                "key_id": r[6],
                "model_id": r[7],
                "arch": r[8],
            }
            if r[9] is not None:
                item["session_id"] = r[9]
            if r[10] is not None:
                item["parent_receipt_hash"] = r[10]
            items.append(item)
        return items

    def get_session_trace(self, session_id):
        """Return ordered causal steps for `session_id` and validate parent pointers."""
        rows = self._query_rows(session_id=session_id)
        seen_hashes = set()
        chain_intact = True
        entries = []
        for idx, r in enumerate(rows):
            seq, r_id, r_hash, prev_h, entry_h, rec_at, kid, mid, arch, sid, parent_h, r_json = r
            if parent_h is not None:
                if parent_h not in seen_hashes:
                    chain_intact = False
            elif idx > 0:
                chain_intact = False
            seen_hashes.add(r_hash)
            entries.append({
                "step": idx,
                "seq": seq,
                "receipt_id": r_id,
                "receipt_hash": r_hash,
                "prev_entry_hash": prev_h,
                "entry_hash": entry_h,
                "recorded_at": rec_at,
                "key_id": kid,
                "model_id": mid,
                "arch": arch,
                "session_id": sid,
                "parent_receipt_hash": parent_h,
                "receipt": json.loads(r_json, object_pairs_hook=_unique_keys),
            })
        return {
            "session_id": session_id,
            "step_count": len(entries),
            "chain_intact": chain_intact and len(entries) > 0,
            "entries": entries,
        }

    def verify_chain(self, *, require_signatures=False, expected_pubkey_hex=None):
        rows = self._query_rows()
        expected_prev = GENESIS_HASH
        expected_seq = 1
        for r in rows:
            seq, r_id, r_hash_db, prev_h, entry_h, rec_at, key_id, model_id, arch, sid, parent_h, r_json = r
            if seq != expected_seq:
                return {"verdict": "CHAIN_BROKEN", "broken_seq": seq, "error": f"expected seq {expected_seq}"}
            if prev_h != expected_prev:
                return {"verdict": "CHAIN_BROKEN", "broken_seq": seq, "error": "prev_entry_hash mismatch"}
            try:
                rec = json.loads(r_json, object_pairs_hook=_unique_keys)
                validate_receipt(rec)
            except ValueError as exc:
                return {"verdict": "CHAIN_BROKEN", "broken_seq": seq, "error": str(exc)}
            if receipt_hash(rec) != r_hash_db or rec["receipt_id"] != r_id:
                return {"verdict": "CHAIN_BROKEN", "broken_seq": seq, "error": "stored receipt_hash mismatch"}
            if "attestation" in rec or require_signatures or expected_pubkey_hex is not None:
                c_res = verify_receipt_crypto(rec, expected_pubkey_hex=expected_pubkey_hex)
                if c_res["verdict"] != "SIGNATURE_VALID":
                    return {"verdict": "CHAIN_BROKEN", "broken_seq": seq, "error": c_res["verdict"]}
            want_h = _compute_entry_hash(
                seq=seq, receipt_id=r_id, r_hash=r_hash_db, prev_entry_hash=prev_h,
                recorded_at=rec_at, key_id=key_id, model_id=model_id, arch=arch,
                session_id=sid, parent_receipt_hash=parent_h,
            )
            if want_h != entry_h:
                return {"verdict": "CHAIN_BROKEN", "broken_seq": seq, "error": "entry_hash mismatch"}
            expected_prev = entry_h
            expected_seq += 1
        return {"verdict": "CHAIN_VALID", "count": len(rows), "head_entry_hash": expected_prev}

    def export_audit_bundle(
        self,
        *,
        priv_hex=None,
        profile="eu-ai-act-art12",
        model_id=None,
        key_id=None,
        session_id=None,
        since=None,
        until=None,
    ):
        if profile not in PROFILES:
            raise ValueError(f"unsupported compliance profile: {profile}")
        rows = self._query_rows(model_id=model_id, key_id=key_id, session_id=session_id, since=since, until=until)
        entries = []
        for r in rows:
            seq, _, _, prev_h, entry_h, rec_at, kid, _, _, sid, parent_h, r_json = r
            item = {
                "seq": seq,
                "recorded_at": rec_at,
                "key_id": kid,
                "prev_entry_hash": prev_h,
                "entry_hash": entry_h,
                "receipt": json.loads(r_json, object_pairs_hook=_unique_keys),
            }
            if sid is not None:
                item["session_id"] = sid
            if parent_h is not None:
                item["parent_receipt_hash"] = parent_h
            entries.append(item)
        complete = model_id is None and key_id is None and session_id is None and since is None and until is None
        chain_meta = {
            "complete_chain": complete,
            "entry_count": len(entries),
            "first_seq": entries[0]["seq"] if entries else 0,
            "last_seq": entries[-1]["seq"] if entries else 0,
            "head_entry_hash": entries[-1]["entry_hash"] if entries else GENESIS_HASH,
        }
        bundle = {
            "schema": BUNDLE_SCHEMA,
            "profile": profile,
            "exported_at": utc_now_rfc3339(),
            "chain": chain_meta,
            "entries": entries,
        }
        if priv_hex:
            bundle = attest_object(bundle, BUNDLE_DOMAIN_PREFIX, priv_hex)
        return bundle


def verify_audit_bundle(bundle, *, expected_pubkey_hex=None, require_signature=False):
    """Verify bundle structure, Ed25519 signature, WORM hash chain, and all contained receipts (zero torch)."""
    if not isinstance(bundle, dict):
        return {"verdict": "INVALID_BUNDLE", "error": "bundle must be a JSON object"}
    try:
        canonical_json(bundle)
    except ValueError as exc:
        return {"verdict": "INVALID_BUNDLE", "error": str(exc)}

    if bundle.get("schema") != BUNDLE_SCHEMA or bundle.get("profile") not in PROFILES:
        return {"verdict": "INVALID_BUNDLE", "error": "invalid bundle schema or compliance profile"}

    chain = bundle.get("chain")
    entries = bundle.get("entries")
    if not isinstance(chain, dict) or not isinstance(entries, list):
        return {"verdict": "INVALID_BUNDLE", "error": "missing chain or entries"}

    has_sig = "attestation" in bundle
    sig_ok = False
    if has_sig or require_signature or expected_pubkey_hex is not None:
        if not has_sig or not verify_object_attestation(bundle, BUNDLE_DOMAIN_PREFIX):
            return {"verdict": "INVALID_SIGNATURE", "error": "bundle Ed25519 signature verification failed"}
        if (
            expected_pubkey_hex is not None
            and bundle["attestation"]["signer_pubkey_hex"] != expected_pubkey_hex.lower()
        ):
            return {"verdict": "PUBKEY_MISMATCH", "error": "bundle signer_pubkey_hex mismatch"}
        sig_ok = True

    if chain.get("entry_count") != len(entries):
        return {"verdict": "CHAIN_BROKEN", "error": "entry_count does not match entries length"}

    if not entries:
        if chain.get("first_seq") != 0 or chain.get("last_seq") != 0 or chain.get("head_entry_hash") != GENESIS_HASH:
            return {"verdict": "CHAIN_BROKEN", "error": "invalid empty chain metadata"}
        return {"verdict": "BUNDLE_VALID", "profile": bundle["profile"], "entries": 0, "signature_verified": sig_ok}

    complete = bool(chain.get("complete_chain"))
    if complete and (entries[0].get("seq") != 1 or entries[0].get("prev_entry_hash") != GENESIS_HASH):
        return {"verdict": "CHAIN_BROKEN", "broken_seq": entries[0].get("seq"), "error": "invalid genesis entry"}

    prev_seq = None
    prev_entry_h = None
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict) or not {
            "seq", "recorded_at", "key_id", "prev_entry_hash", "entry_hash", "receipt"
        }.issubset(entry):
            return {"verdict": "INVALID_BUNDLE", "error": f"malformed entry at index {idx}"}
        seq = entry["seq"]
        if type(seq) is not int or seq < 1 or not HEX64.fullmatch(str(entry["entry_hash"])):
            return {"verdict": "INVALID_BUNDLE", "error": f"invalid seq/hash at index {idx}"}
        rec = entry["receipt"]
        try:
            validate_receipt(rec)
        except ValueError as exc:
            return {"verdict": "RECEIPT_INVALID", "seq": seq, "error": str(exc)}
        if "attestation" in rec or require_signature:
            c_res = verify_receipt_crypto(rec)
            if c_res["verdict"] != "SIGNATURE_VALID":
                return {"verdict": "RECEIPT_INVALID", "seq": seq, "error": c_res["verdict"]}
        if prev_seq is not None:
            if seq <= prev_seq or (complete and seq != prev_seq + 1):
                return {"verdict": "CHAIN_BROKEN", "broken_seq": seq, "error": "non-contiguous sequence"}
            if seq == prev_seq + 1 and entry["prev_entry_hash"] != prev_entry_h:
                return {"verdict": "CHAIN_BROKEN", "broken_seq": seq, "error": "prev_entry_hash mismatch"}
        want_h = _compute_entry_hash(
            seq=seq,
            receipt_id=rec["receipt_id"],
            r_hash=receipt_hash(rec),
            prev_entry_hash=entry["prev_entry_hash"],
            recorded_at=entry["recorded_at"],
            key_id=entry["key_id"],
            model_id=rec["model"]["model_id"],
            arch=rec["model"]["arch"],
            session_id=entry.get("session_id"),
            parent_receipt_hash=entry.get("parent_receipt_hash"),
        )
        if want_h != entry["entry_hash"]:
            return {"verdict": "CHAIN_BROKEN", "broken_seq": seq, "error": "entry_hash mismatch"}
        prev_seq = seq
        prev_entry_h = entry["entry_hash"]

    if (
        chain.get("first_seq") != entries[0]["seq"]
        or chain.get("last_seq") != entries[-1]["seq"]
        or chain.get("head_entry_hash") != entries[-1]["entry_hash"]
    ):
        return {"verdict": "CHAIN_BROKEN", "error": "chain head metadata mismatch"}

    return {
        "verdict": "BUNDLE_VALID",
        "profile": bundle["profile"],
        "entries": len(entries),
        "first_seq": entries[0]["seq"],
        "last_seq": entries[-1]["seq"],
        "head_entry_hash": entries[-1]["entry_hash"],
        "signature_verified": sig_ok,
    }


def read_audit_bundle(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)


def write_audit_bundle(path, bundle, overwrite=False):
    canonical_json(bundle)
    mode = "w" if overwrite else "x"
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, mode, encoding="utf-8") as f:
        json.dump(bundle, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")
