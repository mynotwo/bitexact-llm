"""Zero-torch cryptographic execution receipts (bitexact.receipt.v1).

Pure JSON canonicalization, RFC 6962 SHA-256 Merkle trees, and Ed25519 signatures.
This module must remain completely independent of PyTorch and NumPy.
"""

import datetime as dt
import hashlib
import json
import re
import struct
import uuid
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

SCHEMA = "bitexact.receipt.v1"
MERKLE_ALG = "sha256-rfc6962"
SIG_ALG = "ed25519"
DOMAIN_PREFIX = b"bitexact.receipt.v1\x00"
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
HEX128 = re.compile(r"[0-9a-f]{128}\Z")
TOP_P_MAX_DEN = 10000


def _check_no_floats(obj):
    if isinstance(obj, float):
        raise ValueError("floats are forbidden in bitexact.receipt.v1")
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return
    if isinstance(obj, list):
        for item in obj:
            _check_no_floats(item)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError("JSON object keys must be strings")
            _check_no_floats(v)
        return
    raise ValueError(f"unsupported receipt value type: {type(obj).__name__}")


def canonical_json(obj):
    """Canonical UTF-8 JSON bytes (sorted keys, compact separators, no floats)."""
    _check_no_floats(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def receipt_hash(receipt):
    """SHA-256 hex digest of the canonical receipt JSON."""
    return hashlib.sha256(canonical_json(receipt)).hexdigest()


def prompt_sha256(token_ids):
    """SHA-256 hex digest of packed little-endian uint32 token IDs."""
    if not isinstance(token_ids, list) or not token_ids:
        raise ValueError("prompt_token_ids must be a non-empty list")
    if any(type(t) is not int or t < 0 or t >= (1 << 32) for t in token_ids):
        raise ValueError("prompt token IDs must be uint32 integers")
    return hashlib.sha256(struct.pack(f"<{len(token_ids)}I", *token_ids)).hexdigest()


def _mth(nodes):
    n = len(nodes)
    if n == 1:
        return nodes[0]
    k = 1 << ((n - 1).bit_length() - 1)
    return hashlib.sha256(b"\x01" + _mth(nodes[:k]) + _mth(nodes[k:])).digest()


def merkle_root(row_hashes_hex):
    """RFC 6962 SHA-256 Merkle root over raw 32-byte logits row digests (hex strings)."""
    if not isinstance(row_hashes_hex, list) or not row_hashes_hex:
        raise ValueError("logits row hashes must be a non-empty list")
    leaves = []
    for h in row_hashes_hex:
        if not isinstance(h, str) or not HEX64.fullmatch(h):
            raise ValueError("invalid 64-char hex logits row hash")
        leaves.append(hashlib.sha256(b"\x00" + bytes.fromhex(h)).digest())
    return _mth(leaves).hex()


def generate_keypair():
    """Return (private_key_hex, public_key_hex) for Ed25519 signing."""
    sk = Ed25519PrivateKey.generate()
    pk = sk.public_key()
    return sk.private_bytes_raw().hex(), pk.public_bytes_raw().hex()


def public_key_from_private(priv_hex):
    """Derive 64-char hex Ed25519 public key from 64-char hex raw private seed."""
    if not isinstance(priv_hex, str) or not HEX64.fullmatch(priv_hex):
        raise ValueError("Ed25519 private key must be 64 lowercase hex characters")
    sk = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(priv_hex))
    return sk.public_key().public_bytes_raw().hex()


def utc_now_rfc3339():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_receipt_body(
    *,
    model_id,
    arch,
    mode,
    weights_sha256,
    constants_sha256,
    constants_schema,
    prompt_token_ids,
    max_new_tokens,
    temperature_num,
    temperature_den,
    top_k,
    top_p_num,
    top_p_den,
    seed,
    token_ids,
    logits_row_hashes,
    engine_version,
    git_rev=None,
    include_row_hashes=False,
    redact_prompt=False,
    constraint_sha256=None,
    receipt_id=None,
    created_at=None,
):
    """Build an unsigned bitexact.receipt.v1 dictionary."""
    p_sha = prompt_sha256(prompt_token_ids)
    root = merkle_root(logits_row_hashes)
    execution = {
        "token_ids": list(token_ids),
        "logits_merkle_root": root,
        "merkle_alg": MERKLE_ALG,
        "bounds_checked": True,
        "engine_version": engine_version,
        "git_rev": git_rev,
    }
    if include_row_hashes:
        execution["logits_row_hashes"] = list(logits_row_hashes)
    req_body = {
        "prompt_token_ids": None if redact_prompt else list(prompt_token_ids),
        "prompt_sha256": p_sha,
        "max_new_tokens": max_new_tokens,
        "sampling": {
            "temperature_num": temperature_num,
            "temperature_den": temperature_den,
            "top_k": top_k,
            "top_p_num": top_p_num,
            "top_p_den": top_p_den,
            "seed": seed,
        },
    }
    if constraint_sha256 is not None:
        req_body["constraint_sha256"] = constraint_sha256
    body = {
        "schema": SCHEMA,
        "receipt_id": receipt_id or str(uuid.uuid4()),
        "created_at": created_at or utc_now_rfc3339(),
        "model": {
            "model_id": model_id,
            "arch": arch,
            "mode": mode,
            "weights_sha256": weights_sha256,
            "constants_sha256": constants_sha256,
            "constants_schema": constants_schema,
        },
        "request": req_body,
        "execution": execution,
    }
    return validate_receipt(body)


def attest_object(body, domain_prefix, priv_hex):
    """Attach a domain-separated Ed25519 attestation block to a canonical-JSON object."""
    unsigned = {k: v for k, v in body.items() if k != "attestation"}
    if not isinstance(priv_hex, str) or not HEX64.fullmatch(priv_hex):
        raise ValueError("Ed25519 private key must be 64 lowercase hex characters")
    sk = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(priv_hex))
    pk_hex = sk.public_key().public_bytes_raw().hex()
    sig_hex = sk.sign(domain_prefix + canonical_json(unsigned)).hex()
    return {
        **unsigned,
        "attestation": {
            "alg": SIG_ALG,
            "signer_pubkey_hex": pk_hex,
            "signature_hex": sig_hex,
        },
    }


def verify_object_attestation(doc, domain_prefix):
    """Verify domain-separated Ed25519 attestation on a JSON dict (zero torch)."""
    if not isinstance(doc, dict):
        return False
    att = doc.get("attestation")
    if not isinstance(att, dict) or set(att) != {"alg", "signer_pubkey_hex", "signature_hex"}:
        return False
    if att.get("alg") != SIG_ALG:
        return False
    pk_hex = att.get("signer_pubkey_hex")
    sig_hex = att.get("signature_hex")
    if not isinstance(pk_hex, str) or not HEX64.fullmatch(pk_hex):
        return False
    if not isinstance(sig_hex, str) or not HEX128.fullmatch(sig_hex):
        return False
    unsigned = {k: v for k, v in doc.items() if k != "attestation"}
    try:
        pk = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pk_hex))
        pk.verify(bytes.fromhex(sig_hex), domain_prefix + canonical_json(unsigned))
        return True
    except (InvalidSignature, ValueError):
        return False


def sign_receipt(body, priv_hex):
    """Sign an unsigned (or re-sign stripped) receipt body with raw Ed25519 private key hex."""
    unsigned = {k: v for k, v in body.items() if k != "attestation"}
    validate_receipt(unsigned)
    return validate_receipt(attest_object(unsigned, DOMAIN_PREFIX, priv_hex))


def verify_signature(receipt):
    """Verify Ed25519 attestation on a receipt (zero torch dependencies)."""
    return verify_object_attestation(receipt, DOMAIN_PREFIX)


def verify_receipt_crypto(receipt, *, expected_pubkey_hex=None):
    """Verify receipt schema, optional logits Merkle root, and Ed25519 signature (zero torch)."""
    if isinstance(receipt, dict):
        exe = receipt.get("execution")
        if isinstance(exe, dict):
            row_hashes = exe.get("logits_row_hashes")
            tok_ids = exe.get("token_ids")
            if row_hashes is not None and isinstance(tok_ids, list) and len(row_hashes) == len(tok_ids):
                try:
                    if merkle_root(row_hashes) != exe.get("logits_merkle_root"):
                        return {
                            "verdict": "MERKLE_MISMATCH",
                            "error": "logits_row_hashes does not match logits_merkle_root",
                        }
                except ValueError as exc:
                    return {"verdict": "INVALID_SCHEMA", "error": str(exc)}
    try:
        validate_receipt(receipt)
    except ValueError as exc:
        return {"verdict": "INVALID_SCHEMA", "error": str(exc)}

    att = receipt.get("attestation")
    if not isinstance(att, dict) or not verify_signature(receipt):
        return {"verdict": "INVALID_SIGNATURE", "error": "missing or invalid Ed25519 attestation"}

    if expected_pubkey_hex is not None and att["signer_pubkey_hex"] != expected_pubkey_hex.lower():
        return {
            "verdict": "PUBKEY_MISMATCH",
            "error": "signer_pubkey_hex does not match expected public key",
            "signer_pubkey_hex": att["signer_pubkey_hex"],
        }

    return {
        "verdict": "SIGNATURE_VALID",
        "schema": SCHEMA,
        "receipt_hash": receipt_hash(receipt),
        "model_id": receipt["model"]["model_id"],
        "arch": receipt["model"]["arch"],
        "constants_sha256": receipt["model"]["constants_sha256"],
        "logits_merkle_root": receipt["execution"]["logits_merkle_root"],
        "signer_pubkey_hex": att["signer_pubkey_hex"],
        "tokens": len(receipt["execution"]["token_ids"]),
    }


def _is_nonneg_int(v):
    return type(v) is int and v >= 0


def _is_pos_int(v):
    return type(v) is int and v >= 1


def validate_receipt(receipt):
    """Validate structure, types, absence of floats, and internal digest consistency."""
    if not isinstance(receipt, dict):
        raise ValueError("receipt must be a JSON object")
    _check_no_floats(receipt)

    allowed_top = {"schema", "receipt_id", "created_at", "model", "request", "execution", "attestation"}
    required_top = allowed_top - {"attestation"}
    if not required_top.issubset(receipt) or not set(receipt).issubset(allowed_top):
        raise ValueError("missing or unexpected top-level receipt fields")
    if receipt["schema"] != SCHEMA:
        raise ValueError(f"expected schema {SCHEMA}")
    if not isinstance(receipt["receipt_id"], str) or not receipt["receipt_id"]:
        raise ValueError("receipt_id must be a non-empty string")
    if not isinstance(receipt["created_at"], str) or not receipt["created_at"].endswith("Z"):
        raise ValueError("created_at must be an RFC 3339 UTC timestamp ending in 'Z'")

    model = receipt["model"]
    m_fields = {"model_id", "arch", "mode", "weights_sha256", "constants_sha256", "constants_schema"}
    if not isinstance(model, dict) or set(model) != m_fields:
        raise ValueError("invalid model metadata fields")
    if not isinstance(model["model_id"], str) or not model["model_id"]:
        raise ValueError("model_id must be a non-empty string")
    if model["arch"] not in ("llama", "qwen2", "qwen3"):
        raise ValueError("unsupported model architecture")
    if model["mode"] not in ("exact", "int8"):
        raise ValueError("unsupported execution mode")
    if not isinstance(model["weights_sha256"], str) or not HEX64.fullmatch(model["weights_sha256"]):
        raise ValueError("invalid weights_sha256")
    if not isinstance(model["constants_sha256"], str) or not HEX64.fullmatch(model["constants_sha256"]):
        raise ValueError("invalid constants_sha256")
    if not isinstance(model["constants_schema"], str) or not model["constants_schema"]:
        raise ValueError("invalid constants_schema")

    req = receipt["request"]
    r_req = {"prompt_token_ids", "prompt_sha256", "max_new_tokens", "sampling"}
    r_all = r_req | {"constraint_sha256"}
    if not isinstance(req, dict) or not r_req.issubset(req) or not set(req).issubset(r_all):
        raise ValueError("invalid request fields")
    if "constraint_sha256" in req:
        if not isinstance(req["constraint_sha256"], str) or not HEX64.fullmatch(req["constraint_sha256"]):
            raise ValueError("invalid constraint_sha256")
    if not isinstance(req["prompt_sha256"], str) or not HEX64.fullmatch(req["prompt_sha256"]):
        raise ValueError("invalid prompt_sha256")
    ptoks = req["prompt_token_ids"]
    if ptoks is not None:
        if prompt_sha256(ptoks) != req["prompt_sha256"]:
            raise ValueError("prompt_token_ids does not match prompt_sha256")
    if not _is_pos_int(req["max_new_tokens"]):
        raise ValueError("max_new_tokens must be a positive integer")

    samp = req["sampling"]
    s_fields = {"temperature_num", "temperature_den", "top_k", "top_p_num", "top_p_den", "seed"}
    if not isinstance(samp, dict) or set(samp) != s_fields:
        raise ValueError("invalid sampling fields")
    if not _is_nonneg_int(samp["temperature_num"]) or not _is_pos_int(samp["temperature_den"]):
        raise ValueError("invalid rational temperature")
    if not _is_nonneg_int(samp["top_k"]):
        raise ValueError("top_k must be a non-negative integer")
    if not (_is_pos_int(samp["top_p_den"]) and samp["top_p_den"] <= TOP_P_MAX_DEN):
        raise ValueError("top_p_den out of bounds")
    if not (_is_pos_int(samp["top_p_num"]) and samp["top_p_num"] <= samp["top_p_den"]):
        raise ValueError("top_p_num out of bounds")
    if not _is_nonneg_int(samp["seed"]):
        raise ValueError("seed must be a non-negative integer")

    exe = receipt["execution"]
    e_req = {"token_ids", "logits_merkle_root", "merkle_alg", "bounds_checked", "engine_version", "git_rev"}
    e_all = e_req | {"logits_row_hashes"}
    if not isinstance(exe, dict) or not e_req.issubset(exe) or not set(exe).issubset(e_all):
        raise ValueError("invalid execution fields")
    toks = exe["token_ids"]
    if not isinstance(toks, list) or not toks or len(toks) > req["max_new_tokens"]:
        raise ValueError("token_ids must be non-empty and within max_new_tokens")
    if any(not _is_nonneg_int(t) for t in toks):
        raise ValueError("token_ids must be non-negative integers")
    if exe["merkle_alg"] != MERKLE_ALG:
        raise ValueError(f"unsupported merkle_alg: {exe['merkle_alg']}")
    if not isinstance(exe["logits_merkle_root"], str) or not HEX64.fullmatch(exe["logits_merkle_root"]):
        raise ValueError("invalid logits_merkle_root")
    if exe["bounds_checked"] is not True:
        raise ValueError("bounds_checked must be true")
    if not isinstance(exe["engine_version"], str) or not exe["engine_version"]:
        raise ValueError("engine_version must be a non-empty string")
    if exe["git_rev"] is not None and not isinstance(exe["git_rev"], str):
        raise ValueError("git_rev must be a string or null")
    row_hashes = exe.get("logits_row_hashes")
    if row_hashes is not None:
        if len(row_hashes) != len(toks):
            raise ValueError("logits_row_hashes length must match token_ids length")
        if merkle_root(row_hashes) != exe["logits_merkle_root"]:
            raise ValueError("logits_row_hashes does not match logits_merkle_root")

    if "attestation" in receipt:
        att = receipt["attestation"]
        a_fields = {"alg", "signer_pubkey_hex", "signature_hex"}
        if not isinstance(att, dict) or set(att) != a_fields:
            raise ValueError("invalid attestation fields")
        if att["alg"] != SIG_ALG:
            raise ValueError("unsupported attestation algorithm")
        if not isinstance(att["signer_pubkey_hex"], str) or not HEX64.fullmatch(att["signer_pubkey_hex"]):
            raise ValueError("invalid signer_pubkey_hex")
        if not isinstance(att["signature_hex"], str) or not HEX128.fullmatch(att["signature_hex"]):
            raise ValueError("invalid signature_hex")
    return receipt


def _unique_keys(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"duplicate JSON key: {k}")
        result[k] = v
    return result


def read_receipt(path):
    with open(Path(path), encoding="utf-8") as f:
        data = json.load(f, object_pairs_hook=_unique_keys)
    return validate_receipt(data)


def write_receipt(path, receipt, overwrite=False):
    validate_receipt(receipt)
    mode = "w" if overwrite else "x"
    with open(Path(path), mode, encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")
