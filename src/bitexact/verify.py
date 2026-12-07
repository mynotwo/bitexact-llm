"""Receipt generation and single-pass teacher-forced prefill verification."""

import time
from enum import Enum

from bitexact import __version__
from bitexact.constants_io import load_constants
from bitexact.generate import choose, generate, load, logits_sha
from bitexact.receipt import (
    build_receipt_body,
    merkle_root,
    prompt_sha256,
    sign_receipt,
    validate_receipt,
    verify_signature,
)


class Verdict(str, Enum):
    VERIFIED = "VERIFIED"
    INVALID_SCHEMA = "INVALID_SCHEMA"
    INVALID_SIGNATURE = "INVALID_SIGNATURE"
    CONSTANTS_MISMATCH = "CONSTANTS_MISMATCH"
    PROMPT_MISSING = "PROMPT_MISSING"
    LOGITS_MISMATCH = "LOGITS_MISMATCH"
    TOKEN_MISMATCH = "TOKEN_MISMATCH"
    OVERFLOW_DETECTED = "OVERFLOW_DETECTED"


def generate_with_receipt(
    model,
    prompt_token_ids,
    max_new_tokens,
    *,
    model_id,
    arch,
    mode,
    weights_sha256,
    constants_sha256,
    constants_schema,
    tn=0,
    td=1,
    top_k=0,
    top_p_num=1,
    top_p_den=1,
    seed=0,
    include_row_hashes=False,
    redact_prompt=False,
    priv_hex=None,
    engine_version=None,
    git_rev=None,
    eos_id=None,
    constraint=None,
    decode_token=None,
):
    """Run deterministic generation and emit a signed (or unsigned) bitexact.receipt.v1 document."""
    token_ids, hashes = generate(
        model,
        prompt_token_ids,
        max_new_tokens,
        tn=tn,
        td=td,
        seed=seed,
        top_k=top_k,
        top_p_num=top_p_num,
        top_p_den=top_p_den,
        eos_id=eos_id,
        constraint=constraint,
        decode_token=decode_token,
    )
    body = build_receipt_body(
        model_id=model_id,
        arch=arch,
        mode=mode,
        weights_sha256=weights_sha256,
        constants_sha256=constants_sha256,
        constants_schema=constants_schema,
        prompt_token_ids=prompt_token_ids,
        max_new_tokens=max_new_tokens,
        temperature_num=tn,
        temperature_den=td,
        top_k=top_k,
        top_p_num=top_p_num,
        top_p_den=top_p_den,
        seed=seed,
        token_ids=token_ids,
        logits_row_hashes=hashes,
        engine_version=engine_version or __version__,
        git_rev=git_rev,
        include_row_hashes=include_row_hashes,
        redact_prompt=redact_prompt,
        constraint_sha256=constraint.constraint_sha256 if constraint is not None else None,
    )
    receipt = sign_receipt(body, priv_hex) if priv_hex else body
    return token_ids, receipt


def _fail(verdict, detail, **extra):
    return {"verdict": verdict.value, "detail": detail, **extra}


def verify_receipt(
    receipt,
    *,
    const_path=None,
    const_dict=None,
    model=None,
    device="cpu",
    require_signature=False,
    expected_pubkey_hex=None,
    prompt_token_ids=None,
    allow_legacy_pickle=True,
    constraint=None,
    decode_token=None,
):
    """Verify a bitexact.receipt.v1 document via single-pass teacher-forced prefill."""
    import torch

    t0 = time.perf_counter()
    try:
        validate_receipt(receipt)
    except ValueError as exc:
        return _fail(Verdict.INVALID_SCHEMA, str(exc))

    req_csha = receipt["request"].get("constraint_sha256")
    if req_csha is not None:
        if constraint is None or constraint.constraint_sha256 != req_csha:
            return _fail(Verdict.INVALID_SCHEMA, "constraint_sha256 mismatch or missing constraint")
        if decode_token is None:
            return _fail(Verdict.INVALID_SCHEMA, "decode_token callback required to verify constrained receipt")

    has_sig = "attestation" in receipt
    sig_ok = False
    if has_sig or require_signature or expected_pubkey_hex is not None:
        if not has_sig or not verify_signature(receipt):
            return _fail(Verdict.INVALID_SIGNATURE, "Ed25519 signature verification failed")
        if (
            expected_pubkey_hex is not None
            and receipt["attestation"]["signer_pubkey_hex"] != expected_pubkey_hex.lower()
        ):
            return _fail(Verdict.INVALID_SIGNATURE, "signer_pubkey_hex does not match expected public key")
        sig_ok = True

    req = receipt["request"]
    if req["prompt_token_ids"] is not None:
        p_ids = req["prompt_token_ids"]
        if prompt_token_ids is not None and list(prompt_token_ids) != p_ids:
            return _fail(Verdict.INVALID_SCHEMA, "provided prompt_token_ids disagrees with receipt prompt")
    elif prompt_token_ids is not None:
        p_ids = list(prompt_token_ids)
        try:
            if prompt_sha256(p_ids) != req["prompt_sha256"]:
                return _fail(Verdict.INVALID_SCHEMA, "provided prompt_token_ids does not match prompt_sha256")
        except ValueError as exc:
            return _fail(Verdict.INVALID_SCHEMA, str(exc))
    else:
        return _fail(Verdict.PROMPT_MISSING, "receipt prompt is redacted and no --prompt-ids provided")

    expected_sha = receipt["model"]["constants_sha256"]
    expected_wsha = receipt["model"]["weights_sha256"]
    if model is None:
        if const_dict is None:
            if const_path is None:
                return _fail(Verdict.CONSTANTS_MISMATCH, "no model or constants source provided")
            try:
                const_dict, _ = load_constants(const_path, allow_legacy_pickle=allow_legacy_pickle)
            except (OSError, ValueError) as exc:
                return _fail(Verdict.CONSTANTS_MISMATCH, str(exc))
        if const_dict.get("sha256") != expected_sha:
            return _fail(Verdict.CONSTANTS_MISMATCH, "constants_sha256 mismatch")
        if const_dict.get("weights_sha256") and const_dict["weights_sha256"] != expected_wsha:
            return _fail(Verdict.CONSTANTS_MISMATCH, "weights_sha256 mismatch")
        model = load(const_dict, device)
    else:
        if getattr(model, "sha", None) != expected_sha:
            return _fail(Verdict.CONSTANTS_MISMATCH, "loaded engine constants_sha256 mismatch")
        if getattr(model, "weights_sha", None) and model.weights_sha != expected_wsha:
            return _fail(Verdict.CONSTANTS_MISMATCH, "loaded engine weights_sha256 mismatch")

    exe = receipt["execution"]
    toks = exe["token_ids"]
    seq = p_ids + toks[:-1]
    dev = model.dev
    ids = torch.tensor([seq], dtype=torch.long, device=dev)
    pos = torch.arange(len(seq), dtype=torch.long, device=dev)[None]

    with torch.no_grad():
        try:
            hidden = model.forward(ids, pos, model.new_cache(1, len(seq)))
            logits = model.logits(hidden[0, len(p_ids) - 1 : len(p_ids) - 1 + len(toks)])
            model.check()
        except OverflowError as exc:
            return _fail(Verdict.OVERFLOW_DETECTED, str(exc))

        row_hashes = [logits_sha(logits[i]) for i in range(len(toks))]
        computed_root = merkle_root(row_hashes)
        if computed_root != exe["logits_merkle_root"]:
            first_diff = None
            if exe.get("logits_row_hashes"):
                for i, (a, b) in enumerate(zip(exe["logits_row_hashes"], row_hashes)):
                    if a != b:
                        first_diff = i
                        break
            return _fail(
                Verdict.LOGITS_MISMATCH,
                "recomputed logits Merkle root differs from receipt",
                expected_merkle_root=exe["logits_merkle_root"],
                computed_merkle_root=computed_root,
                first_diff_step=first_diff,
            )

        s = req["sampling"]
        keys = [(s["seed"], t) for t in range(len(toks))]
        if constraint is None:
            sampled = choose(
                model,
                logits,
                keys,
                s["temperature_num"],
                s["temperature_den"],
                top_k=s["top_k"],
                top_p_num=s["top_p_num"],
                top_p_den=s["top_p_den"],
            ).tolist()
        else:
            from bitexact.grammar import build_constraint_mask

            vocab_size = int(model.emb.shape[0])
            constraint.reset()
            sampled = []
            for t in range(len(toks)):
                allowed_ids = constraint.allowed_token_ids(decode_token, vocab_size)
                mask = build_constraint_mask(allowed_ids, vocab_size, dev)
                y_t = int(
                    choose(
                        model,
                        logits[t : t + 1],
                        [keys[t]],
                        s["temperature_num"],
                        s["temperature_den"],
                        top_k=s["top_k"],
                        top_p_num=s["top_p_num"],
                        top_p_den=s["top_p_den"],
                        allowed_mask=mask,
                    )[0]
                )
                sampled.append(y_t)
                if y_t != getattr(constraint, "eos_token_id", None):
                    constraint.advance(decode_token(y_t))
    if sampled != toks:
        first_diff = next(i for i, (a, b) in enumerate(zip(toks, sampled)) if a != b)
        return _fail(
            Verdict.TOKEN_MISMATCH,
            "sampled token sequence differs from receipt",
            first_diff_step=first_diff,
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "verdict": Verdict.VERIFIED.value,
        "positions": len(toks),
        "elapsed_ms": elapsed_ms,
        "logits_merkle_root": computed_root,
        "signature_verified": sig_ok,
    }
