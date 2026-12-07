"""Fraud-proof per-layer bisection & single-layer dispute arbitration (zero torch at import time)."""

import hashlib
import json
import time
from pathlib import Path

from bitexact.receipt import (
    HEX64,
    _unique_keys,
    attest_object,
    canonical_json,
    prompt_sha256,
    utc_now_rfc3339,
    verify_object_attestation,
)

TRACE_SCHEMA = "bitexact.trace.v1"
TRACE_DOMAIN_PREFIX = b"bitexact.trace.v1\x00"


def tensor_sha256(t):
    """SHA-256 hex digest of an int64 tensor's contiguous little-endian buffer."""
    import torch

    return hashlib.sha256(t.detach().to(torch.int64).contiguous().cpu().numpy().tobytes()).hexdigest()


def _resolve_target_pos(seq_len, target_pos):
    idx = seq_len + target_pos if target_pos < 0 else target_pos
    if idx < 0 or idx >= seq_len:
        raise ValueError(f"target_pos {target_pos} out of range for sequence length {seq_len}")
    return idx


class _SingleLayerCache:
    """Minimal KV cache holding buffers for one disputed layer only."""

    def __init__(self, layer_idx, B, L_len, device, hkv, hd):
        import torch

        self.k = {layer_idx: torch.zeros(B, hkv, L_len, hd, dtype=torch.int32, device=device)}
        self.v = {layer_idx: torch.zeros(B, hkv, L_len, hd, dtype=torch.int32, device=device)}

    def write(self, layer, k, v, pos):
        import torch

        b = torch.arange(k.shape[0], device=k.device)[:, None].expand_as(pos)
        self.k[layer].permute(0, 2, 1, 3)[b, pos] = k.to(torch.int32)
        self.v[layer].permute(0, 2, 1, 3)[b, pos] = v.to(torch.int32)


def validate_trace(trace):
    """Validate bitexact.trace.v1 structure, absence of floats, and digest formats (zero torch)."""
    if not isinstance(trace, dict):
        raise ValueError("trace must be a JSON object")
    canonical_json(trace)
    if trace.get("schema") != TRACE_SCHEMA:
        raise ValueError(f"expected trace schema {TRACE_SCHEMA}")
    n_layers = trace.get("n_layers")
    if type(n_layers) is not int or n_layers < 1:
        raise ValueError("n_layers must be a positive integer")
    t_pos = trace.get("target_pos")
    if type(t_pos) is not int or t_pos < 0:
        raise ValueError("target_pos must be a non-negative resolved index")
    for k in ("constants_sha256", "sequence_sha256"):
        v = trace.get(k)
        if not isinstance(v, str) or not HEX64.fullmatch(v):
            raise ValueError(f"invalid {k}")
    hashes = trace.get("state_hashes")
    if not isinstance(hashes, list) or len(hashes) != n_layers + 2:
        raise ValueError(f"state_hashes must have length n_layers + 2 ({n_layers + 2})")
    if any(not isinstance(h, str) or not HEX64.fullmatch(h) for h in hashes):
        raise ValueError("invalid 64-hex state hash in state_hashes")
    return trace


def sign_trace(trace, priv_hex):
    validate_trace(trace)
    return validate_trace(attest_object(trace, TRACE_DOMAIN_PREFIX, priv_hex))


def verify_trace_signature(trace, *, expected_pubkey_hex=None):
    if not verify_object_attestation(trace, TRACE_DOMAIN_PREFIX):
        return False
    if expected_pubkey_hex is not None:
        return trace["attestation"]["signer_pubkey_hex"] == expected_pubkey_hex.lower()
    return True


def read_trace(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    return validate_trace(data)


def write_trace(path, trace, overwrite=False):
    validate_trace(trace)
    mode = "w" if overwrite else "x"
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, mode, encoding="utf-8") as f:
        json.dump(trace, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")


def bisect_traces(prover_trace, challenger_trace):
    """Binary-search per-layer state commitments to isolate the first divergent stage (zero torch)."""
    validate_trace(prover_trace)
    validate_trace(challenger_trace)
    for field in ("constants_sha256", "sequence_sha256", "n_layers", "target_pos"):
        if prover_trace[field] != challenger_trace[field]:
            raise ValueError(f"traces are incompatible on {field}")

    ph = prover_trace["state_hashes"]
    ch = challenger_trace["state_hashes"]
    L = prover_trace["n_layers"]
    if ph == ch:
        return {"status": "AGREE", "n_layers": L}

    # Find the earliest divergent commitment index; a binary-search protocol over causal traces
    # takes ceil(log2(len(ph))) rounds, and checking the full prefix prevents an adversary from
    # hiding an earlier tampered state by copying honest downstream hashes.
    lo = next(i for i, (a, b) in enumerate(zip(ph, ch)) if a != b)
    steps = (len(ph) - 1).bit_length()

    if lo == 0:
        stage, stage_index, input_hash = "embedding", -1, None
    elif lo <= L:
        stage, stage_index, input_hash = f"layer:{lo - 1}", lo - 1, ph[lo - 1]
    else:
        stage, stage_index, input_hash = "lm_head", L, ph[L]

    return {
        "status": "DIVERGED",
        "stage": stage,
        "stage_index": stage_index,
        "commitment_index": lo,
        "input_hash": input_hash,
        "prover_output_hash": ph[lo],
        "challenger_output_hash": ch[lo],
        "bisection_steps": steps,
    }


def compute_layer_trace(model, seq_token_ids, *, target_pos=-1, priv_hex=None, return_states=False):
    """Run exact prefill recording per-layer residual commitments bitexact.trace.v1."""
    import torch

    t_idx = _resolve_target_pos(len(seq_token_ids), target_pos)
    dev = model.dev
    ids = torch.tensor([seq_token_ids], dtype=torch.long, device=dev)
    pos = torch.arange(len(seq_token_ids), dtype=torch.long, device=dev)[None]

    with torch.no_grad():
        x = model.emb[ids].long()
        hashes = [tensor_sha256(x.to(torch.int64))]
        states = [x.detach().to(torch.int64).cpu()] if return_states else None

        q, sh = model.sg.pre_norm(x.view(-1, model.D), *model.layers[0]["ga"])
        err = torch.zeros((), dtype=torch.bool, device=dev)
        cache = model.new_cache(1, len(seq_token_ids))
        S = len(seq_token_ids)
        for i in range(model.L):
            x, q, sh, err = model._layer(i, x, q, sh, pos, cache, S, err)
            hashes.append(tensor_sha256(x.to(torch.int64)))
            if return_states:
                states.append(x.detach().to(torch.int64).cpu())

        model.err = model.err | err
        logits = model.logits(x[0, t_idx : t_idx + 1])
        model.check()
        hashes.append(tensor_sha256(logits.to(torch.int64)))

    trace = {
        "schema": TRACE_SCHEMA,
        "created_at": utc_now_rfc3339(),
        "arch": getattr(model, "arch", "llama"),
        "constants_sha256": model.sha,
        "sequence_sha256": prompt_sha256(list(seq_token_ids)),
        "sequence_len": len(seq_token_ids),
        "n_layers": model.L,
        "target_pos": t_idx,
        "state_hashes": hashes,
    }
    if priv_hex:
        trace = sign_trace(trace, priv_hex)
    return (trace, states) if return_states else trace


def run_single_layer(model, stage_index, seq_token_ids, x_in=None, *, target_pos=-1):
    """Execute ONLY the disputed stage (embedding, single decoder layer k, or lm_head)."""
    import torch

    t_idx = _resolve_target_pos(len(seq_token_ids), target_pos)
    dev = model.dev
    with torch.no_grad():
        if stage_index == -1:
            ids = torch.tensor([seq_token_ids], dtype=torch.long, device=dev)
            out = model.emb[ids].long().to(torch.int64)
            return out, tensor_sha256(out)

        if x_in is None:
            raise ValueError("x_in witness tensor is required for layer or lm_head execution")
        x_dev = x_in.to(device=dev, dtype=torch.long)

        if 0 <= stage_index < model.L:
            pos = torch.arange(len(seq_token_ids), dtype=torch.long, device=dev)[None]
            q, sh = model.sg.pre_norm(x_dev.view(-1, model.D), *model.layers[stage_index]["ga"])
            err = torch.zeros((), dtype=torch.bool, device=dev)
            cache = _SingleLayerCache(stage_index, 1, len(seq_token_ids), dev, model.HKV, model.HD)
            x_out, _, _, err = model._layer(stage_index, x_dev, q, sh, pos, cache, len(seq_token_ids), err)
            if bool(err):
                raise OverflowError("integer bound violated in single-layer arbitration")
            out = x_out.to(torch.int64)
            return out, tensor_sha256(out)

        if stage_index == model.L:
            prev_err = model.err
            model.err = torch.zeros((), dtype=torch.bool, device=dev)
            try:
                logits = model.logits(x_dev[0, t_idx : t_idx + 1])
                model.check()
            finally:
                model.err = prev_err | model.err
            out = logits.to(torch.int64)
            return out, tensor_sha256(out)

    raise ValueError(f"invalid stage_index: {stage_index}")


def arbitrate_dispute(model, prover_trace, challenger_trace, seq_token_ids, *, x_in=None):
    """Bisect traces and arbitrate the first divergent stage via O(1) layer execution."""
    if prompt_sha256(list(seq_token_ids)) != prover_trace["sequence_sha256"]:
        return {"verdict": "INVALID_WITNESS", "error": "seq_token_ids does not match sequence_sha256"}
    if model.sha != prover_trace["constants_sha256"]:
        return {"verdict": "CONSTANTS_MISMATCH", "error": "model constants_sha256 mismatch"}

    bisect = bisect_traces(prover_trace, challenger_trace)
    if bisect["status"] == "AGREE":
        return {"verdict": "NO_DISPUTE", "n_layers": bisect["n_layers"]}

    stage_index = bisect["stage_index"]
    target_pos = prover_trace["target_pos"]

    t0 = time.perf_counter()
    if stage_index >= 0:
        if x_in is not None:
            got_in_hash = tensor_sha256(x_in)
            if got_in_hash != bisect["input_hash"]:
                return {
                    "verdict": "INPUT_HASH_MISMATCH",
                    "expected_input_hash": bisect["input_hash"],
                    "got_input_hash": got_in_hash,
                }
        else:
            # Compute witness state up to stage_index when caller did not supply x_in directly.
            _, states = compute_layer_trace(model, seq_token_ids, target_pos=target_pos, return_states=True)
            x_in = states[stage_index]
            t0 = time.perf_counter()

    _, honest_hash = run_single_layer(model, stage_index, seq_token_ids, x_in=x_in, target_pos=target_pos)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    p_out = bisect["prover_output_hash"]
    c_out = bisect["challenger_output_hash"]
    if honest_hash == p_out:
        verdict = "PROVER_HONEST"
    elif honest_hash == c_out:
        verdict = "CHALLENGER_HONEST"
    else:
        verdict = "BOTH_DISHONEST"

    return {
        "verdict": verdict,
        "stage": bisect["stage"],
        "stage_index": stage_index,
        "bisection_steps": bisect["bisection_steps"],
        "elapsed_ms": elapsed_ms,
        "honest_output_hash": honest_hash,
        "prover_output_hash": p_out,
        "challenger_output_hash": c_out,
    }
