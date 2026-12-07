"""Tests for fraud-proof per-layer bisection & O(1) single-layer dispute arbitration."""

import copy
import subprocess
import sys

import pytest

from bitexact import load, synthetic
from bitexact.bisect import (
    TRACE_SCHEMA,
    arbitrate_dispute,
    bisect_traces,
    compute_layer_trace,
    read_trace,
    run_single_layer,
    tensor_sha256,
    verify_trace_signature,
    write_trace,
)
from bitexact.cli import main
from bitexact.receipt import generate_keypair


@pytest.mark.parametrize("qwen3", [False, True])
def test_single_layer_execution_bit_identical_for_all_stages(qwen3):
    consts = synthetic.qwen3_constants() if qwen3 else synthetic.constants()
    model = load(consts, "cpu")
    seq = synthetic.PROMPTS[0] + [11, 22, 33]
    priv, pub = generate_keypair()

    trace, states = compute_layer_trace(model, seq, target_pos=-1, priv_hex=priv, return_states=True)
    assert trace["schema"] == TRACE_SCHEMA
    assert verify_trace_signature(trace, expected_pubkey_hex=pub)
    assert len(trace["state_hashes"]) == model.L + 2
    assert len(states) == model.L + 1

    # Stage -1 (embedding)
    out_emb, h_emb = run_single_layer(model, -1, seq)
    assert h_emb == trace["state_hashes"][0]
    assert tensor_sha256(states[0]) == h_emb

    # Every decoder layer 0 .. L-1 running strictly alone against its exact input witness state
    for layer_idx in range(model.L):
        out_l, h_l = run_single_layer(model, layer_idx, seq, x_in=states[layer_idx])
        assert h_l == trace["state_hashes"][layer_idx + 1]
        assert tensor_sha256(states[layer_idx + 1]) == h_l

    # Stage L (lm_head)
    _, h_lm = run_single_layer(model, model.L, seq, x_in=states[model.L], target_pos=-1)
    assert h_lm == trace["state_hashes"][model.L + 1]


def test_bisect_and_single_layer_arbitration_verdicts():
    consts = synthetic.qwen3_constants()
    model = load(consts, "cpu")
    seq = synthetic.PROMPTS[1] + [7, 9]

    honest_trace, states = compute_layer_trace(model, seq, target_pos=-1, return_states=True)
    assert bisect_traces(honest_trace, honest_trace)["status"] == "AGREE"
    assert arbitrate_dispute(model, honest_trace, honest_trace, seq)["verdict"] == "NO_DISPUTE"

    # Corrupt layer 1 in challenger trace -> bisection isolates stage "layer:1", prover wins
    bad_challenger = copy.deepcopy(honest_trace)
    bad_challenger["state_hashes"][2] = "f" * 64
    res_p = arbitrate_dispute(model, honest_trace, bad_challenger, seq, x_in=states[1])
    assert res_p["verdict"] == "PROVER_HONEST" and res_p["stage"] == "layer:1" and res_p["stage_index"] == 1

    # Corrupt embedding in prover trace -> bisection isolates stage "embedding", challenger wins
    bad_prover_emb = copy.deepcopy(honest_trace)
    bad_prover_emb["state_hashes"][0] = "e" * 64
    res_c = arbitrate_dispute(model, bad_prover_emb, honest_trace, seq)
    assert res_c["verdict"] == "CHALLENGER_HONEST" and res_c["stage"] == "embedding"

    # Both lie on lm_head -> BOTH_DISHONEST
    bad_p = copy.deepcopy(honest_trace)
    bad_c = copy.deepcopy(honest_trace)
    bad_p["state_hashes"][-1] = "1" * 64
    bad_c["state_hashes"][-1] = "2" * 64
    res_both = arbitrate_dispute(model, bad_p, bad_c, seq, x_in=states[-1])
    assert res_both["verdict"] == "BOTH_DISHONEST" and res_both["stage"] == "lm_head"

    # Wrong input witness tensor rejected fail-closed
    wrong_x = states[1] + 1
    bad_in = arbitrate_dispute(model, honest_trace, bad_challenger, seq, x_in=wrong_x)
    assert bad_in["verdict"] == "INPUT_HASH_MISMATCH"


def test_bisect_zero_torch_compare_and_cli(tmp_path):
    seq = synthetic.PROMPTS[0]
    tok_arg = ",".join(str(t) for t in seq)
    t_ok = tmp_path / "prover.trace.json"
    t_bad = tmp_path / "challenger.trace.json"

    assert main(["bisect", "trace", "--synthetic", "--tokens", tok_arg, "--out", str(t_ok)]) == 0
    tr = read_trace(t_ok)
    tr_bad = copy.deepcopy(tr)
    tr_bad["state_hashes"][1] = ("a" if tr_bad["state_hashes"][1][0] != "a" else "b") + tr_bad["state_hashes"][1][1:]
    write_trace(t_bad, tr_bad)

    assert main(["bisect", "compare", str(t_ok), str(t_ok)]) == 0
    assert main(["bisect", "compare", str(t_ok), str(t_bad)]) == 1
    assert main([
        "bisect", "arbitrate", "--synthetic", "--prover", str(t_ok), "--challenger", str(t_bad), "--tokens", tok_arg,
    ]) == 0

    script = f"""
import sys
sys.modules["torch"] = None
sys.modules["numpy"] = None
import bitexact
from bitexact.cli import main
res = bitexact.bisect_traces(bitexact.read_trace({str(t_ok)!r}), bitexact.read_trace({str(t_bad)!r}))
assert res["status"] == "DIVERGED" and res["stage"] == "layer:0"
assert main(["bisect", "compare", {str(t_ok)!r}, {str(t_bad)!r}]) == 1
print("BISECT_ZERO_TORCH_OK", res["stage"])
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert "BISECT_ZERO_TORCH_OK layer:0" in proc.stdout
