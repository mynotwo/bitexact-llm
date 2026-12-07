"""Benchmark full-model CPU prefill trace vs. O(1) single-layer CPU bisection arbitration.

  python benchmarks/bisect_bench.py --const exact_const.safetensors --tokens 1,2,3,4,5 --gpu cuda:0
  python benchmarks/bisect_bench.py --synthetic
"""

import argparse
import copy
import json
import time

from bitexact import load, load_constants, synthetic
from bitexact.bisect import arbitrate_dispute, compute_layer_trace


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--const", help="path to .safetensors constants")
    src.add_argument("--synthetic", action="store_true", help="run on synthetic Llama")
    src.add_argument("--synthetic-qwen3", action="store_true", help="run on synthetic Qwen3")
    ap.add_argument("--tokens", default="1,42,100,200,300,400", help="comma-separated token IDs")
    ap.add_argument("--gpu", default=None, help="optional CUDA device (e.g. cuda:0) to cross-check against CPU")
    ap.add_argument("--cpu-lazy", action="store_true", help="load CPU weights lazily (needed for 8B on <48 GB RAM)")
    a = ap.parse_args()

    if a.synthetic:
        c = synthetic.constants()
    elif a.synthetic_qwen3:
        c = synthetic.qwen3_constants()
    else:
        c, _ = load_constants(a.const)
    seq = [int(x.strip()) for x in a.tokens.split(",") if x.strip()]

    m_cpu = load(c, "cpu", cpu_lazy=a.cpu_lazy)
    t0 = time.perf_counter()
    cpu_trace, states = compute_layer_trace(m_cpu, seq, return_states=True)
    full_cpu_ms = round((time.perf_counter() - t0) * 1000, 2)

    gpu_match = None
    if a.gpu:
        m_gpu = load(c, a.gpu, gemm="triton")
        gpu_trace = compute_layer_trace(m_gpu, seq)
        gpu_match = gpu_trace["state_hashes"] == cpu_trace["state_hashes"]

    mid_layer = m_cpu.L // 2
    bad_challenger = copy.deepcopy(cpu_trace)
    h = bad_challenger["state_hashes"][mid_layer + 1]
    bad_challenger["state_hashes"][mid_layer + 1] = ("f" if h[0] != "f" else "0") + h[1:]

    arb = arbitrate_dispute(m_cpu, cpu_trace, bad_challenger, seq, x_in=states[mid_layer])
    speedup = round(full_cpu_ms / max(arb["elapsed_ms"], 0.01), 2)
    out = {
        "arch": m_cpu.arch,
        "n_layers": m_cpu.L,
        "seq_len": len(seq),
        "gpu_cpu_layer_match": gpu_match,
        "full_cpu_prefill_ms": full_cpu_ms,
        "single_layer_cpu_ms": arb["elapsed_ms"],
        "arbitration_speedup": speedup,
        "arbitration_verdict": arb["verdict"],
        "isolated_stage": arb["stage"],
        "bisection_steps": arb["bisection_steps"],
    }
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
