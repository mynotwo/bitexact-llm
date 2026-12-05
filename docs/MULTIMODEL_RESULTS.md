# Multi-Model Cross-Hardware Verification & Accuracy Results

All measurements below were collected on current `main` (`exact` unmodified-BF16 mode) using real public Hugging Face checkpoints across three distinct execution stacks:
1. **Producer**: NVIDIA H100 80GB HBM3 (`gemm="triton"`, custom 3-limb split-K `int8` tensor-core kernel)
2. **Same-GPU Cross-Backend Verifier**: NVIDIA H100 80GB HBM3 (`gemm="cublas"`, `torch._int_mm` path, single teacher-forced prefill pass)
3. **Cross-Architecture Verifier**: x86_64 CPU (`cpu_lazy=True`, `float64` exact limb GEMM path, single teacher-forced prefill pass)

Every receipt (`bitexact.receipt.v1`, ~2.5–3.7 KB JSON) uses Ed25519 attestation, zero floats, deterministic `temperature=0.7 / top_k=40 / top_p=0.9` integer sampling, and RFC 6962 SHA-256 logits Merkle trees over per-token `int64` logits digests.

## 1. End-to-End Verification Matrix (7 Real Checkpoints, 3 Architectures)

| Model | Arch | Layers / `D` / `FF` | BF16 Reconstruction | H100 Triton → H100 cuBLAS | H100 → x86 CPU | Receipt Bytes | `/v1/chat/completions` + `/v1/verify` | Tamper Checks (Sig / Token) |
|---|---|---:|---|---:|---:|---:|---|---|
| **Llama-3.2-1B** | `llama` | 16 / 2048 / 8192 | bit-exact (`all_same_bits=True`) | `VERIFIED` (3/3 prompts: 284.0–320.8 ms) | `VERIFIED` (6,829 ms @ 32 tok) | 3,671 B | `VERIFIED` (173.2 ms) | `INVALID_SIGNATURE` / `TOKEN_MISMATCH` |
| **Llama-3.1-8B** | `llama` | 32 / 4096 / 14336 | bit-exact (`all_same_bits=True`) | `VERIFIED` (3/3 prompts: 374.5–566.5 ms) | `VERIFIED` (24,934 ms @ 16 tok) | 2,486 B | `VERIFIED` (309.8 ms) | `INVALID_SIGNATURE` / `TOKEN_MISMATCH` |
| **Qwen2.5-1.5B-Instruct** | `qwen2` | 28 / 1536 / 8960 | bit-exact (`all_same_bits=True`) | `VERIFIED` (3/3 prompts: 407.1–4,103.3 ms*) | `VERIFIED` (6,844 ms @ 32 tok) | 3,675 B | `VERIFIED` (2,447.4 ms) | `INVALID_SIGNATURE` / `TOKEN_MISMATCH` |
| **Qwen2.5-7B-Instruct** | `qwen2` | 28 / 3584 / 18944 | bit-exact (`all_same_bits=True`) | `VERIFIED` (3/3 prompts: 334.8–415.6 ms) | `VERIFIED` (30,574 ms @ 16 tok) | 2,501 B | `VERIFIED` (276.2 ms) | `INVALID_SIGNATURE` / `TOKEN_MISMATCH` |
| **Qwen3-1.7B** | `qwen3` | 28 / 2048 / 6144 | bit-exact (`all_same_bits=True`) | `VERIFIED` (3/3 prompts: 474.5–529.8 ms) | `VERIFIED` (7,690 ms @ 32 tok) | 3,666 B | `VERIFIED` (377.1 ms) | `INVALID_SIGNATURE` / `TOKEN_MISMATCH` |
| **Qwen3-4B-Instruct-2507** | `qwen3` | 36 / 2560 / 9728 | bit-exact (`all_same_bits=True`) | `VERIFIED` (3/3 prompts: 501.7–644.3 ms) | `VERIFIED` (17,708 ms @ 16 tok) | 2,504 B | `VERIFIED` (600.2 ms) | `INVALID_SIGNATURE` / `TOKEN_MISMATCH` |
| **Qwen3-8B** | `qwen3` | 36 / 4096 / 12288 | bit-exact (`all_same_bits=True`) | `VERIFIED` (3/3 prompts: 499.4–695.2 ms) | `VERIFIED` (24,480 ms @ 16 tok) | 2,490 B | `VERIFIED` (412.3 ms) | `INVALID_SIGNATURE` / `TOKEN_MISMATCH` |

*\*Prompt 0 (32 tok) verified in 411.57 ms and Prompt 2 (64 tok) in 407.11 ms; Prompt 1 (64 tok) included a one-time `torch._int_mm` shape compile/autotune at 4,103.26 ms.*

Note: Rebuilding constants and verifying all 7 models uses `experiments/m2_multimodel/run_model.py`. CPU verification times reflect single-node lazy `float64` weight reconstruction (`cpu_lazy=True`, trading RAM for time on 8B checkpoints). H100 decode throughput in standalone eager mode (without vLLM/CUDA graphs) measured `6.30–7.14 tok/s` (`Llama-3.2-1B`), `3.46–4.06 tok/s` (`Llama-3.1-8B`), `3.87–4.43 tok/s` (`Qwen2.5-7B-Instruct`), and `2.57–2.85 tok/s` (`Qwen3-8B`).

## 2. Numerical Fidelity vs FP32 Reference (`attn_implementation="eager"`, TF32 Off)

BitExact executes the **original BF16 weights with zero precision loss** (`all_same_bits=True`, `all_same_val=True`) and uses exact integer matrix products + high-precision fixed-point nonlinearities, eliminating standard BF16 GPU drift relative to the mathematical FP32 reference:

| Model | Positions | BitExact vs FP32 Mean `|Δlogit|` | BitExact vs FP32 Max `|Δlogit|` | BitExact Top-1 Agreement | Standard BF16 vs FP32 Mean `|Δlogit|` | Standard BF16 vs FP32 Max `|Δlogit|` | Standard BF16 Top-1 Agreement |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Llama-3.2-1B** | 52 | `4.26e-5` | `3.94e-4` | **100.0%** | `2.55e-2` | `0.208` | 92.3% |
| **Llama-3.1-8B** | 36 | `3.70e-5` | `4.26e-4` | **100.0%** | `2.06e-2` | `0.260` | 100.0% |
| **Qwen2.5-1.5B-Instruct** | 53 | `7.70e-5` | `3.77e-3` | **100.0%** | `2.13e-1` | `3.897` | 96.2% |
| **Qwen2.5-7B-Instruct** | 37 | `8.52e-5` | `1.44e-3` | **100.0%** | `4.27e-1` | `5.728` | 91.9% |
| **Qwen3-1.7B** | 53 | `3.07e-4` | `3.26e-3` | **100.0%** | `6.30e-2` | `3.028` | 96.2% |
| **Qwen3-4B-Instruct-2507** | 37 | `2.70e-4` | `4.07e-3` | **100.0%** | `4.31e-2` | `0.763` | 100.0% |
| **Qwen3-8B** | 37 | `3.52e-4` | `9.67e-3` | **100.0%** | `4.82e-2` | `0.721` | 100.0% |

Across all 7 models, BitExact stays **137× to 5,015× closer** to the FP32 logits than native BF16 inference, achieves **100.0% argmax token agreement with FP32** across every checked position, and guarantees **0-bit divergence** across hardware.

## 3. Weight & Constants Fingerprints

| Model | `weights_sha256` (prefix) | `constants_sha256` (prefix) | Sparse Residual `nnz_res` | `max_d` | Build Time (CPU) |
|---|---|---|---:|---:|---:|
| **Llama-3.2-1B** | `516e200568f0` | `91eeb6d3d576` | 65,555 | 19 | 263.1 s |
| **Llama-3.1-8B** | `d669d8c22931` | `2f02ac8e43f0` | 396,517 | 19 | 1,434.9 s |
| **Qwen2.5-1.5B-Instruct** | `e8bcda240df2` | `35c09c2056dc` | 81,264 | 17 | 194.4 s |
| **Qwen2.5-7B-Instruct** | `90ff401164cf` | `66db838f72bc` | 780,676 | 21 | 1,047.2 s |
| **Qwen3-1.7B** | `2ee29fbcf46d` | `8165753b9f01` | 92,951 | 20 | 365.9 s |
| **Qwen3-4B-Instruct-2507** | `26d052c833f0` | `44ffba3cc9ef` | 237,928 | 17 | 778.3 s |
| **Qwen3-8B** | `df441f7dbebc` | `8b56fee45753` | 799,338 | 20 | 1,428.8 s |

## 4. Architecture-Specific Integer Headroom Findings

Testing real production checkpoints revealed two key scaling characteristics preserved explicitly by the overflow-checked integer engine (`src/bitexact/exact/`):
1. **Qwen2.5 Large QKV Bias (`qwen2`)**: Production `Qwen2.5` checkpoints carry `k_proj.bias` values exceeding `400.0` (`316.0` in 1.5B, `414.0` in 7B). BitExact stores `bqkv` as `int64` (`bitexact.constants.v1`), shifts post-bias `Q`/`K` by `qk_shift=4` before RoPE, and stores KV caches at `(fk=13, fv=16)`.
2. **Qwen3 Post-QK-Norm & SiLU Outliers (`qwen3`)**: Real `Qwen3` models pair per-head `k_norm.weight` up to `68.0` (producing post-norm `k` up to `347.9` and `v` up to `206.2`) with MLP `|g| ~ 162, |u| ~ 200`. BitExact selects `(fk=12, fv=13, qk_shift=4, silu_shift=4)` for `qwen3` while leaving `llama` (`fk=17, fv=19, qk_shift=0, silu_shift=0`) and `qwen2` (`qk_shift=4, silu_shift=0`) bit-identical. All device-side overflow bounds (`model.check()`) remain enforced without relaxation.
