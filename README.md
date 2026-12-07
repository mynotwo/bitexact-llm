# BitExact LLM

**Run unmodified BF16 Llama, Qwen2.5, and Qwen3 models and get 100% bit-identical `int64` logits across H100, H800, L20, x86 CPU, and Apple Silicon — with ~2.5 KB Ed25519 cryptographic execution receipts.**

Standard GPU inference changes outputs when batch size, KV-cache layout, or GPU SKU changes because IEEE-754 floating-point addition is non-associative. BitExact preserves your **exact original BF16 weights bit for bit**, executes matrix products via overflow-checked integer arithmetic, and emits a tamper-evident **`bitexact.receipt.v1`** receipt that any auditor can replay in **one single teacher-forced prefill pass** on another GPU or a standard laptop CPU.

[Multi-Model H100↔CPU Results](docs/MULTIMODEL_RESULTS.md) ·
[Receipt Spec v1](docs/RECEIPT_SPEC.md) ·
[Browser Receipt Verifier](docs/demo/index.html) ·
[Cloud & BYOC Deploy](docs/CLOUD_DEPLOY.md) ·
[Roadmap](docs/ROADMAP.md) ·
[Charter](CHARTER.md) ·
[Arithmetic Proofs](docs/proofs/proof_bitexact.md)

---

## Installation

Choose only the dependencies you need:

```bash
# 1. Zero-torch auditor / client verifier (~5 MB: schema, RFC 6962 Merkle root, Ed25519)
pip install -e .

# 2. Inference + full mathematical CPU replay verification
pip install -e ".[engine]"

# 3. OpenAI-compatible HTTP server (`bitexact serve`)
pip install -e ".[serve]"

# 4. H100 / Ada / Hopper GPU server with custom Triton int8 kernels
pip install -e ".[cuda,serve]"

# 5. Full developer & test suite
pip install -e ".[test]" ruff
```

---

## 60-Second Quickstart (No Model Weights Required)

Run a local OpenAI-compatible verifiable inference server using the built-in synthetic checkpoint, generate a signed `.bxreceipt`, and verify it both cryptographically (zero PyTorch) and mathematically via prefill:

```bash
# 1. Generate an Ed25519 signing identity
bitexact keygen --out signing.json

# 2. Start OpenAI-compatible server on the synthetic Llama checkpoint
bitexact serve --synthetic --signing-key signing.json --port 8000
```

In a second terminal:

```bash
# 3. Call /v1/chat/completions, verify signature + Merkle root, and replay logits via /v1/verify
python examples/quickstart_openai.py --url http://127.0.0.1:8000 --out receipt.bxreceipt

# 4. Standalone CLI verification:
bitexact verify receipt.bxreceipt --sig-only                      # zero-torch Ed25519 + Merkle check
bitexact verify receipt.bxreceipt --synthetic --require-signature # full mathematical prefill replay
```

Or run cross-platform arithmetic and whole-model self-checks without a server:

```bash
bitexact self-check --out arithmetic.json
bitexact record --synthetic --out synth.json
pytest -q
```

---

## Production Workflow (Real BF16 Checkpoints)

Obtain your authorized Hugging Face checkpoint (`Llama-3.2-1B`, `Llama-3.1-8B`, `Qwen2.5-1.5B/7B`, or `Qwen3-1.7B/4B/8B`), convert weights once into safe Safetensors constants (`bitexact.constants.v1`, zero pickle), and serve:

```bash
# 1. Build bit-exact constants once (supports --device cuda for fast decomposition)
bitexact build --model /path/to/Qwen3-8B --out qwen3-8b.safetensors --device cuda

# 2. Generate signing key
bitexact keygen --out signing.json

# 3. Serve OpenAI-compatible API with Bearer auth & JSONL usage metering
bitexact serve \
  --const qwen3-8b.safetensors \
  --tokenizer /path/to/Qwen3-8B \
  --signing-key signing.json \
  --api-keys "partner1:sk-live-secret" \
  --usage-log usage.jsonl \
  --device cuda:0 --port 8000

# 4. Audit any saved receipt years later on CPU
bitexact verify receipt.bxreceipt --const qwen3-8b.safetensors --require-signature

# 5. Enterprise WORM compliance ledger + signed EU AI Act / SR 26-2 / HIPAA audit export
bitexact serve --const qwen3-8b.safetensors --signing-key signing.json --ledger receipts.db
bitexact audit export --ledger receipts.db --signing-key signing.json --profile eu-ai-act-art12 --out bundle.json
bitexact audit verify bundle.json --sig-only   # zero-torch chain & signature verification

# 6. Fraud-proof per-layer bisection (isolate faulty layer in log2(L) steps, arbitrate in 1 layer)
bitexact bisect trace --const qwen3-8b.safetensors --tokens 1,42,99 --out prover.trace.json
bitexact bisect compare prover.trace.json challenger.trace.json
bitexact bisect arbitrate --const qwen3-8b.safetensors --prover prover.trace.json --challenger challenger.trace.json --tokens 1,42,99
```

For Docker BYOC containers and Modal serverless H100 deployment, see [docs/CLOUD_DEPLOY.md](docs/CLOUD_DEPLOY.md).

---

## Python SDK

Top-level `import bitexact` is **zero-torch safe** by default for lightweight client verification:

```python
from bitexact import read_receipt, verify_receipt_crypto

# Auditor / backend service (no torch / GPU required)
receipt = read_receipt("receipt.bxreceipt")
verdict = verify_receipt_crypto(receipt, expected_pubkey_hex=trusted_pubkey)
assert verdict["verdict"] == "SIGNATURE_VALID"
```

Full engine generation, receipt issuance, and single-pass prefill verification:

```python
from bitexact import generate_keypair, generate_with_receipt, load, verify_receipt

priv_hex, pub_hex = generate_keypair()
model = load("qwen3-8b.safetensors", device="cuda:0")

tokens, receipt = generate_with_receipt(
    model, prompt_ids, max_new_tokens=64,
    model_id="Qwen3-8B", arch=model.arch, mode="exact",
    weights_sha256=model.weights_sha, constants_sha256=model.sha,
    constants_schema="bitexact.constants.v1",
    tn=7, td=10, top_k=40, top_p_num=9, top_p_den=10, seed=42,
    include_row_hashes=True, priv_hex=priv_hex,
)

res = verify_receipt(receipt, const_dict=consts, expected_pubkey_hex=pub_hex)
assert res["verdict"] == "VERIFIED"
```

---

## Cross-Hardware H100 ↔ x86 CPU Results (7 Real Checkpoints)

Every model below reconstructs unmodified BF16 weights bit-for-bit (`all_same_bits=True`) and passes single-pass prefill verification (`VERIFIED`) from **H100 Triton → H100 cuBLAS**, **H100 Triton → x86 CPU**, and `/v1/chat/completions` + `/v1/verify` (full details in [docs/MULTIMODEL_RESULTS.md](docs/MULTIMODEL_RESULTS.md)):

| Model | Arch | H100 Triton → cuBLAS | H100 → x86 CPU | BitExact vs FP32 Mean `\|Δ\|` (Top-1) | Standard BF16 vs FP32 Mean `\|Δ\|` (Top-1) |
|---|---|---:|---:|---:|---:|
| **Llama-3.2-1B** | `llama` | `VERIFIED` (284.0–320.8 ms) | `VERIFIED` (6.83 s / 32 tok) | `4.26e-5` (**100.0%**) | `2.55e-2` (92.3%) |
| **Llama-3.1-8B** | `llama` | `VERIFIED` (374.5–566.5 ms) | `VERIFIED` (24.93 s / 16 tok) | `3.70e-5` (**100.0%**) | `2.06e-2` (100.0%) |
| **Qwen2.5-1.5B-Instruct** | `qwen2` | `VERIFIED` (407.1–4,103.3 ms) | `VERIFIED` (6.84 s / 32 tok) | `7.70e-5` (**100.0%**) | `2.13e-1` (96.2%) |
| **Qwen2.5-7B-Instruct** | `qwen2` | `VERIFIED` (334.8–415.6 ms) | `VERIFIED` (30.57 s / 16 tok) | `8.52e-5` (**100.0%**) | `4.27e-1` (91.9%) |
| **Qwen3-1.7B** | `qwen3` | `VERIFIED` (474.5–529.8 ms) | `VERIFIED` (7.69 s / 32 tok) | `3.07e-4` (**100.0%**) | `6.30e-2` (96.2%) |
| **Qwen3-4B-Instruct-2507** | `qwen3` | `VERIFIED` (501.7–644.3 ms) | `VERIFIED` (17.71 s / 16 tok) | `2.70e-4` (**100.0%**) | `4.31e-2` (100.0%) |
| **Qwen3-8B** | `qwen3` | `VERIFIED` (499.4–695.2 ms) | `VERIFIED` (24.48 s / 16 tok) | `3.52e-4` (**100.0%**) | `4.82e-2` (100.0%) |

You can also inspect real H100-signed `.bxreceipt` files client-side via WebCrypto in [docs/demo/index.html](docs/demo/index.html). Earlier H800, L20, Apple M4 Pro, and vLLM plugin numbers are archived in [docs/RESULTS.md](docs/RESULTS.md).

---

## Repository Layout & Architecture

| Path | Role |
|---|---|
| [`src/bitexact/receipt.py`](src/bitexact/receipt.py) | Zero-torch `bitexact.receipt.v1` canonical JSON, RFC 6962 Merkle trees, Ed25519 attestation |
| [`src/bitexact/constants_io.py`](src/bitexact/constants_io.py) | Safe Safetensors + JSON constants I/O (`bitexact.constants.v1`) and `.pt` converter |
| [`src/bitexact/exact/`](src/bitexact/exact/) | Core engine: BF16 3-limb + sparse residual weights, fixed-point ops, Triton/cuBLAS/CPU backends |
| [`src/bitexact/sampling.py`](src/bitexact/sampling.py) | Deterministic tie-free integer `top_k`, `top_p`, and PCG64 Gumbel-max sampling |
| [`src/bitexact/verify.py`](src/bitexact/verify.py) | Single-pass teacher-forced prefill verification (`VERIFIED`, `LOGITS_MISMATCH`, `TOKEN_MISMATCH`, `INVALID_SIGNATURE`) |
| [`src/bitexact/serve.py`](src/bitexact/serve.py) | OpenAI-compatible HTTP server (`response_format`, `tools`, WORM `/v1/receipts`, `/v1/sessions/{id}/trace`, `/metrics`) |
| [`src/bitexact/grammar.py`](src/bitexact/grammar.py) | Incremental zero-torch JSON / JSON-Schema / OpenAI `tools` constraint engine (`constraint_sha256`) |
| [`src/bitexact/ledger.py`](src/bitexact/ledger.py) | Zero-torch append-only SHA-256 hash-chained SQLite WORM ledger, agent session traces & regulatory bundles |
| [`src/bitexact/bisect.py`](src/bitexact/bisect.py) | Per-layer `bitexact.trace.v1` residual commitments, binary-search localization & single-layer arbitration |
| [`src/bitexact/cli.py`](src/bitexact/cli.py) | Unified `bitexact` CLI (`build`, `keygen`, `serve`, `verify`, `audit`, `bisect`, `convert`, `self-check`, `record`, `compare`) |
| [`deploy/`](deploy/) | Production CUDA `Dockerfile`, Kubernetes Helm chart (`deploy/helm/bitexact/`), and Modal serverless H100 app |
| [`docs/demo/`](docs/demo/) | Standalone WebCrypto browser `.bxreceipt` verifier preloaded with H100 receipts |
| [`benchmarks/verify_suite.py`](benchmarks/verify_suite.py) | Reproducible multi-model H100 ↔ CPU + FP32/BF16 comparison suite |
| [`benchmarks/bisect_bench.py`](benchmarks/bisect_bench.py) | Reproducible GPU ↔ CPU per-layer trace & single-layer arbitration speedup benchmark |
| [`examples/`](examples/) | End-to-end client, generation, and constants-building scripts |

---

## Testing & Verification

```bash
bash scripts/check.sh   # runs ruff, CPU pytest suite, self-check, synthetic record, wheel build & out-of-tree check
```

Historical research logs and exploratory scripts from earlier optimization sweeps (`rl-mismatch`, `abc_rl`, `perf*`) are preserved cleanly in git tag `archive/research-experiments-202612` and branch `rl-mismatch`.

## Scope & Honest Limitations

- **Supported models**: Exact mode verifies `Llama-3.2-1B`, `Llama-3.1-8B`, `Qwen2.5-1.5B/7B`, and `Qwen3-1.7B/4B/8B` (single-GPU shapes up to 4,096 positions). Multi-GPU tensor parallelism and MoE/70B models are scoped for Milestone 3 ([docs/ROADMAP.md](docs/ROADMAP.md)).
- **Throughput vs. verifiability**: Standalone eager `bitexact serve` prioritizes 0-bit determinism and auditability over peak concurrency (`2.6–7.1 tok/s` on H100 for 1B–8B, serialized request lock). It is designed for verifiable endpoints, compliance workflows, and dispute arbitration rather than high-concurrency chat serving.
- **vLLM plugin (`bitexact.vllm_plugin`)**: Targets offline `LLM` / `LLMEngine` on vLLM `0.32.0` (`Llama-3.2-1B` / `Llama-3.1-8B`).
- **Artifacts footprint**: Exact Safetensors constants use ~3 bytes per weight plus sparse residuals and lookup tables (~4.8 GB for 1B).

## License

Apache License 2.0 (see [LICENSE](LICENSE)). Underlying model weights are distributed separately by their respective authors under their own licenses.
