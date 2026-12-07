# BitExact Product Roadmap

Governing principles and scope rules are defined in [CHARTER.md](../CHARTER.md).

## Milestone 0 — Trunk Consolidation & Charter (Complete)
- [x] Consolidate `main` with `origin/redesign` (synthetic checkpoint, clean docs), `origin/refactor/maintainer-baseline` (`report.py`, `scripts/check.sh`, full-tree `ruff`), and `docs/proofs-20261119` (arithmetic proofs appendix).
- [x] Lock down [CHARTER.md](../CHARTER.md), [ROADMAP.md](ROADMAP.md), and [RECEIPT_SPEC.md](RECEIPT_SPEC.md).
- [x] Verify green local CPU checks via `bash scripts/check.sh`.

## Milestone 1 — Verifiable Inference MVP (Complete)
Turn the research engine into an installable, OpenAI-compatible verifiable inference product:
- [x] **Safe Constants Format (`bitexact.constants.v1`)**: Replace pickle `.pt` constants with Safetensors + JSON manifest (`bitexact.constants_io`), with `bitexact convert` migration tool.
- [x] **Cryptographic Receipt & Fast Verifier (`bitexact/receipt.py`, `bitexact/verify.py`, `bitexact verify`)**:
  - Zero-torch canonical JSON + Ed25519 signing/verification and `sha256-rfc6962` logits Merkle root.
  - Single-pass teacher-forced prefill verification (`bitexact verify receipt.json`) returning structured verdicts (`VERIFIED`, `INVALID_SCHEMA`, `INVALID_SIGNATURE`, `CONSTANTS_MISMATCH`, `PROMPT_MISSING`, `LOGITS_MISMATCH`, `TOKEN_MISMATCH`, `OVERFLOW_DETECTED`).
- [x] **Deterministic Sampling Completion**: Exact integer-rank `top_k` and `top_p` in `bitexact/sampling.py` with `Fraction`-backed unit tests and cross-device golden coverage.
- [x] **Qwen3 Architecture Support**: Exact-mode support for Qwen3 (`0.6B`–`14B`, exact integer QK-Norm + standard RoPE + general non-pow2 `ops.rms`) plus a weight-free 2-layer synthetic Qwen3 test fixture (`tests/test_qwen3.py`).
- [x] **OpenAI-Compatible Server (`bitexact serve`)**: FastAPI/Uvicorn HTTP server supporting `/v1/chat/completions`, `/v1/completions` (streaming + non-streaming), `/v1/verify`, `/v1/attestation/pubkey`, `/health`, and per-response `bitexact_receipt`.

## Milestone 2 — Commercial Launch & First Revenue (Weeks 4–6)
- [x] **7-Model Cross-Hardware Proof Matrix ([MULTIMODEL_RESULTS.md](MULTIMODEL_RESULTS.md))**: Reproduced end-to-end H100 Triton → H100 cuBLAS → x86 CPU `VERIFIED` receipts across 7 real checkpoints (`Llama-3.2-1B`, `Llama-3.1-8B`, `Qwen2.5-1.5B/7B`, `Qwen3-1.7B/4B/8B`), 100.0% FP32 top-1 agreement (`mean |Δ| = 3.7e-5 .. 3.5e-4`), and tamper rejection (`INVALID_SIGNATURE` / `TOKEN_MISMATCH`).
- [x] **BitExact Cloud MVP Kit ([CLOUD_DEPLOY.md](CLOUD_DEPLOY.md))**: Added Bearer API key auth (`--api-keys`), JSONL usage metering (`--usage-log`), CORS (`--cors-origins`), `deploy/Dockerfile`, and `deploy/modal_app.py` (awaiting external cloud account provisioning).
- [x] **Interactive Proof & Audit Demo ([docs/demo/index.html](demo/index.html))**: Standalone WebCrypto Ed25519 + RFC 6962 Merkle root browser verifier preloaded with real H100-signed `.bxreceipt` files and 1-line tamper simulation.
- [ ] **Commercial Outreach & Hosted Endpoint Activation**: Provision public hosted endpoint and execute DeAI (`Prime Intellect`, `EigenCloud`, `Gensyn`, `Ritual`) + regulated enterprise design-partner outreach.

## Milestone 3 — Enterprise Compliance Control Plane & Scale (Weeks 7–12)
- [x] **Enterprise WORM Compliance Ledger & Audit Export (`bitexact.ledger`, `/v1/receipts`, `/v1/sessions/{id}/trace`, `/v1/audit/export`, `bitexact audit`)**: Append-only SHA-256 hash-chained SQLite WORM ledger (update/delete triggers aborted), causal multi-step agent session chains (`session_id` + `parent_receipt_hash`), Ed25519-signed regulatory bundles (`eu-ai-act-art12`, `sr-26-2`, `hipaa`, `general`), Prometheus `/metrics`, Kubernetes Helm chart (`deploy/helm/bitexact/`), and zero-torch `--sig-only` verification.
- [x] **Deterministic JSON / Tool Calling (`bitexact.grammar`)**: Pure-Python incremental JSON / JSON-Schema / OpenAI `tools` logit-masking engine integrated with exact integer sampling and `verify_receipt` replay (`constraint_sha256`).
- [x] **Fraud-Proof Bisection Protocol (`bitexact.bisect`, `bitexact bisect`)**: Per-layer `int64` residual-stream commitments (`bitexact.trace.v1`), binary-search layer localization (`embedding` / `layer:k` / `lm_head`), and O(1) single-layer dispute arbitration (`arbitrate_dispute`, verified bit-identical per layer on synthetic Llama & Qwen3; real H100↔CPU multi-layer benchmark queued in `benchmarks/bisect_bench.py`).
- [ ] **Remaining Frontier GPU Scale**: Multi-GPU `TP > 1` exact inference (32B/70B/MoE), CUDA Graph / vLLM throughput scaling for Qwen2.5/Qwen3, and Blackwell/ROCm parity validation.
