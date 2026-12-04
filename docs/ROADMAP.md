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
- [ ] **BitExact Cloud MVP**: Deploy hosted verifiable API (Llama-3.1-8B + Qwen3-8B) on on-demand GPU cloud with API keys, usage metering, and Stripe/USDC billing.
- [ ] **Interactive Proof & Audit Demo**: Public web demo (`remote H100 inference -> download 2 KB .bxreceipt -> verify bit-for-bit locally in CPU/browser`) + silent-quantization detection showcase.
- [ ] **Parallel Commercial Outreach**:
  - **DeAI / Verifiable Compute Partners**: Pitch cross-hardware deterministic verification & fast prefill arbitration to Prime Intellect, Gensyn, Ritual, EigenCloud, NEAR AI, and verifiable inference subnets (integration contracts / ecosystem grants).
  - **Regulated AI Design Partners**: Onboard fintech, healthtech, and legal AI teams needing tamper-evident, replayable audit bundles for EU AI Act / HIPAA / SR 26-2 reviews.

## Milestone 3 — Enterprise Compliance Control Plane & Scale (Weeks 7–12)
- [ ] **Enterprise BYOC / VPC Compliance Gateway**: Docker/Helm deployable gateway with WORM receipt ledger, one-click regulatory audit exports, deterministic JSON/tool-calling grammar constraints, and multi-step agent counterfactual replay.
- [ ] **Multi-GPU & Frontier Scale**: High-throughput bit-identical `TP > 1` exact inference for 32B/70B and MoE models; Blackwell/ROCm parity validation.
- [ ] **Fraud-Proof Bisection Protocol**: Per-layer intermediate-state commitment API enabling single-layer ZK or optimistic dispute resolution.
