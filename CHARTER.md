# BitExact Engineering & Commercial Charter

This charter locks down the product direction, mathematical invariants, commercial boundary, and engineering discipline for `bitexact-llm`. Any change to these rules requires an explicit amendment here.

## 1. Product Positioning & Stop List

- **Core Product**: **BitExact** is a cross-hardware, bit-identical verifiable inference engine and cryptographic execution-receipt standard (`bitexact.receipt.v1`).
- **Core Value Proposition**: Run unmodified BF16 open-weight models on any supported GPU, serve an OpenAI-compatible API, and emit a compact (~2 KB) signed execution receipt. Any auditor, counterparty, or verifier can replay the exact computation in seconds on a standard CPU (or another GPU) and prove mathematically that no weights were swapped, silently quantized, or tampered with.
- **`exact` Mode Is the Product**: `bitexact.exact` preserves original BF16 linear weights bit for bit and is the default product path. `bitexact.int8` is a secondary quantized mode and must always be labeled explicitly as quantized; never present quantized numbers as the BF16 model's speed or identity.
- **Explicit Stop List (Do Not Drift Back Into These)**:
  1. **No generic throughput races**: Do not open new optimization campaigns chasing stock vLLM/SGLang/Fireworks peak tok/s unless a specific latency/cost threshold blocks a live customer or deployment target.
  2. **No further academic RL training ablations**: `rl_mismatch` and `abc_rl` remain archived in git (`origin/rl-mismatch` and tag `archive/research-experiments-202612`); do not spend engineering cycles or GPU budget on standalone RL training papers.
  3. **No unpositioned research branches**: Every feature branch must trace directly to an active item in [docs/ROADMAP.md](docs/ROADMAP.md).

## 2. Technical Invariants (Non-Negotiable Contract)

1. **Bit-Identity First**: Every engine or kernel change must maintain `torch.equal` bit-for-bit identity on `int64` logits and sampled tokens across CPU/GPU devices, batch sizes, padding, KV-cache schedules, and eager/graph execution. Tolerances are never substituted for bit identity.
2. **Unmodified Weights & Mandatory Guards**: `exact` mode preserves original BF16 weights in linear layers and retains device-side overflow and shift guards (`model.check()` raises `OverflowError` on violation). Never fail silently on arithmetic overflow.
3. **Zero-Trust Artifacts**:
   - Constants are migrating from pickle `.pt` files to **`bitexact.constants.v1`** (Safetensors + JSON manifest), uniquely identified by SHA-256.
   - Receipts (**`bitexact.receipt.v1`**) are pure canonical JSON with Ed25519 signatures and SHA-256 Merkle roots; schema validation and signature verification require **zero PyTorch/GPU dependencies**.
4. **Single-Pass Prefill Verification as First-Class Citizen**: `bitexact verify` validates an N-token execution receipt using a single teacher-forced prefill pass over `prompt_token_ids + token_ids[:-1]`, avoiding slow autoregressive decoding during verification.

## 3. Open-Core Commercial Boundary

| Layer | Open Source (`Apache-2.0`, Adoption & Standard) | Commercial Offerings (Revenue) |
|---|---|---|
| **Protocol & Verification** | `.bxreceipt` v1 spec, zero-torch verifier SDK, `bitexact verify` CLI, synthetic cross-arch CI | Managed Verification-as-a-Service, multi-party dispute/arbitration API, optimistic bisection / fraud-proof plugins |
| **Inference Engine** | Single-GPU `exact` engine (Llama-3.1/3.2, Qwen3 small/mid), basic OpenAI-compatible `bitexact serve` | **BitExact Cloud** hosted verifiable API (token premium + SaaS tiers), multi-GPU `TP > 1` exact acceleration, 32B/70B/MoE commercial packs |
| **Enterprise & Compliance** | Per-request JSON receipt generation | **Enterprise BYOC / VPC Compliance Gateway** (immutable WORM receipt ledger, EU AI Act / HIPAA / SR 26-2 audit bundle export, deterministic agent replay & counterfactual time-travel, SLA & custom model porting) |

## 4. Supported Model & API Scope Whitelist

- **Active Model Architectures**:
  - **Llama-3.2-1B / Llama-3.1-8B** (existing baseline)
  - **Qwen3 (0.6B–14B)** and **Qwen2.5 (1.5B–14B)** (M1/M2 priority targets)
  - All other architectures (MoE, 32B/70B+, Gemma, Mistral) are deferred to M3 or paid customer engagements.
- **Minimum Commercial API Contract**:
  - OpenAI-compatible `/v1/chat/completions`, `/v1/completions` (including streaming), `/v1/verify`, and `/health`.
  - Deterministic integer `temperature`, `top_k`, `top_p`, and `seed`, returning `bitexact_receipt` in the response payload and `X-BitExact-Receipt-Hash` in HTTP headers.

## 5. Repository & Engineering Discipline

1. **Single Trunk (`main`)**: All maintained code lives on `main`. Short-lived feature branches merge back to `main` via `--no-ff` or clean PRs; historical experiment branches remain archived.
2. **Mandatory CI Gate**: Every change on `main` must pass `bash scripts/check.sh` (`ruff check`, `pytest -q`, weight-free arithmetic self-check, weight-free synthetic whole-model report, wheel build & out-of-tree smoke check).
3. **Security & Hygiene**: Never touch `.agent-harness/**`. Never commit model weights, secrets, internal hostnames/IPs, local machine paths, or unverified benchmark numbers.

## 6. Commercial North-Star Metrics & Time Gates

- **Primary Metrics**:
  1. External independent verifications & `bitexact verify` runs.
  2. Qualified design partners, DeAI/ecosystem grants, and custom integration inquiries.
  3. Cash revenue (MRR + integration contracts).
- **Execution Discipline**: Ship a usable, verifiable API + receipt flow before expanding scope; no multi-month stealth engineering without external validation.
