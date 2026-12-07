# BitExact Cloud & BYOC Deployment Guide

This guide covers deploying `bitexact serve` as either a serverless pay-per-second cloud API (Modal) or a self-hosted BYOC/VPC compliance container (Docker).

## 1. Prepare Safe Constants & Signing Identity

Build `bitexact.constants.v1` (`.safetensors`, zero pickle) once from your authorized Hugging Face checkpoint, and generate a dedicated Ed25519 signing keypair:

```bash
bitexact build --model /path/to/Qwen3-8B --out qwen3-8b.safetensors --device cuda
bitexact keygen --out signing.json
```

Keep `signing.json` private (`0600`). Share only `public_key_hex` (also exposed at `GET /v1/attestation/pubkey`).

## 2. Docker / BYOC Deployment

Build and run inside any CUDA container host or enterprise VPC:

```bash
docker build -f deploy/Dockerfile -t bitexact-serve:0.1.0 .
docker run --gpus all -p 8000:8000 \
  -v $(pwd)/qwen3-8b.safetensors:/data/constants/model.safetensors:ro \
  -v /path/to/Qwen3-8B:/data/tokenizer:ro \
  -v $(pwd)/signing.json:/data/keys/signing.json:ro \
  -e BITEXACT_API_KEYS="fintech_prod:sk-live-replace-me,audit_ro:sk-audit-replace-me" \
  bitexact-serve:0.1.0
```

## 3. Serverless Cloud Deployment (Modal)

`deploy/modal_app.py` scales to zero when idle and exposes an HTTPS OpenAI-compatible endpoint:

```bash
modal volume create bitexact-constants
modal volume put bitexact-constants ./qwen3-8b.safetensors /constants/model.safetensors
modal volume put bitexact-constants /path/to/Qwen3-8B /tokenizer
modal secret create bitexact-secrets \
  BITEXACT_SIGNING_KEY_HEX="<64-hex-private-key>" \
  BITEXACT_API_KEYS="partner1:sk-live-partner1" \
  BITEXACT_MODEL_ID="Qwen/Qwen3-8B"
modal deploy deploy/modal_app.py
```

## 4. Client Usage, Auth & Metering

- **Public endpoints**: `GET /health`, `GET /v1/attestation/pubkey`
- **Authenticated endpoints** (`Authorization: Bearer <secret>` when `--api-keys` / `BITEXACT_API_KEYS` is set):
  - `POST /v1/chat/completions` and `POST /v1/completions` (streaming & non-streaming): returns `bitexact_receipt` and `X-BitExact-Receipt-Hash`.
  - `POST /v1/verify`: single-pass teacher-forced prefill verification.
- **Metering log (`--usage-log` / `BITEXACT_USAGE_LOG`)**: appends one JSONL row per call with `ts`, `key_id`, `endpoint`, `model_id`, `prompt_tokens`, `completion_tokens`, `receipt_hash`, and `verdict`.
- **WORM Compliance Ledger (`--ledger` / `BITEXACT_LEDGER_PATH`)**: records every issued `.bxreceipt` in an append-only hash-chained SQLite WORM database (`BEFORE UPDATE`/`DELETE` aborted), tracks multi-step agent sessions (`session_id` + `parent_receipt_hash` headers or body fields), exposes authenticated compliance endpoints (`GET /v1/receipts`, `GET /v1/receipts/{receipt_id}`, `GET /v1/sessions/{session_id}/trace`, `POST /v1/audit/export` returning signed `bitexact.audit_bundle.v1` for `eu-ai-act-art12`, `sr-26-2`, or `hipaa`), and validates offline with `bitexact audit verify bundle.json --sig-only` (zero PyTorch) or full model replay.
- **Deterministic Structured Output & Tool Calling**: OpenAI-compatible `response_format` (`json_object` / `json_schema`) and `tools` / `tool_choice` enforced via exact integer logit masking (`constraint_sha256` recorded inside each signed `.bxreceipt`).
- **Observability (`GET /metrics`)**: Prometheus text exposition format (`bitexact_requests_total`, token counters, verification verdicts, and WORM ledger size).

## 5. Kubernetes Helm Chart (`deploy/helm/bitexact`)

Deploy to Kubernetes/BYOC clusters with dedicated GPU limits, non-root security context, read-only model secrets/constants, persistent WORM ledger storage, and optional Prometheus `ServiceMonitor`:

```bash
kubectl create secret generic bitexact-signing-key --from-file=signing.json=signing.json
kubectl create secret generic bitexact-api-keys --from-literal=BITEXACT_API_KEYS="prod:sk-live-replace-me"
helm install bitexact deploy/helm/bitexact \
  --set model.id="Qwen3-8B" \
  --set image.tag="0.1.0"
```
