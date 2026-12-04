# BitExact Cloud & BYOC Deployment Guide

This guide covers deploying `bitexact serve` as either a serverless pay-per-second cloud API (Modal) or a self-hosted BYOC/VPC compliance container (Docker).

## 1. Prepare Safe Constants & Signing Identity

Build `bitexact.constants.v1` (`.safetensors`, zero pickle) once from your authorized Hugging Face checkpoint, and generate a dedicated Ed25519 signing keypair:

```bash
python examples/build_constants.py --model /path/to/Qwen3-8B --mode exact --out qwen3-8b.safetensors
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
