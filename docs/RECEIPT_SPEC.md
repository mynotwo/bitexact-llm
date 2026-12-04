# BitExact Execution Receipt Specification (`bitexact.receipt.v1`)

Status: **Draft v1 (Normative for M1 implementation)**

A `.bxreceipt` file is a self-contained JSON document attesting that an unmodified BF16 (or explicitly labeled `int8`) model executed under `bitexact`'s integer arithmetic contract produced an exact sequence of output tokens and logits digests.

## 1. Design Goals

1. **Zero-Trust, Zero-PyTorch Parsing & Signature Verification**: Any service, browser, or auditor can validate the receipt schema, compute the signing payload, and verify the Ed25519 signature using standard JSON + cryptography libraries without installing PyTorch or downloading model weights.
2. **Fast Replay Verification**: Anyone holding the authorized model weights/constants can verify a receipt of $N$ generated tokens in a **single teacher-forced prefill pass** over `prompt_token_ids + token_ids[:-1]`, rather than running $N$ sequential decode steps.
3. **Cross-Hardware Equivalence**: A receipt generated on an H100/H800/L20 GPU must verify bit-for-bit on an x86 CPU, Apple Silicon CPU, or any other supported GPU.

## 2. Canonical JSON Rules

- Encoding: UTF-8, `sort_keys=True`, `separators=(",", ":")`, `ensure_ascii=False`.
- Duplicate JSON keys MUST be rejected on parse.
- Floating-point numbers MUST NOT appear anywhere in `bitexact.receipt.v1`. Rational parameters (such as temperature and `top_p`) are represented as exact integer numerator/denominator pairs.

## 3. Receipt JSON Schema

```json
{
  "schema": "bitexact.receipt.v1",
  "receipt_id": "0193a8f2-7c1b-7000-8000-000000000001",
  "created_at": "2026-12-04T23:00:00Z",
  "model": {
    "model_id": "meta-llama/Llama-3.1-8B-Instruct",
    "arch": "llama",
    "mode": "exact",
    "weights_sha256": "<64-hex>",
    "constants_sha256": "<64-hex>",
    "constants_schema": "bitexact.constants.v1"
  },
  "request": {
    "prompt_token_ids": [128000, 791, 23070],
    "prompt_sha256": "<64-hex>",
    "max_new_tokens": 64,
    "sampling": {
      "temperature_num": 7,
      "temperature_den": 10,
      "top_k": 0,
      "top_p_num": 1,
      "top_p_den": 1,
      "seed": 42
    }
  },
  "execution": {
    "token_ids": [264, 19724],
    "logits_merkle_root": "<64-hex>",
    "merkle_alg": "sha256-rfc6962",
    "logits_row_hashes": ["<64-hex>", "<64-hex>"],
    "bounds_checked": true,
    "engine_version": "0.1.0",
    "git_rev": "<commit-sha-or-null>"
  },
  "attestation": {
    "alg": "ed25519",
    "signer_pubkey_hex": "<64-hex>",
    "signature_hex": "<128-hex>"
  }
}
```

### Field Constraints

- `schema`: Must equal `"bitexact.receipt.v1"`.
- `receipt_id`: Globally unique string (UUIDv7 recommended).
- `created_at`: RFC 3339 UTC timestamp string ending in `Z`.
- `model`:
  - `arch`: `"llama"`, `"qwen2"`, or `"qwen3"` (whitelist in M1/M2).
  - `mode`: `"exact"` (BF16-preserving) or `"int8"` (quantized).
  - `weights_sha256`: SHA-256 of the sorted Safetensors weight tensors/headers from the source checkpoint.
  - `constants_sha256`: SHA-256 identifying the exact integer constants artifact (`constants_schema`: `"bitexact.constants.v1"` or `"legacy-pt"`).
- `request`:
  - `prompt_sha256`: `SHA256(packed_uint32_le(prompt_token_ids))`.
  - `prompt_token_ids`: Required for full offline replay; may be `null` only in privacy-redacted summaries (which cannot undergo full mathematical replay without out-of-band prompt reveal).
  - `sampling`: Exact integer rules:
    - `temperature_num >= 0`, `temperature_den >= 1` (`temperature_num == 0` selects greedy first-argmax).
    - `top_k >= 0` (`0` disables top-$k$).
    - `1 <= top_p_num <= top_p_den`, `top_p_den >= 1` (`top_p_num == top_p_den` disables nucleus filtering).
    - `seed >= 0` integer.
- `execution`:
  - `token_ids`: Non-empty list of non-negative integers, length `<= max_new_tokens`.
  - `logits_merkle_root`: 64-char lowercase hex digest over all `len(token_ids)` generated logit rows.
  - `merkle_alg`: `"sha256-rfc6962"`.
  - `logits_row_hashes`: Optional array of per-step 64-char hex row digests (useful for pinpointing the exact first diverging step on mismatch). When present, its length must equal `len(token_ids)` and its Merkle root must equal `logits_merkle_root`.
  - `bounds_checked`: Must be `true` (`model.check()` passed with zero overflow/shift-loss flags).
- `attestation` (optional for unsigned local receipts; required for served/commercial receipts):
  - `alg`: `"ed25519"`.
  - `signer_pubkey_hex`: 32-byte Ed25519 public key (64 lowercase hex chars).
  - `signature_hex`: 64-byte Ed25519 signature (128 lowercase hex chars) over `b"bitexact.receipt.v1\x00" + canonical_json_bytes(body_without_attestation)`.

## 4. Logits Merkle Tree (`sha256-rfc6962`)

For each generated position $t \in \{0, \dots, N - 1\}$:

1. Let $r_t = \text{SHA256}(\text{int64\_le}(L_t))$ be the 32-byte digest of the full `int64` logits row $L_t$ (matching `bitexact.generate.logits_sha`, raw 32 bytes).
2. Leaf hash (domain tag `0x00`):
   $$h_t = \text{SHA256}(\texttt{0x00} \parallel r_t)$$
3. Internal node hash for slice $D[0..m]$ with $m \ge 2$ (domain tag `0x01`, RFC 6962 split at largest power of two $k < m$):
   $$\text{MTH}(D[0..m]) = \text{SHA256}(\texttt{0x01} \parallel \text{MTH}(D[0..k]) \parallel \text{MTH}(D[k..m]))$$
4. `logits_merkle_root` is the lowercase hex encoding of $\text{MTH}([h_0, \dots, h_{N-1}])$.

## 5. Verification Algorithm (`bitexact verify`)

1. **Schema & Integrity Check**: Parse JSON rejecting duplicate keys; validate all schema fields, integer constraints, and (`if logits_row_hashes is present`) verify `MTH(logits_row_hashes) == logits_merkle_root`. On failure: `INVALID_SCHEMA`.
2. **Signature Check** (when `attestation` is present or `--require-signature` is set): Verify Ed25519 signature over the domain-separated canonical body. On failure: `INVALID_SIGNATURE`.
3. **Constants Identity Check**: Load the local constants artifact, verify its internal SHA-256 matches `model.constants_sha256` (and `weights_sha256` if provided). On mismatch: `CONSTANTS_MISMATCH`.
4. **Single-Pass Teacher-Forced Prefill**: Run a single forward pass on `prompt_token_ids + token_ids[:-1]` to obtain `int64` logits $L_0, \dots, L_{N-1}$, then call `model.check()`.
   - If `OverflowError` is raised: `OVERFLOW_DETECTED`.
   - Compute `MTH` of $L_0, \dots, L_{N-1}$. If it differs from `execution.logits_merkle_root`: `LOGITS_MISMATCH` (if `logits_row_hashes` is present, report the first differing step index).
5. **Deterministic Sampling Check**: Apply the deterministic sampler with `request.sampling` (`temperature`, `top_k`, `top_p`, `seed`) to $L_0, \dots, L_{N-1}$ and verify the sampled token sequence equals `execution.token_ids` element-for-element. On mismatch: `TOKEN_MISMATCH`.
6. Otherwise return **`VERIFIED`**.
