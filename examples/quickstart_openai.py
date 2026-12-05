"""OpenAI-compatible verifiable inference client example (`bitexact serve`).

Run the server first:
  bitexact keygen --out signing.json
  bitexact serve --synthetic --signing-key signing.json --port 8000

Then run this client:
  python examples/quickstart_openai.py --url http://127.0.0.1:8000 --out receipt.bxreceipt
"""

import argparse
import json
import os

import httpx

from bitexact import verify_receipt_crypto, write_receipt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--api-key", default=os.environ.get("BITEXACT_API_KEY"))
    ap.add_argument("--prompt", default="Hello BitExact!")
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--out", default="receipt.bxreceipt")
    a = ap.parse_args()

    headers = {"Authorization": f"Bearer {a.api_key}"} if a.api_key else {}
    base = a.url.rstrip("/")

    with httpx.Client(timeout=60.0) as client:
        pubkey = client.get(f"{base}/v1/attestation/pubkey").json()["pubkey_ed25519"]
        resp = client.post(
            f"{base}/v1/chat/completions",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": a.prompt}],
                "max_tokens": a.max_tokens,
                "temperature": 0.7,
                "top_k": 16,
                "top_p": 0.9,
                "seed": 42,
                "include_row_hashes": True,
            },
        )
        resp.raise_for_status()
        payload = resp.json()
        receipt = payload["bitexact_receipt"]
        write_receipt(a.out, receipt, overwrite=True)

        # 1. Zero-torch cryptographic check (schema, RFC 6962 Merkle root, Ed25519 signature)
        crypto_res = verify_receipt_crypto(receipt, expected_pubkey_hex=pubkey)
        print("Crypto check:", json.dumps(crypto_res))

        # 2. Full single-pass teacher-forced logits verification via /v1/verify
        verify_res = client.post(
            f"{base}/v1/verify",
            headers=headers,
            json={"receipt": receipt, "require_signature": True},
        )
        verify_res.raise_for_status()
        print("Server prefill verify:", json.dumps(verify_res.json()))
        print(f"Saved receipt to {a.out}")


if __name__ == "__main__":
    main()
