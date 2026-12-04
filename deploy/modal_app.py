"""Modal serverless GPU deployment for BitExact Verifiable Inference API (`bitexact serve`).

Setup:
  modal volume create bitexact-constants
  modal volume put bitexact-constants ./exact_const.safetensors /constants/model.safetensors
  modal volume put bitexact-constants ./hf_tokenizer /tokenizer
  modal secret create bitexact-secrets BITEXACT_SIGNING_KEY_HEX=<64-hex> BITEXACT_API_KEYS="demo:sk-bitexact-demo"
  modal deploy deploy/modal_app.py
"""

import os
from pathlib import Path

import modal

APP_NAME = "bitexact-verifiable-cloud"
VOLUME_NAME = "bitexact-constants"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.6",
        "triton>=3.2",
        "numpy",
        "safetensors",
        "transformers",
        "cryptography>=42",
        "fastapi>=0.115",
        "uvicorn>=0.30",
    )
    .add_local_python_source("bitexact")
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(
    gpu="H100",
    volumes={"/data": vol},
    secrets=[modal.Secret.from_name("bitexact-secrets")],
    scaledown_window=300,
    max_containers=4,
)
@modal.asgi_app()
def serve():
    from transformers import AutoTokenizer

    from bitexact import load
    from bitexact.constants_io import load_constants
    from bitexact.llama import arch_from_cfg
    from bitexact.serve import create_app

    const_path = os.environ.get("BITEXACT_CONST_PATH", "/data/constants/model.safetensors")
    tok_path = os.environ.get("BITEXACT_TOKENIZER_PATH", "/data/tokenizer")
    model_id = os.environ.get("BITEXACT_MODEL_ID", "bitexact-verifiable-8b")

    c, schema = load_constants(const_path, allow_legacy_pickle=False)
    engine = load(c, "cuda:0", gemm="triton")
    tokenizer = AutoTokenizer.from_pretrained(tok_path) if Path(tok_path).exists() else None
    const_meta = {
        "cfg": c.get("cfg") or {},
        "arch": getattr(engine, "arch", arch_from_cfg(c.get("cfg") or {})),
        "mode": "exact" if "lm.limbs" in c else "int8",
        "weights_sha256": c.get("weights_sha256") or ("0" * 64),
        "constants_sha256": c["sha256"],
        "constants_schema": schema,
    }
    return create_app(
        engine,
        const_meta=const_meta,
        tokenizer=tokenizer,
        model_id=model_id,
        priv_hex=os.environ.get("BITEXACT_SIGNING_KEY_HEX"),
        api_keys=os.environ.get("BITEXACT_API_KEYS"),
        usage_log=os.environ.get("BITEXACT_USAGE_LOG", "/data/usage.jsonl"),
        cors_origins=os.environ.get("BITEXACT_CORS_ORIGINS", "*"),
    )
