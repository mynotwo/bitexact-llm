FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BITEXACT_HOST=0.0.0.0 \
    BITEXACT_PORT=8000 \
    BITEXACT_DEVICE=cuda:0

WORKDIR /app

COPY pyproject.toml README.md CHARTER.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir -e ".[triton,serve]" && \
    useradd --create-home --shell /bin/bash bitexact && \
    mkdir -p /data/constants /data/keys /data/logs /data/ledger && \
    chown -R bitexact:bitexact /app /data

USER bitexact
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

# Required mounts/envs at runtime:
#   -v /path/to/exact_const.safetensors:/data/constants/model.safetensors:ro
#   -v /path/to/hf_tokenizer:/data/tokenizer:ro
#   -v /path/to/signing_key.json:/data/keys/signing.json:ro
#   -e BITEXACT_API_KEYS="partner1:secret1"
ENTRYPOINT ["bitexact", "serve"]
CMD ["--const", "/data/constants/model.safetensors", "--tokenizer", "/data/tokenizer", "--signing-key", "/data/keys/signing.json", "--device", "cuda:0", "--host", "0.0.0.0", "--port", "8000", "--usage-log", "/data/logs/usage.jsonl", "--ledger", "/data/ledger/receipts.db", "--cors-origins", "*"]
