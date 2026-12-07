"""OpenAI-compatible verifiable inference HTTP server (`bitexact serve`)."""

import json
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from bitexact import __version__, load
from bitexact.constants_io import load_constants
from bitexact.generate import iter_generate
from bitexact.ledger import ReceiptLedger
from bitexact.llama import arch_from_cfg
from bitexact.receipt import (
    build_receipt_body,
    generate_keypair,
    public_key_from_private,
    receipt_hash,
    sign_receipt,
)
from bitexact.sampling import prob_ratio, temp_ratio
from bitexact.verify import verify_receipt


def _git_rev():
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=2
        ).decode().strip()
    except (OSError, subprocess.SubprocessError):
        return None


class _FallbackCodec:
    """Deterministic UTF-8 byte codec used only when serving without a HF tokenizer (e.g. --synthetic)."""

    def __init__(self, vocab_size, bos_id=1, eos_id=2):
        self.vocab_size = vocab_size
        self.bos_token_id = bos_id
        self.eos_token_id = eos_id

    def encode(self, text):
        span = max(1, self.vocab_size - 3)
        return [self.bos_token_id] + [(b % span) + 3 for b in text.encode("utf-8")]

    def encode_messages(self, messages):
        lines = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        return self.encode("\n".join(lines) + "\nassistant:")

    def decode(self, ids):
        return "".join(f"<{t}>" for t in ids)


class _TokenizerCodec:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.eos_token_id = getattr(tokenizer, "eos_token_id", None)

    def encode(self, text):
        return [int(x) for x in self.tok.encode(text)]

    def encode_messages(self, messages):
        if hasattr(self.tok, "apply_chat_template") and getattr(self.tok, "chat_template", None):
            out = self.tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            if hasattr(out, "input_ids"):
                out = out.input_ids
            elif isinstance(out, dict):
                out = out["input_ids"]
            return [int(x) for x in out]
        lines = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        return self.encode("\n".join(lines) + "\nassistant:")

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)


def _parse_api_keys(spec):
    """Parse 'id1:secret1,id2:secret2' or 'secret1' into {secret: key_id}."""
    if not spec:
        return None
    mapping = {}
    for entry in spec.split(","):
        item = entry.strip()
        if not item:
            continue
        if ":" in item:
            key_id, secret = item.split(":", 1)
            mapping[secret.strip()] = key_id.strip() or "default"
        else:
            mapping[item] = f"key-{len(mapping) + 1}"
    return mapping or None


def create_app(
    engine,
    *,
    const_meta,
    tokenizer=None,
    model_id="bitexact-model",
    priv_hex=None,
    pub_hex=None,
    api_keys=None,
    usage_log=None,
    ledger_path=None,
    cors_origins=None,
):
    """Build a FastAPI app wrapping `engine` with OpenAI-compatible endpoints and .bxreceipt attestation."""
    import hmac

    from fastapi import Depends, FastAPI, Header, HTTPException, Response
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse, StreamingResponse
    from pydantic import BaseModel, Field

    if priv_hex is None:
        priv_hex, pub_hex = generate_keypair()
    elif pub_hex is None:
        pub_hex = public_key_from_private(priv_hex)

    vocab_size = int(engine.emb.shape[0])
    cfg = const_meta.get("cfg") or {}
    arch = const_meta.get("arch") or arch_from_cfg(cfg)
    mode = const_meta.get("mode", "exact")
    weights_sha = const_meta.get("weights_sha256") or ("0" * 64)
    constants_sha = const_meta["constants_sha256"]
    constants_schema = const_meta.get("constants_schema", "bitexact.constants.v1")
    git_rev = _git_rev()

    eos_default = cfg.get("eos_token_id")
    if isinstance(eos_default, list):
        eos_default = eos_default[0] if eos_default else None
    codec = _TokenizerCodec(tokenizer) if tokenizer is not None else _FallbackCodec(
        vocab_size,
        bos_id=int(cfg.get("bos_token_id") or 1),
        eos_id=int(eos_default) if eos_default is not None else 2,
    )
    lock = threading.Lock()
    usage_lock = threading.Lock()
    key_map = _parse_api_keys(api_keys) if isinstance(api_keys, str) else api_keys
    usage_path = Path(usage_log) if usage_log else None
    if usage_path is not None:
        usage_path.parent.mkdir(parents=True, exist_ok=True)
    ledger = ReceiptLedger(ledger_path) if ledger_path else None

    app = FastAPI(title="BitExact Verifiable Inference API", version=__version__)
    if cors_origins:
        origins = (
            [o.strip() for o in cors_origins.split(",") if o.strip()]
            if isinstance(cors_origins, str)
            else list(cors_origins)
        )
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
            expose_headers=["X-BitExact-Receipt-Hash", "X-BitExact-Ledger-Seq"],
        )

    def _auth_key_id(authorization: str | None = Header(default=None)):
        if not key_map:
            return "anonymous"
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer API key")
        token = authorization[7:].strip()
        for secret, key_id in key_map.items():
            if hmac.compare_digest(token, secret):
                return key_id
        raise HTTPException(status_code=401, detail="Invalid API key")

    def _log_usage(key_id, endpoint, prompt_tokens=0, completion_tokens=0, r_hash=None, verdict=None):
        if usage_path is None:
            return
        entry = {
            "ts": int(time.time()),
            "key_id": key_id,
            "endpoint": endpoint,
            "model_id": model_id,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "receipt_hash": r_hash,
            "verdict": verdict,
        }
        line = json.dumps(entry, sort_keys=True) + "\n"
        with usage_lock:
            with open(usage_path, "a", encoding="utf-8") as f:
                f.write(line)

    class CompletionReq(BaseModel):
        model: str = model_id
        prompt: str | list[int]
        max_tokens: int = Field(default=32, ge=1, le=4096)
        temperature: float = Field(default=0.0, ge=0.0, le=10.0)
        top_k: int = Field(default=0, ge=0)
        top_p: float = Field(default=1.0, gt=0.0, le=1.0)
        seed: int = Field(default=0, ge=0)
        stream: bool = False
        include_row_hashes: bool = False
        redact_prompt: bool = False

    class ChatMessage(BaseModel):
        role: str
        content: str

    class ChatReq(BaseModel):
        model: str = model_id
        messages: list[ChatMessage]
        max_tokens: int = Field(default=32, ge=1, le=4096)
        temperature: float = Field(default=0.0, ge=0.0, le=10.0)
        top_k: int = Field(default=0, ge=0)
        top_p: float = Field(default=1.0, gt=0.0, le=1.0)
        seed: int = Field(default=0, ge=0)
        stream: bool = False
        include_row_hashes: bool = False
        redact_prompt: bool = False

    class VerifyReq(BaseModel):
        receipt: dict[str, Any]
        prompt_token_ids: list[int] | None = None
        require_signature: bool = False

    class AuditExportReq(BaseModel):
        profile: str = "eu-ai-act-art12"
        model_id: str | None = None
        key_id: str | None = None
        since: str | None = None
        until: str | None = None

    def _encode_prompt(prompt):
        if isinstance(prompt, list):
            if not prompt or any(type(t) is not int or not (0 <= t < vocab_size) for t in prompt):
                raise HTTPException(status_code=400, detail="prompt token IDs must be valid vocab indices")
            return prompt
        ids = codec.encode(prompt)
        if not ids:
            raise HTTPException(status_code=400, detail="encoded prompt is empty")
        return ids

    def _build_signed_receipt(p_ids, max_tokens, tn, td, top_k, pn, pd, seed, toks, hashes, inc_rows, redact):
        body = build_receipt_body(
            model_id=model_id,
            arch=arch,
            mode=mode,
            weights_sha256=weights_sha,
            constants_sha256=constants_sha,
            constants_schema=constants_schema,
            prompt_token_ids=p_ids,
            max_new_tokens=max_tokens,
            temperature_num=tn,
            temperature_den=td,
            top_k=top_k,
            top_p_num=pn,
            top_p_den=pd,
            seed=seed,
            token_ids=toks,
            logits_row_hashes=hashes,
            engine_version=__version__,
            git_rev=git_rev,
            include_row_hashes=inc_rows,
            redact_prompt=redact,
        )
        return sign_receipt(body, priv_hex)

    def _run_sync(p_ids, max_tokens, temperature, top_k, top_p, seed, include_row_hashes, redact_prompt):
        tn, td = temp_ratio(temperature)
        pn, pd = prob_ratio(top_p)
        eos_id = codec.eos_token_id
        with lock:
            toks, hashes = [], []
            for y, hsh in iter_generate(
                engine, p_ids, max_tokens, tn=tn, td=td, seed=seed,
                top_k=top_k, top_p_num=pn, top_p_den=pd, eos_id=eos_id,
            ):
                toks.append(y)
                hashes.append(hsh)
        receipt = _build_signed_receipt(
            p_ids, max_tokens, tn, td, top_k, pn, pd, seed, toks, hashes, include_row_hashes, redact_prompt
        )
        finish_reason = "stop" if (eos_id is not None and toks and toks[-1] == eos_id) else "length"
        text = codec.decode(toks)
        return toks, text, finish_reason, receipt

    def _run_stream(p_ids, max_tokens, temperature, top_k, top_p, seed,
                    include_row_hashes, redact_prompt, chat, key_id, endpoint):
        tn, td = temp_ratio(temperature)
        pn, pd = prob_ratio(top_p)
        eos_id = codec.eos_token_id
        req_id = f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        obj_name = "chat.completion.chunk" if chat else "text_completion"

        def event_gen():
            toks, hashes = [], []
            with lock:
                for y, hsh in iter_generate(
                    engine, p_ids, max_tokens, tn=tn, td=td, seed=seed,
                    top_k=top_k, top_p_num=pn, top_p_den=pd, eos_id=eos_id,
                ):
                    toks.append(y)
                    hashes.append(hsh)
                    piece = codec.decode([y])
                    if chat:
                        choice = {"index": 0, "delta": {"content": piece}, "finish_reason": None}
                    else:
                        choice = {"index": 0, "text": piece, "finish_reason": None}
                    chunk = {"id": req_id, "object": obj_name, "created": created,
                             "model": model_id, "choices": [choice]}
                    yield f"data: {json.dumps(chunk)}\n\n"
            receipt = _build_signed_receipt(
                p_ids, max_tokens, tn, td, top_k, pn, pd, seed, toks, hashes, include_row_hashes, redact_prompt
            )
            ledger_meta = ledger.append(receipt, key_id=key_id) if ledger is not None else None
            _log_usage(key_id, endpoint, len(p_ids), len(toks), receipt_hash(receipt))
            finish_reason = "stop" if (eos_id is not None and toks and toks[-1] == eos_id) else "length"
            final_choice = {"index": 0, "delta": {}, "finish_reason": finish_reason} if chat else {
                "index": 0, "text": "", "finish_reason": finish_reason
            }
            final_chunk = {
                "id": req_id, "object": obj_name, "created": created, "model": model_id,
                "choices": [final_choice], "bitexact_receipt": receipt,
            }
            if ledger_meta is not None:
                final_chunk["ledger_seq"] = ledger_meta["seq"]
            yield f"data: {json.dumps(final_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "model_id": model_id,
            "arch": arch,
            "mode": mode,
            "constants_sha256": constants_sha,
            "pubkey_ed25519": pub_hex,
            "ledger_enabled": ledger is not None,
        }

    @app.get("/v1/models")
    def list_models(key_id: str = Depends(_auth_key_id)):
        return {
            "object": "list",
            "data": [{"id": model_id, "object": "model", "owned_by": "bitexact"}],
        }

    @app.get("/v1/attestation/pubkey")
    def attestation_pubkey():
        return {
            "alg": "ed25519",
            "pubkey_ed25519": pub_hex,
            "model_id": model_id,
            "constants_sha256": constants_sha,
            "weights_sha256": weights_sha,
        }

    @app.post("/v1/completions")
    def completions(req: CompletionReq, response: Response, key_id: str = Depends(_auth_key_id)):
        p_ids = _encode_prompt(req.prompt)
        if req.stream:
            return _run_stream(
                p_ids, req.max_tokens, req.temperature, req.top_k, req.top_p,
                req.seed, req.include_row_hashes, req.redact_prompt,
                chat=False, key_id=key_id, endpoint="/v1/completions",
            )
        toks, text, finish_reason, receipt = _run_sync(
            p_ids, req.max_tokens, req.temperature, req.top_k, req.top_p,
            req.seed, req.include_row_hashes, req.redact_prompt,
        )
        r_hash = receipt_hash(receipt)
        ledger_meta = ledger.append(receipt, key_id=key_id) if ledger is not None else None
        _log_usage(key_id, "/v1/completions", len(p_ids), len(toks), r_hash)
        payload = {
            "id": f"cmpl-{receipt['receipt_id']}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": model_id,
            "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": len(p_ids),
                "completion_tokens": len(toks),
                "total_tokens": len(p_ids) + len(toks),
            },
            "bitexact_receipt": receipt,
        }
        headers = {"X-BitExact-Receipt-Hash": r_hash}
        if ledger_meta is not None:
            headers["X-BitExact-Ledger-Seq"] = str(ledger_meta["seq"])
        return JSONResponse(payload, headers=headers)

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatReq, response: Response, key_id: str = Depends(_auth_key_id)):
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]
        if not msgs:
            raise HTTPException(status_code=400, detail="messages must be non-empty")
        p_ids = codec.encode_messages(msgs)
        if req.stream:
            return _run_stream(
                p_ids, req.max_tokens, req.temperature, req.top_k, req.top_p,
                req.seed, req.include_row_hashes, req.redact_prompt,
                chat=True, key_id=key_id, endpoint="/v1/chat/completions",
            )
        toks, text, finish_reason, receipt = _run_sync(
            p_ids, req.max_tokens, req.temperature, req.top_k, req.top_p,
            req.seed, req.include_row_hashes, req.redact_prompt,
        )
        r_hash = receipt_hash(receipt)
        ledger_meta = ledger.append(receipt, key_id=key_id) if ledger is not None else None
        _log_usage(key_id, "/v1/chat/completions", len(p_ids), len(toks), r_hash)
        payload = {
            "id": f"chatcmpl-{receipt['receipt_id']}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": len(p_ids),
                "completion_tokens": len(toks),
                "total_tokens": len(p_ids) + len(toks),
            },
            "bitexact_receipt": receipt,
        }
        headers = {"X-BitExact-Receipt-Hash": r_hash}
        if ledger_meta is not None:
            headers["X-BitExact-Ledger-Seq"] = str(ledger_meta["seq"])
        return JSONResponse(payload, headers=headers)

    @app.post("/v1/verify")
    def verify_endpoint(req: VerifyReq, key_id: str = Depends(_auth_key_id)):
        with lock:
            res = verify_receipt(
                req.receipt,
                model=engine,
                prompt_token_ids=req.prompt_token_ids,
                require_signature=req.require_signature,
            )
        _log_usage(key_id, "/v1/verify", 0, int(res.get("positions") or 0), verdict=res.get("verdict"))
        return res

    @app.get("/v1/receipts")
    def list_receipts(
        model_id: str | None = None,
        key_filter: str | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: int = 100,
        offset: int = 0,
        key_id: str = Depends(_auth_key_id),
    ):
        if ledger is None:
            raise HTTPException(status_code=503, detail="WORM ledger is not enabled")
        items = ledger.list(
            model_id=model_id,
            key_id=key_filter,
            since=since,
            until=until,
            limit=max(1, min(limit, 1000)),
            offset=max(0, offset),
        )
        return {"head": ledger.head(), "items": items}

    @app.get("/v1/receipts/{receipt_id}")
    def get_receipt(receipt_id: str, key_id: str = Depends(_auth_key_id)):
        if ledger is None:
            raise HTTPException(status_code=503, detail="WORM ledger is not enabled")
        item = ledger.get(receipt_id)
        if item is None:
            raise HTTPException(status_code=404, detail=f"receipt not found: {receipt_id}")
        return item

    @app.post("/v1/audit/export")
    def export_audit(req: AuditExportReq, key_id: str = Depends(_auth_key_id)):
        if ledger is None:
            raise HTTPException(status_code=503, detail="WORM ledger is not enabled")
        try:
            return ledger.export_audit_bundle(
                priv_hex=priv_hex,
                profile=req.profile,
                model_id=req.model_id,
                key_id=req.key_id,
                since=req.since,
                until=req.until,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def run_server(args):
    """CLI entrypoint helper for `bitexact serve`."""
    import os

    import uvicorn

    if args.synthetic:
        from bitexact import synthetic
        c = synthetic.constants()
        schema = "bitexact.constants.v1"
        default_id = "synthetic-llama"
    elif args.synthetic_qwen3:
        from bitexact import synthetic
        c = synthetic.qwen3_constants()
        schema = "bitexact.constants.v1"
        default_id = "synthetic-qwen3"
    else:
        c, schema = load_constants(args.const)
        default_id = Path(args.const).stem

    engine = load(c, args.device)
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    priv_hex, pub_hex = None, None
    if args.signing_key:
        key_data = json.loads(Path(args.signing_key).read_text(encoding="utf-8"))
        priv_hex = key_data["private_key_hex"]
        pub_hex = key_data.get("public_key_hex")

    const_meta = {
        "cfg": c.get("cfg") or {},
        "arch": getattr(engine, "arch", arch_from_cfg(c.get("cfg") or {})),
        "mode": "exact" if "lm.limbs" in c else "int8",
        "weights_sha256": c.get("weights_sha256") or ("0" * 64),
        "constants_sha256": c["sha256"],
        "constants_schema": schema,
    }
    app = create_app(
        engine,
        const_meta=const_meta,
        tokenizer=tokenizer,
        model_id=args.model_id or default_id,
        priv_hex=priv_hex,
        pub_hex=pub_hex,
        api_keys=getattr(args, "api_keys", None) or os.environ.get("BITEXACT_API_KEYS"),
        usage_log=getattr(args, "usage_log", None) or os.environ.get("BITEXACT_USAGE_LOG"),
        ledger_path=getattr(args, "ledger", None) or os.environ.get("BITEXACT_LEDGER_PATH"),
        cors_origins=getattr(args, "cors_origins", None) or os.environ.get("BITEXACT_CORS_ORIGINS"),
    )
    uvicorn.run(app, host=args.host, port=args.port)
