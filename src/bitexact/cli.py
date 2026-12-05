"""Unified BitExact CLI: build, keygen, verify, convert, serve, self-check, record, compare."""

import argparse
import json
import os
import sys
from pathlib import Path


def _cmd_keygen(args):
    from bitexact.receipt import generate_keypair

    out = Path(args.out)
    if out.exists():
        raise ValueError(f"key file already exists: {out}")
    priv_hex, pub_hex = generate_keypair()
    payload = {"alg": "ed25519", "private_key_hex": priv_hex, "public_key_hex": pub_hex}
    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({"public_key_hex": pub_hex, "key_file": str(out)}))
    return 0


def _cmd_convert(args):
    from bitexact.constants_io import convert_pt_to_safetensors

    sha = convert_pt_to_safetensors(args.src, args.dst)
    print(json.dumps({"schema": "bitexact.constants.v1", "sha256": sha, "dst": str(args.dst)}))
    return 0


def _cmd_build(args):
    from bitexact.constants_io import build_constants

    _, info = build_constants(
        args.model,
        args.out,
        mode=args.mode,
        n_layers=args.layers,
        device=args.device,
    )
    print(json.dumps(info, sort_keys=True), flush=True)
    return 0


def _cmd_verify(args):
    from bitexact.receipt import read_receipt, verify_receipt_crypto

    receipt = read_receipt(args.receipt)
    if args.sig_only:
        result = verify_receipt_crypto(receipt, expected_pubkey_hex=args.pubkey)
        print(json.dumps(result, sort_keys=True))
        return 0 if result["verdict"] == "SIGNATURE_VALID" else 1

    from bitexact.verify import Verdict, verify_receipt

    const_dict = None
    if args.synthetic:
        from bitexact import synthetic
        const_dict = synthetic.constants()
    elif args.synthetic_qwen3:
        from bitexact import synthetic
        if not hasattr(synthetic, "qwen3_constants"):
            raise ValueError("synthetic Qwen3 constants are not available yet")
        const_dict = synthetic.qwen3_constants()

    p_ids = None
    if args.prompt_ids:
        p_ids = [int(x.strip()) for x in args.prompt_ids.split(",") if x.strip()]

    result = verify_receipt(
        receipt,
        const_path=args.const,
        const_dict=const_dict,
        device=args.device,
        require_signature=args.require_signature or args.pubkey is not None,
        expected_pubkey_hex=args.pubkey,
        prompt_token_ids=p_ids,
        allow_legacy_pickle=not args.strict_constants,
    )
    print(json.dumps(result, sort_keys=True))
    return 0 if result["verdict"] == Verdict.VERIFIED.value else 1


def _cmd_serve(args):
    from bitexact.serve import run_server

    run_server(args)
    return 0


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] in ("self-check", "record", "compare"):
        from bitexact.repro import main as repro_main
        return repro_main(argv)

    ap = argparse.ArgumentParser(prog="bitexact", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    bd = sub.add_parser("build", help="build safe bitexact.constants.v1 (.safetensors) from a HF checkpoint")
    bd.add_argument("--model", required=True, help="HF directory with config.json and model.safetensors")
    bd.add_argument("--out", required=True, help="output constants path (.safetensors)")
    bd.add_argument("--mode", choices=["exact", "int8"], default="exact")
    bd.add_argument("--device", default="cpu", help="decomposition device ('cpu' or 'cuda')")
    bd.add_argument("--layers", type=int, default=None, help="first N layers only (tests)")

    kg = sub.add_parser("keygen", help="generate an Ed25519 receipt signing keypair")
    kg.add_argument("--out", required=True)

    cv = sub.add_parser("convert", help="convert legacy .pt constants to bitexact.constants.v1 (.safetensors)")
    cv.add_argument("src")
    cv.add_argument("dst")

    vf = sub.add_parser("verify", help="verify a .bxreceipt file (zero-torch --sig-only or single-pass prefill)")
    vf.add_argument("receipt")
    src = vf.add_mutually_exclusive_group(required=True)
    src.add_argument("--sig-only", action="store_true", help="verify schema, Merkle root, and signature only")
    src.add_argument("--const", help="path to constants (.safetensors or .pt)")
    src.add_argument("--synthetic", action="store_true", help="verify against synthetic Llama constants")
    src.add_argument("--synthetic-qwen3", action="store_true", help="verify against synthetic Qwen3 constants")
    vf.add_argument("--device", default="cpu")
    vf.add_argument("--require-signature", action="store_true")
    vf.add_argument("--pubkey", default=None, help="expected 64-hex Ed25519 public key")
    vf.add_argument("--strict-constants", action="store_true", help="disallow legacy pickle .pt constants")
    vf.add_argument("--prompt-ids", help="comma-separated prompt token IDs when prompt is redacted")

    sv = sub.add_parser("serve", help="start OpenAI-compatible verifiable inference HTTP server")
    ssrc = sv.add_mutually_exclusive_group(required=True)
    ssrc.add_argument("--const", help="path to constants (.safetensors or .pt)")
    ssrc.add_argument("--synthetic", action="store_true")
    ssrc.add_argument("--synthetic-qwen3", action="store_true")
    sv.add_argument("--tokenizer", default=None, help="HF tokenizer directory")
    sv.add_argument("--model-id", default=None)
    sv.add_argument("--device", default="cpu")
    sv.add_argument("--signing-key", default=None, help="JSON keypair from `bitexact keygen`")
    sv.add_argument("--api-keys", default=None, help="comma-separated id:secret Bearer API keys")
    sv.add_argument("--usage-log", default=None, help="optional JSONL metering log path")
    sv.add_argument("--cors-origins", default=None, help="comma-separated CORS origins (e.g. *)")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)

    # Also register repro commands in --help output.
    sub.add_parser("self-check", help="CPU arithmetic checks; no GPU, weights or network")
    sub.add_parser("record", help="record identity report and check schedule invariance")
    sub.add_parser("compare", help="compare compatible identity reports")

    args = ap.parse_args(argv)
    try:
        if args.command == "build":
            return _cmd_build(args)
        if args.command == "keygen":
            return _cmd_keygen(args)
        if args.command == "convert":
            return _cmd_convert(args)
        if args.command == "verify":
            return _cmd_verify(args)
        if args.command == "serve":
            return _cmd_serve(args)
        raise ValueError(f"unknown command: {args.command}")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, OverflowError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
