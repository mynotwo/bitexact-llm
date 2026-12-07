"""Unified BitExact CLI: build, keygen, verify, convert, serve, audit, bisect, self-check, record, compare."""

import argparse
import json
import os
import sys
from pathlib import Path


def _parse_int_list(raw):
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _load_const_source(args, *, allow_legacy_pickle=True):
    if getattr(args, "synthetic", False):
        from bitexact import synthetic
        return synthetic.constants(), None
    if getattr(args, "synthetic_qwen3", False):
        from bitexact import synthetic
        return synthetic.qwen3_constants(), None
    from bitexact.constants_io import load_constants

    const_dict, _ = load_constants(args.const, allow_legacy_pickle=allow_legacy_pickle)
    return const_dict, args.const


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


def _cmd_verify(args):
    from bitexact.receipt import read_receipt, verify_receipt_crypto

    receipt = read_receipt(args.receipt)
    if args.sig_only:
        result = verify_receipt_crypto(receipt, expected_pubkey_hex=args.pubkey)
        print(json.dumps(result, sort_keys=True))
        return 0 if result["verdict"] == "SIGNATURE_VALID" else 1

    from bitexact.verify import Verdict, verify_receipt

    const_dict = None
    if args.synthetic or args.synthetic_qwen3:
        const_dict, _ = _load_const_source(args)

    p_ids = _parse_int_list(args.prompt_ids) if args.prompt_ids else None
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


def _cmd_audit(args):
    from bitexact.ledger import ReceiptLedger, read_audit_bundle, verify_audit_bundle, write_audit_bundle

    if args.audit_command == "export":
        priv_hex = None
        if args.signing_key:
            priv_hex = json.loads(Path(args.signing_key).read_text(encoding="utf-8"))["private_key_hex"]
        ledger = ReceiptLedger(args.ledger)
        try:
            bundle = ledger.export_audit_bundle(
                priv_hex=priv_hex,
                profile=args.profile,
                model_id=args.model_id,
                key_id=args.key_id,
                session_id=args.session_id,
                since=args.since,
                until=args.until,
            )
        finally:
            ledger.close()
        write_audit_bundle(args.out, bundle, overwrite=True)
        print(
            json.dumps(
                {"out": str(args.out), "chain": bundle["chain"], "profile": bundle["profile"]},
                sort_keys=True,
            )
        )
        return 0

    if args.audit_command == "verify":
        bundle = read_audit_bundle(args.bundle)
        crypto_res = verify_audit_bundle(
            bundle,
            expected_pubkey_hex=args.pubkey,
            require_signature=args.require_signature,
        )
        if crypto_res["verdict"] != "BUNDLE_VALID" or args.sig_only:
            print(json.dumps(crypto_res, sort_keys=True))
            return 0 if crypto_res["verdict"] == "BUNDLE_VALID" else 1

        from bitexact import load
        from bitexact.verify import Verdict, verify_receipt

        const_dict, _ = _load_const_source(args, allow_legacy_pickle=not args.strict_constants)
        engine = load(const_dict, args.device)
        entries = bundle["entries"] if args.sample is None else bundle["entries"][: args.sample]
        checked = 0
        for entry in entries:
            vres = verify_receipt(
                entry["receipt"],
                model=engine,
                require_signature=args.require_signature or args.pubkey is not None,
                expected_pubkey_hex=args.pubkey,
            )
            if vres["verdict"] != Verdict.VERIFIED.value:
                out = {
                    "verdict": vres["verdict"],
                    "failed_seq": entry["seq"],
                    "detail": vres.get("detail"),
                    "checked": checked,
                }
                print(json.dumps(out, sort_keys=True))
                return 1
            checked += 1
        out = {**crypto_res, "verdict": "BUNDLE_MATHEMATICALLY_VERIFIED", "replayed": checked}
        print(json.dumps(out, sort_keys=True))
        return 0

    raise ValueError(f"unknown audit command: {args.audit_command}")


def _cmd_bisect(args):
    from bitexact.bisect import arbitrate_dispute, bisect_traces, compute_layer_trace, read_trace, write_trace

    if args.bisect_command == "compare":
        res = bisect_traces(read_trace(args.prover), read_trace(args.challenger))
        print(json.dumps(res, sort_keys=True))
        return 0 if res["status"] == "AGREE" else 1

    from bitexact import load

    const_dict, _ = _load_const_source(args)
    engine = load(const_dict, args.device)
    tokens = _parse_int_list(args.tokens)

    if args.bisect_command == "trace":
        priv_hex = None
        if args.signing_key:
            priv_hex = json.loads(Path(args.signing_key).read_text(encoding="utf-8"))["private_key_hex"]
        trace = compute_layer_trace(engine, tokens, target_pos=args.target_pos, priv_hex=priv_hex)
        write_trace(args.out, trace, overwrite=True)
        print(
            json.dumps(
                {"out": str(args.out), "n_layers": trace["n_layers"], "state_hashes": len(trace["state_hashes"])},
                sort_keys=True,
            )
        )
        return 0

    if args.bisect_command == "arbitrate":
        res = arbitrate_dispute(engine, read_trace(args.prover), read_trace(args.challenger), tokens)
        print(json.dumps(res, sort_keys=True))
        return 0

    raise ValueError(f"unknown bisect command: {args.bisect_command}")


def _add_model_source_args(parser):
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--const", help="path to constants (.safetensors or .pt)")
    src.add_argument("--synthetic", action="store_true", help="use synthetic Llama constants")
    src.add_argument("--synthetic-qwen3", action="store_true", help="use synthetic Qwen3 constants")
    return src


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
    vf_src = _add_model_source_args(vf)
    vf_src.add_argument("--sig-only", action="store_true", help="verify schema, Merkle root, and signature only")
    vf.add_argument("--device", default="cpu")
    vf.add_argument("--require-signature", action="store_true")
    vf.add_argument("--pubkey", default=None, help="expected 64-hex Ed25519 public key")
    vf.add_argument("--strict-constants", action="store_true", help="disallow legacy pickle .pt constants")
    vf.add_argument("--prompt-ids", help="comma-separated prompt token IDs when prompt is redacted")

    sv = sub.add_parser("serve", help="start OpenAI-compatible verifiable inference HTTP server")
    _add_model_source_args(sv)
    sv.add_argument("--tokenizer", default=None, help="HF tokenizer directory")
    sv.add_argument("--model-id", default=None)
    sv.add_argument("--device", default="cpu")
    sv.add_argument("--signing-key", default=None, help="JSON keypair from `bitexact keygen`")
    sv.add_argument("--api-keys", default=None, help="comma-separated id:secret Bearer API keys")
    sv.add_argument("--usage-log", default=None, help="optional JSONL metering log path")
    sv.add_argument("--ledger", default=None, help="optional SQLite WORM compliance ledger path")
    sv.add_argument("--cors-origins", default=None, help="comma-separated CORS origins (e.g. *)")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)

    au = sub.add_parser("audit", help="export or verify compliance audit bundles from a WORM ledger")
    au_sub = au.add_subparsers(dest="audit_command", required=True)
    au_exp = au_sub.add_parser("export", help="export a signed regulatory audit bundle from WORM SQLite ledger")
    au_exp.add_argument("--ledger", required=True)
    au_exp.add_argument("--out", required=True)
    au_exp.add_argument("--signing-key", default=None)
    au_exp.add_argument(
        "--profile", default="eu-ai-act-art12", choices=["eu-ai-act-art12", "sr-26-2", "hipaa", "general"]
    )
    au_exp.add_argument("--model-id", default=None)
    au_exp.add_argument("--key-id", default=None)
    au_exp.add_argument("--session-id", default=None)
    au_exp.add_argument("--since", default=None)
    au_exp.add_argument("--until", default=None)

    au_ver = au_sub.add_parser("verify", help="verify an exported audit bundle (chain, signatures, and replay)")
    au_ver.add_argument("bundle")
    au_src = _add_model_source_args(au_ver)
    au_src.add_argument("--sig-only", action="store_true", help="zero-torch verification of bundle chain & signatures")
    au_ver.add_argument("--device", default="cpu")
    au_ver.add_argument("--require-signature", action="store_true")
    au_ver.add_argument("--pubkey", default=None)
    au_ver.add_argument("--strict-constants", action="store_true")
    au_ver.add_argument("--sample", type=int, default=None, help="replay only first N entries on engine")

    bs = sub.add_parser("bisect", help="per-layer state commitment traces & single-layer dispute arbitration")
    bs_sub = bs.add_subparsers(dest="bisect_command", required=True)
    bs_tr = bs_sub.add_parser("trace", help="compute signed per-layer residual hashes for a token sequence")
    _add_model_source_args(bs_tr)
    bs_tr.add_argument("--tokens", required=True, help="comma-separated token IDs")
    bs_tr.add_argument("--out", required=True)
    bs_tr.add_argument("--target-pos", type=int, default=-1)
    bs_tr.add_argument("--device", default="cpu")
    bs_tr.add_argument("--signing-key", default=None)

    bs_cmp = bs_sub.add_parser("compare", help="binary-search two traces for the first divergent layer (zero torch)")
    bs_cmp.add_argument("prover")
    bs_cmp.add_argument("challenger")

    bs_arb = bs_sub.add_parser("arbitrate", help="bisect two traces and arbitrate the divergent layer on engine")
    _add_model_source_args(bs_arb)
    bs_arb.add_argument("--prover", required=True)
    bs_arb.add_argument("--challenger", required=True)
    bs_arb.add_argument("--tokens", required=True)
    bs_arb.add_argument("--device", default="cpu")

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
        if args.command == "audit":
            return _cmd_audit(args)
        if args.command == "bisect":
            return _cmd_bisect(args)
        raise ValueError(f"unknown command: {args.command}")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, OverflowError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
