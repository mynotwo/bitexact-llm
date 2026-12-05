"""Multi-model H100 <-> x86 CPU verifiable inference experiment runner (M2)."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch


def _find_snapshot(path_str):
    p = Path(path_str)
    if (p / "config.json").is_file():
        return str(p)
    snaps = sorted((p / "snapshots").glob("*")) if (p / "snapshots").is_dir() else []
    for s in snaps:
        if (s / "config.json").is_file():
            return str(s)
    raise FileNotFoundError(f"cannot find config.json under {path_str}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--const-path", default=None, help="optional path to save/load safetensors constants")
    ap.add_argument("--cpu-verify-tokens", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--skip-fp32", action="store_true")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from bitexact import load
    from bitexact.constants_io import SCHEMA as CONST_SCHEMA
    from bitexact.constants_io import load_constants, read_constants_manifest, save_constants
    from bitexact.exact.consts import FR, build, summary
    from bitexact.receipt import generate_keypair, sign_receipt, verify_signature, write_receipt
    from bitexact.serve import create_app
    from bitexact.verify import Verdict, generate_with_receipt, verify_receipt

    model_dir = _find_snapshot(a.model_dir)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if a.const_path and Path(a.const_path).is_file():
        c, c_schema = load_constants(a.const_path, allow_legacy_pickle=False)
        build_info = {"loaded_cached": True, "sha256": c["sha256"], "layers": c["n_layers"]}
    else:
        c = build(model_dir)
        build_info = summary(c)
        assert build_info["all_same_val"] and build_info["all_same_bits"], f"bit reconstruction failed: {build_info}"
        c_schema = CONST_SCHEMA
        if a.const_path:
            save_constants(c, a.const_path)
            manifest = read_constants_manifest(a.const_path)
            assert manifest["sha256"] == c["sha256"]
    build_sec = round(time.perf_counter() - t0, 2)

    tok = AutoTokenizer.from_pretrained(model_dir)
    prompts_text = [
        "Explain step by step why integer addition is associative while IEEE-754 floating-point addition is not.",
        (
            "Compliance check: Loan application #4821 has debt-to-income 0.48, "
            "credit score 675, verified income. Decision:"
        ),
        "Write a concise Python function to compute the RFC 6962 SHA-256 Merkle root of a list of 32-byte digests.",
    ]
    prompt_ids_list = [tok.encode(p) for p in prompts_text]

    priv_hex, pub_hex = generate_keypair()
    weights_sha = c.get("weights_sha256") or ("0" * 64)
    model_gpu_triton = load(c, "cuda:0", gemm="triton")
    arch = model_gpu_triton.arch

    # 1. Generate receipts on H100 Triton (prompt 0 uses cpu_verify_tokens so same receipt verifies on CPU & GPU)
    receipts = []
    gen_timings_ms = []
    gen_tok_s = []
    for idx, p_ids in enumerate(prompt_ids_list):
        n_tok = a.cpu_verify_tokens if idx == 0 else a.max_new
        torch.cuda.synchronize()
        tg0 = time.perf_counter()
        toks, rec = generate_with_receipt(
            model_gpu_triton,
            p_ids,
            n_tok,
            model_id=a.name,
            arch=arch,
            mode="exact",
            weights_sha256=weights_sha,
            constants_sha256=c["sha256"],
            constants_schema=c_schema,
            tn=7,
            td=10,
            top_k=40,
            top_p_num=9,
            top_p_den=10,
            seed=42 + idx,
            include_row_hashes=True,
            priv_hex=priv_hex,
        )
        torch.cuda.synchronize()
        dt_ms = round((time.perf_counter() - tg0) * 1000, 2)
        gen_timings_ms.append(dt_ms)
        gen_tok_s.append(round(len(toks) / (dt_ms / 1000.0), 2))
        receipts.append((toks, rec))

    write_receipt(out_dir / f"{a.name}.bxreceipt", receipts[0][1], overwrite=True)

    # 2. Cross-backend H100 cuBLAS verification (single-pass prefill)
    model_gpu_cublas = load(c, "cuda:0", gemm="cublas")
    cublas_verdicts = []
    for _, rec in receipts:
        torch.cuda.synchronize()
        vr = verify_receipt(rec, model=model_gpu_cublas, require_signature=True)
        torch.cuda.synchronize()
        assert vr["verdict"] == Verdict.VERIFIED.value, f"cuBLAS verify failed for {a.name}: {vr}"
        cublas_verdicts.append(vr)

    # 3. Tamper rejection checks on H100
    bad_tok = json.loads(json.dumps(receipts[0][1]))
    vocab_sz = int(model_gpu_cublas.emb.shape[0])
    bad_tok["execution"]["token_ids"][-1] = (bad_tok["execution"]["token_ids"][-1] + 1) % vocab_sz
    bad_tok = sign_receipt(bad_tok, priv_hex)
    tamper_tok_verdict = verify_receipt(bad_tok, model=model_gpu_cublas, require_signature=True)["verdict"]
    assert tamper_tok_verdict == Verdict.TOKEN_MISMATCH.value

    bad_sig = json.loads(json.dumps(receipts[0][1]))
    s0 = bad_sig["attestation"]["signature_hex"]
    bad_sig["attestation"]["signature_hex"] = ("f" if s0[0] != "f" else "0") + s0[1:]
    tamper_sig_verdict = verify_receipt(bad_sig, model=model_gpu_cublas, require_signature=True)["verdict"]
    assert tamper_sig_verdict == Verdict.INVALID_SIGNATURE.value

    # 4. Live bitexact serve API roundtrip via FastAPI TestClient on H100
    from fastapi.testclient import TestClient

    const_meta = {
        "cfg": c.get("cfg") or {},
        "arch": arch,
        "mode": "exact",
        "weights_sha256": weights_sha,
        "constants_sha256": c["sha256"],
        "constants_schema": c_schema,
    }
    app = create_app(model_gpu_triton, const_meta=const_meta, tokenizer=tok, model_id=a.name,
                     priv_hex=priv_hex, pub_hex=pub_hex)
    client = TestClient(app)
    srv_resp = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": prompts_text[0]}],
        "max_tokens": 16, "temperature": 0.7, "top_k": 40, "top_p": 0.9, "seed": 7,
    })
    assert srv_resp.status_code == 200
    srv_rec = srv_resp.json()["bitexact_receipt"]
    assert verify_signature(srv_rec)
    srv_ver = client.post("/v1/verify", json={"receipt": srv_rec, "require_signature": True}).json()
    assert srv_ver["verdict"] == Verdict.VERIFIED.value

    # Capture teacher-forced BitExact logits on prompt 0 + generated tokens before freeing GPU models
    p0_seq = prompt_ids_list[0] + receipts[0][0][:-1]
    p0_t = torch.tensor([p0_seq], dtype=torch.long, device="cuda:0")
    pos0 = torch.arange(len(p0_seq), dtype=torch.long, device="cuda:0")[None]
    with torch.no_grad():
        h_exact = model_gpu_triton.forward(p0_t, pos0, model_gpu_triton.new_cache(1, len(p0_seq)))
        lg_exact = (model_gpu_triton.logits(h_exact[0]).double() / float(1 << FR)).cpu()
        model_gpu_triton.check()

    del model_gpu_triton, model_gpu_cublas, app, client
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Cross-architecture x86 CPU verification of the exact H100 receipt!
    model_cpu = load(c, "cpu", cpu_lazy=True)
    cpu_vr = verify_receipt(receipts[0][1], model=model_cpu, require_signature=True)
    assert cpu_vr["verdict"] == Verdict.VERIFIED.value, f"CPU verify failed for {a.name}: {cpu_vr}"
    del model_cpu
    gc.collect()

    # 6. FP32 vs BF16 vs BitExact numerical agreement (teacher-forced on p0_seq)
    acc = {}
    if not a.skip_fp32:
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.no_grad():
                m_fp32 = AutoModelForCausalLM.from_pretrained(
                    model_dir, torch_dtype=torch.float32, attn_implementation="eager"
                ).to("cuda:0").eval()
                lg_fp32 = m_fp32(p0_t).logits[0].double().cpu()
                del m_fp32
                gc.collect()
                torch.cuda.empty_cache()

                m_bf16 = AutoModelForCausalLM.from_pretrained(
                    model_dir, torch_dtype=torch.bfloat16, attn_implementation="eager"
                ).to("cuda:0").eval()
                lg_bf16 = m_bf16(p0_t).logits[0].double().cpu()
                del m_bf16
                gc.collect()
                torch.cuda.empty_cache()

            ex_diff = (lg_exact - lg_fp32).abs()
            bf_diff = (lg_bf16 - lg_fp32).abs()
            fp32_top1 = lg_fp32.argmax(-1)
            acc = {
                "positions_checked": int(lg_fp32.shape[0]),
                "exact_vs_fp32_mean_abs": float(ex_diff.mean()),
                "exact_vs_fp32_max_abs": float(ex_diff.max()),
                "exact_vs_fp32_top1_agree": float((lg_exact.argmax(-1) == fp32_top1).float().mean()),
                "bf16_vs_fp32_mean_abs": float(bf_diff.mean()),
                "bf16_vs_fp32_max_abs": float(bf_diff.max()),
                "bf16_vs_fp32_top1_agree": float((lg_bf16.argmax(-1) == fp32_top1).float().mean()),
            }
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    report = {
        "name": a.name,
        "arch": arch,
        "n_layers": int(c["n_layers"]),
        "dims": {
            "H": int(c["cfg"].get("num_attention_heads")),
            "HKV": int(c["cfg"].get("num_key_value_heads")),
            "HD": int(c["cfg"].get("head_dim") or c["cfg"]["hidden_size"] // c["cfg"]["num_attention_heads"]),
            "D": int(c["cfg"]["hidden_size"]),
            "FF": int(c["cfg"]["intermediate_size"]),
            "V": int(c["cfg"]["vocab_size"]),
        },
        "gpu": torch.cuda.get_device_name(0),
        "weights_sha256": weights_sha,
        "constants_sha256": c["sha256"],
        "build_sec": build_sec,
        "build_info": build_info,
        "gen_prompt0_tokens": len(receipts[0][0]),
        "gen_timings_ms": gen_timings_ms,
        "gen_tok_s": gen_tok_s,
        "gpu_cublas_verify": cublas_verdicts,
        "cpu_verify": cpu_vr,
        "tamper_token_verdict": tamper_tok_verdict,
        "tamper_sig_verdict": tamper_sig_verdict,
        "serve_verify": srv_ver,
        "accuracy_vs_fp32": acc,
        "receipt_bytes": len(json.dumps(receipts[0][1]).encode("utf-8")),
        "sample_prompt0_text": tok.decode(receipts[0][0], skip_special_tokens=True),
    }
    (out_dir / f"{a.name}.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"DONE {a.name}: arch={arch} cpu_verify={cpu_vr['verdict']} ({cpu_vr['elapsed_ms']} ms) "
          f"cublas_verify={cublas_verdicts[0]['elapsed_ms']} ms acc={acc}", flush=True)


if __name__ == "__main__":
    main()
