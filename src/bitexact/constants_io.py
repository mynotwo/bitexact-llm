"""Safe Safetensors + JSON constants I/O (bitexact.constants.v1), with legacy .pt fallback."""

import json
import os
import struct
from pathlib import Path

SCHEMA = "bitexact.constants.v1"


def _expected_digest(c):
    if "lm.limbs" in c:
        from bitexact.exact.consts import sha256
        return sha256(c)
    from bitexact.int8.consts import sha256
    return sha256(c)


def is_safetensors_file(path):
    p = Path(path)
    if p.suffix.lower() == ".safetensors":
        return True
    if not p.is_file():
        return False
    with open(p, "rb") as f:
        hdr = f.read(8)
        if len(hdr) < 8:
            return False
        n = struct.unpack("<Q", hdr)[0]
        if not 2 <= n <= 64 * 1024 * 1024:
            return False
        head = f.read(1)
        return head == b"{"


def save_constants(c, path):
    """Write constants dict `c` as a single Safetensors file with a JSON manifest in metadata."""
    import torch
    from safetensors.torch import save_file

    tensors = {}
    meta = {}
    for k, v in c.items():
        if torch.is_tensor(v):
            tensors[k] = v.detach().cpu().contiguous()
        else:
            meta[k] = v
    metadata = {
        "bitexact_schema": SCHEMA,
        "bitexact_manifest": json.dumps(meta, sort_keys=True, separators=(",", ":")),
    }
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(dst), metadata=metadata)
    return str(dst)


def read_constants_manifest(path):
    """Read only the JSON manifest + schema metadata from a bitexact.constants.v1 file (no tensor load)."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        md = f.metadata() or {}
    if md.get("bitexact_schema") != SCHEMA or "bitexact_manifest" not in md:
        raise ValueError(f"not a valid {SCHEMA} file: {path}")
    manifest = json.loads(md["bitexact_manifest"])
    manifest["constants_schema"] = SCHEMA
    return manifest


def load_constants(path, allow_legacy_pickle=True, verify_digest=True):
    """Load constants from bitexact.constants.v1 (.safetensors) or legacy pickle (.pt)."""
    p = Path(path)
    if is_safetensors_file(p):
        from safetensors import safe_open

        with safe_open(str(p), framework="pt", device="cpu") as f:
            md = f.metadata() or {}
            if md.get("bitexact_schema") != SCHEMA or "bitexact_manifest" not in md:
                raise ValueError(f"invalid constants schema in {path}")
            c = json.loads(md["bitexact_manifest"])
            for k in f.keys():
                c[k] = f.get_tensor(k)
        schema = SCHEMA
    else:
        if not allow_legacy_pickle:
            raise ValueError(f"legacy pickle constants are disabled; convert {path} to .safetensors first")
        import torch

        c = torch.load(str(p), map_location="cpu", weights_only=False)
        schema = "legacy-pt"

    if verify_digest:
        expected = _expected_digest(c)
        if c.get("sha256") != expected:
            raise ValueError("constants digest does not match its stored identity")
    return c, schema


def convert_pt_to_safetensors(src_pt, dst_safetensors):
    """Convert a legacy .pt constants file to bitexact.constants.v1 and verify exact round-trip."""
    import torch

    if os.path.abspath(str(src_pt)) == os.path.abspath(str(dst_safetensors)):
        raise ValueError("source and destination paths must be distinct")
    c, _ = load_constants(src_pt, allow_legacy_pickle=True, verify_digest=True)
    save_constants(c, dst_safetensors)
    reloaded, schema = load_constants(dst_safetensors, allow_legacy_pickle=False, verify_digest=True)
    if schema != SCHEMA or reloaded.get("sha256") != c.get("sha256"):
        raise ValueError("converted constants failed digest verification")
    for k, v in c.items():
        if torch.is_tensor(v):
            if k not in reloaded or not torch.equal(v.cpu(), reloaded[k].cpu()):
                raise ValueError(f"converted tensor mismatch for key {k}")
        elif reloaded.get(k) != v:
            raise ValueError(f"converted metadata mismatch for key {k}")
    return reloaded["sha256"]


def build_constants(model_dir, out_path=None, *, mode="exact", n_layers=None, device="cpu"):
    """Build constants dict from a HF checkpoint and optionally save as bitexact.constants.v1 (.safetensors)."""
    if mode == "exact":
        from bitexact.exact.consts import build, summary

        c = build(str(model_dir), n_layers=n_layers, device=device)
        info = dict(summary(c))
        if c.get("weights_sha256"):
            info["weights_sha256"] = c["weights_sha256"]
    elif mode == "int8":
        from bitexact.int8.consts import build

        c = build(str(model_dir), n_layers=n_layers)
        info = {"layers": c["n_layers"], "sha256": c["sha256"]}
    else:
        raise ValueError(f"unsupported mode: {mode}")

    info["mode"] = mode
    info["schema"] = SCHEMA
    if out_path is not None:
        dst = Path(out_path)
        if dst.suffix.lower() == ".pt":
            import torch

            dst.parent.mkdir(parents=True, exist_ok=True)
            torch.save(c, dst)
            info["schema"] = "legacy-pt"
        else:
            save_constants(c, dst)
        info["out"] = str(dst)
    return c, info
