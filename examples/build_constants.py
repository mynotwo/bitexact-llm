"""Build an engine's integer constants from a HF Llama, Qwen2.5, or Qwen3 checkpoint.

  bitexact build --model PATH/Qwen3-8B --out exact_const.safetensors --device cuda
  python examples/build_constants.py --model PATH/Llama-3.2-1B --mode exact --out exact_const.safetensors

The printed sha256 identifies the integer model; files built from the same checkpoint on different
machines or devices should print the same value.
"""

import argparse
import json

from bitexact.constants_io import build_constants


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF directory with config.json and model.safetensors")
    ap.add_argument("--mode", choices=["exact", "int8"], default="exact")
    ap.add_argument("--out", required=True, help="output .safetensors constants path")
    ap.add_argument("--device", default="cpu", help="decomposition device ('cpu' or 'cuda')")
    ap.add_argument("--layers", type=int, default=None, help="first N layers only (tests)")
    a = ap.parse_args()
    _, info = build_constants(a.model, a.out, mode=a.mode, n_layers=a.layers, device=a.device)
    print(json.dumps(info, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
