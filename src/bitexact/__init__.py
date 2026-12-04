"""bitexact: bit-reproducible verifiable LLM inference with integer arithmetic.

  bitexact.exact        the engine: original bf16 weights, int64 fixed-point activations, exact limb GEMMs
  bitexact.constants_io safe Safetensors + JSON constants (bitexact.constants.v1)
  bitexact.receipt      zero-torch cryptographic execution receipts (bitexact.receipt.v1)
  bitexact.verify       single-pass teacher-forced prefill verification
  bitexact.repro        identity reports: self-check, record, compare
  bitexact.synthetic    platform-independent synthetic checkpoints for weight-free whole-model checks
  bitexact.vllm_plugin  the integer engines inside vLLM (optional extra)
  bitexact.int8         int8 weights: faster, but a quantized (different) model
"""

import importlib

__version__ = "0.1.0"
__all__ = ["generate", "load", "logits_sha"]


def __getattr__(name):
    if name in __all__:
        mod = importlib.import_module("bitexact.generate")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
