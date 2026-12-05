"""bitexact: cross-hardware bit-identical LLM inference with cryptographic execution receipts.

  bitexact.receipt      zero-torch Ed25519 + RFC 6962 receipt validation & signing
  bitexact.constants_io safe Safetensors + JSON constants (bitexact.constants.v1)
  bitexact.exact        original bf16 weights, int64 fixed-point activations, exact limb GEMMs
  bitexact.verify       single-pass teacher-forced prefill verification
  bitexact.serve        OpenAI-compatible verifiable inference server
  bitexact.repro        identity reports: self-check, record, compare
  bitexact.synthetic    platform-independent synthetic checkpoints for weight-free checks
"""

__version__ = "0.1.0"

from bitexact.constants_io import (  # noqa: E402
    SCHEMA as CONSTANTS_SCHEMA,
)
from bitexact.constants_io import (  # noqa: E402
    build_constants,
    load_constants,
    read_constants_manifest,
    save_constants,
)
from bitexact.generate import generate, iter_generate, load, logits_sha  # noqa: E402
from bitexact.receipt import (  # noqa: E402
    SCHEMA as RECEIPT_SCHEMA,
)
from bitexact.receipt import (  # noqa: E402
    generate_keypair,
    merkle_root,
    read_receipt,
    receipt_hash,
    sign_receipt,
    validate_receipt,
    verify_receipt_crypto,
    verify_signature,
    write_receipt,
)
from bitexact.verify import Verdict, generate_with_receipt, verify_receipt  # noqa: E402

__all__ = [
    "__version__",
    "CONSTANTS_SCHEMA",
    "RECEIPT_SCHEMA",
    "Verdict",
    "build_constants",
    "generate",
    "generate_keypair",
    "generate_with_receipt",
    "iter_generate",
    "load",
    "load_constants",
    "logits_sha",
    "merkle_root",
    "read_constants_manifest",
    "read_receipt",
    "receipt_hash",
    "save_constants",
    "sign_receipt",
    "validate_receipt",
    "verify_receipt",
    "verify_receipt_crypto",
    "verify_signature",
    "write_receipt",
]
