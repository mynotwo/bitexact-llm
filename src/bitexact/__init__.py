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

from bitexact.bisect import (  # noqa: E402
    TRACE_SCHEMA,
    arbitrate_dispute,
    bisect_traces,
    compute_layer_trace,
    read_trace,
    write_trace,
)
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
from bitexact.grammar import JsonConstraint, ToolCallConstraint  # noqa: E402
from bitexact.ledger import (  # noqa: E402
    BUNDLE_SCHEMA as AUDIT_BUNDLE_SCHEMA,
)
from bitexact.ledger import (  # noqa: E402
    ReceiptLedger,
    read_audit_bundle,
    verify_audit_bundle,
    write_audit_bundle,
)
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
    "AUDIT_BUNDLE_SCHEMA",
    "CONSTANTS_SCHEMA",
    "RECEIPT_SCHEMA",
    "TRACE_SCHEMA",
    "JsonConstraint",
    "ReceiptLedger",
    "ToolCallConstraint",
    "Verdict",
    "arbitrate_dispute",
    "bisect_traces",
    "build_constants",
    "compute_layer_trace",
    "generate",
    "generate_keypair",
    "generate_with_receipt",
    "iter_generate",
    "load",
    "load_constants",
    "logits_sha",
    "merkle_root",
    "read_audit_bundle",
    "read_constants_manifest",
    "read_receipt",
    "read_trace",
    "receipt_hash",
    "save_constants",
    "sign_receipt",
    "validate_receipt",
    "verify_audit_bundle",
    "verify_receipt",
    "verify_receipt_crypto",
    "verify_signature",
    "write_audit_bundle",
    "write_receipt",
    "write_trace",
]
