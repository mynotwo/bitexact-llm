"""Mechanized bit-exactness receipt, module boundary, and .trae exclusion contracts for bitexact-llm."""
from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_zero_trae_boilerplate() -> None:
    trae = [p for p in REPO_ROOT.rglob(".trae*") if ".git" not in p.parts]
    assert trae == [], f"Forbidden .trae boilerplate: {trae}"


def test_bitexact_core_package_and_exact_kernels_exist() -> None:
    src = REPO_ROOT / "src" / "bitexact"
    required = (
        "__init__.py",
        "cli.py",
        "generate.py",
        "exact/__init__.py",
        "exact/model.py",
        "exact/ops.py",
        "exact/wmm.py",
    )
    for rel in required:
        p = src / rel
        assert p.is_file(), f"Missing bitexact module: {rel}"
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))


def test_proofs_and_empirical_results_preserved() -> None:
    assert (REPO_ROOT / "docs" / "proofs" / "proof_bitexact.md").is_file()
    assert (REPO_ROOT / "docs" / "RESULTS.md").is_file()
    assert (REPO_ROOT / "tests" / "test_receipt_verify.py").is_file()
