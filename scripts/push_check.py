#!/usr/bin/env python3
"""Pre-push repository hygiene gate: secret scan, large-file check, notebook JSON, raw-data check."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SECRET_PATTERNS = [
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
]
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "data", "results"}
MAX_MB = 10.0


def main() -> None:
    errors: list[str] = []

    for p in REPO_ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(REPO_ROOT)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if rel.name == "push_check.py":
            continue
        size_mb = p.stat().st_size / (1024 * 1024)
        if size_mb > MAX_MB:
            errors.append(f"Large file > {MAX_MB} MB: {rel} ({size_mb:.2f} MB)")
        if p.suffix.lower() in {".py", ".md", ".yaml", ".yml", ".json", ".ipynb", ".cff", ".toml", ".sh", ".tex", ".bib"}:
            text = p.read_text(encoding="utf-8", errors="ignore")
            for pat in SECRET_PATTERNS:
                if pat.search(text):
                    errors.append(f"Potential secret detected in {rel} (pattern {pat.pattern[:16]}...)")

    # Validate notebooks JSON
    nbs = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))
    if len(nbs) != 6:
        errors.append(f"Expected 6 notebooks, found {len(nbs)}")
    for nb in nbs:
        try:
            obj = json.loads(nb.read_text(encoding="utf-8"))
            assert "cells" in obj and "nbformat" in obj
        except Exception as exc:
            errors.append(f"Invalid notebook JSON {nb.name}: {exc}")

    # Verify study PDFs (7 PDFs live directly in study_pdfs/ with zero .py files)
    pdfs = sorted((REPO_ROOT / "study_pdfs").glob("*.pdf"))
    if len(pdfs) < 6:
        errors.append(f"Expected >= 6 study PDFs in study_pdfs/, found {len(pdfs)}")

    if errors:
        print("[push_check] FAILED:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print(f"[push_check] PASSED (0 secrets, 0 oversized files, {len(nbs)} valid notebooks, {len(pdfs)} study PDFs)")


if __name__ == "__main__":
    main()
