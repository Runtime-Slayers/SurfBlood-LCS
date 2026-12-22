"""Configuration loader for SurfBlood-LCS."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
RESULTS_DIR = REPO_ROOT / "results"
DATA_DIR = REPO_ROOT / "data"


def load_yaml(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / name
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_results_dirs() -> dict[str, Path]:
    subdirs = [
        "figures",
        "animations",
        "tables",
        "models_smoke",
        "cad",
        "emag",
        "study_pdfs",
        "logs",
        "data",
        "poster",
    ]
    out: dict[str, Path] = {}
    for s in subdirs:
        p = RESULTS_DIR / s
        p.mkdir(parents=True, exist_ok=True)
        out[s] = p
    return out
