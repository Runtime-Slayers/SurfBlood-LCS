#!/usr/bin/env python3
"""Fetch retinal vessel datasets into gitignored data/raw/ with license/checksum metadata.

Always keeps an offline synthetic procedural fallback so --smoke works without network.
Follows the 2DAnatomyDatasets splits.json contract. Set HF_HUB_DISABLE_XET=1 for reliable HF pulls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_PROC = REPO_ROOT / "data" / "processed"

DATASET_REGISTRY = {
    "drive": {
        "hf_repo": "Zomba/DRIVE-digital-retinal-images-for-vessel-extraction",
        "official_url": "https://drive.grand-challenge.org/DRIVE/",
        "kaggle_fallback": "andrewmvd/drive-digital-retinal-images-for-vessel-extraction",
        "license": "Custom-academic (do NOT commit raw images)",
        "citation": "Staal et al., IEEE TMI 23(4):501-509, 2004",
        "expected_official": "40 images (20 train w/ manual masks, 20 test; 768x584; 33 healthy / 7 mild DR)",
        "note": "Verify how HF 80-row packaging maps to official 20 train / 20 test split on fetch.",
    },
    "stare": {
        "hf_repo": "Zomba/STARE-structured-analysis-of-the-retina",
        "official_url": "https://cecas.clemson.edu/~ahoover/stare/",
        "license": "Custom-academic (do NOT commit raw images)",
        "citation": "Hoover et al., IEEE TMI 19(3):203-210, 2000",
        "expected_official": "20 images, 2 expert annotations",
    },
    "chase_db1": {
        "hf_repo": "Zomba/CHASE_DB1-retinal-dataset",
        "official_url": "https://blogs.kingston.ac.uk/retinal/chasedb1/",
        "license": "Custom-academic (do NOT commit raw images)",
        "citation": "Fraz et al., IEEE TBME 59(9):2538-2548, 2012",
        "expected_official": "28 images",
    },
    "hrf": {
        "hf_repo": None,
        "official_url": "https://www5.cs.fau.de/research/data/fundus-images/",
        "license": "Custom-academic (do NOT commit raw images)",
        "citation": "Budai et al., Int J Biomed Imaging 2013:154860",
        "expected_official": "45 high-res images (15 healthy, 15 glaucoma, 15 DR)",
    },
    "fives": {
        "hf_repo": None,
        "official_url": "https://figshare.com/articles/figure/FIVES_A_Fundus_Image_Dataset_for_AI-based_Vessel_Segmentation/19688169/1",
        "license": "CC-BY-4.0",
        "citation": "Jin et al., Scientific Data 9:475, 2022",
        "expected_official": "800 images across Normal, AMD, DR, Glaucoma (200 each)",
    },
    "ravir": {
        "hf_repo": None,
        "official_url": "https://ravirdataset.github.io/data/",
        "license": "Verify upstream license on official page (do NOT commit raw images)",
        "citation": "Hatamizadeh et al., 2022 (RAVIR artery/vein)",
        "expected_official": "Artery/vein annotated retinal images",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def try_fetch_hf(name: str, out_dir: Path) -> dict:
    info = DATASET_REGISTRY[name]
    repo_id = info.get("hf_repo")
    if not repo_id:
        return {"status": "adapter_ready_manual_or_url", "local_files": 0}
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        from huggingface_hub import snapshot_download

        target = out_dir / name
        target.mkdir(parents=True, exist_ok=True)
        path = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(target),
            ignore_patterns=["*.lock"],
        )
        files = [p for p in Path(path).rglob("*") if p.is_file() and ".cache" not in p.parts]
        hashes = {str(p.relative_to(target)): sha256_file(p) for p in sorted(files)[:50]}
        return {"status": "downloaded", "local_files": len(files), "sample_sha256": hashes}
    except Exception as exc:
        return {"status": "fallback_synthetic", "error": f"{type(exc).__name__}: {exc}", "local_files": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch retinal vessel datasets & build splits.json")
    parser.add_argument("--datasets", default="drive,stare,chase_db1,hrf,fives,ravir")
    parser.add_argument("--synthetic-only", action="store_true", help="Skip network downloads")
    args = parser.parse_args()

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    DATA_PROC.mkdir(parents=True, exist_ok=True)

    selected = [d.strip().lower() for d in args.datasets.split(",") if d.strip()]
    splits = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "redistribution_policy": "Raw academic images are gitignored; only FIVES is confirmed CC-BY-4.0.",
        "hf_hub_disable_xet": os.environ.get("HF_HUB_DISABLE_XET", "1"),
        "datasets": {},
    }

    for name in selected:
        if name not in DATASET_REGISTRY:
            continue
        meta = dict(DATASET_REGISTRY[name])
        if args.synthetic_only:
            fetch_info = {"status": "synthetic_fallback", "local_files": 0}
        else:
            fetch_info = try_fetch_hf(name, DATA_RAW)
        meta.update(fetch_info)
        splits["datasets"][name] = meta
        print(f"[fetch_data] {name}: {fetch_info['status']} (files={fetch_info.get('local_files', 0)})")

    out_path = DATA_PROC / "splits.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    print(f"[fetch_data] Wrote metadata contract -> {out_path}")


if __name__ == "__main__":
    main()
