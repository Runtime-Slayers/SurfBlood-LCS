#!/usr/bin/env python3
"""Generate all 6 standalone Google Colab GPU notebooks (00_ through 05_) as valid nbformat v4 JSON."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_DIR = REPO_ROOT / "notebooks"


def _code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


def _md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def _make_nb(cells: list[dict]) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


HEADER = """# Universal SurfBlood-LCS Colab Bootstrap (Drive Auto-Resume + GPU Detect)
import os, torch
SMOKE_TEST = False  # Set True for fast sanity verification
USE_GPU = "auto"
DEVICE = "cuda" if (USE_GPU == "auto" and torch.cuda.is_available()) else "cpu"
os.environ["HF_HUB_DISABLE_XET"] = "1"
print(f"DEVICE={DEVICE} | SMOKE_TEST={SMOKE_TEST}")

try:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK_DIR = "/content/drive/MyDrive/SurfBlood-LCS"
except Exception:
    WORK_DIR = os.getcwd()
os.makedirs(WORK_DIR, exist_ok=True)
print("WORK_DIR:", WORK_DIR)
"""

SPECS = [
    (
        "00_setup_and_fetch_data.ipynb",
        "# 00 — Setup & Fetch Retinal Datasets\nInstall pinned deps, verify NumbaCS/Magpylib, and fetch DRIVE/STARE/CHASE_DB1 from Hugging Face with `HF_HUB_DISABLE_XET=1`.",
        """!pip install -q numpy scipy pandas pyarrow pyyaml tqdm gymnasium stable-baselines3 torch scikit-image networkx matplotlib plotly pillow reportlab streamlit magpylib numbacs huggingface_hub
!pip install -q -e . || true
!python scripts/fetch_data.py --datasets drive,stare,chase_db1,hrf,fives,ravir
""",
    ),
    (
        "01_lcs_ftle_cftle_lab.ipynb",
        "# 01 — LCS, FTLE, Elliptic (LAVD/TRA) & Phase-Space Barriers\nProduces OUT-01 through OUT-17 at high grid resolution.",
        """from microrl_lcs.config import ensure_results_dirs
from microrl_lcs.viz import generate_out01_to_out17
dirs = ensure_results_dirs()
nx, ny = (41, 21) if SMOKE_TEST else (201, 101)
dpi = 130 if SMOKE_TEST else 300
cache = generate_out01_to_out17(dirs, nx=nx, ny=ny, dpi=dpi)
print("Completed OUT-01..OUT-17 at", nx, "x", ny)
""",
    ),
    (
        "02_train_rl_baselines_and_ablations.ipynb",
        "# 02 — Multi-Seed RL Training (PPO / SAC / TD3 / V-RACER Proxy) & Ablations\nOffloads full 10-seed PhD training with Google Drive checkpointing.",
        """import os
from microrl_lcs.envs import DoubleGyreEnv
from microrl_lcs.agents import train_sb3_agent

SEEDS = [42] if SMOKE_TEST else list(range(10))
TOTAL_STEPS = 5000 if SMOKE_TEST else 250000
ckpt_dir = os.path.join(WORK_DIR, "checkpoints")
os.makedirs(ckpt_dir, exist_ok=True)

for algo in ["ppo", "sac", "td3", "vracer_proxy"]:
    for seed in SEEDS:
        out_zip = os.path.join(ckpt_dir, f"{algo}_seed{seed}.zip")
        if os.path.exists(out_zip):
            print("RESUME skip:", out_zip)
            continue
        env = DoubleGyreEnv(obs_mode="ftle_oracle", constant_throttle=1.0 if algo == "vracer_proxy" else None, seed=seed)
        model, hist = train_sb3_agent("ppo" if algo == "vracer_proxy" else algo, env, total_timesteps=TOTAL_STEPS, seed=seed, save_path=out_zip)
        print(f"Saved {out_zip} (episodes={len(hist['rewards'])})")
""",
    ),
    (
        "03_cftle_eval_pareto_generalization.ipynb",
        "# 03 — cFTLE Sweeps, Pareto Frontier, Noise 0x-30x & Zero-Shot Cohort Eval\nProduces OUT-26 through OUT-43 and OUT-53 through OUT-56.",
        """from microrl_lcs.config import ensure_results_dirs
from microrl_lcs.viz import generate_out01_to_out17, generate_out18_to_out60
dirs = ensure_results_dirs()
nx, ny = (41, 21) if SMOKE_TEST else (161, 81)
eval_eps = 5 if SMOKE_TEST else 200
ts = 2000 if SMOKE_TEST else 100000
cache = generate_out01_to_out17(dirs, nx=nx, ny=ny, dpi=130 if SMOKE_TEST else 300)
out = generate_out18_to_out60(dirs, cache, rl_timesteps=ts, eval_episodes=eval_eps, dpi=130 if SMOKE_TEST else 300)
print(out["master_df"])
""",
    ),
    (
        "04_cad_magpylib_safety.ipynb",
        "# 04 — Blender-Free CAD (`build123d`), Magpylib 3D Fields & FDA/ICNIRP Safety Audit\nProduces OUT-44 through OUT-52 and OUT-59.",
        """!pip install -q build123d magpylib || true
from microrl_lcs.config import ensure_results_dirs
from microrl_lcs.cad import build_cad01_abf, build_cad02_bifurcation_chip, build_cad03_retinal_phantom, build_cad04_coil_rig, generate_gmsh_quality_report
from microrl_lcs.emag_safety import compute_dbdt_audit, simulate_helmholtz_octomag_magpylib

dirs = ensure_results_dirs()
for fn in [build_cad01_abf, build_cad02_bifurcation_chip, build_cad03_retinal_phantom, build_cad04_coil_rig]:
    print(fn(dirs["cad"]))
print("Mesh QA:", {k: v for k, v in generate_gmsh_quality_report(dirs["cad"]).items() if not k.endswith("_array")})
print("Magpylib:", {k: v for k, v in simulate_helmholtz_octomag_magpylib().items() if isinstance(v, (int, float, str))})
print("dB/dt continuous 4mT/1kHz:", compute_dbdt_audit(4.0, 1000.0, 1.0, "continuous", 1.0))
""",
    ),
    (
        "05_build_study_pdfs_and_poster.ipynb",
        "# 05 — Build 6-Volume Team Study PDFs (OUT-57), LaTeX Tables & Hero Poster (OUT-60)",
        """!python study_pdfs/build_pdfs.py
!ls -lh results/study_pdfs/ results/poster/
""",
    ),
]


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    for name, md_intro, code_body in SPECS:
        nb = _make_nb([_md(md_intro), _code(HEADER), _code(code_body)])
        out = NB_DIR / name
        out.write_text(json.dumps(nb, indent=2), encoding="utf-8")
        # Validate parse
        json.loads(out.read_text(encoding="utf-8"))
        print(f"[build_notebooks] Wrote & validated {out.name}")


if __name__ == "__main__":
    main()
