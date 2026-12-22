# SurfBlood-LCS — Workspace Rules

Project: **SurfBlood-LCS** (Surfing Bloodstream "Space Highways" for Low-Energy Microrobot Drug Delivery).

## Core Architecture & Engineering Standards
- **Python**: `>=3.11` (3.12 recommended), managed with `uv`. Source lives in `src/microrl_lcs/`.
- **NO Blender anywhere**: Pure Python OpenCASCADE BREP CAD-as-code (`build123d` / `build123d-mcp`), `cadgmsh` (optional), and `magpylib>=6.3` for electromagnetics.
- **Strict honesty / zero fabrication**: Never invent citations, metrics, or missing paper values. Mark unextracted primary-paper values as `TODO_VERIFY_FROM_PDF`. Label local fast-run metrics as `[SMOKE]` until replaced by full Colab multi-seed runs.
- **Offline-first smoke execution**: Every script must support `--smoke` (small grid, 2k–5k RL steps, 1 seed, synthetic retinal fallback graph if raw datasets are absent). Offload multi-seed PhD sweeps to `notebooks/00_*.ipynb`–`05_*.ipynb` on Google Colab.
- **Token & log hygiene**: Redirect verbose command/training output to `results/logs/*.log`; inspect tails or compact JSON summaries only. Update `docs/PROJECT_STATE.md` (<= 3 KB) after each milestone.
- **Modular rules**: Domain details live in `.agents/rules/` (`rl_physics.md`, `cad_emag.md`, `outputs_stats.md`, `git_readme.md`). Reusable SOPs live in `.agents/skills/*/SKILL.md` (never use deprecated `.agents/workflows/`).

## Non-Negotiable Data & Secret Hygiene
- Do NOT commit raw retinal datasets (only FIVES is confirmed CC-BY-4.0), `.env`, `HF_TOKEN`, GitHub tokens, large checkpoints (`*.zip`, `*.pt`), or large raw dumps (`>10 MB`).
- Raw images go under gitignored `data/raw/`; `scripts/fetch_data.py` tracks metadata, checksums, and licenses in `splits.json`.

## Verification Gates
- `ruff check src tests scripts app`
- `pytest tests/`
- `python scripts/run_smoke.py`
- `python scripts/push_check.py` before any `git push`.
