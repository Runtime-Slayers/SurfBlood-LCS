# Contributing to SurfBlood-LCS

## Branch & Commit Policy
- Use **Conventional Commits**: `feat:`, `fix:`, `exp:`, `cad:`, `docs:`, `chore:`.
- Do NOT commit raw retinal images (except verify-only metadata), `.env`, tokens, checkpoints (`*.zip`, `*.pt`), or files `>10 MB`.
- Before opening a PR or pushing, run:
  ```bash
  .venv/bin/ruff check src tests scripts app
  .venv/bin/pytest tests/
  .venv/bin/python scripts/push_check.py
  ```
- Tag local fast-run benchmarks `[SMOKE]` until replaced by 10-seed Google Colab evaluations.
