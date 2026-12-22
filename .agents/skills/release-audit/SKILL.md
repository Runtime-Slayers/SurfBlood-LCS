---
name: release-audit
description: Run secret scanning, large-file checks, ruff lint, pytest, and smoke verification before committing or pushing to GitHub.
---

# Release Audit Skill

1. Run `python scripts/push_check.py`.
2. Verify zero secrets/tokens (no `github_pat_`, `ghp_`, `hf_`, `.env`), zero files `>10 MB`, zero raw retinal images staged, and valid JSON for all 6 `.ipynb` notebooks.
3. Run `ruff check src tests scripts app` and `pytest tests/`.
4. Verify `docs/OUTPUT_MANIFEST.md` accurately lists `OUT-01`–`OUT-60` and `[SMOKE]` tags where applicable.
5. Present staged diff summary before pushing to a remote repository.
