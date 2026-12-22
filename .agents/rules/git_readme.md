---
trigger: model_decision
description: Apply when staging commits, writing README/docs, updating CI workflows, or preparing GitHub releases.
---

# Git, README & Release Hygiene Rules

- Use Conventional Commits (`feat:`, `fix:`, `exp:`, `cad:`, `docs:`, `chore:`).
- Keep `README.md` organized around the 11-block blueprint (badges, 30-s pitch + hero visual, real benchmark table with `[SMOKE]` caveat, quickstart, CAD/EM setup, dataset provenance, study PDFs & app, safety disclaimer, repo map + contributing, license matrix, BibTeX).
- Never commit secrets, tokens, `.env`, raw retinal images (except verify-only metadata), checkpoints (`*.zip`, `*.pt`), or files `>10 MB`.
- Always execute `python scripts/push_check.py` before pushing. Never print or store personal access tokens in repo files or git remote URLs.
