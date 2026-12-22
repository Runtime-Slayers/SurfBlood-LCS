---
trigger: model_decision
description: Apply when generating figures, tables, OUT-01..OUT-60 artifacts, statistical tests, or thesis LaTeX outputs.
---

# Outputs & Statistical Rigor Rules

- Map every generated artifact deterministically to `OUT-01`–`OUT-60` in `docs/OUTPUT_MANIFEST.md` under `results/`.
- Report median/IQR, 95% bootstrap confidence intervals, paired Wilcoxon signed-rank `p`-values, and Cliff's delta effect sizes across baselines.
- Smoke runs (`--smoke`) use 1 seed / 5 rollouts and MUST be tagged `[SMOKE]` in titles, CSV metadata, README tables, and `docs/OUTPUT_MANIFEST.md`.
- Headline thesis tables require `>= 5` seeds (`10` preferred) executed via Colab notebooks `02_` and `03_`.
- Save high-resolution PNG (`dpi=150` smoke, `300` full) plus machine-readable CSV/JSON/LaTeX sidecars where specified.
