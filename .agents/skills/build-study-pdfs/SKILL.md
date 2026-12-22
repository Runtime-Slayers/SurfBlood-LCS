---
name: build-study-pdfs
description: Compile the 6-volume progressive team study PDF pack (Vol 01–Vol 06, OUT-57) from Markdown/Python generators embedding live figures from results/.
---

# Build Study PDFs Skill

1. Confirm figures referenced by `study_pdfs/build_pdfs.py` exist in `results/figures/` (run `python scripts/run_smoke.py` first if missing).
2. Run `python scripts/build_study_pdfs.py` (uses ReportLab for deterministic builds).
3. Verify all PDFs directly in `study_pdfs/` (zero `.py` files inside `study_pdfs/`).
4. Regenerate automatically after Colab full runs overwrite smoke figures.
