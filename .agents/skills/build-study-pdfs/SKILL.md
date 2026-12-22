---
name: build-study-pdfs
description: Compile the 6-volume progressive team study PDF pack (Vol 01–Vol 06, OUT-57) from Markdown/Python generators embedding live figures from results/.
---

# Build Study PDFs Skill

1. Confirm figures referenced by `study_pdfs/build_pdfs.py` exist in `results/figures/` (run `python scripts/run_smoke.py` first if missing).
2. Run `python study_pdfs/build_pdfs.py` (uses WeasyPrint when system libraries are available, else ReportLab fallback).
3. Verify all 6 PDFs in `results/study_pdfs/` are non-empty, legible, and properly titled Vol 01 through Vol 06.
4. Regenerate automatically after Colab full runs overwrite smoke figures.
