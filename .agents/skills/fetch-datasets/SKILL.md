---
name: fetch-datasets
description: Download retinal vessel datasets (DRIVE, STARE, CHASE_DB1, HRF, FIVES, RAVIR) into gitignored data/raw/ with license metadata, checksums, and offline synthetic fallback.
---

# Fetch Datasets Skill

1. Set `export HF_HUB_DISABLE_XET=1` before Hugging Face pulls.
2. Run `python scripts/fetch_data.py --datasets drive,stare,chase_db1` (or `--synthetic-only` offline).
3. Verify `data/processed/splits.json` records dataset name, split mapping (check how HF DRIVE 80 rows map to official 20 train / 20 test), license, citation, and SHA-256 checksums.
4. Use manual binary masks directly for skeletonization/Poiseuille graph construction — do NOT train a U-Net unless `--with-seg` is explicitly passed.
5. Never commit raw non-CC-BY retinal images to Git.
