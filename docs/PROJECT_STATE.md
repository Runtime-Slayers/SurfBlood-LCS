# Project State (`PROJECT_STATE.md`)

- **Phase**: ALL PHASES COMPLETE — Local smoke + **Colab Tesla T4 5-seed** + **Kaggle Tesla T4 Stage 2–3 (real masks, noise curriculum, neural cFTLE, 55-image atlas, 2 GIFs)** integrated cleanly!
- **Headline Verified Results (`Tesla T4`)**:
  - `OUT-54` (`250` eps/RL): **PPO** `J=9.198` (`100%` arr, `1.63 T/s` RMS), **SAC** `J=9.323` (`100%` arr, `1.89 T/s` RMS) vs **Greedy** `J=107.20` (`25.13 T/s`), **V-RACER** `J=90.88` (`25.13 T/s`), **MPC** `J=123.59`.
  - `OUT-53` (`150` random starts, `5×` noise): `SAC_NoiseCurr` `33.78 J` (`100%` arr) vs `Greedy` `144.90 J` (`97.33%`), CI95 `[-122.17, -101.34]`, Cliff's δ = `-0.9901`, `p = 2.49e-26`.
  - `OUT-24`/`OUT-37`: `SAC_NoiseCurr` recovered `20×` noise from `65%` → **`90%`** (`51.7 J`) and `30×` → **`85%`** (`47.9 J`).
  - `OUT-21`: `λ_E = 0 → 2.0` drops peak `dB/dt` `25.13 → 12.75 T/s`, duty `99.6% → 14.6%`, Joule `63.5 → 6.05` at `100%` arrival.
  - `OUT-40`: `100%` arrival zero-shot across Healthy / 40% Stenosis / 35% Aneurysm / High HR (`PI=1.4`).
  - `OUT-08`: Real `DRIVE` (`80` files) & `CHASE_DB1` (`56` files) fetched; `STARE` mirror returned 0 image matches.
  - `OUT-50`: Magpylib v6.3.0 = `10.572 mT`, `93.36%` uniformity, `0.0564 T/m` mean grad.
- **Visual Inventory**: 51 base PNGs + **55 novel atlas PNGs (`atlas_55/`)** + **6 Stage-2 visuals + animated GIF (`gpu_stage2/`)** + **6 refreshed Study PDFs (`OUT-57`)**.
- **Next**: Rebuild Study PDFs with real GPU figures, run `ruff` + `pytest` + `push_check.py`, commit cleanly, and push to GitHub once user confirms target repo URL (and rotate pasted token afterwards).
