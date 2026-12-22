---
trigger: glob
globs: "src/microrl_lcs/cad/**, src/microrl_lcs/emag_safety/**"
---

# CAD-as-Code & Electromagnetic Safety Rules

- **NO Blender**. Build exact OpenCASCADE BREP solids with `build123d` (export STEP + STL + orthographic SVG/PNG) and validate solids (`validate()` / manifold / positive volume).
- Parametric dimensions live in `configs/cad_coil_safety.yaml` — no magic literals.
- **Magpylib v6 API**: Inspect installed version (`magpylib>=6.3` or latest installed) docstrings before writing coil code; v6 introduces breaking changes vs v5.
- **Biomedical safety references** (device-level analogies, NOT clinical clearance):
  - FDA Final Guidance (June 2014, Docket `FDA-2020-D-0957`, 21 CFR 892.1000): static >8 T (>1 mo) / >4 T (neonates), WB SAR >4 W/kg (15 min), Head SAR >3.2 W/kg (10 min), painful PNS `dB/dt`.
  - Legacy AAPM/IEC/FDA MRI slide curve: normal mode `20 T/s`; hyperbolic normal-mode `0.8 * r_b * (1 + 0.36 / tau_ms)` with `r_b = 20 T/s`. At `f = 1 kHz`, `B = 4 mT` circularly polarized, peak `|dB/dt| = 2*pi*f*B = 25.13 T/s`, half-period proxy `tau = 0.5 ms` -> `27.52 T/s` (91.3% utilization).
  - ICNIRP 2009 static & ICNIRP 2020 RF (100 kHz–300 GHz; note `1 kHz` is **below** RF regime so PNS `dB/dt` dominates; 41°C local thermal margin). Intermediate 1 Hz–100 kHz ICNIRP guideline flagged `TODO_VERIFY_FROM_PDF` for thesis finalization.
- Always distinguish **peak `|dB/dt|`**, **vector-norm RMS `|dB/dt|`**, and **single-axis scalar RMS `dB/dt`**.
