# Biomedical Magnetic Safety & Scope Notes (`SAFETY_NOTES.md`)

> **Disclaimer**: All safety calculations below are engineering device-level analogies for academic research simulation only—NOT clinical clearance or regulatory certification.

## Verified Regulatory Benchmarks
1. **FDA Final Guidance (June 2014, Docket `FDA-2020-D-0957`, 21 CFR 892.1000)**:
   - Static field SR: `> 8 T` (patients `> 1 mo`), `> 4 T` (neonates `<= 1 mo`).
   - WB SAR: `> 4 W/kg` (15 min); Head SAR: `> 3.2 W/kg` (10 min).
   - Acoustic: `> 140 dB` peak or `> 99 dBA` rms.
   - `dB/dt`: severe discomfort or painful peripheral nerve stimulation (PNS).
2. **Legacy IEC/FDA MRI Slides (AAPM 2002)**:
   - Legacy normal mode `dB/dt = 20 T/s`.
   - First-order hyperbolic normal-mode formula: `dB/dt_lim = 0.8 * r_b * (1 + 0.36 / tau_ms)` with `r_b = 20 T/s`.
3. **ICNIRP Static (2009) & RF (2020)**:
   - Static: head motion in `0.5–1.6 T` generating up to `0.3 T/s` (non-patient occupational/public scope).
   - RF (`100 kHz–300 GHz`): `4 W/kg` WB operational threshold; local tissue `>= 41°C` flagged potentially harmful.
   - **Important gap**: ICNIRP intermediate low-frequency (`1 Hz–100 kHz`) guideline must be fetched and cited before thesis submission (`TODO_VERIFY_FROM_PDF`).

## Key 1 kHz / 4 mT Engineering Calculation
For a circularly polarized rotating field `B(t) = (B cos(2*pi*f*t), B sin(2*pi*f*t))` at `f = 1000 Hz`, `B = 0.004 T`:
- Peak `|dB/dt| = 2 * pi * f * B = 25.133 T/s` (+25.7% above legacy 20 T/s).
- Half-period sinusoidal proxy `tau = 0.5 ms` -> hyperbolic normal-mode limit = `0.8 * 20 * (1 + 0.36/0.5) = 27.52 T/s`.
- Continuous actuation consumes **91.3%** of that first-order proxy threshold.
- Bang-bang 30% duty cycle cuts Joule power (`I^2 R`) by **70%** and vector-norm RMS `|dB/dt|` to `25.133 * sqrt(0.30) = 13.77 T/s` (single-axis scalar RMS `17.77 -> 9.73 T/s`), **yet peak active-pulse `|dB/dt|` remains `25.133 T/s`**.
- Continuous variable-throttle RL (`u in [0, 1]`) scales both amplitude and frequency, cutting **both** Joule power and peak `|dB/dt|` simultaneously.

## Explicit Unmodeled Translational Realities
- Immune clearance, biocompatibility, biodegradability, hemolysis/endothelial shear limits, real-time imaging latency beyond synthetic lag sweeps, compliant FSI vessel walls, and non-Newtonian hematocrit shear-thinning inside small capillaries.
