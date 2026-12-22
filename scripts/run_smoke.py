#!/usr/bin/env python3
"""Run the complete end-to-end SurfBlood-LCS smoke pipeline (OUT-01..OUT-60)."""

from __future__ import annotations

import argparse
import time

from microrl_lcs.config import ensure_results_dirs
from microrl_lcs.viz import generate_out01_to_out17, generate_out18_to_out60


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SurfBlood-LCS offline smoke pipeline")
    parser.add_argument("--ci-fast", action="store_true", help="Ultra-fast CI mode")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dirs = ensure_results_dirs()
    nx, ny = (25, 13) if args.ci_fast else (41, 21)
    dpi = 90 if args.ci_fast else 130
    rl_ts = 600 if args.ci_fast else 2000
    eval_eps = 3 if args.ci_fast else 5

    print(f"[run_smoke] Starting (ci_fast={args.ci_fast}, grid={nx}x{ny}, rl_ts={rl_ts})...")
    lcs_cache = generate_out01_to_out17(dirs, nx=nx, ny=ny, dpi=dpi)
    print(f"[run_smoke] OUT-01..OUT-17 complete ({time.perf_counter() - t0:.1f}s)")
    out = generate_out18_to_out60(
        dirs, lcs_cache, rl_timesteps=rl_ts, eval_episodes=eval_eps, dpi=dpi, ci_fast=args.ci_fast
    )
    print(f"[run_smoke] OUT-18..OUT-56, OUT-58..OUT-60 complete ({time.perf_counter() - t0:.1f}s)")
    print("[run_smoke] Master benchmark [SMOKE]:")
    print(out["master_df"][["policy", "arrival_pct", "mean_joule_proxy", "duty_cycle_pct", "vec_rms_dbdt_T_s"]].to_string(index=False))


if __name__ == "__main__":
    main()
