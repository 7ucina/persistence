#!/usr/bin/env python3
"""One-command end-to-end reproduction script for Persistence (Looped SWA reference).

Runs the full pipeline in order:
  1. Train Block-Recurrent Looped SWA + <BOB>  (L=4, d=128, B_blk=48, K=4, 3.5k WSD, ~13 min)
  2. Train Parallel Looped SWA                 (L=4, d=128, 3.5k K=16 + 1k K=24 WSD, ~27 min)
  3. Run head-to-head benchmark suite          (evaluate.py -> results/benchmark_results.json)
  4. Generate 2x2 showcase figure              (plot_results.py -> results/showcase.png)

Usage:
  python reproduce.py                  # Full end-to-end training + evaluation + plotting
  python reproduce.py --eval-only      # Skip training; re-evaluate saved checkpoints & replot
  python reproduce.py --eval-only --quick  # Fast smoke check on saved checkpoints
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def run_step(title: str, cmd: list[str], cwd: Path, env: dict[str, str]) -> None:
    print(f"\n{'=' * 78}\n  {title}\n  $ {' '.join(cmd)}\n{'=' * 78}", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)
    print(f"  [DONE] {title} in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce all checkpoints, benchmarks, and plots.")
    ap.add_argument("--device", default="cuda:0", help="Compute device (default: cuda:0).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for training runs.")
    ap.add_argument("--eval-only", action="store_true", help="Skip training and run evaluate.py + plot_results.py.")
    ap.add_argument("--quick", action="store_true", help="Pass --quick to evaluate.py (faster smoke evaluation).")
    ap.add_argument("--no-compile", action="store_true", help="Disable torch.compile across all steps.")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    py = sys.executable
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    common_flags = ["--device", args.device] + (["--no-compile"] if args.no_compile else [])
    t_total = time.perf_counter()

    if not args.eval_only:
        run_step(
            "Step 1/4: Train Block-Recurrent Looped SWA + <BOB> (L=4, d=128, B=48, K=4)",
            [py, "train.py", "--mode", "block_recurrent", "--seed", str(args.seed), *common_flags],
            root,
            env,
        )
        run_step(
            "Step 2/4: Train Parallel Looped SWA (L=4, d=128, Stage 1 K=16 + Stage 2 K=24)",
            [py, "train.py", "--mode", "parallel", "--seed", str(args.seed), *common_flags],
            root,
            env,
        )

    eval_cmd = [py, "evaluate.py", *common_flags] + (["--quick"] if args.quick else [])
    run_step("Step 3/4: Run Head-to-Head Benchmark Suite", eval_cmd, root, env)
    run_step("Step 4/4: Generate Showcase Figure", [py, "plot_results.py"], root, env)

    print(
        f"\nAll reproduction steps completed in {(time.perf_counter() - t_total) / 60.0:.1f} min.\n"
        f"  Results JSON:      {root / 'results/benchmark_results.json'}\n"
        f"  Showcase PNG:      {root / 'results/showcase.png'}\n"
        f"  Wavefront Heatmap: {root / 'results/wavefront_heatmap.png'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
