"""Feedback size sweep for FrozenLake: at which beta does feedback stop changing the best policy?

For each beta and each condition, the exact optimal-policy check (control.check)
is run. Fixed conditions (high, mid, low) are checked once; random placement is
checked for the 30 run seeds' draws.

    python -m control.beta_sweep --out outputs/exp2/beta_sweep_frozen_lake.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from control.check import check_condition
from control.games import draw_condition
from control.run import RUN_SEED_START

ENV = "FrozenLake-v1"
BETAS = (0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.075, 0.05, 0.025, 0.01)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--out", default="outputs/exp2/beta_sweep_frozen_lake.csv")
    a = ap.parse_args(argv)
    rows = []
    for beta in BETAS:
        for cond in ("high", "mid", "low", "random2"):
            seeds = range(RUN_SEED_START, RUN_SEED_START + (a.seeds if cond == "random2" else 1))
            for seed in seeds:
                _, _, draw_ss, tie_ss = np.random.SeedSequence(seed).spawn(4)
                pts = draw_condition(ENV, cond, np.random.default_rng(draw_ss))
                r = check_condition(ENV, pts, tie_ss, beta=beta)
                rows.append(dict(beta=beta, condition=cond, seed=seed, points=[min(p) for p in pts], **r))
        line = {c: sum(r["changed"] for r in rows if r["beta"] == beta and r["condition"] == c) for c in ("high", "mid", "low", "random2")}
        print(f"beta {beta}: changed {line}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
