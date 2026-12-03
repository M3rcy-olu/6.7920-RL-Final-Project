"""Step-limit sweep for Experiment 2 (D14): no-feedback condition, max-return Q0.

For each game, step limit, lambda and alpha, runs Sarsa(lambda) on the
tuning seeds and reports, per setting:

* stuck seeds: seeds whose greedy test never reaches the success threshold;
* late share: share of greedy tests in the last fifth of the run at or above
  the threshold (how stable the learned policy is);
* steps to threshold: median environment steps until a greedy test first
  reaches the threshold (seeds that never do count as the budget);
* cut-off share: episodes ended by the step limit, over the whole run.

Success threshold: 1 (chain worlds, CliffWalking); 90% of the optimal success
rate within the step limit (FrozenLake).

    python -m control.sweep --out outputs/exp2/step_limits.csv
"""
from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from control.games import GAMES, get_game, optimal_success
from control.run import TUNE_SEEDS, run_one

LIMIT_MULTS = {  # step limit as a multiple of the optimal route length L*
    "MiniGrid-Proj-Chain-Cost-Graded-v0": (20, 50, 100, 200),
    "MiniGrid-Proj-Chain-Cost-Graded-Rev-v0": (20, 50, 100, 200),
    "CliffWalking-v1": (20, 50, 100, 200),
}
FROZEN_LIMITS = (50, 100, 200)
BUDGET = {"MiniGrid-Proj-Chain-Cost-Graded-v0": 5_000_000, "MiniGrid-Proj-Chain-Cost-Graded-Rev-v0": 5_000_000,
          "CliffWalking-v1": 500_000, "FrozenLake-v1": 500_000}
LAMS = (0.0, 0.5, 0.9, 1.0)
ALPHAS = (0.05, 0.2, 0.5)


def limits(env_id: str) -> list[int]:
    if env_id == "FrozenLake-v1":
        return list(FROZEN_LIMITS)
    return [m * get_game(env_id).optimal_steps for m in LIMIT_MULTS[env_id]]


def threshold(env_id: str, limit: int) -> float:
    return 0.9 * optimal_success(env_id, limit) if env_id == "FrozenLake-v1" else 1.0 - 1e-9


def _job(args):
    env_id, limit, lam, alpha, seed, budget = args
    o = run_one(env_id, "none", lam, alpha, seed, step_limit=limit, budget=budget)
    thr = threshold(env_id, limit)
    hit = np.flatnonzero(o["success"] >= thr)
    return dict(game=env_id, limit=limit, lam=lam, alpha=alpha, seed=seed, threshold=thr,
                final_success=float(o["success"][-1]), stuck=not hit.size,
                late_share=float((o["success"][len(o["success"]) * 4 // 5:] >= thr).mean()),
                steps_to_threshold=int(o["env_steps"][hit[0]]) if hit.size else -1,
                episodes=int(o["episode"][-1]), steps=int(o["env_steps"][-1]),
                cut_share=float(o["w_cut"].sum() / max(1, o["w_episodes"].sum())))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", nargs="+", default=list(GAMES))
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--out", default="outputs/exp2/step_limits.csv")
    a = ap.parse_args(argv)
    jobs = [(g, lim, lam, al, s, BUDGET[g]) for g in a.games for lim in limits(g) for lam in LAMS
            for al in ALPHAS for s in TUNE_SEEDS]
    print(f"{len(jobs)} runs", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(a.out, "w", newline="") as f, ProcessPoolExecutor(a.workers) as ex:
        w = None
        for i, row in enumerate(ex.map(_job, jobs, chunksize=1), 1):
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader()
            w.writerow(row)
            if i % 50 == 0:
                f.flush()
                print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
