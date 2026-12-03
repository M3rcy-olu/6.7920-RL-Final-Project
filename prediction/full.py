"""Full noise experiment: tune alpha per lambda on the clean world, then run every noise level.

Step 1 (tune): for each game and lambda, run the alpha grid on clean rewards
with tuning seeds, and keep the alpha with the lowest mean area under the
RMSE curve (error against the clean V^pi, x-axis = episodes). The choice is
saved to ``<out_dir>/noise_alpha.json``.

Step 2 (run): with that alpha fixed per (game, lambda), run every corruption
level on fresh seeds, disjoint from the tuning seeds. Level 0 is run once.

    python -m prediction.full --seeds 30 --out-dir outputs/noise_full
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from prediction.run import ALPHAS, GAMES, LAMS, LEVELS, _job

# Base picked the top of the shared grid in the pilot, so extend it there.
EXTRA_ALPHAS = {"MiniGrid-Proj-Chain-Base-v0": (0.7, 1.0)}
TUNE_SEEDS = range(10)
RUN_SEED_START = 1000


def _auc(rows, key="rmse_clean"):
    ep = np.array([r["episode"] for r in rows], dtype=float)
    y = np.array([r[key] for r in rows])
    return float(np.trapezoid(y, ep) / (ep[-1] - ep[0]))


def _run_all(jobs, workers, out_csv):
    t0, done, results = time.time(), 0, []
    with open(out_csv, "w", newline="") as f, ProcessPoolExecutor(workers) as ex:
        writer = None
        for rows in ex.map(_job, jobs, chunksize=2):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            results.append(rows)
            done += 1
            if done % max(1, len(jobs) // 20) == 0:
                f.flush()
                print(f"  {done}/{len(jobs)} runs, {time.time() - t0:.0f}s", flush=True)
    return results


def tune(games, lams, workers, out_dir):
    jobs = [(g, "gaussian", 0.0, lam, a, s)
            for g in games for lam in lams for a in (*ALPHAS, *EXTRA_ALPHAS.get(g, ()))
            for s in TUNE_SEEDS]
    print(f"tune: {len(jobs)} clean runs")
    results = _run_all(jobs, workers, out_dir / "tune.csv")
    aucs = defaultdict(list)
    for rows in results:
        r = rows[0]
        aucs[(r["game"], r["lam"], r["alpha"])].append(_auc(rows))
    choice = {}
    for g in games:
        choice[g] = {}
        for lam in lams:
            cands = {a: np.mean(v) for (gg, l, a), v in aucs.items() if gg == g and l == lam}
            best = min(cands, key=cands.get)
            grid = sorted(cands)
            choice[g][str(lam)] = dict(alpha=best, auc=cands[best], at_grid_edge=best in (grid[0], grid[-1]))
    (out_dir / "noise_alpha.json").write_text(json.dumps(choice, indent=2))
    return choice


def run(games, lams, choice, seeds, workers, out_dir):
    levels = [("gaussian", 0.0)] + [(k, lv) for k in ("gaussian", "flip") for lv in LEVELS[k] if lv > 0]
    jobs = [(g, k, lv, lam, choice[g][str(lam)]["alpha"], s)
            for g in games for k, lv in levels for lam in lams
            for s in range(RUN_SEED_START, RUN_SEED_START + seeds)]
    print(f"run: {len(jobs)} runs")
    _run_all(jobs, workers, out_dir / "results.csv")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", nargs="+", default=list(GAMES))
    ap.add_argument("--lams", nargs="+", type=float, default=list(LAMS))
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--out-dir", default="outputs/noise_full")
    ap.add_argument("--skip-tune", action="store_true", help="reuse <out-dir>/noise_alpha.json")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.skip_tune:
        choice = json.loads((out / "noise_alpha.json").read_text())
    else:
        choice = tune(a.games, a.lams, a.workers, out)
    for g in a.games:
        print(g, {lam: (c["alpha"], "EDGE" if c["at_grid_edge"] else "") for lam, c in choice[g].items()})
    run(a.games, a.lams, choice, a.seeds, a.workers, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
