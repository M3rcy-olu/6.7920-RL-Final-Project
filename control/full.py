"""Experiment 2: tune alpha per (game, lambda) on the no-feedback condition, then run every condition.

Settings (decided 2026-11-29, D14): step limits and budgets from the step-limit
sweep, the nine Experiment 3 lambda values, one alpha grid for every game.

Step 1 (tune): every (game, lambda, alpha) on the no-feedback condition with the
10 tuning seeds. Score: area under the greedy-test success curve against
environment steps, divided by the budget (higher is better). The best alpha
per (game, lambda) goes to ``<out>/alpha.json`` (grid-edge choices flagged).

Step 2 (run): every condition x lambda on the 30 run seeds (from 1000) with
that alpha; FrozenLake's feedback conditions at beta = 0.5 and 0.05. One
``.npz`` per run under ``<out>/runs/<game>/beta<beta>/<condition>/``.

    python -m control.full tune --out outputs/exp2
    python -m control.full run --out outputs/exp2 [--games ...] [--conditions ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from control.games import GAMES, SHORT, condition_names
from control.run import RUN_SEED_START, TUNE_SEEDS, run_one

STEP_LIMIT = {"MiniGrid-Proj-Chain-Cost-Graded-v0": 1120, "MiniGrid-Proj-Chain-Cost-Graded-Rev-v0": 1120,
              "CliffWalking-v1": 260, "FrozenLake-v1": 100}
BUDGET = {"MiniGrid-Proj-Chain-Cost-Graded-v0": 5_000_000, "MiniGrid-Proj-Chain-Cost-Graded-Rev-v0": 5_000_000,
          "CliffWalking-v1": 100_000, "FrozenLake-v1": 500_000}
LAMS = (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 0.9, 0.95, 1.0)
ALPHAS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.7, 1.0)
# FrozenLake chose 0.005 (the grid's bottom) at lambda 0.95 and 1, so its grid goes lower (D14).
EXTRA_ALPHAS = {"FrozenLake-v1": (0.001, 0.002)}


def alphas(game: str) -> tuple:
    return tuple(sorted({*ALPHAS, *EXTRA_ALPHAS.get(game, ())}))
# Feedback sizes per game: FrozenLake also at 0.05, where feedback does not change its best policy (D14).
BETAS = {"FrozenLake-v1": (0.5, 0.05)}
DEFAULT_BETAS = (0.5,)


def success_auc(out: dict) -> float:
    """Area under success vs environment steps, held at its last value up to the budget, / budget."""
    x = np.append(out["env_steps"], out["budget"]).astype(float)
    y = np.append(out["success"], out["success"][-1])
    keep = x <= out["budget"]
    return float(np.trapezoid(y[keep], x[keep]) / out["budget"])


def _tune_job(args):
    g, lam, alpha, seed = args
    o = run_one(g, "none", lam, alpha, seed, step_limit=STEP_LIMIT[g], budget=BUDGET[g])
    return dict(game=g, lam=lam, alpha=alpha, seed=seed, auc=success_auc(o), final_success=float(o["success"][-1]),
                cut_share=float(o["w_cut"].sum() / max(1, o["w_episodes"].sum())))


def tune(games, workers, out: Path):
    """Runs only the (game, lambda, alpha, seed) not already in tune.csv, then picks from all rows."""
    path_csv = out / "tune.csv"
    rows = []
    if path_csv.exists():
        with open(path_csv, newline="") as f:
            rows = [dict(r, lam=float(r["lam"]), alpha=float(r["alpha"]), seed=int(r["seed"]), auc=float(r["auc"]))
                    for r in csv.DictReader(f)]
    done = {(r["game"], r["lam"], r["alpha"], r["seed"]) for r in rows}
    jobs = [(g, lam, a, s) for g in games for lam in LAMS for a in alphas(g) for s in TUNE_SEEDS
            if (g, lam, a, s) not in done]
    print(f"tune: {len(jobs)} runs", flush=True)
    t0 = time.time()
    with open(path_csv, "a", newline="") as f, ProcessPoolExecutor(workers) as ex:
        w = None
        for i, row in enumerate(ex.map(_tune_job, jobs, chunksize=1), 1):
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row))
                if f.tell() == 0:
                    w.writeheader()
            w.writerow(row)
            rows.append(row)
            if i % 100 == 0:
                f.flush()
                print(f"  {i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    path = out / "alpha.json"
    choice = json.loads(path.read_text()) if path.exists() else {}
    for g in games:
        choice[g] = {}
        grid = alphas(g)
        for lam in LAMS:
            score = {a: np.mean([r["auc"] for r in rows if r["game"] == g and r["lam"] == lam and r["alpha"] == a])
                     for a in grid}
            best = max(score, key=score.get)
            choice[g][str(lam)] = dict(alpha=best, auc=score[best], at_grid_edge=best in (grid[0], grid[-1]))
    path.write_text(json.dumps(choice, indent=2))
    return choice


def _run_job(args):
    g, cond, beta, lam, alpha, seed, out = args
    o = run_one(g, cond, lam, alpha, seed, step_limit=STEP_LIMIT[g], budget=BUDGET[g], beta=beta)
    d = Path(out) / "runs" / SHORT[g] / f"beta{beta}" / cond
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"lam{lam}_seed{seed}.npz",
                        **{k: json.dumps(v) if k == "points" else v for k, v in o.items()})
    return dict(game=g, condition=cond, beta=beta, lam=lam, alpha=alpha, seed=seed, auc=success_auc(o),
                final_success=float(o["success"][-1]))


def run(games, conditions, seeds, workers, out: Path, betas=None, csv_name="runs.csv"):
    choice = json.loads((out / "alpha.json").read_text())
    jobs = [(g, c, beta, lam, choice[g][str(lam)]["alpha"], s, str(out))
            for g in games for c in condition_names(g) if not conditions or c in conditions
            for beta in (DEFAULT_BETAS[:1] if c == "none" else BETAS.get(g, DEFAULT_BETAS))
            if c == "none" or betas is None or beta in betas
            for lam in LAMS for s in range(RUN_SEED_START, RUN_SEED_START + seeds)]
    print(f"run: {len(jobs)} runs", flush=True)
    t0 = time.time()
    with open(out / csv_name, "a", newline="") as f, ProcessPoolExecutor(workers) as ex:
        w = csv.DictWriter(f, fieldnames=["game", "condition", "beta", "lam", "alpha", "seed", "auc", "final_success"])
        if f.tell() == 0:
            w.writeheader()
        for i, row in enumerate(ex.map(_run_job, jobs, chunksize=1), 1):
            w.writerow(row)
            if i % 100 == 0:
                f.flush()
                print(f"  {i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["tune", "run"])
    ap.add_argument("--games", nargs="+", default=list(GAMES))
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--csv", default="runs.csv", help="summary file in --out (one per concurrent job)")
    ap.add_argument("--betas", nargs="*", type=float, default=None, help="only these feedback sizes")
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--out", default="outputs/exp2")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == "tune":
        choice = tune(a.games, a.workers, out)
        for g in a.games:
            print(g, {lam: (c["alpha"], "EDGE" if c["at_grid_edge"] else "") for lam, c in choice[g].items()})
    else:
        run(a.games, a.conditions, a.seeds, a.workers, out, a.betas, a.csv)


if __name__ == "__main__":
    main()
