"""Experiment 2 metrics (D14) from the saved runs, with paired comparisons across seeds.

Per run (one .npz), from the greedy tests and training windows:

 1. conv_steps      time to convergence: env steps at the first test at or above the
                    success threshold (budget if never; stuck runs are also counted in 7)
 2. conv_level      success level at convergence: mean success over the last fifth of tests
 3. curve_sd        noise across seeds: per condition, SD across seeds of the success
                    curve, averaged over test points (one number per condition, not per run)
 4. paid_rate       feedback paid: points paid per episode / number of points
 5. regret          cumulative regret: area of (optimal return - test return) over env
                    steps / budget (in return units: chain 1, CliffWalking 13 per step... raw)
 6. final_return    greedy return in the unmodified world at the last test
 7. stuck           never reached the threshold
 8. relapse         stability: share of tests after the first hit that fall below threshold
 9. agree_point     oracle agreement at the feedback points, averaged over training
    agree_before    oracle agreement at route states before the first point (chain, Cliff)
    agree_final     oracle agreement over the whole route at the last test
10. q_err           RMSE of max_a Q - V* on the route, at the last test
11. seek            feedback seeking: candidate-cell visits per episode in the last fifth
                    of training (compare against none: extra visits are detours)
12. ep_len, cut     mean episode length and cut-off share over training

Threshold: 1 (chain worlds, CliffWalking); 90% of the optimal success rate (FrozenLake).

    python -m control.analyze --game CliffWalking-v1 [--beta 0.5]
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from control.games import CHAIN_GAMES, SHORT, get_game, optimal_success
from control.full import STEP_LIMIT

METRICS = ("auc", "conv_steps", "conv_level", "paid_rate", "regret", "final_return", "stuck", "relapse",
           "agree_point", "agree_before", "agree_final", "q_err", "seek", "ep_len", "cut")


def threshold(env_id):
    return 0.9 * optimal_success(env_id, STEP_LIMIT[env_id]) if env_id == "FrozenLake-v1" else 1 - 1e-9


def optimal_return(env_id):
    if env_id == "FrozenLake-v1":
        return optimal_success(env_id, STEP_LIMIT[env_id])
    return -13.0 if env_id == "CliffWalking-v1" else 1.0


def run_metrics(path: Path) -> dict:
    d = np.load(path)
    env_id = str(d["env_id"])
    g = get_game(env_id)
    budget = int(d["budget"])
    x, succ, ret = d["env_steps"].astype(float), d["success"], d["ret"]
    thr = threshold(env_id)
    hit = np.flatnonzero(succ >= thr)
    n = len(succ)
    xs = np.append(x, budget)
    keep = xs <= budget
    auc = float(np.trapezoid(np.append(succ, succ[-1])[keep], xs[keep]) / budget)
    gap = optimal_return(env_id) - np.append(ret, ret[-1])
    regret = float(np.trapezoid(gap[keep], xs[keep]) / budget)
    route = [int(s) for s in (d["route"] if "route" in d.files else g.route)]
    pts = [s for p in json.loads(str(d["points"])) for s in p]
    pos = [route.index(s) for s in pts if s in route]
    agree = d["agree"]
    ordered = env_id != "FrozenLake-v1"  # route order is a path only in deterministic games
    before = list(range(min(pos))) if pos and ordered else []
    eps = d["w_episodes"].astype(float)
    last = slice(n * 4 // 5, n)
    return dict(
        auc=auc,
        conv_steps=float(x[hit[0]]) if hit.size else float(budget),
        conv_level=float(succ[last].mean()),
        paid_rate=float(d["w_paid"].sum() / max(1, eps.sum()) / int(d["n_points"])) if int(d["n_points"]) else np.nan,
        regret=regret,
        final_return=float(ret[-1]),
        stuck=float(not hit.size),
        relapse=float((succ[hit[0] + 1:] < thr).mean()) if hit.size and hit[0] + 1 < n else np.nan,
        agree_point=float(agree[:, pos].mean()) if pos else np.nan,
        agree_before=float(agree[:, before].mean()) if before else np.nan,
        agree_final=float(agree[-1].mean()),
        q_err=float(d["q_err"][-1]),
        seek=float(d["w_visits"][last].sum() / max(1, eps[last].sum())),
        ep_len=float(d["w_steps"].sum() / max(1, eps.sum())),
        cut=float(d["w_cut"].sum() / max(1, eps.sum())),
        _succ=succ,
    )


def collect(env_id, beta, root=Path("outputs/exp2/runs")):
    """{(condition, lam): {seed: metrics}}; 'none' is read from its own beta folder."""
    base = root / SHORT[env_id]
    out = defaultdict(dict)
    for cdir in sorted((base / f"beta{beta}").iterdir()) if (base / f"beta{beta}").exists() else []:
        for f in cdir.glob("*.npz"):
            lam, seed = f.stem.split("_seed")
            out[(cdir.name, float(lam[3:]))][int(seed)] = run_metrics(f)
    if not any(c == "none" for c, _ in out):
        for f in (base / "beta0.5" / "none").glob("*.npz"):
            lam, seed = f.stem.split("_seed")
            out[("none", float(lam[3:]))][int(seed)] = run_metrics(f)
    return out


def curve_sd(runs: dict) -> float:
    curves = [r["_succ"] for r in runs.values()]
    n = min(len(c) for c in curves)
    return float(np.std(np.array([c[:n] for c in curves]), axis=0, ddof=1).mean())


def paired(a: dict, b: dict, key: str):
    s = sorted(set(a) & set(b))
    v = np.array([a[i][key] - b[i][key] for i in s])
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan
    return float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", required=True)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--out", default=None, help="csv of per-(condition, lambda) means")
    a = ap.parse_args(argv)
    data = collect(a.game, a.beta)
    rows = []
    for (cond, lam), runs in sorted(data.items(), key=lambda k: (k[0][1], k[0][0])):
        row = dict(condition=cond, lam=lam, n=len(runs), curve_sd=curve_sd(runs))
        for m in METRICS:
            row[m] = float(np.nanmean([r[m] for r in runs.values()])) if any(
                np.isfinite(r[m]) for r in runs.values()) else np.nan
        rows.append(row)
    out = Path(a.out or f"outputs/exp2/metrics_{SHORT[a.game]}_beta{a.beta}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
