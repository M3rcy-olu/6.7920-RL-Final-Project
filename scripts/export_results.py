"""Export the Experiment 2 and 3 results into the tracked ``results/`` folder.

``outputs/`` holds the raw runs and stays local (it is git-ignored and large).
This script reads it and writes small, shareable tables:

results/exp2_critical_feedback/
    condition_means.csv   one row per (game, beta, condition, lambda): mean and 95% CI
                          over the 30 run seeds of AUC, time to convergence, converged
                          level, feedback paid rate, stuck share, relapse
    curves.csv            mean greedy-test success on a 50-point grid of env steps
    stats_*.csv           the formal tests (control/stats.py; Holm / BH corrected)
    alpha.json            tuned step size per (game, lambda)
results/exp3_reliability/
    summary.csv           mean and 95% CI over 30 seeds of RMSE AUC and final RMSE, against
                          the clean V^pi and the corrupted world's V^pi, per (game, kind,
                          level, lambda); `score` is the D15 one (Gaussian: clean, flip: corrupted)
    best_lambda.csv       lambda with the lowest mean score per (game, kind, level), and the
                          lambdas whose 95% CI overlaps the best one's
    curves.csv            mean RMSE curve on a 50-point grid of episodes
    noise_alpha.json      tuned step size per (game, lambda)
    figures/*.png

    python scripts/export_results.py          (run control.stats first)
"""
from __future__ import annotations

import csv
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results"
E2_SRC, E3_SRC = ROOT / "outputs/exp2", ROOT / "outputs/noise_full"
E2, E3 = OUT / "exp2_critical_feedback", OUT / "exp3_reliability"
GRID = 50
METRICS = ("auc", "conv_steps", "conv_level", "paid_rate", "stuck", "relapse")


def ci95(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if len(v) < 2:
        return (float(v.mean()) if len(v) else np.nan), np.nan, len(v)
    return float(v.mean()), float(2.045 * v.std(ddof=1) / np.sqrt(len(v))), len(v)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- Experiment 2
def _curve(path):
    d = np.load(path)
    b = float(d["budget"])
    x = np.linspace(0, b, GRID)
    y = np.interp(x, d["env_steps"].astype(float), d["success"].astype(float))
    p = Path(path)
    return (p.parts[-4], float(p.parts[-3][4:]), p.parts[-2], float(p.stem.split("_seed")[0][3:])), y, b


def exp2():
    rows = list(csv.DictReader(open(E2_SRC / "run_metrics.csv")))
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        k = (r["game"], float(r["beta"]), r["condition"], float(r["lam"]))
        for m in METRICS:
            groups[k][m].append(float(r[m]))
    means = []
    for (g, b, c, lam), v in sorted(groups.items()):
        row = dict(game=g, beta=b, condition=c, lam=lam, n=len(v["auc"]))
        for m in METRICS:
            mu, h, _ = ci95(v[m])
            row[m], row[m + "_ci95"] = mu, h
        means.append(row)
    write_csv(E2 / "condition_means.csv", means)

    files = sorted(str(f) for f in (E2_SRC / "runs").glob("*/beta*/*/*.npz"))
    acc, budget = defaultdict(list), {}
    with ProcessPoolExecutor(11) as ex:
        for k, y, b in ex.map(_curve, files, chunksize=20):
            acc[k].append(y)
            budget[k[0]] = b
    curves = []
    for k, ys in sorted(acc.items()):
        m = np.mean(ys, axis=0)
        for i, (x, y) in enumerate(zip(np.linspace(0, budget[k[0]], GRID), m)):
            curves.append(dict(game=k[0], beta=k[1], condition=k[2], lam=k[3], env_steps=int(x), success=y))
    write_csv(E2 / "curves.csv", curves)
    for name in ("stats_primary", "stats_secondary", "stats_trend", "stats_lambda"):
        shutil.copy(E2_SRC / f"{name}.csv", E2 / f"{name}.csv")
    shutil.copy(E2_SRC / "alpha.json", E2 / "alpha.json")
    stats = {n: list(csv.DictReader(open(E2 / f"stats_{n}.csv"))) for n in ("primary", "secondary", "trend", "lambda")}
    return means, curves, stats


# ---------------------------------------------------------------- Experiment 3
def _auc(ep, y):
    return float(np.trapezoid(y, ep) / (ep[-1] - ep[0]))


def exp3():
    """Per-run AUC against both targets. The score follows D15: Gaussian runs against the clean
    V^pi, flip runs against the corrupted world's V^pi (what TD converges to)."""
    E3.mkdir(parents=True, exist_ok=True)
    shutil.copy(E3_SRC / "noise_alpha.json", E3 / "noise_alpha.json")
    (E3 / "figures").mkdir(exist_ok=True)
    for f in (E3_SRC / "figures").glob("*.png"):
        shutil.copy(f, E3 / "figures" / f.name)

    runs = defaultdict(list)  # (game, kind, level, lam, seed) -> [(episode, clean, target)]
    alpha = {}
    for src in (ROOT / "outputs/noise_full/results.csv", ROOT / "outputs/noise_full_lam05/results.csv"):
        with open(src, newline="") as f:
            for r in csv.DictReader(f):
                k = (r["game"], r["kind"], float(r["level"]), float(r["lam"]))
                runs[k + (int(r["seed"]),)].append((int(r["episode"]), float(r["rmse_clean"]),
                                                    float(r["rmse_target"])))
                alpha[k] = float(r["alpha"])
    cells = defaultdict(lambda: defaultdict(list))
    curve_acc = defaultdict(lambda: defaultdict(list))
    for (g, k, lv, lam, seed), v in runs.items():
        a = np.array(sorted(v))
        ep = a[:, 0]
        c = cells[(g, k, lv, lam)]
        c["auc_clean"].append(_auc(ep, a[:, 1]))
        c["auc_target"].append(_auc(ep, a[:, 2]))
        c["final_clean"].append(a[-1, 1])
        c["final_target"].append(a[-1, 2])
        for e, cl, tg in a:
            curve_acc[(g, k, lv, lam)][int(e)].append((cl, tg))
    summary = []
    for (g, k, lv, lam), c in sorted(cells.items()):
        row = dict(game=g, kind=k, level=lv, lam=lam, alpha=alpha[(g, k, lv, lam)], n=len(c["auc_clean"]))
        for m in ("auc_clean", "auc_target", "final_clean", "final_target"):
            row[m], row[m + "_ci95"], _ = ci95(c[m])
        key = "auc_clean" if k == "gaussian" else "auc_target"
        row["score"], row["score_ci95"] = row[key], row[key + "_ci95"]
        summary.append(row)
    write_csv(E3 / "summary.csv", summary)

    best_rows = []
    groups = defaultdict(list)
    for r in summary:
        groups[(r["game"], r["kind"], r["level"])].append(r)
    for (g, k, lv), rs in sorted(groups.items()):
        b = min(rs, key=lambda r: r["score"])
        tied = [r["lam"] for r in rs if r["score"] - r["score_ci95"] <= b["score"] + b["score_ci95"]]
        at = {r["lam"]: r["score"] for r in rs}
        best_rows.append(dict(game=g, kind=k, level=lv, scored_against="clean V" if k == "gaussian" else "corrupted V",
                              best_lam=b["lam"], best_score=b["score"], score_lam0=at[0.0], score_lam1=at[1.0],
                              lams_within_ci_of_best=" ".join(f"{x:g}" for x in tied)))
    write_csv(E3 / "best_lambda.csv", best_rows)

    curves = []
    for k, by_ep in sorted(curve_acc.items()):
        eps = np.array(sorted(by_ep))
        pick = np.unique(np.round(np.linspace(0, len(eps) - 1, GRID)).astype(int))
        for i in pick:
            v = np.array(by_ep[eps[i]])
            curves.append(dict(game=k[0], kind=k[1], level=k[2], lam=k[3], episode=int(eps[i]),
                               rmse_clean=v[:, 0].mean(), rmse_target=v[:, 1].mean()))
    write_csv(E3 / "curves.csv", curves)
    return summary, best_rows, curves


def main():
    OUT.mkdir(exist_ok=True)
    exp2()
    exp3()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
