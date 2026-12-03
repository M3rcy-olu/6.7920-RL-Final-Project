"""Experiment 2 formal statistics (D14): paired tests, multiple-comparison correction,
criticality trend tests and the lambda interaction.

Unit: one run seed (30 run seeds, 1000-1029). Every condition of a game is run on the
same seeds, so condition comparisons are paired by seed (the D14 plan).

Tests
-----
* Paired difference (per game/part, lambda): mean over seeds of metric(A) - metric(B),
  95% t interval, Cohen's d_z, and a two-sided sign-flip permutation p
  (20,000 random sign flips, fixed RNG; no normality assumption).
* Criticality trend:
    - Minigrid single rooms: per seed, the gain AUC(critical_room k) - AUC(noncritical_room k)
      of both worlds (8 values) regressed on the room's cost rank (1 = cost 0.1 ... 4 = cost 1)
      and its position in the chain (0..3). Cost and position are uncorrelated across the
      two worlds (Rev reverses the costs), so the two slopes separate "more critical rooms
      gain more" from "earlier rooms gain more". Sign-flip test on the per-seed slopes.
    - FrozenLake Part A bands: per seed, the slope of AUC over band criticality rank
      (low 1, mid 2, high 3). Sign-flip test on the per-seed slopes.
* Lambda interaction: OLS slope of the per-seed primary difference on lambda, with a
  permutation p from shuffling the lambda labels (20,000 shuffles).

Families and corrections
------------------------
* primary   critical vs non-critical, AUC, every game/part/beta and lambda: Holm over the
            whole family (the confirmatory claim).
* secondary each family below gets Benjamini-Hochberg (exploratory):
            conv   the primary contrasts on time to convergence (conv_steps)
            random critical vs random placement, AUC
            none   every feedback condition vs none, AUC and conv_level (the exploration
                   limitation)
            rooms  critical_room k vs noncritical_room k, AUC
* trend, lam   Holm within each family.

    python -m control.stats [--refresh]
writes outputs/exp2/run_metrics.csv (per-run cache) and outputs/exp2/stats_*.csv.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from control.analyze import run_metrics

ROOT = Path("outputs/exp2")
RUNS = ROOT / "runs"
CACHE = ROOT / "run_metrics.csv"
KEEP = ("auc", "conv_steps", "conv_level", "paid_rate", "stuck", "relapse")
LAMS = (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 0.9, 0.95, 1.0)
N_PERM = 20_000

# (label, game folder, beta of A, cond A, beta of B, cond B)
PRIMARY = [
    ("Minigrid Cost-Graded", "cost_graded", 0.5, "critical", 0.5, "noncritical"),
    ("Minigrid Rev", "cost_graded_rev", 0.5, "critical", 0.5, "noncritical"),
    ("CliffWalking A", "cliff_walking", 0.5, "critical", 0.5, "noncritical"),
    ("CliffWalking B", "cliff_walking", 0.5, "path_critical", 0.5, "path_noncritical"),
    ("FrozenLake A b0.5", "frozen_lake", 0.5, "high", 0.5, "low"),
    ("FrozenLake A b0.05", "frozen_lake", 0.05, "high", 0.05, "low"),
    ("FrozenLake B b0.05", "frozen_lake", 0.05, "path_critical", 0.05, "path_noncritical"),
]
RANDOM = [
    ("Minigrid Cost-Graded", "cost_graded", 0.5, "critical", 0.5, "random4"),
    ("Minigrid Rev", "cost_graded_rev", 0.5, "critical", 0.5, "random4"),
    ("CliffWalking A", "cliff_walking", 0.5, "critical", 0.5, "random2"),
    ("CliffWalking B", "cliff_walking", 0.5, "path_critical", 0.5, "path_random2"),
    ("FrozenLake A b0.5", "frozen_lake", 0.5, "high", 0.5, "random2"),
    ("FrozenLake A b0.05", "frozen_lake", 0.05, "high", 0.05, "random2"),
    ("FrozenLake B b0.05", "frozen_lake", 0.05, "path_critical", 0.05, "path_random1"),
]
FEEDBACK = {
    "cost_graded": [(0.5, c) for c in ("critical", "noncritical", "random4")],
    "cost_graded_rev": [(0.5, c) for c in ("critical", "noncritical", "random4")],
    "cliff_walking": [(0.5, c) for c in ("critical", "noncritical", "random2", "path_critical",
                                         "path_noncritical", "path_random2")],
    "frozen_lake": [(b, c) for b in (0.5, 0.05) for c in ("high", "mid", "low", "random2")]
                   + [(0.05, c) for c in ("path_critical", "path_noncritical", "path_random1")],
}
WORLD_LABEL = {"cost_graded": "Minigrid Cost-Graded", "cost_graded_rev": "Minigrid Rev",
               "cliff_walking": "CliffWalking", "frozen_lake": "FrozenLake"}
# Room cost rank (1 = wrong door costs 0.1 ... 4 = costs everything), by room position.
COST_RANK = {"cost_graded": (4, 3, 2, 1), "cost_graded_rev": (1, 2, 3, 4)}
BAND_RANK = {"low": 1, "mid": 2, "high": 3}


# ---------------------------------------------------------------- per-run table
def _one(path: str) -> dict:
    p = Path(path)
    m = run_metrics(p)
    lam, seed = p.stem.split("_seed")
    return dict(game=p.parts[-4], beta=float(p.parts[-3][4:]), condition=p.parts[-2], lam=float(lam[3:]),
                seed=int(seed), **{k: m[k] for k in KEEP})


def load(refresh=False, workers=11):
    if CACHE.exists() and not refresh:
        with open(CACHE, newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        files = sorted(str(f) for f in RUNS.glob("*/beta*/*/*.npz"))
        print(f"reading {len(files)} runs", flush=True)
        with ProcessPoolExecutor(workers) as ex:
            rows = list(ex.map(_one, files, chunksize=20))
        with open(CACHE, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    table = {}
    for r in rows:
        key = (r["game"], float(r["beta"]), r["condition"], float(r["lam"]))
        table.setdefault(key, {})[int(r["seed"])] = {k: float(r[k]) for k in KEEP}
    return table


def get(table, game, beta, cond, lam):
    """{seed: metrics}; 'none' lives only under beta 0.5."""
    return table.get((game, 0.5 if cond == "none" else beta, cond, lam), {})


# ---------------------------------------------------------------- tests
_RNG = np.random.default_rng(20261129)


def signflip_p(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    if len(v) < 2 or np.allclose(v, 0):
        return 1.0
    obs = abs(v.mean())
    signs = _RNG.choice((-1.0, 1.0), size=(N_PERM, len(v)))
    null = np.abs((signs * v).mean(axis=1))
    return float((1 + np.sum(null >= obs - 1e-15)) / (N_PERM + 1))


def _t975(df: int) -> float:
    """Two-sided 95% t quantile (no scipy); Cornish-Fisher expansion, exact to ~1e-4 for df >= 5."""
    z = 1.959964
    return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)         + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3)


def describe(v: np.ndarray) -> dict:
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 2:
        return dict(n=n, mean=np.nan, ci_lo=np.nan, ci_hi=np.nan, dz=np.nan, p=np.nan)
    sd = v.std(ddof=1)
    h = _t975(n - 1) * sd / np.sqrt(n)
    return dict(n=n, mean=v.mean(), ci_lo=v.mean() - h, ci_hi=v.mean() + h,
                dz=v.mean() / sd if sd > 0 else np.nan, p=signflip_p(v))


def diffs(a: dict, b: dict, key: str) -> np.ndarray:
    s = sorted(set(a) & set(b))
    return np.array([a[i][key] - b[i][key] for i in s])


def holm(ps):
    ps = np.asarray(ps, float)
    out = np.full(len(ps), np.nan)
    ok = np.flatnonzero(np.isfinite(ps))
    order = ok[np.argsort(ps[ok])]
    m, run = len(order), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[j]))
        out[j] = run
    return out


def bh(ps):
    ps = np.asarray(ps, float)
    out = np.full(len(ps), np.nan)
    ok = np.flatnonzero(np.isfinite(ps))
    order = ok[np.argsort(ps[ok])]
    m, run = len(order), 1.0
    for i in range(m - 1, -1, -1):
        j = order[i]
        run = min(run, ps[j] * m / (i + 1))
        out[j] = run
    return out


def contrast_rows(table, specs, key, family):
    rows = []
    for label, game, ba, ca, bb, cb in specs:
        for lam in LAMS:
            d = describe(diffs(get(table, game, ba, ca, lam), get(table, game, bb, cb, lam), key))
            rows.append(dict(family=family, test=label, a=ca, b=cb, beta=ba, lam=lam, metric=key, **d))
    return rows


def correct(rows, how):
    adj = (holm if how == "holm" else bh)([r["p"] for r in rows])
    for r, q in zip(rows, adj):
        r["p_adj"], r["correction"] = q, how
    return rows


def room_trend(table):
    """Per lambda: per-seed OLS of the room gain on cost rank and position (both worlds)."""
    rows = []
    for lam in LAMS:
        b_cost, b_pos = [], []
        seeds = None
        gains = {}
        for game, ranks in COST_RANK.items():
            for k in range(4):
                g = diffs(get(table, game, 0.5, f"critical_room{k}", lam),
                          get(table, game, 0.5, f"noncritical_room{k}", lam), "auc")
                s = sorted(set(get(table, game, 0.5, f"critical_room{k}", lam))
                           & set(get(table, game, 0.5, f"noncritical_room{k}", lam)))
                gains[(game, k)] = dict(zip(s, g))
                seeds = set(s) if seeds is None else seeds & set(s)
        X = np.array([[1.0, COST_RANK[game][k], k] for game in COST_RANK for k in range(4)])
        for s in sorted(seeds):
            y = np.array([gains[(game, k)][s] for game in COST_RANK for k in range(4)])
            coef = np.linalg.lstsq(X, y, rcond=None)[0]
            b_cost.append(coef[1])
            b_pos.append(coef[2])
        for name, v in (("cost rank", b_cost), ("position", b_pos)):
            rows.append(dict(family="trend", test=f"Minigrid rooms: gain vs {name}", a="per seed slope",
                             b="", beta=0.5, lam=lam, metric="auc gain", **describe(np.array(v))))
    return rows


def band_trend(table):
    rows = []
    for beta in (0.5, 0.05):
        for lam in LAMS:
            runs = {c: get(table, "frozen_lake", beta, c, lam) for c in BAND_RANK}
            seeds = sorted(set.intersection(*(set(r) for r in runs.values())))
            x = np.array([BAND_RANK[c] for c in BAND_RANK], float)
            slopes = [np.polyfit(x, [runs[c][s]["auc"] for c in BAND_RANK], 1)[0] for s in seeds]
            rows.append(dict(family="trend", test=f"FrozenLake A b{beta}: AUC vs band rank", a="per seed slope",
                             b="", beta=beta, lam=lam, metric="auc", **describe(np.array(slopes))))
    return rows


def lam_interaction(table):
    rows = []
    for label, game, ba, ca, bb, cb in PRIMARY:
        x, y = [], []
        for lam in LAMS:
            d = diffs(get(table, game, ba, ca, lam), get(table, game, bb, cb, lam), "auc")
            d = d[np.isfinite(d)]
            x += [lam] * len(d)
            y += list(d)
        x, y = np.array(x), np.array(y)
        slope = np.polyfit(x, y, 1)[0]
        null = np.array([np.polyfit(_RNG.permutation(x), y, 1)[0] for _ in range(N_PERM // 4)])
        p = float((1 + np.sum(np.abs(null) >= abs(slope) - 1e-15)) / (len(null) + 1))
        # gap at small lambda (<= 0.5) vs large (>= 0.9), as a readable effect size
        lo, hi = y[x <= 0.5].mean(), y[x >= 0.9].mean()
        rows.append(dict(family="lam", test=label, a=ca, b=cb, beta=ba, lam="all", metric="auc diff vs lambda",
                         n=len(y), mean=slope, ci_lo=lo, ci_hi=hi, dz=np.nan, p=p))
    return rows


def write(rows, name):
    path = ROOT / f"stats_{name}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="re-read every run file")
    a = ap.parse_args(argv)
    t = load(a.refresh)
    primary = correct(contrast_rows(t, PRIMARY, "auc", "primary"), "holm")
    conv = correct(contrast_rows(t, PRIMARY, "conv_steps", "conv"), "bh")
    rand = correct(contrast_rows(t, RANDOM, "auc", "random"), "bh")
    none = []
    for game, conds in FEEDBACK.items():
        specs = [(f"{WORLD_LABEL[game]} {c} b{b}", game, b, c, 0.5, "none") for b, c in conds]
        none += contrast_rows(t, specs, "auc", "none") + contrast_rows(t, specs, "conv_level", "none")
    none = correct(none, "bh")
    rooms = correct(contrast_rows(t, [(f"{WORLD_LABEL[g]} room {k}", g, 0.5, f"critical_room{k}", 0.5,
                                       f"noncritical_room{k}") for g in COST_RANK for k in range(4)],
                                  "auc", "rooms"), "bh")
    trend = correct(room_trend(t) + band_trend(t), "holm")
    lam = correct(lam_interaction(t), "holm")
    for name, rows in (("primary", primary), ("secondary", conv + rand + none + rooms), ("trend", trend),
                       ("lambda", lam)):
        print("wrote", write(rows, name))


if __name__ == "__main__":
    main()
