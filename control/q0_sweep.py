"""Q0 / exploration sweep for Experiment 2 (D14): fixes the Q0 confound.

With max-return Q0 and fixed epsilon = 0.1, feedback lowers the true values of
late states (only 1 - beta is left there), so Q0 is far more optimistic in the
feedback conditions and they explore much longer. This sweep compares
exploration settings on the placement-blind conditions (none and random
placement) at beta = 0.5. Critical and non-critical are deliberately not run,
so the choice cannot be steered by the comparison the experiment tests:

* fixed epsilon = 0.1 with Q0 at 100%, 50%, 25% and 0% of the way from the
  return of the worst route to the max return (chain: 1, .5, .25, 0;
  CliffWalking: 0, -3.25, -6.5, -13);
* epsilon falling linearly 1 -> 0.05 over the first 80% of the budget (in steps)
  with Q0 = 0, as in the Q-learning baselines.

Per (setting, lambda) alpha is picked on the no-feedback condition (best mean
AUC over the alpha grid), as the main tuning does, and every condition is then
read at that alpha. Tuning seeds 0-9, game step limits and budgets as in
control.full.

    python -m control.q0_sweep --out outputs/exp2/q0_sweep.csv
"""
from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from control.full import BUDGET, STEP_LIMIT, success_auc
from control.run import TUNE_SEEDS, run_one

GAMES = ("MiniGrid-Proj-Chain-Cost-Graded-v0", "CliffWalking-v1")
# Placement-blind conditions only: the setting is chosen without seeing critical vs non-critical.
CONDITIONS = {"MiniGrid-Proj-Chain-Cost-Graded-v0": ("none", "random4"),
              "CliffWalking-v1": ("none", "random2")}
# (label, q0, epsilon start, epsilon end or None for fixed)
SETTINGS = {"MiniGrid-Proj-Chain-Cost-Graded-v0": [("q0=1", 1.0, 0.1, None), ("q0=0.5", 0.5, 0.1, None),
                                                    ("q0=0.25", 0.25, 0.1, None), ("q0=0", 0.0, 0.1, None),
                                                    ("decay,q0=0", 0.0, 1.0, 0.05)],
            "CliffWalking-v1": [("q0=0", 0.0, 0.1, None), ("q0=-3.25", -3.25, 0.1, None),
                                ("q0=-6.5", -6.5, 0.1, None), ("q0=-13", -13.0, 0.1, None),
                                ("decay,q0=0", 0.0, 1.0, 0.05)]}
LAMS = (0.0, 0.5, 0.9, 1.0)
ALPHAS = (0.05, 0.2, 0.5)


def _job(args):
    g, label, q0, eps, eps_end, cond, lam, alpha, seed = args
    o = run_one(g, cond, lam, alpha, seed, step_limit=STEP_LIMIT[g], budget=BUDGET[g], q0=q0, epsilon=eps,
                eps_end=eps_end)
    succ = o["success"]
    hit = np.flatnonzero(succ >= 1 - 1e-9)
    n_ep = max(1, o["w_episodes"].sum())
    first = slice(0, max(1, len(succ) // 5))  # first fifth of the tests
    return dict(game=g, setting=label, condition=cond, lam=lam, alpha=alpha, seed=seed, auc=success_auc(o),
                final_success=float(succ[-1]), late_success=float(succ[len(succ) * 4 // 5:].mean()),
                stuck=int(not hit.size), steps_to_success=int(o["env_steps"][hit[0]]) if hit.size else -1,
                cut_share=float(o["w_cut"].sum() / n_ep),
                early_cut_share=float(o["w_cut"][first].sum() / max(1, o["w_episodes"][first].sum())),
                paid_rate=float(o["w_paid"].sum() / n_ep / max(1, o["n_points"])) if o["n_points"] else 0.0)


def summarize(rows):
    """Per (game, setting, lambda): alpha chosen on none, then every condition at it."""
    out = []
    keys = sorted({(r["game"], r["setting"], r["lam"]) for r in rows}, key=str)
    for g, st, lam in keys:
        sub = [r for r in rows if r["game"] == g and r["setting"] == st and r["lam"] == lam]
        none = {a: np.mean([r["auc"] for r in sub if r["condition"] == "none" and r["alpha"] == a])
                for a in {r["alpha"] for r in sub}}
        a_best = max(none, key=none.get)
        for cond in CONDITIONS[g]:
            rs = [r for r in sub if r["condition"] == cond and r["alpha"] == a_best]
            out.append(dict(game=g, setting=st, lam=lam, alpha=a_best, condition=cond,
                            auc=np.mean([r["auc"] for r in rs]), auc_sd=np.std([r["auc"] for r in rs]),
                            late_success=np.mean([r["late_success"] for r in rs]),
                            stuck=sum(r["stuck"] for r in rs), n=len(rs),
                            cut_share=np.mean([r["cut_share"] for r in rs]),
                            early_cut_share=np.mean([r["early_cut_share"] for r in rs]),
                            paid_rate=np.mean([r["paid_rate"] for r in rs])))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", nargs="+", default=list(GAMES))
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--out", default="outputs/exp2/q0_sweep.csv")
    a = ap.parse_args(argv)
    jobs = [(g, lab, q0, e0, e1, c, lam, al, s) for g in a.games for (lab, q0, e0, e1) in SETTINGS[g]
            for c in CONDITIONS[g] for lam in LAMS for al in ALPHAS for s in TUNE_SEEDS]
    # long chain runs first so the pool stays busy
    jobs.sort(key=lambda j: j[0].startswith("Cliff"))
    print(f"{len(jobs)} runs", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    with open(out, "w", newline="") as f, ProcessPoolExecutor(a.workers) as ex:
        w = None
        for i, row in enumerate(ex.map(_job, jobs, chunksize=1), 1):
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader()
            w.writerow(row)
            rows.append(row)
            if i % 100 == 0:
                f.flush()
                print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    summ = summarize(rows)
    with open(out.with_name(out.stem + "_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
