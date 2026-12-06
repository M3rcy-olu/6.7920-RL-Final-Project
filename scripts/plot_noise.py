"""Figures and a tidy summary table for the noise (reliability) experiment.

Reads ``outputs/noise_full/results.csv`` plus ``outputs/noise_full_lam05/results.csv``
(lambda = 0.5 was run separately), and writes to ``outputs/noise_full/figures/``:

* ``summary.csv``: one row per (game, kind, level, lambda) with mean and 95% CI
  of the normalized RMSE AUC and of the final RMSE, over seeds.
* ``fig1_auc_vs_lambda.png``: AUC vs lambda, one line per noise level.
* ``fig2_best_lambda.png``: best lambda vs noise level.
* ``fig3_curves_<game>.png``: RMSE learning curves at a few lambdas.
* ``fig4_flip_bias.png``: final error vs the clean and the corrupted targets.

    python scripts/plot_noise.py
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [ROOT / "outputs/noise_full/results.csv", ROOT / "outputs/noise_full_lam05/results.csv"]
OUT = ROOT / "outputs/noise_full/figures"

GAMES = ["MiniGrid-Proj-Chain-Base-v0", "CliffWalking-v1", "FrozenLake-v1"]
SHORT = {"MiniGrid-Proj-Chain-Base-v0": "Chain Base", "CliffWalking-v1": "CliffWalking", "FrozenLake-v1": "FrozenLake"}
KINDS = ["gaussian", "flip"]
KIND_LABEL = {"gaussian": "Gaussian noise (σ)", "flip": "Sign flips (p)"}
# Ordinal blue ramp (light -> dark = low -> high noise), from the dataviz reference palette.
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e6e5e1"


def load():
    """runs[(game, kind, level, lam, seed)] = (episodes, rmse_clean, rmse_target, alpha)."""
    acc = defaultdict(lambda: ([], [], []))
    alpha = {}
    for path in SOURCES:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                key = (r["game"], r["kind"], float(r["level"]), float(r["lam"]), int(r["seed"]))
                e, c, t = acc[key]
                e.append(int(r["episode"]))
                c.append(float(r["rmse_clean"]))
                t.append(float(r["rmse_target"]))
                alpha[key] = float(r["alpha"])
    runs = {}
    for key, (e, c, t) in acc.items():
        o = np.argsort(e)
        runs[key] = (np.array(e)[o], np.array(c)[o], np.array(t)[o], alpha[key])
    # Level 0 is the same clean run for both kinds: copy it under "flip" too.
    for (g, k, lv, lam, s), v in list(runs.items()):
        if k == "gaussian" and lv == 0.0:
            runs[(g, "flip", 0.0, lam, s)] = v
    return runs


def auc(ep, y):
    return float(np.trapezoid(y, ep) / (ep[-1] - ep[0]))


def mean_ci(x):
    x = np.asarray(x)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def summarize(runs):
    cells = defaultdict(list)
    for (g, k, lv, lam, s), (ep, c, t, a) in runs.items():
        cells[(g, k, lv, lam)].append((auc(ep, c), c[-1], t[-1], a))
    table = []
    for (g, k, lv, lam), vals in sorted(cells.items()):
        v = np.array(vals)
        am, ac = mean_ci(v[:, 0])
        fm, fc = mean_ci(v[:, 1])
        tm, tc = mean_ci(v[:, 2])
        table.append(dict(game=g, kind=k, level=lv, lam=lam, alpha=v[0, 3], n_seeds=len(v),
                          auc_mean=am, auc_ci95=ac, final_clean_mean=fm, final_clean_ci95=fc,
                          final_target_mean=tm, final_target_ci95=tc))
    return table


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def levels_of(table, g, k):
    return sorted({r["level"] for r in table if r["game"] == g and r["kind"] == k})


def fig_auc_vs_lambda(table):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
    for i, k in enumerate(KINDS):
        for j, g in enumerate(GAMES):
            ax = axes[i, j]
            style(ax)
            for n, lv in enumerate(levels_of(table, g, k)):
                rs = sorted((r for r in table if r["game"] == g and r["kind"] == k and r["level"] == lv),
                            key=lambda r: r["lam"])
                lam = np.array([r["lam"] for r in rs])
                m = np.array([r["auc_mean"] for r in rs])
                ci = np.array([r["auc_ci95"] for r in rs])
                col = RAMP[n]
                ax.fill_between(lam, m - ci, m + ci, color=col, alpha=0.18, linewidth=0)
                ax.plot(lam, m, color=col, linewidth=2, marker="o", markersize=4, label=f"{lv:g}")
                b = int(np.argmin(m))
                ax.plot(lam[b], m[b], marker="*", markersize=13, color=col, markeredgecolor="white", zorder=5)
            ax.set_title(f"{SHORT[g]} — {KIND_LABEL[k]}", fontsize=10, color=INK, loc="left")
            ax.set_xlabel("λ", color=MUTED)
            if j == 0:
                ax.set_ylabel("RMSE vs clean V^π\n(area under curve, lower = better)", color=MUTED, fontsize=9)
            if j == len(GAMES) - 1:
                ax.legend(title="noise level", fontsize=7, title_fontsize=7, frameon=False,
                          loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("Learning error across λ at each noise level (mean ± 95% CI, 30 seeds; ★ = best λ)",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.savefig(OUT / "fig1_auc_vs_lambda.png", dpi=150)
    plt.close(fig)


def fig_best_lambda(table):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True, sharey=True)
    markers = ["o", "s", "^"]
    cols = ["#2a78d6", "#e87b2e", "#3a9e6b"]  # categorical: one hue per game
    for ax, k in zip(axes, KINDS):
        style(ax)
        for gi, g in enumerate(GAMES):
            lvs = levels_of(table, g, k)
            best, lo, hi = [], [], []
            for lv in lvs:
                rs = [r for r in table if r["game"] == g and r["kind"] == k and r["level"] == lv]
                rb = min(rs, key=lambda r: r["auc_mean"])
                best.append(rb["lam"])
                # lambdas whose CI overlaps the best one: "statistically tied" range
                tied = [r["lam"] for r in rs if r["auc_mean"] - r["auc_ci95"] <= rb["auc_mean"] + rb["auc_ci95"]]
                lo.append(min(tied))
                hi.append(max(tied))
            x = np.arange(len(lvs)) + (gi - 1) * 0.12
            best, lo, hi = map(np.array, (best, lo, hi))
            ax.errorbar(x, best, yerr=[best - lo, hi - best], color=cols[gi], marker=markers[gi],
                        markersize=7, linewidth=2, capsize=3, label=SHORT[g])
            ax.set_xticks(np.arange(len(lvs)), [f"{v:g}" for v in lvs])
        ax.set_title(KIND_LABEL[k], fontsize=10, color=INK, loc="left")
        ax.set_xlabel("noise level", color=MUTED)
        ax.set_ylim(-0.05, 1.05)
    axes[0].set_ylabel("best λ (bars = λs tied within CI)", color=MUTED, fontsize=9)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Does more noise favour a different λ?", fontsize=12, color=INK, x=0.01, ha="left")
    fig.savefig(OUT / "fig2_best_lambda.png", dpi=150)
    plt.close(fig)


def fig_curves(runs, g, lams=(0.0, 0.5, 0.9, 1.0)):
    fig, axes = plt.subplots(2, len(lams), figsize=(14, 6.5), constrained_layout=True, sharey="row")
    for i, k in enumerate(KINDS):
        lvs = sorted({key[2] for key in runs if key[0] == g and key[1] == k})
        for j, lam in enumerate(lams):
            ax = axes[i, j]
            style(ax)
            for n, lv in enumerate(lvs):
                cs = [v for key, v in runs.items() if key[:4] == (g, k, lv, lam)]
                if not cs:
                    continue
                ep = cs[0][0]
                y = np.array([c[1] for c in cs])
                m, ci = y.mean(0), 1.96 * y.std(0, ddof=1) / np.sqrt(len(y))
                ax.fill_between(ep, m - ci, m + ci, color=RAMP[n], alpha=0.18, linewidth=0)
                ax.plot(ep, m, color=RAMP[n], linewidth=2, label=f"{lv:g}")
            ax.set_xscale("log")
            ax.set_title(f"λ = {lam:g} — {KIND_LABEL[k]}", fontsize=9, color=INK, loc="left")
            if i == 1:
                ax.set_xlabel("episode (log scale)", color=MUTED)
            if j == 0:
                ax.set_ylabel("RMSE vs clean V^π", color=MUTED, fontsize=9)
            if j == len(lams) - 1:
                ax.legend(title="level", fontsize=7, title_fontsize=7, frameon=False)
    fig.suptitle(f"{SHORT[g]}: learning curves (mean ± 95% CI, 30 seeds)", fontsize=12, color=INK, x=0.01, ha="left")
    fig.savefig(OUT / f"fig3_curves_{SHORT[g].replace(' ', '_').lower()}.png", dpi=150)
    plt.close(fig)


def fig_flip_bias(table, lam=0.9):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, g in zip(axes, GAMES):
        style(ax)
        rs = sorted((r for r in table if r["game"] == g and r["kind"] == "flip" and r["lam"] == lam),
                    key=lambda r: r["level"])
        p = np.array([r["level"] for r in rs])
        for key, lab, col in (("final_clean", "vs clean V^π (what we want)", "#2a78d6"),
                              ("final_target", "vs corrupted-world V^π (TD fixed point)", "#e87b2e")):
            m = np.array([r[f"{key}_mean"] for r in rs])
            ci = np.array([r[f"{key}_ci95"] for r in rs])
            ax.errorbar(p, m, yerr=ci, color=col, marker="o", markersize=6, linewidth=2, capsize=3, label=lab)
        ax.set_title(SHORT[g], fontsize=10, color=INK, loc="left")
        ax.set_xlabel("flip probability p", color=MUTED)
    axes[0].set_ylabel(f"final RMSE (λ = {lam:g})", color=MUTED, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Sign flips bias the target: the gap between the lines is bias, not slow learning",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.savefig(OUT / "fig4_flip_bias.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load()
    table = summarize(runs)
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    fig_auc_vs_lambda(table)
    fig_best_lambda(table)
    for g in GAMES:
        fig_curves(runs, g)
    fig_flip_bias(table)
    print(f"wrote {len(table)} summary rows and figures to {OUT}")


if __name__ == "__main__":
    main()
