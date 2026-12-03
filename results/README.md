# Results

Small, shareable tables for Experiments 2 and 3. The raw runs (one `.npz` or CSV row per
run, several GB) stay in `outputs/`, which is git-ignored. Rebuild this folder with:

```
python -m control.stats              # Experiment 2 statistical tests -> outputs/exp2/stats_*.csv
python scripts/export_results.py     # copies and summarises into results/
```

Experiment 1 (reward delay) is Jenny's, in her Overleaf slides.

## Experiment 2: feedback at critical vs non-critical states (`exp2_critical_feedback/`)

Sarsa(λ) control. A bonus β is paid the first time per episode the learner reaches a
feedback point. Design and every decision: D14 in the decision record. Code: `control/`.

| File | One row per | What it holds |
|---|---|---|
| `condition_means.csv` | game, β, condition, λ | Mean and 95% CI over 30 run seeds of success AUC, steps to first success, converged level, paid rate, stuck share, relapse |
| `curves.csv` | game, β, condition, λ, step | Mean greedy-test success on a 50-point grid of environment steps |
| `stats_primary.csv` | game/part, λ | Critical minus non-critical success AUC: paired sign-flip test, Holm over all 63 tests (the confirmatory claim) |
| `stats_secondary.csv` | family, test, λ, metric | Exploratory tests, Benjamini–Hochberg per family: `conv` (steps to first success), `random` (critical vs random), `none` (each condition vs no feedback), `rooms` (single rooms) |
| `stats_trend.csv` | test, λ | Minigrid room gain regressed on cost rank and position; FrozenLake AUC on band rank. Holm |
| `stats_lambda.csv` | test | Slope of the critical advantage on λ. Here `ci_lo` and `ci_hi` hold the mean gap at λ ≤ 0.5 and λ ≥ 0.9. Holm |
| `alpha.json` | game, λ | Tuned step size |

Games and parts: `cost_graded` and `cost_graded_rev` (Minigrid, visit-matched by design);
`cliff_walking` and `frozen_lake` Part A (`critical`/`noncritical`, `high`/`mid`/`low`: global
Q* criticality) and Part B (`path_*`: fixed points on the route the exploring learner takes).
`none` is stored under β = 0.5 and is shared by both FrozenLake β values.

Headline: in Minigrid, critical feedback beats non-critical at every λ from 0 to 0.9 in both
worlds (Holm p ≤ 0.004), and the advantage shrinks as λ grows. CliffWalking and FrozenLake
show no clean critical advantage, for the visitation reasons in D14. The single-room gains
follow position in the chain, not cost.

## Experiment 3: reliability of feedback (`exp3_reliability/`)

TD(λ) prediction of a fixed ε-greedy policy with corrupted nonzero rewards (Gaussian σ|r|,
or sign flips with probability p). Design: D15. Code: `prediction/`.

| File | One row per | What it holds |
|---|---|---|
| `summary.csv` | game, kind, level, λ | Mean and 95% CI over 30 seeds of error AUC and final RMSE against the clean V^π and the corrupted world's V^π. `score` is the D15 score: clean for Gaussian, corrupted for flips |
| `best_lambda.csv` | game, kind, level | λ with the lowest mean score, and every λ whose CI overlaps it |
| `curves.csv` | game, kind, level, λ, episode | Mean RMSE (both targets) on a 50-point grid of episodes |
| `noise_alpha.json` | game, λ | Step size tuned on clean rewards, then fixed |
| `figures/` | | Plots from `scripts/plot_noise.py`. Note: their AUC panels score flips against the clean V^π |

Level 0 is run once, under `gaussian`; it is the clean baseline for both kinds.

Headline: the best λ under noise depends on the game. In the chain world it falls from 0.95
(clean) to 0.8, and to 0 at σ = 2 or flips p ≥ 0.2. In CliffWalking it rises to 1. In
FrozenLake it stays at 0.5–0.8. Caveat: CliffWalking's λ = 1 and FrozenLake's λ ≥ 0.95 sit at
the smallest tuned step size (0.003), which also averages noise.
