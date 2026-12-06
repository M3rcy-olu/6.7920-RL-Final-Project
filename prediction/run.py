"""TD(lambda) prediction of a frozen policy under corrupted rewards.

One run = one (game, corruption kind, level, lambda, alpha, seed). Episodes are
simulated from the exact model (same dynamics as the gym env, much faster), the
learner sees corrupted rewards, and error is logged against two targets:

* ``rmse_clean``: the clean world's V^pi (what we want the agent to learn);
* ``rmse_target``: V^pi of the corrupted world's expected reward, the fixed
  point TD actually converges to. For Gaussian noise the two are the same; for
  flips the gap between them is the bias the corruption causes.

Errors are root-mean-square over states, weighted by the policy's expected
visits per episode (states it never reaches carry no weight).

Usage (sweep, writes one CSV row per logged point)::

    python -m prediction.run --games all --kinds gaussian flip --seeds 10 --out outputs/noise_pilot.csv
"""
from __future__ import annotations

import argparse
import csv
import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from prediction.corruption import corrupt, expected_reward_factor
from prediction.model import exact_values, load_policy, make_model, occupancy, policy_matrix
from td.learner import LinearTD

GAMES = {
    # env id: (policy file, episodes in the pilot budget)
    "MiniGrid-Proj-Chain-Base-v0": ("q_learning/policies/chain_base.json", 1000),
    "CliffWalking-v1": ("q_learning/policies/cliff_walking.json", 5000),
    "FrozenLake-v1": ("q_learning/policies/frozen_lake.json", 3000),
}
FALLBACK_DIR = Path("outputs/baselines")  # Jenny's chain policies until PR #7 is merged
LEVELS = {"gaussian": (0.0, 0.1, 0.5, 1.0, 2.0), "flip": (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)}  # p = 0.5: expected reward 0 (kept as a bound)
LAMS = (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 0.9, 0.95, 1.0)  # D6 grid {0, .5, .8, .9, .95, 1} plus .2, .4, .6
ALPHAS = (0.003, 0.01, 0.03, 0.1, 0.3, 0.5)
EPSILON = 0.1
GAMMA = 0.99

_CACHE: dict = {}


def policy_path(env_id: str) -> Path:
    p = Path(GAMES[env_id][0])
    return p if p.exists() else FALLBACK_DIR / p.name


def setup(env_id: str, kind: str, level: float, gamma: float = GAMMA, epsilon: float = EPSILON):
    """Model, policy matrix, both targets and state weights (cached per process)."""
    key = (env_id, kind, level, gamma, epsilon)
    if key not in _CACHE:
        base = (env_id, gamma, epsilon)
        if base not in _CACHE:
            model = make_model(env_id)
            policy = load_policy(policy_path(env_id))
            pi = policy_matrix(model, policy, epsilon)
            v = exact_values(model, pi, gamma)
            d = occupancy(model, pi, policy.max_steps)
            _CACHE[base] = (model, pi, v, d / d.sum(), policy.max_steps)
        model, pi, v, weights, max_steps = _CACHE[base]
        factor = expected_reward_factor(kind, level)
        v_target = v if factor == 1.0 else exact_values(model, pi, gamma, model.reward * factor)
        _CACHE[key] = (model, pi, v, v_target, weights, max_steps)
    return _CACHE[key]


def run_one(env_id, kind, level, lam, alpha, seed, *, episodes=None, gamma=GAMMA,
            epsilon=EPSILON, n_logs=50):
    model, pi, v_clean, v_target, weights, max_steps = setup(env_id, kind, level, gamma, epsilon)
    episodes = episodes or GAMES[env_id][1]
    env_ss, noise_ss = np.random.SeedSequence(seed).spawn(2)
    rng, noise_rng = np.random.default_rng(env_ss), np.random.default_rng(noise_ss)
    cum_pi = np.cumsum(pi, axis=1)
    cum_p = np.cumsum(model.prob, axis=2)
    learner = LinearTD(model.n_states, alpha=alpha, gamma=gamma, lam=lam)
    log_at = set(np.unique(np.geomspace(1, episodes, n_logs).astype(int)))

    def err(target):
        diff = learner.weights - target
        return float(np.sqrt(weights @ diff**2))

    rows, steps_total, truncated = [], 0, 0
    start_cdf = np.cumsum(model.start)
    for ep in range(1, episodes + 1):
        s = int(np.searchsorted(start_cdf, rng.random(), side="right"))
        learner.begin_episode(np.array([s]))
        for t in range(max_steps):
            a = int(np.searchsorted(cum_pi[s], rng.random(), side="right"))
            k = int(np.searchsorted(cum_p[s, a], rng.random(), side="right"))
            k = min(k, model.prob.shape[2] - 1)
            s2, r, done = int(model.next[s, a, k]), float(model.reward[s, a, k]), bool(model.done[s, a, k])
            cut = not done and t == max_steps - 1
            learner.observe(corrupt(r, kind, level, noise_rng), np.array([s2]),
                            terminated=done, truncated=cut)
            steps_total += 1
            s = s2
            if done:
                break
        truncated += cut
        if ep in log_at:
            rows.append(dict(episode=ep, env_steps=steps_total,
                             rmse_clean=err(v_clean), rmse_target=err(v_target)))
    for row in rows:
        row.update(game=env_id, kind=kind, level=level, lam=lam, alpha=alpha, seed=seed,
                   gamma=gamma, epsilon=epsilon, truncated_frac=truncated / episodes)
    return rows


def _job(args):
    return run_one(*args)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", nargs="+", default=["all"])
    ap.add_argument("--kinds", nargs="+", default=["gaussian", "flip"])
    ap.add_argument("--lams", nargs="+", type=float, default=list(LAMS))
    ap.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS))
    ap.add_argument("--levels", nargs="+", type=float, default=None,
                    help="override the per-kind level grid")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="outputs/noise_pilot.csv")
    a = ap.parse_args(argv)
    games = list(GAMES) if a.games == ["all"] else a.games
    jobs = [(g, k, lv, lam, al, sd)
            for g in games for k in a.kinds for lv in (a.levels or LEVELS[k])
            for lam, al, sd in itertools.product(a.lams, a.alphas, range(a.seeds))]
    print(f"{len(jobs)} runs on {a.workers} workers")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0, done = time.time(), 0
    with open(a.out, "w", newline="") as f, ProcessPoolExecutor(a.workers) as ex:
        writer = None
        for rows in ex.map(_job, jobs, chunksize=4):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            done += 1
            if done % max(1, len(jobs) // 20) == 0:
                f.flush()
                print(f"{done}/{len(jobs)} runs, {time.time() - t0:.0f}s", flush=True)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
