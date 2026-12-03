"""Exact check that feedback does not change the best policy (D14).

For each game and condition, the world with feedback is solved exactly. Its
state is (state, which points have already paid this episode), because each
point pays at most once per episode. The optimal policy of that world is then
evaluated in the unmodified world (original rewards, no feedback). If it earns
less than the unmodified optimum, the feedback changed what the agent should
do, and the condition is reported (Mercy decides what to do).

Random placement is checked for the draws of the given run seeds.

    python -m control.check --seeds 30 --out outputs/exp2/policy_check.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from control.games import BETA, GAMES, GAMMA, condition_names, draw_condition, get_game, make_feedback
from control.run import RUN_SEED_START


def _augmented(game, fb, gamma, with_feedback: bool):
    """(next, prob, reward, done) over (mask, state, action, outcome)."""
    m = game.model
    n = fb.n
    M = 1 << n
    S, A, K = m.prob.shape
    base = m.reward.copy()
    if with_feedback and n:
        pos = base > 0
        base = np.where(pos, base * fb.goal_factor, base) + np.where(m.done, fb.goal_charge, 0.0)
    nxt = np.empty((M, S, A, K), dtype=np.int64)
    rew = np.empty((M, S, A, K))
    for mask in range(M):
        new_mask = np.full(S, mask, dtype=np.int64)
        bonus = np.zeros((S, A))
        for s in np.flatnonzero(fb.point_of >= 0):
            p = fb.point_of[s]
            if not mask >> p & 1:
                new_mask[s] = mask | (1 << p)
                if with_feedback:
                    bonus[s] = -fb.size
                    bonus[s, fb.good[s]] = fb.size
        nxt[mask] = new_mask[:, None, None] * S + m.next
        rew[mask] = base + bonus[:, :, None]
    prob = np.broadcast_to(m.prob, (M, S, A, K))
    done = np.broadcast_to(m.done, (M, S, A, K))
    return nxt.reshape(M * S, A, K), prob.reshape(M * S, A, K), rew.reshape(M * S, A, K), done.reshape(M * S, A, K)


def _solve(nxt, prob, rew, done, gamma, tol=1e-11, max_iter=200_000):
    v = np.zeros(nxt.shape[0])
    for _ in range(max_iter):
        q = (prob * (rew + gamma * np.where(done, 0.0, v[nxt]))).sum(axis=2)
        v_new = q.max(axis=1)
        if np.abs(v_new - v).max() < tol:
            return q
        v = v_new
    raise RuntimeError("value iteration did not converge")


def _evaluate(pi, nxt, prob, rew, done, gamma, tol=1e-11, max_iter=200_000):
    w = pi[..., None] * prob
    r = (w * rew).sum(axis=(1, 2))
    cont = w * ~done
    v = np.zeros(nxt.shape[0])
    for _ in range(max_iter):
        v_new = r + gamma * (cont * v[nxt]).sum(axis=(1, 2))
        if np.abs(v_new - v).max() < tol:
            return v_new
        v = v_new
    raise RuntimeError("policy evaluation did not converge")


def feedback_values(game, fb, gamma: float = GAMMA, horizon: int = 10_000) -> np.ndarray:
    """Optimal state values of the feedback world, one per state, for the Q-error metric.

    The feedback world is Markov only in (mask of paid points, state), so each
    state's value is averaged over masks, weighted by how often the optimal
    feedback-world policy (ties uniform) reaches (mask, state) from the start.
    States it never reaches use mask 0 (no point paid). With no points this is V*.
    """
    if fb.n == 0:
        return game.q_star.max(axis=1)
    nxt, prob, rew, done = _augmented(game, fb, gamma, with_feedback=True)
    q = _solve(nxt, prob, rew, done, gamma)
    v = q.max(axis=1)
    best = q >= v[:, None] - 1e-9
    pi = best / best.sum(axis=1, keepdims=True)
    S = game.n_states
    flow_w = pi[..., None] * prob * ~done
    d = np.zeros(nxt.shape[0])
    d[:S] = game.model.start
    occ = np.zeros_like(d)
    for _ in range(horizon):
        occ += d
        d = np.bincount(nxt.ravel(), weights=(d[:, None, None] * flow_w).ravel(), minlength=d.size)
        if d.sum() < 1e-12:
            break
    occ, v = occ.reshape(-1, S), v.reshape(-1, S)
    tot = occ.sum(axis=0)
    return np.where(tot > 0, (occ * v).sum(axis=0) / np.maximum(tot, 1e-300), v[0])


def check_condition(env_id: str, points: tuple, tie_seed, gamma: float = GAMMA, beta: float = BETA) -> dict:
    """tie_seed: the run's tie-breaking SeedSequence (or any seed), so the oracle matches the run."""
    g = get_game(env_id)
    fb = make_feedback(env_id, points, np.random.default_rng(tie_seed), beta)
    aug_fb = _augmented(g, fb, gamma, with_feedback=True)
    q_fb = _solve(*aug_fb, gamma)
    best = q_fb >= q_fb.max(axis=1, keepdims=True) - 1e-9
    pi = best / best.sum(axis=1, keepdims=True)  # uniform over tied optimal actions
    aug_orig = _augmented(g, fb, gamma, with_feedback=False)
    start = int(np.argmax(g.model.start))
    v_orig = _evaluate(pi, *aug_orig, gamma)[start]  # mask 0 block comes first
    v_star = g.q_star.max(axis=1)[start]
    # On-route disagreement: route states (no point paid yet) whose best actions differ.
    S = g.n_states
    differs = [s for s in g.route
               if not set(np.flatnonzero(best[s])) <= set(np.flatnonzero(g.q_star[s] >= g.q_star[s].max() - 1e-9))]
    return dict(v_star=v_star, v_with_feedback_policy=v_orig, gap=v_star - v_orig,
                changed=bool(v_star - v_orig > 1e-9), route_states_changed=len(differs),
                n_points=fb.n, states=S)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", nargs="+", default=list(GAMES))
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--out", default="outputs/exp2/policy_check.csv")
    a = ap.parse_args(argv)
    rows = []
    for env_id in a.games:
        for cond in condition_names(env_id):
            if cond == "none":
                continue
            seeds = range(RUN_SEED_START, RUN_SEED_START + a.seeds)
            for seed in seeds:
                _, _, draw_ss, tie_ss = np.random.SeedSequence(seed).spawn(4)
                points = draw_condition(env_id, cond, np.random.default_rng(draw_ss))
                r = check_condition(env_id, points, tie_ss)
                rows.append(dict(game=env_id, condition=cond, seed=seed, points=[sorted(p) for p in points], **r))
                print(f"{env_id:<40} {cond:<20} seed {seed}: gap {r['gap']:.2e} "
                      f"{'CHANGED' if r['changed'] else 'same'}", flush=True)
                # Fixed conditions only differ by tie-breaking; random ones by the draw too.
                if not cond.startswith("random") and not _has_ties(env_id, points):
                    break
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out}")


def _has_ties(env_id, points) -> bool:
    from control.games import best_actions
    g = get_game(env_id)
    return any(len(best_actions(g.q_star[s])) > 1 for p in points for s in p)


if __name__ == "__main__":
    main()
