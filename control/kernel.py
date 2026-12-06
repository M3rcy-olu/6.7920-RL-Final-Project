"""Compiled (numba) training loop for Experiment 2: Sarsa(lambda) with feedback.

Same maths as ``control.sarsa.Sarsa`` plus the feedback rules in
``control.games`` (tested against the pure-Python loop in
tests/test_control.py). Accumulating traces are kept sparse: an active list of
(s, a) indices, pruned of traces below ``TRACE_FLOOR``.
"""
from __future__ import annotations

import numba as nb
import numpy as np

TRACE_FLOOR = 1e-12


@nb.njit(cache=True)
def _act(q, s, A, epsilon, rng):
    if rng.random() < epsilon:
        return rng.integers(0, A)
    base = s * A
    best = q[base]
    for a in range(1, A):
        if q[base + a] > best:
            best = q[base + a]
    n = 0
    for a in range(A):
        if q[base + a] == best:
            n += 1
    if n == 1:
        for a in range(A):
            if q[base + a] == best:
                return a
    k = rng.integers(0, n)
    for a in range(A):
        if q[base + a] == best:
            if k == 0:
                return a
            k -= 1
    return 0


@nb.njit(cache=True)
def train_chunk(q, A, alpha, gamma, lam, epsilon, eps_end, eps_slope, steps_before, cdf, nxt, rew, done, start_cdf,
                point_of, good, size, goal_factor, goal_charge, n_points, cand_of,
                step_limit, max_episodes, steps_left, env_rng, act_rng,
                z_idx, z_val, z_pos, paid_out, good_out, visits_out):
    """Run up to max_episodes episodes, stopping once steps_left is used up.

    Exploration: epsilon - eps_slope * (global step), floored at eps_end
    (eps_slope = 0 keeps it fixed); global step = steps_before + steps so far.
    Returns (episodes, steps, cut-off episodes). Feedback paid / paid-good per
    point and candidate visits are added into the *_out arrays.
    """
    K = cdf.shape[2]
    gl = gamma * lam
    episodes = 0
    steps = 0
    cuts = 0
    paid = np.zeros(max(n_points, 1), dtype=np.bool_)
    while episodes < max_episodes and steps < steps_left:
        episodes += 1
        paid[:] = False
        u = env_rng.random()
        s = 0
        while s < start_cdf.shape[0] - 1 and start_cdf[s] <= u:
            s += 1
        a = _act(q, s, A, max(eps_end, epsilon - eps_slope * (steps_before + steps)), act_rng)
        n_active = 0
        limit = 64
        cur = s * A + a
        t = 0
        while True:
            if K == 1:
                k = 0
            else:
                u = env_rng.random()
                k = 0
                while k < K - 1 and cdf[s, a, k] <= u:
                    k += 1
            s2 = nxt[s, a, k]
            r = rew[s, a, k]
            d = done[s, a, k]
            if n_points > 0:
                if r > 0:
                    r *= goal_factor
                if d:
                    r += goal_charge
            c = cand_of[s]
            if c >= 0:
                visits_out[c] += 1
            p = point_of[s]
            if p >= 0 and not paid[p]:
                paid[p] = True
                paid_out[p] += 1
                if a == good[s]:
                    r += size
                    good_out[p] += 1
                else:
                    r -= size
            t += 1
            cut = (not d) and t >= step_limit
            if d:
                a2 = 0
                v_next = 0.0
            else:
                a2 = _act(q, s2, A, max(eps_end, epsilon - eps_slope * (steps_before + steps + t)), act_rng)
                v_next = q[s2 * A + a2]
            delta = r + gamma * v_next - q[cur]
            # accumulating trace on the active list
            for j in range(n_active):
                z_val[j] *= gl
            pos = z_pos[cur]
            if pos >= 0:
                z_val[pos] += 1.0
            else:
                z_pos[cur] = n_active
                z_idx[n_active] = cur
                z_val[n_active] = 1.0
                n_active += 1
            ad = alpha * delta
            for j in range(n_active):
                q[z_idx[j]] += ad * z_val[j]
            if n_active > limit:
                m = 0
                for j in range(n_active):
                    if z_val[j] >= TRACE_FLOOR:
                        z_idx[m] = z_idx[j]
                        z_val[m] = z_val[j]
                        z_pos[z_idx[m]] = m
                        m += 1
                    else:
                        z_pos[z_idx[j]] = -1
                n_active = m
                limit = max(64, 2 * n_active)
            if d or cut:
                break
            s = s2
            a = a2
            cur = s * A + a
        for j in range(n_active):
            z_pos[z_idx[j]] = -1
        steps += t
        if cut:
            cuts += 1
    return episodes, steps, cuts
