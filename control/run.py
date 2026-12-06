"""One Experiment 2 run: Sarsa(lambda) on one game under one feedback condition.

A run trains until ``budget`` environment steps are used (finishing the
episode in progress), with a greedy test every ``test_every`` training
episodes. Tests are exact, from the model, so they add no noise: the greedy
policy (ties to the lowest action index) is rolled out in the deterministic
games and its outcome distribution is propagated in FrozenLake. Test episodes
do not count toward the budget.

Logged at every test (arrays in the returned dict):

* ``success``: chain worlds, a full-return episode; CliffWalking, reaching the
  goal without falling; FrozenLake, the probability of reaching the goal.
* ``ret`` / ``ret_disc``: undiscounted / discounted return in the unmodified
  world (no feedback, full goal reward).
* ``agree``: per route state, whether the greedy action is a Q* best action
  (oracle agreement at and before the feedback points).
* ``q_err``: RMSE over route states of max_a Q(s, a) against the optimal values of the
  run's own world (with its feedback; ``control.check.feedback_values``);
  ``q_err_unmod`` against V* of the unmodified world (D14: not comparable across conditions).
* per training window: episodes, steps, cut-offs, feedback paid and paid for
  the good action per point, and visits to every candidate point (detours).

Randomness: one SeedSequence per (game, condition, seed) split into streams
for the environment, exploration, the random-placement draw and the oracle's
tie-breaking. The same seed gives the same draw stream in every condition.
"""
from __future__ import annotations

import numpy as np

from control.games import (BETA, EPSILON, GAMMA, CHAIN_GAMES, CLIFF_GOAL, CLIFF_PENALTY, adjust_reward,
                           best_actions, draw_condition, get_game, make_feedback)
from control.sarsa import Sarsa

TUNE_SEEDS = range(10)
RUN_SEED_START = 1000  # run seeds 1000.. never overlap the tuning seeds


def greedy_test(game, q: np.ndarray, step_limit: int, gamma: float = GAMMA):
    """Exact (success, return, discounted return) of the greedy policy, cut at step_limit."""
    m = game.model
    pi = q.reshape(m.n_states, m.n_actions).argmax(axis=1)
    if m.prob.shape[2] == 1:  # deterministic: roll out, stop on a repeated state
        s = int(np.argmax(m.start))
        ret = disc = 0.0
        fell, seen = False, set()
        for t in range(step_limit):
            if s in seen:
                break
            seen.add(s)
            a = pi[s]
            r, done, s = float(m.reward[s, a, 0]), bool(m.done[s, a, 0]), int(m.next[s, a, 0])
            ret += r
            disc += gamma**t * r
            fell |= r <= CLIFF_PENALTY
            if done:
                if game.env_id in CHAIN_GAMES:
                    return float(ret > 1 - 1e-9), ret, disc
                return float(not fell), ret, disc
        return 0.0, ret, disc
    # stochastic (FrozenLake): propagate the state distribution
    d = m.start.copy()
    idx = np.arange(m.n_states)
    p, nxt, rew, done = m.prob[idx, pi], m.next[idx, pi], m.reward[idx, pi], m.done[idx, pi]
    succ = disc = 0.0
    for t in range(step_limit):
        flow = d[:, None] * p
        gain = (flow * rew).sum()
        succ += gain
        disc += gamma**t * gain
        d = np.bincount(nxt.ravel(), weights=(flow * ~done).ravel(), minlength=m.n_states)
        if d.sum() < 1e-12:
            break
    return succ, succ, disc


_OWN_CACHE: dict = {}


def _own_values(g, fb, gamma):
    """control.check.feedback_values, cached per (game, points, oracle actions, sizes) in this process."""
    from control.check import feedback_values  # avoids a circular import
    key = (g.env_id, tuple(sorted(tuple(sorted(p)) for p in fb.points)), fb.good.tobytes(), fb.size,
           fb.goal_factor, fb.goal_charge, gamma)
    if key not in _OWN_CACHE:
        if len(_OWN_CACHE) > 64:
            _OWN_CACHE.clear()
        _OWN_CACHE[key] = feedback_values(g, fb, gamma)
    return _OWN_CACHE[key]


def run_one(env_id: str, condition: str, lam: float, alpha: float, seed: int, *, step_limit: int,
            budget: int, test_every: int = 50, beta: float = BETA, epsilon: float = EPSILON,
            gamma: float = GAMMA, q0: float | None = None, eps_end: float | None = None,
            eps_decay_frac: float = 0.8, engine: str = "numba") -> dict:
    """engine: "numba" (compiled, the default) or "python" (reference loop, same results).

    q0: initial Q value (default: the game's max-return Q0).
    eps_end: if set, epsilon falls linearly from ``epsilon`` to ``eps_end`` over the
    first ``eps_decay_frac`` of the budget (in environment steps), then stays there.
    """
    g = get_game(env_id)
    m = g.model
    env_ss, act_ss, draw_ss, tie_ss = np.random.SeedSequence(seed).spawn(4)
    rng, act_rng = np.random.default_rng(env_ss), np.random.default_rng(act_ss)
    points = draw_condition(env_id, condition, np.random.default_rng(draw_ss))
    part_b = condition.startswith("path_")
    fb = make_feedback(env_id, points, np.random.default_rng(tie_ss), beta,
                       oracle_q=g.path_q if part_b else None)
    route = g.path_route if part_b else g.route  # states whose agreement and Q error are logged
    oracle = g.path_q if part_b else g.q_star

    S, A = m.n_states, m.n_actions
    q0 = g.q0 if q0 is None else q0
    learner = Sarsa(S, A, alpha=alpha, gamma=gamma, lam=lam, q0=q0)
    if eps_end is None:
        eps_end, eps_slope = epsilon, 0.0
    else:
        eps_slope = (epsilon - eps_end) / (eps_decay_frac * budget)
    gstep = [0]  # global step index for the python engine

    def eps_now():
        return max(eps_end, epsilon - eps_slope * gstep[0])
    q = learner.q
    cum_p = np.cumsum(m.prob, axis=2)
    start_cdf = np.cumsum(m.start)
    cand_of = np.full(S, -1, dtype=np.int64)
    for c, states in enumerate(g.candidates):
        for s in states:
            cand_of[s] = c
    v_star = g.q_star.max(axis=1)
    v_own = _own_values(g, fb, gamma)  # optimal values of this run's own (feedback) world
    best = [best_actions(oracle[s]) for s in route]

    def act(s):
        if act_rng.random() < eps_now():
            return int(act_rng.integers(0, A))
        row = q[s * A:(s + 1) * A]
        b = np.flatnonzero(row == row.max())
        return int(b[0]) if b.size == 1 else int(b[act_rng.integers(0, b.size)])

    log = {k: [] for k in ("episode", "env_steps", "success", "ret", "ret_disc", "q_err", "q_err_unmod", "agree",
                           "w_episodes", "w_steps", "w_cut", "w_paid", "w_paid_good", "w_visits")}
    win = dict(episodes=0, steps=0, cut=0, paid=np.zeros(fb.n), good=np.zeros(fb.n),
               visits=np.zeros(len(g.candidates)))

    def test(ep, steps):
        succ, ret, disc = greedy_test(g, q, step_limit, gamma)
        qs = q.reshape(S, A)
        greedy = qs[route].argmax(axis=1)
        log["episode"].append(ep)
        log["env_steps"].append(steps)
        log["success"].append(succ)
        log["ret"].append(ret)
        log["ret_disc"].append(disc)
        log["q_err"].append(float(np.sqrt(np.mean((qs[route].max(axis=1) - v_own[route]) ** 2))))
        log["q_err_unmod"].append(float(np.sqrt(np.mean((qs[route].max(axis=1) - v_star[route]) ** 2))))
        log["agree"].append(np.array([a in b for a, b in zip(greedy, best)]))
        log["w_episodes"].append(win["episodes"])
        log["w_steps"].append(win["steps"])
        log["w_cut"].append(win["cut"])
        log["w_paid"].append(win["paid"].copy())
        log["w_paid_good"].append(win["good"].copy())
        log["w_visits"].append(win["visits"].copy())
        win.update(episodes=0, steps=0, cut=0)
        win["paid"][:], win["good"][:], win["visits"][:] = 0, 0, 0

    steps, ep = 0, 0
    test(0, 0)
    point_of, good, size = fb.point_of, fb.good, fb.size
    if engine == "numba":
        from control.kernel import train_chunk
        z_idx = np.zeros(S * A, dtype=np.int64)
        z_val = np.zeros(S * A)
        z_pos = np.full(S * A, -1, dtype=np.int64)
        paid_out, good_out = np.zeros(max(fb.n, 1)), np.zeros(max(fb.n, 1))
        visits_out = np.zeros(max(len(g.candidates), 1))
        nxt, rew, dn = m.next, m.reward, m.done
        while steps < budget:
            n_ep, n_st, n_cut = train_chunk(
                q, A, alpha, gamma, lam, epsilon, eps_end, eps_slope, steps, cum_p, nxt, rew, dn, start_cdf, point_of, good, size,
                fb.goal_factor, fb.goal_charge, fb.n, cand_of, step_limit, test_every, budget - steps,
                rng, act_rng, z_idx, z_val, z_pos, paid_out, good_out, visits_out)
            ep += n_ep
            steps += n_st
            win["episodes"] += n_ep
            win["steps"] += n_st
            win["cut"] += n_cut
            win["paid"][:] = paid_out[:fb.n]
            win["good"][:] = good_out[:fb.n]
            win["visits"][:] = visits_out[:len(g.candidates)]
            paid_out[:], good_out[:], visits_out[:] = 0, 0, 0
            if ep % test_every == 0:
                test(ep, steps)
    while engine == "python" and steps < budget:
        ep += 1
        paid = np.zeros(fb.n, dtype=bool)
        s = int(np.searchsorted(start_cdf, rng.random(), side="right"))
        gstep[0] = steps
        a = act(s)
        learner.begin_episode(s, a)
        for t in range(step_limit):
            if m.prob.shape[2] == 1:
                k = 0
            else:
                k = int(np.searchsorted(cum_p[s, a], rng.random(), side="right"))
                k = min(k, m.prob.shape[2] - 1)
            s2, r, done = int(m.next[s, a, k]), float(m.reward[s, a, k]), bool(m.done[s, a, k])
            r = adjust_reward(fb, r, done)
            c = cand_of[s]
            if c >= 0:
                win["visits"][c] += 1
            p = point_of[s]
            if p >= 0 and not paid[p]:
                paid[p] = True
                win["paid"][p] += 1
                if a == good[s]:
                    r += size
                    win["good"][p] += 1
                else:
                    r -= size
            cut = not done and t == step_limit - 1
            gstep[0] = steps + t + 1
            a2 = 0 if done else act(s2)
            learner.observe(r, s2, a2, terminated=done, truncated=cut)
            s, a = s2, a2
            if done:
                break
        steps += t + 1
        win["episodes"] += 1
        win["steps"] += t + 1
        win["cut"] += int(cut)
        if ep % test_every == 0:
            test(ep, steps)
    if log["episode"][-1] != ep:
        test(ep, steps)

    out = {k: np.asarray(v) for k, v in log.items()}
    out.update(env_id=env_id, condition=condition, lam=lam, alpha=alpha, seed=seed, step_limit=step_limit,
               budget=budget, beta=beta, epsilon=epsilon, eps_end=eps_end, eps_slope=eps_slope, q0=q0, gamma=gamma, n_points=fb.n,
               points=[sorted(p) for p in points], route=np.asarray(route))
    return out
