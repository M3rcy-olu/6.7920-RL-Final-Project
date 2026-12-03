"""Experiment 2: games, feedback points, Sarsa(lambda) and the exact checks."""
from __future__ import annotations

import numpy as np
import pytest

from control.games import (CHAIN_GAMES, CLIFF_CRITICAL, CLIFF_NONCRITICAL, FROZEN_BANDS, PICKUP, adjust_reward,
                           best_actions, condition_names, draw_condition, get_game, make_feedback)
from control.run import greedy_test, run_one
from control.sarsa import Sarsa
from td.learner import LinearTD

CHAIN = CHAIN_GAMES[0]


def test_sarsa_matches_linear_td_control():
    rng = np.random.default_rng(0)
    S, A = 7, 3
    fast = Sarsa(S, A, alpha=0.3, gamma=0.9, lam=0.8)
    ref = LinearTD(S, n_actions=A, alpha=0.3, gamma=0.9, lam=0.8)
    for _ in range(20):
        s, a = int(rng.integers(S)), int(rng.integers(A))
        fast.begin_episode(s, a)
        ref.begin_episode(s, a)
        for t in range(15):
            s2, a2, r = int(rng.integers(S)), int(rng.integers(A)), float(rng.normal())
            done, cut = t == 14 and rng.random() < 0.5, False
            cut = t == 14 and not done
            fast.observe(r, s2, a2, terminated=done, truncated=cut)
            ref.observe(r, s2, a2, terminated=done, truncated=cut)
    assert fast.q.reshape(S, A) == pytest.approx(ref.weights.T, abs=1e-10)


def test_sarsa_initial_values():
    assert np.all(Sarsa(4, 2, alpha=0.1, gamma=0.9, lam=0.5, q0=1.0).q == 1.0)


def test_chain_critical_points_are_correct_key_pickups():
    g = get_game(CHAIN)
    fb = make_feedback(CHAIN, draw_condition(CHAIN, "critical", np.random.default_rng(0)), np.random.default_rng(0))
    assert fb.n == 4
    for p in fb.points:
        for s in p:
            assert fb.good[s] == PICKUP
            assert best_actions(g.q_star[s]).tolist() == [PICKUP]


def test_chain_noncritical_points_follow_the_pickup():
    g = get_game(CHAIN)
    for k in range(4):
        (crit,), (after,) = g.critical[f"critical_room{k}"], g.noncritical[f"noncritical_room{k}"]
        assert after == {int(g.model.next[s, PICKUP, 0]) for s in crit}
        assert all(g.model.keys[s][3] is not None for s in after)  # holding the key


def test_perfect_chain_episode_still_returns_one_with_feedback():
    g = get_game(CHAIN)
    for cond in ("critical", "noncritical"):
        fb = make_feedback(CHAIN, draw_condition(CHAIN, cond, np.random.default_rng(0)), np.random.default_rng(0))
        total, paid = 0.0, set()
        for s, s2 in zip(g.route, list(g.route[1:]) + [None]):
            a = int(np.argmax(g.q_star[s])) if fb.good[s] < 0 else int(fb.good[s])
            m = g.model
            r = adjust_reward(fb, float(m.reward[s, a, 0]), bool(m.done[s, a, 0]))
            p = fb.point_of[s]
            if p >= 0 and p not in paid:
                paid.add(p)
                r += fb.size if a == fb.good[s] else -fb.size
            total += r
        assert total == pytest.approx(1.0)
        assert paid == set(range(4))


def test_cliff_perfect_episode_returns_minus_13_with_feedback():
    env = "CliffWalking-v1"
    g = get_game(env)
    fb = make_feedback(env, draw_condition(env, "critical", np.random.default_rng(0)), np.random.default_rng(0))
    assert [sorted(p)[0] for p in fb.points] == list(CLIFF_CRITICAL)
    total, s = 0.0, int(np.argmax(g.model.start))
    for _ in range(13):
        a = int(np.argmax(g.q_star[s]))
        r, done = float(g.model.reward[s, a, 0]), bool(g.model.done[s, a, 0])
        r = adjust_reward(fb, r, done)
        if fb.point_of[s] >= 0:
            r += fb.size if a == fb.good[s] else -fb.size
        total += r
        s = int(g.model.next[s, a, 0])
    assert done and total == pytest.approx(-13.0)
    assert fb.size == pytest.approx(3.25)


def test_frozen_lake_bands_and_pool():
    env = "FrozenLake-v1"
    g = get_game(env)
    assert condition_names(env) == ["none", "random2", "high", "mid", "low", "path_random1", "path_critical",
                                    "path_noncritical"]
    for band, cells in FROZEN_BANDS.items():
        pts = draw_condition(env, band, np.random.default_rng(0))
        assert [min(p) for p in pts] == list(cells)
    assert 0 not in g.pool and 15 not in g.pool
    assert set(CLIFF_NONCRITICAL) <= set(get_game("CliffWalking-v1").pool)
    assert 36 not in get_game("CliffWalking-v1").pool


def test_random_draw_is_fixed_by_seed_and_from_the_pool():
    for env, name, n in ((CHAIN, "random4", 4), (CHAIN, "random1", 1), ("FrozenLake-v1", "random2", 2)):
        g = get_game(env)
        a = draw_condition(env, name, np.random.default_rng(5))
        b = draw_condition(env, name, np.random.default_rng(5))
        assert a == b and len(a) == n
        assert all(min(p) in set(g.pool.tolist()) for p in a)


def test_greedy_test_of_q_star_succeeds():
    for env in (CHAIN, "CliffWalking-v1"):
        g = get_game(env)
        succ, ret, _ = greedy_test(g, g.q_star.ravel(), 10_000)
        assert succ == 1.0
    g = get_game("FrozenLake-v1")
    succ, _, _ = greedy_test(g, g.q_star.ravel(), 100)
    assert 0.7 < succ < 0.85


def test_feedback_free_world_keeps_the_optimum():
    from control.check import check_condition
    for env in ("FrozenLake-v1", "CliffWalking-v1"):
        r = check_condition(env, (), 0)
        assert r["gap"] == pytest.approx(0.0, abs=1e-9)


def test_run_logs_feedback_and_tests():
    out = run_one("CliffWalking-v1", "critical", 0.5, 0.1, 0, step_limit=500, budget=3000, test_every=10)
    assert out["n_points"] == 2
    assert out["w_paid"].sum() > 0
    assert (out["w_paid_good"] <= out["w_paid"]).all()
    assert out["env_steps"][-1] >= 3000
    assert out["agree"].shape[1] == len(get_game("CliffWalking-v1").route)


@pytest.mark.parametrize("env,cond,limit", [("CliffWalking-v1", "critical", 500), ("FrozenLake-v1", "high", 100),
                                            (CHAIN, "noncritical_room1", 3000)])
def test_numba_engine_matches_python_reference(env, cond, limit):
    a = run_one(env, cond, 0.8, 0.2, 7, step_limit=limit, budget=20_000, test_every=20, engine="numba")
    b = run_one(env, cond, 0.8, 0.2, 7, step_limit=limit, budget=20_000, test_every=20, engine="python")
    for k in ("episode", "env_steps", "success", "ret", "q_err", "w_paid", "w_paid_good", "w_visits", "w_cut"):
        assert np.allclose(a[k], b[k]), k


@pytest.mark.parametrize("env,cond,limit", [("CliffWalking-v1", "critical", 500), ("FrozenLake-v1", "high", 100),
                                            (CHAIN, "random4", 3000)])
def test_numba_matches_python_with_q0_and_epsilon_decay(env, cond, limit):
    kw = dict(step_limit=limit, budget=20_000, test_every=20, epsilon=1.0, eps_end=0.05, q0=0.0)
    a = run_one(env, cond, 0.8, 0.2, 7, engine="numba", **kw)
    b = run_one(env, cond, 0.8, 0.2, 7, engine="python", **kw)
    for k in ("episode", "env_steps", "success", "q_err", "w_paid", "w_visits", "w_cut"):
        assert np.allclose(a[k], b[k]), k


def test_feedback_values_match_v_star_without_feedback_and_differ_with_it():
    from control.check import feedback_values
    for env, cond in (("CliffWalking-v1", "critical"), ("FrozenLake-v1", "high"), (CHAIN, "critical")):
        g = get_game(env)
        none = make_feedback(env, (), np.random.default_rng(0))
        assert np.allclose(feedback_values(g, none), g.q_star.max(axis=1))
        fb = make_feedback(env, draw_condition(env, cond, np.random.default_rng(0)), np.random.default_rng(0))
        v = feedback_values(g, fb)
        assert np.isfinite(v).all() and not np.allclose(v[g.route], g.q_star.max(axis=1)[g.route])


def test_cliff_part_b_points_lie_on_the_safe_route_and_are_visit_matched():
    from prediction.model import occupancy
    env = "CliffWalking-v1"
    g = get_game(env)
    assert list(g.path_route[:3]) == [36, 24, 12] and g.path_route[-1] == 35
    m = g.model
    pi = np.full((m.n_states, m.n_actions), 0.1 / m.n_actions)
    pi[np.arange(m.n_states), g.path_q.argmax(axis=1)] += 0.9
    visits = occupancy(m, pi, 260)
    pts = [min(p) for c in ("path_critical", "path_noncritical") for p in draw_condition(env, c, np.random.default_rng(0))]
    assert set(pts) <= set(g.path_pool.tolist())
    assert visits[pts].min() > 0.8 * visits[pts].max()
    out = run_one(env, "path_critical", 0.5, 0.2, 0, step_limit=260, budget=3000, test_every=10)
    assert out["agree"].shape[1] == len(g.path_route)


def test_frozen_lake_part_b_cells_are_reached_equally_often():
    env = "FrozenLake-v1"
    g = get_game(env)
    assert draw_condition(env, "path_critical", np.random.default_rng(0)) == (frozenset({13}),)
    assert draw_condition(env, "path_noncritical", np.random.default_rng(0)) == (frozenset({14}),)
    assert g.path_q[13].var() > 1.5 * g.path_q[14].var()
    assert min(draw_condition(env, "path_random1", np.random.default_rng(3))[0]) in (10, 13, 14)


def test_stats_corrections_and_signflip():
    from control.stats import bh, holm, signflip_p
    ps = [0.01, 0.04, 0.03, 0.005]
    # Holm: sorted .005,.01,.03,.04 -> x4,x3,x2,x1 = .02,.03,.06,.04 -> monotone .02,.03,.06,.06
    assert np.allclose(holm(ps), [0.03, 0.06, 0.06, 0.02])
    # BH: .005*4/1=.02, .01*4/2=.02, .03*4/3=.04, .04*4/4=.04
    assert np.allclose(bh(ps), [0.02, 0.04, 0.04, 0.02])
    rng = np.random.default_rng(0)
    assert signflip_p(rng.normal(1.0, 0.5, 30)) < 0.001
    assert signflip_p(rng.normal(0.0, 1.0, 30)) > 0.01
