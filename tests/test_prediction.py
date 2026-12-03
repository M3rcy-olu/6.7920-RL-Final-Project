"""Exact values, reward corruption and the prediction runner (Experiment 3)."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

from prediction.corruption import corrupt, expected_reward_factor
from prediction.model import (chain_model, exact_values, load_policy, occupancy,
                              policy_matrix, toy_text_model)
from prediction.run import run_one

TOY = {"CliffWalking-v1": "q_learning/policies/cliff_walking.json",
       "FrozenLake-v1": "q_learning/policies/frozen_lake.json"}


@pytest.mark.parametrize("env_id", list(TOY))
def test_exact_values_solve_the_bellman_equation(env_id):
    m = toy_text_model(env_id)
    pi = policy_matrix(m, load_policy(TOY[env_id]), 0.1)
    v = exact_values(m, pi, 0.99)
    w = pi[..., None] * m.prob
    P = np.zeros((m.n_states, m.n_states))
    np.add.at(P, (np.repeat(np.arange(m.n_states), w[0].size), m.next.ravel()),
              (w * ~m.done).ravel())
    r = (w * m.reward).sum(axis=(1, 2))
    assert v == pytest.approx(np.linalg.solve(np.eye(m.n_states) - 0.99 * P, r), abs=1e-8)


def test_toy_text_model_matches_env_dynamics():
    env = gym.make("FrozenLake-v1").unwrapped
    m = toy_text_model("FrozenLake-v1")
    for s in range(16):
        for a in range(4):
            for k, (p, s2, r, d) in enumerate(env.P[s][a]):
                assert (m.prob[s, a, k], m.next[s, a, k], m.reward[s, a, k], m.done[s, a, k]) == (p, s2, r, d)
    assert m.prob.sum(axis=2) == pytest.approx(np.ones((16, 4)))


def test_chain_exact_value_of_the_greedy_policy_is_the_discounted_plan():
    m = chain_model("MiniGrid-Proj-Chain-Rooms-2-v0")
    pi = np.zeros((m.n_states, m.n_actions))
    pi[:, 0] = 1.0  # placeholder, replaced on the plan's path below
    env = gym.make("MiniGrid-Proj-Chain-Rooms-2-v0").unwrapped
    from mini_envs.chain_rooms import plan
    env.reset(seed=0)
    actions = plan(env)
    s, rewards = int(m.start.argmax()), []
    for a in actions:
        pi[s] = 0.0
        pi[s, a] = 1.0
        rewards.append(m.reward[s, a, 0])
        s = int(m.next[s, a, 0])
    v = exact_values(m, pi, 0.9)
    expected = sum(0.9**t * r for t, r in enumerate(rewards))
    assert v[int(m.start.argmax())] == pytest.approx(expected)
    assert sum(rewards) == pytest.approx(1.0)


def test_occupancy_sums_to_expected_episode_length():
    m = toy_text_model("FrozenLake-v1")
    pi = np.full((16, 4), 0.25)
    d = occupancy(m, pi, 10_000)
    # Monte Carlo episode length under the uniform policy.
    rng = np.random.default_rng(0)
    env = gym.make("FrozenLake-v1")
    lengths = []
    for i in range(3000):
        env.reset(seed=i)
        n, done = 0, False
        while not done:
            _, _, term, trunc, _ = env.step(int(rng.integers(4)))
            n += 1
            done = term or trunc
        lengths.append(n)
    assert d.sum() == pytest.approx(np.mean(lengths), rel=0.05)


def test_corruption_leaves_zero_rewards_alone_and_has_the_right_mean():
    rng = np.random.default_rng(0)
    assert corrupt(0.0, "gaussian", 2.0, rng) == 0.0
    assert corrupt(0.0, "flip", 0.5, rng) == 0.0
    g = [corrupt(-1.0, "gaussian", 0.5, rng) for _ in range(20000)]
    assert np.mean(g) == pytest.approx(-1.0, abs=0.02)
    assert np.std(g) == pytest.approx(0.5, abs=0.02)
    f = [corrupt(0.25, "flip", 0.2, rng) for _ in range(20000)]
    assert set(f) == {0.25, -0.25}
    assert np.mean(f) == pytest.approx(0.25 * expected_reward_factor("flip", 0.2), abs=0.01)


def test_flip_target_is_the_clean_value_scaled():
    m = toy_text_model("CliffWalking-v1")
    pi = policy_matrix(m, load_policy(TOY["CliffWalking-v1"]), 0.1)
    v = exact_values(m, pi, 0.99)
    vf = exact_values(m, pi, 0.99, m.reward * expected_reward_factor("flip", 0.3))
    assert vf == pytest.approx(0.4 * v)


@pytest.mark.parametrize("env_id", list(TOY))
def test_clean_td0_error_falls(env_id):
    rows = run_one(env_id, "gaussian", 0.0, 0.0, 0.1, 0, episodes=400, n_logs=10)
    assert rows[-1]["rmse_clean"] < 0.5 * rows[0]["rmse_clean"]
    assert rows[-1]["rmse_clean"] == rows[-1]["rmse_target"]
    assert rows[-1]["env_steps"] > rows[0]["env_steps"]
