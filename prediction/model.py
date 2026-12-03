"""Exact tabular models of the three games, and exact values of a frozen policy.

A ``Model`` holds every transition as padded arrays ``(S, A, K)``: probability,
next state, reward and whether the episode ends. K is 1 for the deterministic
chain worlds and up to 3 for slippery FrozenLake.

The chain worlds come from ``transition_table`` (full Markov state, including
the loss field); CliffWalking and FrozenLake come from ``env.unwrapped.P``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np

import mini_envs  # noqa: F401  (registers ids)
from gym_envs import adapters as gym_adapter
from mini_envs.adapters import _encode_chain
from mini_envs.chain_rooms import plan, transition_table
from q_learning import Policy


@dataclass
class Model:
    env_id: str
    prob: np.ndarray    # (S, A, K) float
    next: np.ndarray    # (S, A, K) int
    reward: np.ndarray  # (S, A, K) float
    done: np.ndarray    # (S, A, K) bool, True if the transition ends the episode
    start: np.ndarray   # (S,) start distribution
    keys: list          # policy key of each state
    optimal_steps: int | None = None

    @property
    def n_states(self) -> int:
        return self.prob.shape[0]

    @property
    def n_actions(self) -> int:
        return self.prob.shape[1]


def chain_model(env_id: str, feedback_every: int | None = 1) -> Model:
    env = gym.make(env_id, feedback_every=feedback_every).unwrapped
    t = transition_table(env)
    S, A = t.next.shape
    start = np.zeros(S)
    start[t.start] = 1.0
    return Model(
        env_id=env_id,
        prob=np.ones((S, A, 1)),
        next=t.next[..., None].astype(np.int64),
        reward=t.reward[..., None].astype(float),
        done=t.terminal[..., None].astype(bool),
        start=start,
        keys=[_encode_chain(s) for s in t.states],
        optimal_steps=len(plan(env)),
    )


def toy_text_model(env_id: str) -> Model:
    env = gym.make(env_id).unwrapped
    S, A = env.observation_space.n, env.action_space.n
    K = max(len(env.P[s][a]) for s in range(S) for a in range(A))
    prob = np.zeros((S, A, K))
    nxt = np.zeros((S, A, K), dtype=np.int64)
    rew = np.zeros((S, A, K))
    done = np.zeros((S, A, K), dtype=bool)
    for s in range(S):
        for a in range(A):
            for k, (p, s2, r, d) in enumerate(env.P[s][a]):
                prob[s, a, k], nxt[s, a, k], rew[s, a, k], done[s, a, k] = p, s2, r, d
    start = np.asarray(env.initial_state_distrib, dtype=float)
    return Model(env_id, prob, nxt, rew, done, start / start.sum(), [(s,) for s in range(S)])


def make_model(env_id: str) -> Model:
    if env_id in gym_adapter.ENVS:
        return toy_text_model(env_id)
    return chain_model(env_id)


def policy_matrix(model: Model, policy: Policy, epsilon: float) -> np.ndarray:
    """Frozen epsilon-greedy policy as an (S, A) matrix.

    States the policy never needs (terminal rows of the chain table) get the
    uniform policy; they are never acted in.
    """
    A = model.n_actions
    pi = np.full((model.n_states, A), 1.0 / A)
    for s, key in enumerate(model.keys):
        a = policy.actions.get(tuple(key))
        if a is not None:
            pi[s] = epsilon / A
            pi[s, a] += 1.0 - epsilon
    return pi


def load_policy(path: str | Path) -> Policy:
    return Policy.load(path)


def exact_values(model: Model, pi: np.ndarray, gamma: float, reward: np.ndarray | None = None,
                 tol: float = 1e-11, max_iter: int = 1_000_000) -> np.ndarray:
    """V^pi by iterative policy evaluation (no truncation; cut-offs bootstrap)."""
    r = model.reward if reward is None else reward
    w = pi[..., None] * model.prob                  # (S, A, K)
    r_pi = (w * r).sum(axis=(1, 2))
    cont = w * (~model.done)                         # weight of each continuing outcome
    V = np.zeros(model.n_states)
    for _ in range(max_iter):
        V_new = r_pi + gamma * (cont * V[model.next]).sum(axis=(1, 2))
        if np.abs(V_new - V).max() < tol:
            return V_new
        V = V_new
    raise RuntimeError("policy evaluation did not converge")


def occupancy(model: Model, pi: np.ndarray, max_steps: int) -> np.ndarray:
    """Expected visits per episode to each state, with episodes cut at max_steps."""
    w = pi[..., None] * model.prob * (~model.done)
    d = model.start.copy()
    total = np.zeros(model.n_states)
    for _ in range(max_steps):
        total += d
        flow = d[:, None, None] * w
        d = np.bincount(model.next.ravel(), weights=flow.ravel(), minlength=model.n_states)
        if d.sum() < 1e-12:
            break
    return total
