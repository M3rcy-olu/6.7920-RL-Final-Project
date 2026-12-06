"""Exact fixed-policy no-delay references, not optimal-policy values.

Toy-text: solve the model Bellman equations on policy-reachable states.
Fixed-layout deterministic MiniGrid: backward Bellman evaluation on its unique
reset-reachable, time-indexed policy path. No unvisited-state claim is made.
"""
from collections import deque

import numpy as np

from q_learning import Policy
from q_learning.adapters import make_env
from td.delay_experiment import collect


def solve_model(model, actions, start, gamma):
    """V = r_pi + gamma P_pi V; terminal continuation is exactly zero."""
    if not 0 <= gamma < 1:
        raise ValueError('model solver requires 0 <= gamma < 1')
    reachable, todo = set(), deque([start])
    while todo:
        s = todo.popleft()
        if s in reachable:
            continue
        if s not in actions:
            raise ValueError(f'missing action for reachable nonterminal state {s}')
        reachable.add(s)
        for prob, nxt, _, done in model[s][actions[s]]:
            if prob > 0 and not done:
                todo.append(int(nxt))
    states = sorted(reachable)
    index = {s: i for i, s in enumerate(states)}
    p = np.zeros((len(states), len(states)))
    r = np.zeros(len(states))
    for s, i in index.items():
        transitions = model[s][actions[s]]
        if not np.isclose(sum(t[0] for t in transitions), 1):
            raise ValueError('transition probabilities do not sum to one')
        for prob, nxt, reward, done in transitions:
            r[i] += prob * reward
            if not done and prob:
                p[i, index[int(nxt)]] += prob
    v = np.linalg.solve(np.eye(len(states)) - gamma * p, r)
    residual = float(np.max(np.abs(v - (r + gamma * p @ v))))
    return {s: float(v[i]) for s, i in index.items()}, residual


def backward_path(rewards, gamma):
    """Exact Bellman evaluation iff this is the unique deterministic path."""
    v = np.zeros(len(rewards) + 1)
    for t in range(len(rewards) - 1, -1, -1):
        v[t] = rewards[t] + gamma * v[t + 1]
    residual = max((abs(v[t] - rewards[t] - gamma * v[t+1])
                    for t in range(len(rewards))), default=0.0)
    return v, float(residual)


def baseline(path, gamma=0.99):
    policy = Policy.load(path)
    env = make_env(policy.env_id, policy.max_steps)
    try:
        obs, _ = env.reset(seed=0)
        if hasattr(env.unwrapped, 'P'):
            values, residual = solve_model(env.unwrapped.P,
                {s[0]: a for s, a in policy.actions.items()}, int(obs), gamma)
            return dict(kind='transition_model_linear_solve', start_value=values[int(obs)],
                        bellman_residual=residual, evaluated_states=len(values),
                        reference='episodic true termination, time-limit cutoff is not terminal')
        # These registered environments have fixed layout and deterministic steps.
        # Reject randomized layouts and check independent reset seeds as a guard.
        if getattr(env.unwrapped, 'randomize', False):
            raise ValueError('randomized layout requires an explicit transition model')
        if not (policy.env_id.startswith('MiniGrid-Proj-Chain-') or
                policy.env_id == 'MiniGrid-Proj-KeyDoor-v0'):
            raise ValueError('determinism has not been established for this environment')
    finally:
        env.close()
    trajectories = [collect(policy, 1, seed)[0] for seed in (0, 100000, 200000)]
    first = trajectories[0]
    if not first['terminated'] or any(t != first for t in trajectories[1:]):
        raise ValueError('unique completed deterministic policy path not verified')
    values, residual = backward_path(first['rewards'], gamma)
    return dict(kind='deterministic_policy_path_bellman', start_value=float(values[0]),
                bellman_residual=residual, evaluated_states=len(first['rewards']),
                reference='unique reset-reachable time-indexed path; zero terminal value',
                path_steps=len(first['rewards']), reset_seeds_checked=[0, 100000, 200000])
