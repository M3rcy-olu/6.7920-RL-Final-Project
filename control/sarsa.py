"""Fast tabular Sarsa(lambda) with accumulating traces (D3).

Same update as ``td.learner.LinearTD`` in control mode with one-hot state
features (tested in tests/test_control.py), but the eligibility trace is kept
sparse: only (s, a) pairs with a trace above ``TRACE_FLOOR`` are stored. That
is exact up to the dropped traces (each below 1e-12) and much faster on
worlds with thousands of states.
"""
from __future__ import annotations

import numpy as np

TRACE_FLOOR = 1e-12


class Sarsa:
    def __init__(self, n_states: int, n_actions: int, *, alpha: float, gamma: float, lam: float, q0: float = 0.0):
        self.q = np.full(n_states * n_actions, float(q0))
        self.n_actions = n_actions
        self.alpha, self.gamma, self.lam = alpha, gamma, lam
        self._pos = np.full(n_states * n_actions, -1, dtype=np.int64)  # index -> slot in the active trace
        self._idx = np.empty(0, dtype=np.int64)
        self._z = np.empty(0)
        self._cur = -1
        self._limit = 64

    def q_values(self, s: int) -> np.ndarray:
        return self.q[s * self.n_actions:(s + 1) * self.n_actions]

    def begin_episode(self, s: int, a: int) -> None:
        self._pos[self._idx] = -1
        self._idx = np.empty(0, dtype=np.int64)
        self._z = np.empty(0)
        self._limit = 64
        self._cur = s * self.n_actions + a

    def observe(self, r: float, s2: int, a2: int, *, terminated: bool, truncated: bool) -> None:
        i = self._cur
        q = self.q
        v_next = 0.0 if terminated else q[s2 * self.n_actions + a2]
        delta = r + self.gamma * v_next - q[i]
        gl = self.gamma * self.lam
        z = self._z
        if z.size:
            z *= gl
        p = self._pos[i]
        if p >= 0:
            z[p] += 1.0
        else:
            self._pos[i] = self._idx.size
            self._idx = np.append(self._idx, i)
            self._z = z = np.append(z, 1.0)
        q[self._idx] += self.alpha * delta * z
        if z.size > self._limit:  # drop traces that have decayed below the floor
            keep = z >= TRACE_FLOOR
            self._pos[self._idx[~keep]] = -1
            self._idx, self._z = self._idx[keep], z[keep]
            self._pos[self._idx] = np.arange(self._idx.size)
            self._limit = max(64, 2 * self._idx.size)
        self._cur = -1 if (terminated or truncated) else s2 * self.n_actions + a2
