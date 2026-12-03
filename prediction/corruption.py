"""Reward corruption for the reliability-of-feedback experiment.

Only nonzero rewards are corrupted: the room payouts in the chain worlds, the
-1 steps and -100 cliff in CliffWalking, and the +1 goal in FrozenLake.

* ``gaussian`` (level sigma): r -> r + sigma * |r| * N(0, 1). Zero mean, so the
  true values do not change.
* ``flip`` (level p): r -> -r with probability p. The expected reward becomes
  (1 - 2p) r, so the values of the corrupted world shrink by that factor.
"""
from __future__ import annotations

import numpy as np

KINDS = ("gaussian", "flip")


def corrupt(r: float, kind: str, level: float, rng: np.random.Generator) -> float:
    if r == 0.0 or level == 0.0:
        return r
    if kind == "gaussian":
        return r + level * abs(r) * rng.standard_normal()
    if kind == "flip":
        return -r if rng.random() < level else r
    raise ValueError(f"unknown corruption kind: {kind}")


def expected_reward_factor(kind: str, level: float) -> float:
    """E[corrupted r] / r, the same for every nonzero reward."""
    if kind == "gaussian":
        return 1.0
    if kind == "flip":
        return 1.0 - 2.0 * level
    raise ValueError(f"unknown corruption kind: {kind}")
