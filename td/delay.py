"""Reward timing only: unchanged actions, transitions and true terminal time."""
from collections import deque

import gymnasium as gym


class RewardQueue:
    """Pay a reward k steps later, capped at true termination.

    ``end`` holds every reward until true termination. A time-limit cutoff is
    NOT a termination: pending rewards remain pending and must not be treated
    as zero future value. ``state`` exposes the queue for Markov encoders.
    """

    def __init__(self, k):
        if k != "end" and (type(k) is not int or k < 0):
            raise ValueError("k must be a nonnegative integer or 'end'")
        self.k = k
        self.reset()

    def reset(self):
        self._pending = deque()
        self._step = 0

    @property
    def state(self):
        return tuple((due - self._step, reward) for due, reward in self._pending)

    def advance(self, reward, *, terminated=False):
        self._step += 1
        if reward:
            due = self._step + self.k if self.k != "end" else float("inf")
            self._pending.append((due, float(reward)))
        payout = 0.0
        while self._pending and (terminated or self._pending[0][0] <= self._step):
            payout += self._pending.popleft()[1]
        return payout


class RewardDelay(gym.Wrapper):
    """Shared online wrapper. Observation encoding must include ``queue.state``.

    On truncation this leaves pending reward in the queue. Bootstrap from the
    augmented state; do not flush or pretend the cutoff is a true terminal.
    """

    def __init__(self, env, k):
        super().__init__(env)
        self.queue = RewardQueue(k)

    def reset(self, **kwargs):
        self.queue.reset()
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info, original_reward=float(reward))
        return obs, self.queue.advance(reward, terminated=terminated), terminated, truncated, info
