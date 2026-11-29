"""Timing, conservation, censoring, and paired-prediction regression checks."""
import gymnasium as gym
import numpy as np
import pytest

from td.delay import RewardDelay, RewardQueue
from td.delay_experiment import encode_splits, retime, returns, run_policy


def trajectory(rewards, terminated=True):
    return dict(states=[(i,) for i in range(len(rewards) + 1)],
                rewards=rewards, terminated=terminated, truncated=not terminated)


@pytest.mark.parametrize("k", [0, 1, 5, 50, "end"])
def test_terminal_only_unchanged(k):
    raw = trajectory([0, 0, 1])
    assert retime(raw, k)["rewards"] == raw["rewards"]


def test_exact_delay_and_terminal_flush():
    assert retime(trajectory([1, 2, 3, 4]), 1)["rewards"] == [0, 1, 2, 7]
    assert retime(trajectory([1, 2, 3, 4]), "end")["rewards"] == [0, 0, 0, 10]
    assert retime(trajectory([1, -2, 3, -4]), 0)["rewards"] == [1, -2, 3, -4]


@pytest.mark.parametrize("k", [0, 1, 5, 50, "end"])
def test_conservation_and_mc_undiscounted(k):
    raw = trajectory([1, -2, 0, 3])
    delayed = retime(raw, k)
    assert sum(delayed["rewards"]) == sum(raw["rewards"])
    assert returns(delayed["rewards"], 1)[0] == returns(raw["rewards"], 1)[0]
    assert len(delayed["states"]) == len(raw["states"])


def test_cutoff_does_not_flush_and_reset_clears():
    q = RewardQueue(5)
    assert q.advance(2) == 0
    assert q.state == ((5, 2.0),)
    assert retime(trajectory([2, 0], terminated=False), 5)["rewards"] == [0, 0]
    q.reset()
    assert q.state == ()
    assert q.advance(0, terminated=True) == 0


@pytest.mark.parametrize("k", [-1, 1.2, True, "bad"])
def test_invalid_delay(k):
    with pytest.raises(ValueError):
        RewardQueue(k)


def test_queue_is_part_of_feature_state():
    a, b = trajectory([1, 0, 0]), trajectory([2, 0, 0])
    encoded, _ = encode_splits([[a, b]], 2)
    assert encoded[0][0].features[1] != encoded[0][1].features[1]


class Sequence(gym.Env):
    observation_space = gym.spaces.Discrete(5)
    action_space = gym.spaces.Discrete(1)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return 0, {}

    def step(self, action):
        self.t += 1
        return self.t, float(self.t), self.t == 4, False, {}


def test_wrapper_matches_replay():
    env = RewardDelay(Sequence(), 1)
    env.reset()
    actual = [env.step(0)[1] for _ in range(4)]
    assert actual == [0, 1, 2, 7]
    assert env.queue.state == ()
    env.reset()
    assert env.step(0)[1] == 0


def test_frozenlake_pilot_is_reproducible_and_unchanged():
    kwargs = dict(train=3, validation=2, test=3, alphas=(0.05,), delays=(0, 5, "end"), lambdas=(0.0,))
    result = run_policy("q_learning/policies/frozen_lake.json", **kwargs)
    assert result == run_policy("q_learning/policies/frozen_lake.json", **kwargs)
    for method in ("td", "mc"):
        rows = [r for r in result["rows"] if r["method"] == method]
        assert all(r["changed_test_trajectories"] == 0 for r in rows)
        assert len({r["sample_return_mse"] for r in rows}) == 1
        assert all(np.isfinite(r["sample_return_mse"]) for r in rows)


def test_policy_returns_and_values_are_reported():
    result = run_policy("q_learning/policies/cliff_walking.json", train=3,
                        validation=2, test=3, alphas=(0.05,),
                        delays=(0, 5, "end"), lambdas=(0.0,))
    rows = result["rows"]
    assert len({r["mean_policy_return"] for r in rows}) == 1
    assert len({r["mean_discounted_policy_return"] for r in rows}) > 1
    for row in rows:
        assert row["value_function"]
        assert all(v["samples"] > 0 for v in row["value_function"])
        assert all(np.isfinite(v["estimated_value"]) and np.isfinite(v["empirical_value"])
                   for v in row["value_function"])
