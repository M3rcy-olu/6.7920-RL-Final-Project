"""Paired fixed-policy prediction pilot, using the existing TD implementation.

No policy training or environment transitions are modified. Collect once per
split, replay the same trajectories for every k, lambda and alpha. Evaluation
is held-out sampled-return MSE, not exact value error or a control experiment.
"""
from pathlib import Path

import numpy as np

from q_learning import Policy
from q_learning.adapters import CHAIN_ENVS, make_env, state
from td.delay import RewardQueue
from td.learner import Episode, LinearTD

LAMBDAS = (0.0, 0.5, 0.8, 0.9, 0.95, 1.0)
DELAYS = (0, 5, 10, 25, 50, "end")


def collect(policy, count, seed):
    env = make_env(policy.env_id, policy.max_steps)
    trajectories = []
    try:
        def encode(obs):
            if policy.env_id in CHAIN_ENVS:
                # Includes cumulative loss, unlike the baseline action encoder.
                return tuple(env.unwrapped.markov_state())
            return state(obs, env)

        for index in range(count):
            obs, _ = env.reset(seed=seed + index)
            states, rewards = [encode(obs)], []
            while True:
                action = policy.act(obs, env)  # unseen states fail, never silently random
                obs, reward, terminated, truncated, _ = env.step(action)
                states.append(encode(obs))
                rewards.append(float(reward))
                if terminated or truncated:
                    break
            trajectories.append(dict(states=states, rewards=rewards,
                                     terminated=bool(terminated), truncated=bool(truncated)))
    finally:
        env.close()
    return trajectories


def retime(trajectory, k):
    queue = RewardQueue(k)
    states = [(trajectory["states"][0], 0, queue.state)]
    rewards = []
    for index, reward in enumerate(trajectory["rewards"]):
        terminal = trajectory["terminated"] and index == len(trajectory["rewards"]) - 1
        rewards.append(queue.advance(reward, terminated=terminal))
        states.append((trajectory["states"][index + 1], index + 1, queue.state))
    return dict(trajectory, states=states, rewards=rewards)


def returns(rewards, gamma):
    out, total = [], 0.0
    for reward in reversed(rewards):
        total = reward + gamma * total
        out.append(total)
    return list(reversed(out))


def encode_splits(splits, k):
    mapping, encoded = {}, []
    # Only a feature vocabulary is shared. No test/validation targets enter fitting.
    # Queue + elapsed time + full base state includes delayed-reward history.
    for split in splits:
        episodes = []
        for raw in split:
            timed = retime(raw, k)
            features = [mapping.setdefault(s, len(mapping)) for s in timed["states"]]
            episodes.append(Episode(features, timed["rewards"], timed["terminated"]))
        encoded.append(episodes)
    return encoded, list(mapping)


def score(learner, episodes, seen):
    errors, start_errors, unseen = [], [], 0
    for episode in episodes:
        truth = returns(episode.rewards, learner.gamma)
        for index, target in zip(episode.features[:-1], truth):
            errors.append((learner.value(index) - target) ** 2)
            unseen += index not in seen
        start_errors.append((learner.value(episode.features[0]) - truth[0]) ** 2)
    return dict(sample_return_mse=float(np.mean(errors)),
                start_return_mse=float(np.mean(start_errors)),
                unseen_state_fraction=unseen / len(errors))



def value_function(learner, episodes, states):
    """Fitted V and held-out empirical returns for each observed test state."""
    samples = {}
    for episode in episodes:
        for index, target in zip(episode.features[:-1], returns(episode.rewards, learner.gamma)):
            samples.setdefault(index, []).append(target)
    return [dict(state=repr(states[index]), estimated_value=learner.value(index),
                 empirical_value=float(np.mean(targets)), samples=len(targets))
            for index, targets in sorted(samples.items())]


def fit(episodes, n_features, method, lam, alpha, gamma):
    learner = LinearTD(n_features, alpha=alpha, gamma=gamma, lam=lam,
                       update_rule="offline" if method == "mc" else "accumulating")
    seen, checkpoints = set(), []
    for number, episode in enumerate(episodes, 1):
        learner.update(episode)
        seen.update(episode.features[:-1])
        if number in (1, 5, 10, len(episodes)):
            checkpoints.append(dict(episodes=number, start_value=learner.value(episode.features[0])))
    return learner, seen, checkpoints


def run_policy(path, *, train=25, validation=10, test=25, seed=0,
               alphas=(0.05, 0.2), gamma=0.99, delays=DELAYS, lambdas=LAMBDAS):
    if min(train, validation, test) < 1 or not alphas or any(a <= 0 for a in alphas):
        raise ValueError("positive split sizes and alpha values required")
    if max(train, validation, test) >= 100000:
        raise ValueError("split sizes must be below disjoint seed-block spacing")
    policy = Policy.load(path)
    seeds = [seed * 1000000 + offset for offset in (0, 100000, 200000)]
    raw = [collect(policy, count, base) for count, base in zip((train, validation, test), seeds)]
    # Censored returns are not valid MC labels. Exclude identically for all methods,
    # and explicitly report the conditioning rather than flush at time limits.
    splits = [[t for t in split if t["terminated"]] for split in raw]
    if any(not split for split in splits):
        raise ValueError("a split has no completed episodes; increase horizon or sample size")
    metadata = dict(env=policy.env_id, policy=str(Path(path)), max_steps=policy.max_steps,
                    seed=seed, split_seeds=seeds,
                    completed=[len(s) for s in splits],
                    truncation_fractions=[sum(t["truncated"] for t in s) / len(s) for s in raw],
                    mean_game_steps=[float(np.mean([len(t["rewards"]) for t in s])) for s in raw],
                    mean_original_return=[float(np.mean([sum(t["rewards"]) for t in s])) for s in raw])
    methods = [("td", lam) for lam in lambdas] + [("mc", 1.0)]
    # Tune on k=0 validation ONLY, separately per environment/method/lambda;
    # then hold alpha fixed across delays to avoid conflating delay and tuning.
    encoded0, n0 = encode_splits(splits, 0)
    selected, tuning = {}, []
    for method, lam in methods:
        candidates = []
        for alpha in alphas:
            learner, seen, _ = fit(encoded0[0], len(n0), method, lam, alpha, gamma)
            mse = score(learner, encoded0[1], seen)["sample_return_mse"]
            if not np.isfinite(mse):
                raise ValueError("nonfinite validation error")
            candidates.append((mse, alpha))
            tuning.append(dict(method=method, lam=lam, alpha=alpha, validation_mse=mse))
        selected[(method, lam)] = min(candidates)[1]
    rows = []
    for k in delays:
        encoded, n = encode_splits(splits, k)
        changed = sum(retime(t, k)["rewards"] != t["rewards"] for t in splits[2])
        for method, lam in methods:
            alpha = selected[(method, lam)]
            learner, seen, checkpoints = fit(encoded[0], len(n), method, lam, alpha, gamma)
            metrics = score(learner, encoded[2], seen)
            if not all(np.isfinite(v) for v in metrics.values()):
                raise ValueError("nonfinite evaluation metric")
            rows.append(dict(k=k, method=method, lam=lam, alpha=alpha, gamma=gamma,
                             changed_test_trajectories=changed,
                             test_trajectories=len(splits[2]), n_features=len(n),
                             mean_policy_return=float(np.mean([sum(e.rewards) for e in encoded[2]])),
                             mean_discounted_policy_return=float(np.mean([returns(e.rewards, gamma)[0] for e in encoded[2]])),
                             value_function=value_function(learner, encoded[2], n),
                             checkpoints=checkpoints, **metrics))
    return dict(**metadata, tuning=tuning, rows=rows)
