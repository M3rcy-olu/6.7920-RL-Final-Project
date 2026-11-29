# Reward-delay prediction pilot

Terminal convention agreed with Nathaniel Nov 29: keep the original game end.
Delay each intermediate reward by k transitions, capped at true termination.
At termination pay the pending sum plus the terminal reward. `end` holds all
rewards until that same termination. No waiting tail, added decisions, reward
noise or world-structure edits. Negative rewards are delayed too.

A time-limit truncation is **not** a true termination. The shared wrapper
retains its queue at a cutoff, for bootstrapping from an augmented state.
The pilot excludes censored trajectories identically for all methods, since
sampled complete returns are its evaluation labels. It reports exclusion and
truncation counts. This conditions results on completion, not all trajectories.
In this pilot only FrozenLake test data had a cutoff (1/25); the other splits
and environments had none.

## Reproduce

From the repository root with the existing project dependencies:

```sh
python scripts/run_delay.py --out experiments/delay/pilot.jsonl
python -m pytest tests/test_delay.py -q
```

Defaults used for committed `pilot.jsonl`:

- All 16 saved policies: 13 chain worlds, CliffWalking, FrozenLake, KeyDoor.
  Cost-Graded-8 remains excluded; no policy is retrained.
- Fixed-policy **value prediction**, not SARSA/control or return improvement.
- k = 0, 5, 10, 25, 50, end.
- Accumulating TD(lambda): lambda = 0, .5, .8, .9, .95, 1.
  Accumulating TD(1) is **not** labeled MC; a separate offline lambda=1
  run provides an episodic Monte Carlo comparator using the existing learner.
- Alpha candidates .05, .2, selected per environment/method/lambda on k=0
  validation sampled-return MSE, then fixed across every delay condition.
  Candidate scores and selected alphas are saved. This is a small pilot grid,
  not a claim of optimally tuned hyperparameters.
- Gamma .99, zero initial values, no action exploration or policy updates.
- One seed block (0): train seeds 0..24, validation 100000..100009,
  test 200000..200024. Defaults: 25/10/25 trajectories per split.
- Reuse identical raw trajectories across k, methods and alpha candidates.
  Environment horizons are the saved policies' original horizons.
- Features: full symbolic state, elapsed step, and pending reward queue.
  The chain experiment state includes cumulative loss, unlike the action
  policy's compact encoding. This avoids hiding reward-delay history.
  The feature vocabulary covers all splits, but only training rewards fit
  weights; validation alone selects alpha. Report unseen training-state
  fraction on test transitions. Queue contents are observable in this design.
- MSE against **held-out sampled discounted returns**, averaged over test
  transitions. This is not exact V error: stochastic-return variance remains.
  Start-state MSE is also saved. Checkpoints record training start predictions,
  not independent performance estimates.

## What changes?

FrozenLake and original KeyDoor have terminal-only nonzero rewards, so every k
has exactly identical reward sequences, features and fitted results. They are
negative controls, not substantive delay experiments. CliffWalking has an
intermediate -1 step cost. Chain worlds have staged room feedback (Base pays
.25 at steps 17, 30, 43 and 56 on its frozen policy).

All raw trajectories preserve actions, length and undiscounted total reward.
The 672 fitted conditions are 16 worlds x 6 delays x 7 learners.

Selected pilot results, TD(0) test sampled-return MSE after 25 train episodes:

| Environment | k=0 | k=5 | end |
| --- | ---: | ---: | ---: |
| Chain Base | .250615 | .296465 | .502892 |
| Chain Hard | .124370 | .132777 | .280009 |
| CliffWalking | 13.776492 | 45.798429 | 75.013011 |
| FrozenLake | .484813 | .484813 | .484813 |
| KeyDoor | .447255 | .447255 | .447255 |

These are an initial execution and mechanism check, not a statistical finding.
No cross-world comparison of MSE scale is implied. Deterministic frozen chain
paths provide repeated identical trajectories; they do not explore wrong-door
costs, so Base and the two four-room cost worlds coincide here. Longer delay
changes discounted targets at gamma .99 as well as credit propagation. A
multi-seed, larger-budget study and gamma=1 sensitivity check are needed before
attributing differences solely to learning speed. At gamma=1 the initial-state
MC target is invariant under retiming, but later-state returns need not be.
This pilot does not evaluate policy learning, exact values, noise or decisions.

## Policy returns and fitted values

Undiscounted frozen-policy return is identical across delays in all 16 worlds.
Discounted return can change because payout timing changes at gamma .99, even
though actions and success are unchanged. Each result row includes both returns
and a state-by-state `value_function`: augmented state, estimated V, held-out
empirical mean return, and sample count. Compare queue-augmented states with
care: different delays define different state spaces. The common initial state
is directly comparable. These empirical means are not exact stochastic values.

Initial-state TD(0) estimates and held-out mean discounted return:

| World | k | Estimated V | Empirical V | Undiscounted return |
| --- | --- | ---: | ---: | ---: |
| MiniGrid-Proj-Chain-Base-v0 | 0 | 5.68126e-08 | 0.707411 | 1 |
| MiniGrid-Proj-Chain-Base-v0 | 5 | 1.03314e-13 | 0.67979 | 1 |
| MiniGrid-Proj-Chain-Base-v0 | end | 0 | 0.575355 | 1 |
| CliffWalking-v1 | 0 | -4.88174 | -12.2479 | -13 |
| CliffWalking-v1 | 5 | -0.740685 | -11.7788 | -13 |
| CliffWalking-v1 | end | -0.00425254 | -11.523 | -13 |
