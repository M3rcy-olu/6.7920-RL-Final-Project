# Experiment 1: reward-delay comparison with an exact no-delay Bellman baseline

## Answer and scientific validity

**Yes, the baseline is computable for all 16 saved policies.** This experiment compares the value learned after each reward delay to the exact **no-delay fixed-policy** value at the common initial state. It is not test-versus-train error and does not use a sampled return as the reported target.

**This is a valid baseline-deviation experiment, not a pure measure of estimator accuracy under delay.** At gamma = 0.99, moving payouts can change the correct discounted value. Deviation therefore combines finite-training estimation error and a real timing-induced change in value. It does not establish reward reliability, policy quality, or a causal learning-speed result. Exact here means policy evaluation, not Bellman optimality or an optimal-policy value.

## Quantity measured

- Reference: `V^pi_0(s_start)`, exact expected discounted return under the saved policy with no added reward delay.
- Estimate: `Vhat_k(s_start, time=0, empty_queue)` after fitting on delay-k rewards.
- Signed deviation: `Vhat_k - V^pi_0`. Squared deviation: `(Vhat_k - V^pi_0)^2`.
- The primary score is one squared initial-state deviation per world/method/delay, not an MSE over unrelated states. No cross-world averaging or significance claim is made.
- We also export the change in squared deviation relative to the same learner at k=0. No predictions are used to construct the reference.

## Exact baseline construction

FrozenLake and CliffWalking: traverse nonterminal states reachable under the saved action table, then solve `(I - gamma P_pi)V = r_pi` from the environment transition model. Terminal transitions have zero continuation. Bellman residuals are checked below. Unreachable cliff cells do not require policy actions.

The 13 chain worlds and fixed-layout KeyDoor: dynamics, layout and policy are deterministic. Their reset-reachable time-indexed policy graph is one terminating path. Backward Bellman evaluation `V_t = r_t + gamma V_(t+1)`, `V_T=0`, is exact on that path, rather than a noisy Monte Carlo approximation. Three reset seeds verify the same path. This does not enumerate or certify values for off-path states. KeyDoor time-dependent terminal reward uses the saved horizon.

Important: in deterministic worlds this exact calculation numerically equals the discounted return of the unique path. Therefore the earlier sampled-return target was already exact on those paths. The substantive target change is in stochastic FrozenLake, and the explicit use of the **no-delay** reference for all k. FrozenLake rewards are terminal-only, so delay does not change its target at all.

## Controlled training setup

Fresh rerun using the existing TD implementation and unchanged action policies. 25 training, 10 validation and 25 requested test episodes, seed block 0. Gamma 0.99; accumulating TD(lambda) for lambda 0, .5, .8, .9, .95, 1, and separate offline Monte Carlo. Delays 0, 5, 10, 25, 50, end. Alpha .05 or .2 is chosen using the original k=0 validation sampled-return criterion, then held fixed across delays. Evaluation alone now uses exact baseline deviation; no oracle information enters fitting or tuning.

Original raw trajectories are paired across delays and methods. Reward retiming preserves actions, true terminal time and undiscounted total return; there is no waiting tail. Censored trajectories remain excluded by the existing training pipeline. FrozenLake completes 24/25 test trajectories. Its exact Bellman baseline is unconditional on completion and ignores the artificial time-limit cutoff, whereas fitting excludes censored paths. That mismatch is a remaining limitation, not silently redefined ground truth. The primary reset prediction itself is deterministic once fitted, and test outcomes do not enter its baseline score.

This retains the original small training budget to isolate the change of reference. It is not a converged-value or multi-seed study. Extremely small early-state TD(0) predictions can reflect slow reward propagation with 25 episodes, not a broken oracle.

## Exact reference values

| World | Exact no-delay start V | Bellman residual | Evaluated states |
| --- | ---: | ---: | ---: |
| MiniGrid-Proj-Chain-Base-v0 | 0.707410959 | 0 | 56 |
| MiniGrid-Proj-Chain-Cost-Graded-v0 | 0.707410959 | 0 | 56 |
| MiniGrid-Proj-Chain-Cost-Graded-Rev-v0 | 0.707410959 | 0 | 56 |
| MiniGrid-Proj-Chain-Delay-L1-v0 | 0.759492117 | 5.55e-17 | 44 |
| MiniGrid-Proj-Chain-Delay-L16-v0 | 0.538381658 | 5.55e-17 | 104 |
| MiniGrid-Proj-Chain-Delay-L8-v0 | 0.644603178 | 0 | 72 |
| MiniGrid-Proj-Chain-Doors-3-v0 | 0.621053626 | 5.55e-17 | 76 |
| MiniGrid-Proj-Chain-Doors-4-v0 | 0.607914659 | 0 | 89 |
| MiniGrid-Proj-Chain-Hard-v0 | 0.464815113 | 5.55e-17 | 150 |
| MiniGrid-Proj-Chain-Rooms-2-v0 | 0.777452733 | 0 | 36 |
| MiniGrid-Proj-Chain-Rooms-6-v0 | 0.587838736 | 5.55e-17 | 106 |
| MiniGrid-Proj-Chain-Rooms-8-v0 | 0.495100006 | 5.55e-17 | 132 |
| MiniGrid-Proj-Chain-Size-7-v0 | 0.668358895 | 5.55e-17 | 65 |
| CliffWalking-v1 | -12.2478977 | 3.55e-15 | 13 |
| FrozenLake-v1 | 0.542025932 | 1.11e-16 | 11 |
| MiniGrid-Proj-KeyDoor-v0 | 0.811680072 | 0 | 16 |

## TD(0): squared deviation from exact no-delay start value

| World | k=0 | k=5 | k=10 | k=25 | k=50 | end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniGrid-Proj-Chain-Base-v0 | 0.50043 | 0.50043 | 0.50043 | 0.50043 | 0.50043 | 0.50043 |
| MiniGrid-Proj-Chain-Cost-Graded-v0 | 0.50043 | 0.50043 | 0.50043 | 0.50043 | 0.50043 | 0.50043 |
| MiniGrid-Proj-Chain-Cost-Graded-Rev-v0 | 0.50043 | 0.50043 | 0.50043 | 0.50043 | 0.50043 | 0.50043 |
| MiniGrid-Proj-Chain-Delay-L1-v0 | 0.576803 | 0.576828 | 0.576828 | 0.576828 | 0.576828 | 0.576828 |
| MiniGrid-Proj-Chain-Delay-L16-v0 | 0.289855 | 0.289855 | 0.289855 | 0.289855 | 0.289855 | 0.289855 |
| MiniGrid-Proj-Chain-Delay-L8-v0 | 0.415513 | 0.415513 | 0.415513 | 0.415513 | 0.415513 | 0.415513 |
| MiniGrid-Proj-Chain-Doors-3-v0 | 0.385708 | 0.385708 | 0.385708 | 0.385708 | 0.385708 | 0.385708 |
| MiniGrid-Proj-Chain-Doors-4-v0 | 0.36956 | 0.36956 | 0.36956 | 0.36956 | 0.36956 | 0.36956 |
| MiniGrid-Proj-Chain-Hard-v0 | 0.216053 | 0.216053 | 0.216053 | 0.216053 | 0.216053 | 0.216053 |
| MiniGrid-Proj-Chain-Rooms-2-v0 | 0.604433 | 0.604433 | 0.604433 | 0.604433 | 0.604433 | 0.604433 |
| MiniGrid-Proj-Chain-Rooms-6-v0 | 0.345554 | 0.345554 | 0.345554 | 0.345554 | 0.345554 | 0.345554 |
| MiniGrid-Proj-Chain-Rooms-8-v0 | 0.245124 | 0.245124 | 0.245124 | 0.245124 | 0.245124 | 0.245124 |
| MiniGrid-Proj-Chain-Size-7-v0 | 0.446704 | 0.446704 | 0.446704 | 0.446704 | 0.446704 | 0.446704 |
| CliffWalking-v1 | 54.2603 | 132.416 | 149.766 | 149.907 | 149.907 | 149.907 |
| FrozenLake-v1 | 0.293792 | 0.293792 | 0.293792 | 0.293792 | 0.293792 | 0.293792 |
| MiniGrid-Proj-KeyDoor-v0 | 0.658822 | 0.658822 | 0.658822 | 0.658822 | 0.658822 | 0.658822 |

## Monte Carlo: squared deviation from the same reference

| World | k=0 | k=5 | k=10 | k=25 | k=50 | end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniGrid-Proj-Chain-Base-v0 | 7.14238e-06 | 0.000911365 | 0.00317606 | 0.0123505 | 0.0180176 | 0.0180176 |
| MiniGrid-Proj-Chain-Cost-Graded-v0 | 7.14238e-06 | 0.000911365 | 0.00317606 | 0.0123505 | 0.0180176 | 0.0180176 |
| MiniGrid-Proj-Chain-Cost-Graded-Rev-v0 | 7.14238e-06 | 0.000911365 | 0.00317606 | 0.0123505 | 0.0180176 | 0.0180176 |
| MiniGrid-Proj-Chain-Delay-L1-v0 | 8.23277e-06 | 0.00102581 | 0.00357104 | 0.0109224 | 0.0127333 | 0.0127333 |
| MiniGrid-Proj-Chain-Delay-L16-v0 | 4.13695e-06 | 0.000575288 | 0.00201247 | 0.0103116 | 0.0253753 | 0.0340634 |
| MiniGrid-Proj-Chain-Delay-L8-v0 | 5.9304e-06 | 0.000779982 | 0.00272188 | 0.011789 | 0.0241278 | 0.0245122 |
| MiniGrid-Proj-Chain-Doors-3-v0 | 5.505e-06 | 0.000724957 | 0.00253001 | 0.010091 | 0.022099 | 0.0231785 |
| MiniGrid-Proj-Chain-Doors-4-v0 | 5.27454e-06 | 0.000725624 | 0.00253719 | 0.0120888 | 0.0305849 | 0.0386221 |
| MiniGrid-Proj-Chain-Hard-v0 | 3.08361e-06 | 0.000512129 | 0.00180467 | 0.0092188 | 0.0260663 | 0.0585502 |
| MiniGrid-Proj-Chain-Rooms-2-v0 | 8.62675e-06 | 0.000562793 | 0.00189144 | 0.00587715 | 0.00587715 | 0.00587715 |
| MiniGrid-Proj-Chain-Rooms-6-v0 | 4.93192e-06 | 0.000789009 | 0.00277624 | 0.0134814 | 0.0368076 | 0.0581103 |
| MiniGrid-Proj-Chain-Rooms-8-v0 | 3.49853e-06 | 0.000595735 | 0.00210134 | 0.0100495 | 0.0275503 | 0.0520141 |
| MiniGrid-Proj-Chain-Size-7-v0 | 6.37557e-06 | 0.000826099 | 0.0028809 | 0.0118502 | 0.020952 | 0.020952 |
| CliffWalking-v1 | 0.00214103 | 0.263754 | 0.549938 | 0.59048 | 0.59048 | 0.59048 |
| FrozenLake-v1 | 0.0281609 | 0.0281609 | 0.0281609 | 0.0281609 | 0.0281609 | 0.0281609 |
| MiniGrid-Proj-KeyDoor-v0 | 9.40306e-06 | 9.40306e-06 | 9.40306e-06 | 9.40306e-06 | 9.40306e-06 | 9.40306e-06 |

## Main findings and whether to invest further

- Chain Base: TD(0) squared baseline deviation is 0.500430 at both no delay and end (rounded). Its initial prediction barely propagates within 25 training episodes, so this setup gives little discrimination for TD(0).
- Chain Base Monte Carlo: squared baseline deviation rises from 0.00000714 (no delay) to 0.018018 (end). Much of this is a genuine change of discounted value, not failure to estimate the delayed return.
- CliffWalking TD(0): squared baseline deviation rises from 54.2603 to 149.907. Monte Carlo rises from 0.002141 to 0.590480. These are squared initial-state deviations, not the transition-averaged MSE in the old report.
- FrozenLake exact no-delay value is 0.542026. All delays produce identical predictions and baseline deviations because rewards were already terminal-only. This is a negative control, not evidence that delaying intermediate rewards is harmless.
- Verdict: useful as a small descriptive deviation check, but not sufficient evidence of reward reliability or pure value-estimation degradation. Do not spend a large run budget interpreting it as that stronger claim. This run deliberately retained the original small budget. No policy retraining or larger study was run.
- Terminology: estimated V is the fitted predictor; empirical V is an observed sample mean of discounted returns; undiscounted return is the reward sum without timing weights. TD(0) bootstraps one step and is not Monte Carlo.

## Reproduce and inspect

```sh
python -m pytest tests/test_bellman_baseline.py tests/test_delay.py -q
python scripts/run_bellman_baseline.py
```

Run from the repository root with the project dependencies. In this workspace the interpreter is `/home/user/store/buddy/rl-q-venv/bin/python`.

- `td/bellman_baseline.py`: reference solvers and feasibility checks.
- `scripts/run_bellman_baseline.py`: fresh fitting, score calculation and report generation.
- `experiments/bellman_baseline/results.json`: exact references, residuals, training settings, policy hashes, all 672 fitted comparisons.
- `experiments/bellman_baseline/results.csv`: signed, absolute and squared deviations, selected alphas and k=0 score changes for all learners.
- Existing `experiments/delay/README.md` and `pilot.jsonl` are unchanged.

## Interpretation

Use these scores to answer: **how far is the learned initial-state value under delayed rewards from the exact original no-delay value?** Do not relabel them as exact per-delay prediction errors. Distinguishing estimation error from changed discounted value would require a different target. For this requested baseline comparison, no such extra experiment was run.

## Publication provenance

These saved results were generated on December 3 from pilot commit `5bde60e5e667425622b4bfba7e003ff36e37ce95` with the baseline implementation included in this PR. The JSON `git_head` records the original tracked checkout, not a claim that the then-untracked baseline code was already committed. Publication checks recompute all 16 references, verify policy hashes and score arithmetic, and run the test suite. The full training experiment was not rerun for publication. This is an Experiment 1 analysis, not Experiments 2 or 3.
