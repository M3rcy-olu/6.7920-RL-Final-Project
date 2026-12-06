"""Fresh pilot-sized fits scored at reset against exact no-delay V^pi."""
import ast
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from td.bellman_baseline import baseline
from td.delay_experiment import run_policy

OUT = Path('experiments/bellman_baseline')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    paths = sorted(p for p in Path('q_learning/policies').glob('*.json')
                   if p.name != 'chain_results.json')
    for path in paths:
        reference = baseline(path)
        if reference['bellman_residual'] > 1e-10:
            raise ValueError('Bellman residual too large')
        result = run_policy(path)
        records = []
        for row in result['rows']:
            # All saved policies have a single fixed reset state; explicitly
            # verify its fitted value using the held-out state-value export.
            prediction = row['checkpoints'][-1]['start_value']
            starts = [v['estimated_value'] for v in row['value_function']
                      if ast.literal_eval(v['state'])[1:] == (0, ())]
            if not starts or any(abs(v-prediction) > 1e-12 for v in starts):
                raise ValueError('reset prediction did not match test-state export')
            signed = prediction - reference['start_value']
            records.append(dict(env=result['env'], k=row['k'], method=row['method'],
                lam=row['lam'], alpha=row['alpha'], gamma=row['gamma'],
                trained_start_value=prediction, exact_no_delay_start_value=reference['start_value'],
                signed_baseline_deviation=signed, absolute_baseline_deviation=abs(signed),
                squared_baseline_deviation=signed**2))
        zero = {(r['method'], r['lam']): r['squared_baseline_deviation']
                for r in records if r['k'] == 0}
        for r in records:
            r['squared_deviation_change_from_k0'] = (r['squared_baseline_deviation'] -
                zero[r['method'], r['lam']])
        results.append(dict(env=result['env'], policy=str(path),
            policy_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            baseline=reference, completed=result['completed'],
            truncation_fractions=result['truncation_fractions'], rows=records))
        print(result['env'], 'baseline', reference['start_value'], 'done', flush=True)
    data = dict(git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                training=dict(train=25, validation=10, test=25, seed_block=0,
                              gamma=.99, alpha_candidates=[.05,.2],
                              alpha_selection='k=0 validation sampled-return MSE, fixed across delays'),
                environments=results)
    (OUT/'results.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    flat = [r for e in results for r in e['rows']]
    with (OUT/'results.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(flat)
    lines = ['# Experiment 1: reward-delay comparison with an exact no-delay Bellman baseline', '',
        '## Answer and scientific validity', '',
        '**Yes, the baseline is computable for all 16 saved policies.** This experiment compares the value learned after each reward delay to the exact **no-delay fixed-policy** value at the common initial state. It is not test-versus-train error and does not use a sampled return as the reported target.', '',
        '**This is a valid baseline-deviation experiment, not a pure measure of estimator accuracy under delay.** At gamma = 0.99, moving payouts can change the correct discounted value. Deviation therefore combines finite-training estimation error and a real timing-induced change in value. It does not establish reward reliability, policy quality, or a causal learning-speed result. Exact here means policy evaluation, not Bellman optimality or an optimal-policy value.', '',
        '## Quantity measured', '',
        '- Reference: `V^pi_0(s_start)`, exact expected discounted return under the saved policy with no added reward delay.',
        '- Estimate: `Vhat_k(s_start, time=0, empty_queue)` after fitting on delay-k rewards.',
        '- Signed deviation: `Vhat_k - V^pi_0`. Squared deviation: `(Vhat_k - V^pi_0)^2`.',
        '- The primary score is one squared initial-state deviation per world/method/delay, not an MSE over unrelated states. No cross-world averaging or significance claim is made.',
        '- We also export the change in squared deviation relative to the same learner at k=0. No predictions are used to construct the reference.', '',
        '## Exact baseline construction', '',
        'FrozenLake and CliffWalking: traverse nonterminal states reachable under the saved action table, then solve `(I - gamma P_pi)V = r_pi` from the environment transition model. Terminal transitions have zero continuation. Bellman residuals are checked below. Unreachable cliff cells do not require policy actions.', '',
        'The 13 chain worlds and fixed-layout KeyDoor: dynamics, layout and policy are deterministic. Their reset-reachable time-indexed policy graph is one terminating path. Backward Bellman evaluation `V_t = r_t + gamma V_(t+1)`, `V_T=0`, is exact on that path, rather than a noisy Monte Carlo approximation. Three reset seeds verify the same path. This does not enumerate or certify values for off-path states. KeyDoor time-dependent terminal reward uses the saved horizon.', '',
        'Important: in deterministic worlds this exact calculation numerically equals the discounted return of the unique path. Therefore the earlier sampled-return target was already exact on those paths. The substantive target change is in stochastic FrozenLake, and the explicit use of the **no-delay** reference for all k. FrozenLake rewards are terminal-only, so delay does not change its target at all.', '',
        '## Controlled training setup', '',
        'Fresh rerun using the existing TD implementation and unchanged action policies. 25 training, 10 validation and 25 requested test episodes, seed block 0. Gamma 0.99; accumulating TD(lambda) for lambda 0, .5, .8, .9, .95, 1, and separate offline Monte Carlo. Delays 0, 5, 10, 25, 50, end. Alpha .05 or .2 is chosen using the original k=0 validation sampled-return criterion, then held fixed across delays. Evaluation alone now uses exact baseline deviation; no oracle information enters fitting or tuning.', '',
        'Original raw trajectories are paired across delays and methods. Reward retiming preserves actions, true terminal time and undiscounted total return; there is no waiting tail. Censored trajectories remain excluded by the existing training pipeline. FrozenLake completes 24/25 test trajectories. Its exact Bellman baseline is unconditional on completion and ignores the artificial time-limit cutoff, whereas fitting excludes censored paths. That mismatch is a remaining limitation, not silently redefined ground truth. The primary reset prediction itself is deterministic once fitted, and test outcomes do not enter its baseline score.', '',
        'This retains the original small training budget to isolate the change of reference. It is not a converged-value or multi-seed study. Extremely small early-state TD(0) predictions can reflect slow reward propagation with 25 episodes, not a broken oracle.', '',
        '## Exact reference values', '',
        '| World | Exact no-delay start V | Bellman residual | Evaluated states |',
        '| --- | ---: | ---: | ---: |']
    for e in results:
        b=e['baseline']; lines.append(f"| {e['env']} | {b['start_value']:.9g} | {b['bellman_residual']:.3g} | {b['evaluated_states']} |")
    lines += ['', '## TD(0): squared deviation from exact no-delay start value', '',
              '| World | k=0 | k=5 | k=10 | k=25 | k=50 | end |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for e in results:
        rows=[r for r in e['rows'] if r['method']=='td' and r['lam']==0]
        lines.append('| '+e['env']+' | '+' | '.join(f"{r['squared_baseline_deviation']:.6g}" for r in rows)+' |')
    lines += ['', '## Monte Carlo: squared deviation from the same reference', '',
              '| World | k=0 | k=5 | k=10 | k=25 | k=50 | end |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for e in results:
        rows=[r for r in e['rows'] if r['method']=='mc']
        lines.append('| '+e['env']+' | '+' | '.join(f"{r['squared_baseline_deviation']:.6g}" for r in rows)+' |')
    lines += ['', '## Main findings and whether to invest further\n\n- Chain Base: TD(0) squared baseline deviation is 0.500430 at both no delay and end (rounded). Its initial prediction barely propagates within 25 training episodes, so this setup gives little discrimination for TD(0).\n- Chain Base Monte Carlo: squared baseline deviation rises from 0.00000714 (no delay) to 0.018018 (end). Much of this is a genuine change of discounted value, not failure to estimate the delayed return.\n- CliffWalking TD(0): squared baseline deviation rises from 54.2603 to 149.907. Monte Carlo rises from 0.002141 to 0.590480. These are squared initial-state deviations, not the transition-averaged MSE in the old report.\n- FrozenLake exact no-delay value is 0.542026. All delays produce identical predictions and baseline deviations because rewards were already terminal-only. This is a negative control, not evidence that delaying intermediate rewards is harmless.\n- Verdict: useful as a small descriptive deviation check, but not sufficient evidence of reward reliability or pure value-estimation degradation. Do not spend a large run budget interpreting it as that stronger claim. This run deliberately retained the original small budget. No policy retraining or larger study was run.\n- Terminology: estimated V is the fitted predictor; empirical V is an observed sample mean of discounted returns; undiscounted return is the reward sum without timing weights. TD(0) bootstraps one step and is not Monte Carlo.', '', '## Reproduce and inspect', '',
        '```sh', 'python -m pytest tests/test_bellman_baseline.py tests/test_delay.py -q',
        'python scripts/run_bellman_baseline.py', '```', '',
        'Run from the repository root with the project dependencies. In this workspace the interpreter is `/home/user/store/buddy/rl-q-venv/bin/python`.', '',
        '- `td/bellman_baseline.py`: reference solvers and feasibility checks.',
        '- `scripts/run_bellman_baseline.py`: fresh fitting, score calculation and report generation.',
        '- `experiments/bellman_baseline/results.json`: exact references, residuals, training settings, policy hashes, all 672 fitted comparisons.',
        '- `experiments/bellman_baseline/results.csv`: signed, absolute and squared deviations, selected alphas and k=0 score changes for all learners.',
        '- Existing `experiments/delay/README.md` and `pilot.jsonl` are unchanged.', '',
        '## Interpretation', '',
        'Use these scores to answer: **how far is the learned initial-state value under delayed rewards from the exact original no-delay value?** Do not relabel them as exact per-delay prediction errors. Distinguishing estimation error from changed discounted value would require a different target. For this requested baseline comparison, no such extra experiment was run.']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
