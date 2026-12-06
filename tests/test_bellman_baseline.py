import numpy as np
import pytest

from td.bellman_baseline import backward_path, solve_model, baseline
from td.delay_experiment import collect, retime
from q_learning import Policy


def test_stochastic_expected_value_not_one_sample():
    model = {0: {0: [(0.5, 1, 0, True), (0.5, 2, 1, True)]}}
    v, residual = solve_model(model, {0: 0}, 0, .99)
    assert v[0] == .5  # Either observed outcome is 0 or 1, never .5.
    assert residual == 0


def test_cycle_has_exact_geometric_solution():
    v, residual = solve_model({0: {0: [(1, 0, 2, False)]}}, {0: 0}, 0, .5)
    assert v[0] == 4
    assert residual == 0


def test_terminal_does_not_bootstrap_or_need_action():
    v, _ = solve_model({0: {0: [(1, 9, 3, True)]}}, {0: 0}, 0, .99)
    assert v == {0: 3}


def test_missing_nonterminal_action_fails():
    with pytest.raises(ValueError, match='missing action'):
        solve_model({0: {0: [(1, 9, 3, False)]}}, {0: 0}, 0, .99)


def test_path_matches_closed_form_and_discounting_shift():
    v, residual = backward_path([1, 0, 2], .5)
    np.testing.assert_allclose(v, [1.5, 1, 2, 0])
    assert residual == 0
    delayed, _ = backward_path([0, 0, 3], .5)
    assert delayed[0] == .75
    assert backward_path([1, 0, 2], 1)[0][0] == backward_path([0, 0, 3], 1)[0][0]


@pytest.mark.parametrize('name', ['chain_base', 'cliff_walking', 'key_door'])
def test_deterministic_baseline_matches_independent_discounted_sum(name):
    path = f'q_learning/policies/{name}.json'
    b = baseline(path)
    raw = collect(Policy.load(path), 1, 17)[0]
    expected = sum(.99 ** t * r for t, r in enumerate(raw['rewards']))
    assert b['start_value'] == pytest.approx(expected)
    assert b['bellman_residual'] < 1e-10


def test_frozenlake_exact_value_is_not_conditional_sample_mean():
    b = baseline('q_learning/policies/frozen_lake.json')
    assert 0 < b['start_value'] < 1
    assert b['bellman_residual'] < 1e-10
    # All reward is already terminal, so reward retiming cannot alter it.
    raw = collect(Policy.load('q_learning/policies/frozen_lake.json'), 2, 30)
    for t in raw:
        assert retime(t, 'end')['rewards'] == t['rewards']
