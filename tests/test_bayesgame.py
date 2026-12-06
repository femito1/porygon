"""Analytically check the information constraints, not production strength."""

import numpy as np
import pytest

from porygon.bayesgame import solve_joint_types


def test_minimum_does_not_commute_with_private_type_average():
    # Separate complete-information minima choose different columns;
    # averaging those replies is [.5, .5] and yields .6, whereas the
    # opponent with no z information must choose column 0, yielding .4.
    mats = [[np.array([[0.0, 1.0]])], [np.array([[0.8, 0.6]])]]
    sol = solve_joint_types(mats, iters=2000)
    clairvoyant_mixture = np.array([0.5, 0.5])
    mean_matrix = (mats[0][0] + mats[1][0]) / 2
    assert float((mean_matrix @ clairvoyant_mixture).item()) == pytest.approx(0.6)
    assert sol.value == pytest.approx(0.4, abs=0.001)
    assert sol.ys[0][0] > 0.999
    assert sol.exploitability < 0.001


def test_correlated_types_require_conditional_prior():
    mats = [[np.array([[0., 1.]]), np.array([[0., 1.]])],
            [np.array([[1., 0.]]), np.array([[1., 0.]])]]
    sol = solve_joint_types(mats, np.array([[.45, .05], [.05, .45]]), iters=2000)
    assert sol.value == pytest.approx(.1, abs=.001)
    assert sol.ys[0][0] > .999 and sol.ys[1][1] > .999
    independent = solve_joint_types(mats, iters=2000)
    assert independent.value == pytest.approx(.5, abs=.001)


def test_saddle_exploitability_and_mixed_equilibrium():
    sol = solve_joint_types([[np.array([[1., -1.], [-1., 1.]])]], iters=10000)
    assert sol.value == pytest.approx(0., abs=.003)
    np.testing.assert_allclose(sol.xs[0], [.5, .5], atol=.003)
    np.testing.assert_allclose(sol.ys[0], [.5, .5], atol=.003)
    assert 0 <= sol.exploitability < .01
    assert sol.exploitability == pytest.approx(sol.maximizer_gap + sol.minimizer_gap)


def test_type_specific_legal_masks_and_heterogeneous_action_sets():
    mats = [[np.array([[.4, -99.], [99., -99.]]), np.array([[.4], [99.]])],
            [np.array([[.2, -99.]]), np.array([[.2]])]]
    sol = solve_joint_types(mats, our_masks=[np.array([1, 0]), np.array([1])],
                            opp_masks=[np.array([1, 0]), np.array([1])], iters=50)
    np.testing.assert_array_equal(sol.xs[0], [1, 0])
    np.testing.assert_array_equal(sol.ys[0], [1, 0])
    assert sol.value == pytest.approx(.3)
    assert sol.exploitability == pytest.approx(0)


def test_zero_probability_type_is_harmless_and_uniform():
    sol = solve_joint_types([[np.array([[.7]])], [np.array([[99.], [-99.]])]],
                            np.array([[1.], [0.]]), iters=50)
    assert sol.value == pytest.approx(.7)
    np.testing.assert_array_equal(sol.xs[1], [.5, .5])
    assert sol.exploitability == pytest.approx(0)


def test_row_player_can_condition_on_its_own_private_type():
    # Sharing one x across z would incorrectly cap this value at .5.
    mats = [[np.array([[1.], [0.]])], [np.array([[0.], [1.]])]]
    sol = solve_joint_types(mats, iters=1000)
    assert sol.xs[0][0] > .999 and sol.xs[1][1] > .999
    assert sol.value == pytest.approx(1., abs=.001)
    assert sol.exploitability < .001


def test_scaling_joint_weights_preserves_the_game():
    mats = [[np.array([[.7]])], [np.array([[.2]])]]
    weights = np.array([[3.], [1.]])
    sol = solve_joint_types(mats, weights, iters=10)
    scaled = solve_joint_types(mats, weights * 1e300, iters=10)
    assert sol.value == pytest.approx(.575)
    assert sol.value == pytest.approx(scaled.value)


def test_type_relabeling_preserves_value_and_strategies():
    mats = [[np.array([[0., 1.]]), np.array([[0., 1.]])],
            [np.array([[1., 0.]]), np.array([[1., 0.]])]]
    weights = np.array([[.45, .05], [.05, .45]])
    sol = solve_joint_types(mats, weights, iters=1000)
    other = solve_joint_types([list(reversed(row)) for row in reversed(mats)],
                              weights[::-1, ::-1], iters=1000)
    assert sol.value == pytest.approx(other.value)
    for a, b in zip(sol.ys, reversed(other.ys)):
        np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("kwargs", [
    {"weights": np.array([[-1.]])}, {"weights": np.array([[0.]])},
    {"weights": np.array([[np.nan]])}, {"weights": np.ones((2, 1))},
    {"our_masks": [np.array([0])]}, {"opp_masks": [np.array([.2])]},
    {"iters": 0}, {"iters": 1.5}, {"iters": True},
])
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        solve_joint_types([[np.array([[.5]])]], **kwargs)


def test_hidden_type_must_not_change_other_players_action_set():
    with pytest.raises(ValueError, match="acting player's type"):
        solve_joint_types([[np.ones((1, 2)), np.ones((2, 2))]])


@pytest.mark.parametrize("matrix", [np.array([[np.nan]]), np.array([]), np.ones((1, 1, 1))])
def test_invalid_payoffs(matrix):
    with pytest.raises(ValueError):
        solve_joint_types([[matrix]])
