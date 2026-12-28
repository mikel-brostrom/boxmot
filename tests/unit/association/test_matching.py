"""Joint calibrated matching uses complete alternatives and permits no match."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from boxmot_platform.association.matching import candidate_components, joint_assignment


def solve(costs, *, allowed=None, row_keys=None, column_keys=None, **options):
    """Use metre-scale defaults while keeping explicit gates in each fixture."""
    values = np.asarray(costs, dtype=np.float64)
    return joint_assignment(
        values,
        allowed=np.ones(values.shape, dtype=bool) if allowed is None else allowed,
        row_keys=row_keys if row_keys is not None else [f"a-{index}" for index in range(values.shape[0])],
        column_keys=column_keys if column_keys is not None else [f"b-{index}" for index in range(values.shape[1])],
        unmatched_cost=options.pop("unmatched_cost", 0.5),
        ambiguity_margin=options.pop("ambiguity_margin", 0.05),
        **options,
    )


def test_candidate_components_include_transitive_connections_and_omit_isolated_vertices():
    gates = np.array(
        [
            [False, True, False, False, False],
            [True, False, True, False, False],
            [False, False, False, False, False],
            [False, False, True, True, False],
        ]
    )
    assert candidate_components(gates) == (((0,), (1,)), ((1, 3), (0, 2, 3)))


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (3, 0), (3, 4)])
def test_candidate_components_without_edges_are_empty(shape):
    assert candidate_components(np.zeros(shape, dtype=bool)) == ()


@pytest.mark.parametrize("gates", [np.array([True]), np.array([[1]]), np.zeros((2, 2, 2), dtype=bool)])
def test_candidate_components_validate_explicit_boolean_matrix(gates):
    with pytest.raises(ValueError, match="two-dimensional boolean"):
        candidate_components(gates)


def test_joint_assignment_resolves_competition_that_nearest_neighbor_cannot():
    result = solve([[0.10, 0.20], [0.11, 0.80]], ambiguity_margin=0.25)

    assert result.pairs == ((0, 1), (1, 0))
    assert result.ambiguous_pairs == ()
    assert result.unmatched_rows == result.unmatched_columns == ()
    assert [margin for _, _, margin in result.alternative_margins] == pytest.approx([0.59, 0.59])


def test_unmatched_option_does_not_force_maximum_cardinality():
    result = solve([[0.10, 0.49], [0.49, 1.90]], unmatched_cost=0.30)

    assert result.pairs == ((0, 0),)
    assert result.unmatched_rows == result.unmatched_columns == (1,)


def test_unmatched_alternative_counts_both_endpoints():
    result = solve([[0.50]], unmatched_cost=0.30, ambiguity_margin=0.15)

    assert result.pairs == ()
    assert result.ambiguous_pairs == ((0, 0),)
    assert result.alternative_margins[0][2] == pytest.approx(0.10)


@pytest.mark.parametrize("cost", [1.0, 1.1])
def test_pair_that_cannot_improve_on_unmatched_is_not_selected(cost):
    result = solve([[cost]], ambiguity_margin=0)
    assert result.pairs == result.ambiguous_pairs == ()
    assert result.unmatched_rows == result.unmatched_columns == (0,)


def test_forbidden_edges_remain_forbidden_even_when_their_cost_is_lower():
    result = solve([[0.0, 0.2], [0.2, 0.0]], allowed=np.array([[False, True], [True, False]]))
    assert result.pairs == ((0, 1), (1, 0))


@pytest.mark.parametrize("margin", [0, 0.05])
def test_exact_global_tie_is_rejected_without_greedy_reassignment(margin):
    result = solve([[0.10, 0.20], [0.20, 0.30]], ambiguity_margin=margin)

    assert result.pairs == ()
    assert len(result.ambiguous_pairs) == 2
    assert result.unmatched_rows == result.unmatched_columns == (0, 1)
    assert [value for _, _, value in result.alternative_margins] == pytest.approx([0, 0])


def test_only_ambiguous_edges_are_withheld_within_a_connected_component():
    allowed = np.array([[True, True, False], [True, True, False], [True, False, True]])
    result = solve([[0.10, 0.20, 0], [0.20, 0.30, 0], [0.90, 0, 0.05]], allowed=allowed)

    assert result.pairs == ((2, 2),)
    assert len(result.ambiguous_pairs) == 2
    assert result.unmatched_rows == result.unmatched_columns == (0, 1)


def test_stable_keys_make_results_independent_of_input_order():
    costs = np.array([[0.10, 0.20, 0.95], [0.11, 0.80, 0.95], [0.95, 0.95, 0.10]])
    row_keys, column_keys = ["c", "a", "b"], ["z", "x", "y"]
    expected = None
    for row_order in itertools.permutations(range(3)):
        for column_order in itertools.permutations(range(3)):
            rows, columns = [row_keys[index] for index in row_order], [column_keys[index] for index in column_order]
            result = solve(costs[np.ix_(row_order, column_order)], row_keys=rows, column_keys=columns)
            pairs = tuple((rows[row], columns[column]) for row, column in result.pairs)
            expected = pairs if expected is None else expected
            assert pairs == expected


def test_matching_is_symmetric_when_camera_orientation_is_reversed():
    costs = np.array([[0.10, 0.20, 0.90], [0.11, 0.80, 0.90]])
    forward, backward = solve(costs), solve(costs.T)

    assert set(forward.pairs) == {(column, row) for row, column in backward.pairs}
    assert set(forward.ambiguous_pairs) == {(column, row) for row, column in backward.ambiguous_pairs}
    assert forward.unmatched_rows == backward.unmatched_columns
    assert forward.unmatched_columns == backward.unmatched_rows


def test_dense_component_limit_keeps_independent_small_component():
    allowed = np.zeros((4, 4), dtype=bool)
    allowed[:3, :3] = True
    allowed[3, 3] = True
    result = solve(np.full((4, 4), 0.1), allowed=allowed, max_component_vertices=4)

    assert result.oversized_components == 1
    assert result.pairs == ((3, 3),)
    assert result.unmatched_rows == result.unmatched_columns == (0, 1, 2)


def test_component_bound_does_not_limit_total_number_of_sparse_objects():
    size = 100
    result = solve(np.full((size, size), 0.1), allowed=np.eye(size, dtype=bool), max_component_vertices=2)

    assert len(result.pairs) == size
    assert result.oversized_components == 0


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (3, 0)])
def test_empty_view_leaves_other_view_unmatched(shape):
    result = solve(np.empty(shape))
    assert result.pairs == result.ambiguous_pairs == ()
    assert result.unmatched_rows == tuple(range(shape[0]))
    assert result.unmatched_columns == tuple(range(shape[1]))


def test_solver_does_not_mutate_input_costs_or_gates():
    costs = np.array([[0.1, 0.2], [0.2, 0.3]])
    allowed = np.array([[True, True], [True, False]])
    original_costs, original_allowed = costs.copy(), allowed.copy()
    solve(costs, allowed=allowed)
    np.testing.assert_array_equal(costs, original_costs)
    np.testing.assert_array_equal(allowed, original_allowed)


@pytest.mark.parametrize(
    "costs, options",
    [
        ([[float("nan")]], {}),
        ([[float("inf")]], {}),
        ([[-0.1]], {}),
        ([[0.1]], {"allowed": np.array([[1]])}),
        ([[0.1]], {"allowed": np.array([True])}),
        ([[0.1]], {"row_keys": []}),
        ([[0.1], [0.2]], {"row_keys": ["duplicate", "duplicate"]}),
        ([[0.1]], {"column_keys": [1]}),
        ([[0.1]], {"unmatched_cost": 0}),
        ([[0.1]], {"unmatched_cost": float("inf")}),
        ([[0.1]], {"ambiguity_margin": -1}),
        ([[0.1]], {"ambiguity_margin": float("nan")}),
        ([[0.1]], {"max_component_vertices": 1}),
        ([[0.1]], {"max_component_vertices": 2.5}),
    ],
)
def test_invalid_assignment_contract_is_rejected(costs, options):
    with pytest.raises(ValueError):
        solve(costs, **options)


@pytest.mark.parametrize("shape", [(2, 3), (3, 2), (3, 3), (1, 4)])
def test_global_objective_and_ambiguity_match_exhaustive_partial_assignments(shape):
    rng = np.random.default_rng(42)
    for _ in range(20):
        costs = rng.uniform(0.01, 1.5, size=shape)
        allowed = rng.random(shape) > 0.15
        alternatives = []
        # Exhaustive tiny-case oracle includes every partial injective mapping;
        # unlike the implementation it uses neither dummy slots nor a solver.
        for columns in itertools.product(range(-1, shape[1]), repeat=shape[0]):
            pairs = {(row, column) for row, column in enumerate(columns) if column >= 0}
            if len({column for _, column in pairs}) != len(pairs):
                continue
            if any(not allowed[row, column] for row, column in pairs):
                continue
            objective = sum(costs[row, column] for row, column in pairs) + 0.5 * (sum(shape) - 2 * len(pairs))
            alternatives.append((objective, pairs))
        objective, optimum_pairs = min(alternatives, key=lambda candidate: candidate[0])
        expected = {
            pair
            for pair in optimum_pairs
            if min(score for score, pairs in alternatives if pair not in pairs) - objective > 0.05
        }
        result = solve(costs, allowed=allowed)

        assert set(result.pairs) == expected
        assert set(result.ambiguous_pairs) == optimum_pairs - expected
