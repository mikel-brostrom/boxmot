"""Deterministic, bounded joint assignment for calibrated camera observations."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

MAX_COMPONENT_VERTICES = 64


@dataclass(frozen=True)
class JointAssignment:
    """Original input indices, including edges withheld for ambiguous evidence."""

    pairs: tuple[tuple[int, int], ...]
    ambiguous_pairs: tuple[tuple[int, int], ...]
    unmatched_rows: tuple[int, ...]
    unmatched_columns: tuple[int, ...]
    alternative_margins: tuple[tuple[int, int, float], ...]
    oversized_components: int


def joint_assignment(
    costs: np.ndarray,
    *,
    allowed: np.ndarray,
    row_keys: Sequence[str],
    column_keys: Sequence[str],
    unmatched_cost: float,
    ambiguity_margin: float,
    max_component_vertices: int = MAX_COMPONENT_VERTICES,
) -> JointAssignment:
    """Minimize geometric costs with an explicit cost for each unmatched object.

    ``allowed`` supplies hard gates independently of finite nonnegative costs.
    An edge must improve on leaving both endpoints unmatched, whose combined
    cost is ``2 * unmatched_cost``. Keys are unique within each view and give
    deterministic ordering even if input rows arrive in a different order.

    For every selected edge, solve the component again with that edge forbidden.
    Retain it only if the alternative total cost exceeds the optimum by more
    than ``ambiguity_margin``. This tests complete one-to-one alternatives,
    including unmatched objects, rather than a row's nearest two neighbors.
    Withheld edges are not greedily reassigned to another ambiguous pairing.

    Disconnected gated components are independent. Components with more than
    ``max_component_vertices`` total row and column vertices are left unmatched
    to bound repeated assignment work in dense crowds. At most one extra solve
    per selected edge is needed within each accepted-size component.
    """
    values = np.asarray(costs, dtype=np.float64)
    gates = np.asarray(allowed)
    if values.ndim != 2 or gates.shape != values.shape or gates.dtype != np.bool_:
        raise ValueError("Costs and boolean gates must be equally shaped two-dimensional arrays.")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Assignment costs must be finite and nonnegative.")
    if (
        not math.isfinite(unmatched_cost)
        or unmatched_cost <= 0
        or not math.isfinite(2 * unmatched_cost)
    ):
        raise ValueError("The unmatched endpoint cost must be finite and positive.")
    if not math.isfinite(ambiguity_margin) or ambiguity_margin < 0:
        raise ValueError("The ambiguity margin must be finite and nonnegative.")
    if type(max_component_vertices) is not int or max_component_vertices < 2:
        raise ValueError("The component vertex limit must be an integer of at least two.")
    row_order = _ordered_keys(row_keys, values.shape[0])
    column_order = _ordered_keys(column_keys, values.shape[1])
    ordered = values[np.ix_(row_order, column_order)]
    # Nonbeneficial edges can never improve an assignment; excluding them also
    # prevents expensive components connected only by implausible pairings.
    eligible = gates[np.ix_(row_order, column_order)] & (ordered < 2 * unmatched_cost)
    pairs: list[tuple[int, int]] = []
    ambiguous: list[tuple[int, int]] = []
    margins: list[tuple[int, int, float]] = []
    oversized = 0
    for rows, columns in candidate_components(eligible):
        if len(rows) + len(columns) > max_component_vertices:
            oversized += 1
            continue
        real_costs = ordered[np.ix_(rows, columns)]
        real_gates = eligible[np.ix_(rows, columns)]
        matrix = _augmented_costs(real_costs, real_gates, unmatched_cost)
        selected_rows, selected_columns = linear_sum_assignment(matrix)
        optimum = math.fsum(matrix[selected_rows, selected_columns])
        for row, column in zip(selected_rows, selected_columns):
            if row >= len(rows) or column >= len(columns):
                continue
            original = (row_order[rows[row]], column_order[columns[column]])
            edge_cost = matrix[row, column]
            matrix[row, column] = np.inf
            alternative_rows, alternative_columns = linear_sum_assignment(matrix)
            alternative = math.fsum(matrix[alternative_rows, alternative_columns])
            matrix[row, column] = edge_cost
            delta = max(0.0, alternative - optimum)
            margins.append((*original, delta * unmatched_cost))
            # Numerical ties must remain ambiguous even when the caller uses a
            # zero margin. Normalization keeps this tolerance scale-independent.
            tolerance = 32 * np.finfo(np.float64).eps * max(1.0, abs(optimum), abs(alternative))
            if delta <= ambiguity_margin / unmatched_cost + tolerance:
                ambiguous.append(original)
            else:
                pairs.append(original)
    paired_rows, paired_columns = {row for row, _ in pairs}, {column for _, column in pairs}
    pair_order = lambda pair: (row_keys[pair[0]], column_keys[pair[1]])
    return JointAssignment(
        pairs=tuple(sorted(pairs, key=pair_order)),
        ambiguous_pairs=tuple(sorted(ambiguous, key=pair_order)),
        unmatched_rows=tuple(row for row in row_order if row not in paired_rows),
        unmatched_columns=tuple(column for column in column_order if column not in paired_columns),
        alternative_margins=tuple(sorted(margins, key=pair_order)),
        oversized_components=oversized,
    )


def _ordered_keys(keys: Sequence[str], size: int) -> list[int]:
    """Validate unique view-local identifiers and return their canonical order."""
    if len(keys) != size or any(not isinstance(key, str) for key in keys) or len(set(keys)) != size:
        raise ValueError("Each view must supply a unique string key for every object.")
    return sorted(range(size), key=keys.__getitem__)


def candidate_components(allowed: np.ndarray) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    """Return connected gated components before evaluating expensive pair costs.

    Indices retain their input meaning and each component is sorted. Isolated
    vertices without any permitted edge are omitted. Callers can conservatively
    abstain on oversized components before running motion or appearance models.
    """
    allowed = np.asarray(allowed)
    if allowed.ndim != 2 or allowed.dtype != np.bool_:
        raise ValueError("Candidate gates must be a two-dimensional boolean array.")
    row_neighbors = [np.flatnonzero(row).tolist() for row in allowed]
    column_neighbors = [np.flatnonzero(column).tolist() for column in allowed.T]
    seen_rows: set[int] = set()
    result: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for seed, neighbors in enumerate(row_neighbors):
        if not neighbors or seed in seen_rows:
            continue
        rows, columns = {seed}, set()
        pending = [seed]
        seen_rows.add(seed)
        while pending:
            row = pending.pop()
            for column in row_neighbors[row]:
                if column in columns:
                    continue
                columns.add(column)
                for neighbor in column_neighbors[column]:
                    if neighbor not in seen_rows:
                        seen_rows.add(neighbor)
                        rows.add(neighbor)
                        pending.append(neighbor)
        result.append((tuple(sorted(rows)), tuple(sorted(columns))))
    return tuple(result)


def _augmented_costs(costs: np.ndarray, allowed: np.ndarray, unmatched_cost: float) -> np.ndarray:
    """Add private unmatched slots and normalize costs for stable subtraction."""
    rows, columns = costs.shape
    augmented = np.full((rows + columns, rows + columns), np.inf, dtype=np.float64)
    augmented[:rows, :columns][allowed] = costs[allowed] / unmatched_cost
    augmented[np.arange(rows), columns + np.arange(rows)] = 1.0
    augmented[rows + np.arange(columns), np.arange(columns)] = 1.0
    augmented[rows:, columns:] = 0.0
    return augmented
