# Mikel Broström 🔥 BoxMOT 🧾 Apache-2.0 license
# Full license text: https://github.com/mikel-brostrom/boxmot/blob/master/LICENSES/Apache-2.0.txt

from collections.abc import Callable

import numpy as np

from boxmot.trackers.common.association.matching import solve_assignment
from boxmot.trackers.common.tracking.records import AssociationResult


def speed_direction_batch(dets, tracks, *, is_obb=False):
    tracks = tracks[..., np.newaxis]
    if is_obb:
        CX1, CY1 = dets[:, 0], dets[:, 1]
        CX2, CY2 = tracks[:, 0], tracks[:, 1]
    else:
        CX1, CY1 = (dets[:, 0] + dets[:, 2]) / 2.0, (dets[:, 1] + dets[:, 3]) / 2.0
        CX2, CY2 = (tracks[:, 0] + tracks[:, 2]) / 2.0, (tracks[:, 1] + tracks[:, 3]) / 2.0
    dx = CX1 - CX2
    dy = CY1 - CY2
    norm = np.sqrt(dx**2 + dy**2) + 1e-6
    dx = dx / norm
    dy = dy / norm
    return dy, dx  # size: num_track x num_det


def compute_aw_max_metric(emb_cost, w_association_emb, bottom=0.5):
    w_emb = np.full_like(emb_cost, w_association_emb)

    for idx in range(emb_cost.shape[0]):
        inds = np.argsort(-emb_cost[idx])
        # If there's less than two matches, just keep original weight
        if len(inds) < 2:
            continue
        if emb_cost[idx, inds[0]] == 0:
            row_weight = 0
        else:
            row_weight = 1 - max((emb_cost[idx, inds[1]] / emb_cost[idx, inds[0]]) - bottom, 0) / (1 - bottom)
        w_emb[idx] *= row_weight

    for idj in range(emb_cost.shape[1]):
        inds = np.argsort(-emb_cost[:, idj])
        # If there's less than two matches, just keep original weight
        if len(inds) < 2:
            continue
        if emb_cost[inds[0], idj] == 0:
            col_weight = 0
        else:
            col_weight = 1 - max((emb_cost[inds[1], idj] / emb_cost[inds[0], idj]) - bottom, 0) / (1 - bottom)
        w_emb[:, idj] *= col_weight

    return w_emb * emb_cost


def associate(
    detections,
    trackers,
    asso_func,
    similarity_threshold,
    velocities,
    previous_obs,
    vdc_weight,
    emb_cost=None,
    w_assoc_emb=None,
    aw_off=None,
    aw_param=None,
    is_obb=False,
    similarity_conditioner: Callable[[np.ndarray], np.ndarray] | None = None,
    gate_before_assignment: bool = False,
    cost_conditioner: Callable[[np.ndarray], np.ndarray] | None = None,
):
    """Match geometry and motion, optionally conditioning geometric similarity.

    Conditioning precedes the unique-match fast path and affects both ranking
    and final geometric acceptance. Appearance gating still uses the original
    geometry so guidance does not change how motion or embeddings are weighted.
    A final cost conditioner receives detection-by-track negative similarities
    after all ranking cues and disables the unique-pair shortcut.
    """
    if len(trackers) == 0:
        return AssociationResult(
            matches=np.empty((0, 2), dtype=int),
            unmatched_tracks=np.empty((0,), dtype=int),
            unmatched_dets=np.arange(len(detections), dtype=int),
            cost_matrix=np.empty((0, len(detections)), dtype=float),
        )

    Y, X = speed_direction_batch(detections, previous_obs, is_obb=is_obb)
    inertia_Y, inertia_X = velocities[:, 0], velocities[:, 1]
    inertia_Y = np.repeat(inertia_Y[:, np.newaxis], Y.shape[1], axis=1)
    inertia_X = np.repeat(inertia_X[:, np.newaxis], X.shape[1], axis=1)
    diff_angle_cos = inertia_X * X + inertia_Y * Y
    diff_angle_cos = np.clip(diff_angle_cos, a_min=-1, a_max=1)
    diff_angle = np.arccos(diff_angle_cos)
    diff_angle = (np.pi / 2.0 - np.abs(diff_angle)) / np.pi

    valid_mask = np.ones(previous_obs.shape[0])
    # Observation rows end in confidence.  In OBB mode column four is a
    # perfectly valid (and often negative) angle, not the missing-observation
    # sentinel used by the original AABB implementation.
    confidence_idx = 5 if is_obb else 4
    valid_mask[np.where(previous_obs[:, confidence_idx] < 0)] = 0

    original_similarity = asso_func(detections, trackers)
    similarity_matrix = (
        original_similarity
        if similarity_conditioner is None
        else similarity_conditioner(original_similarity)
    )
    scores = np.repeat(detections[:, -1][:, np.newaxis], trackers.shape[0], axis=1)
    valid_mask = np.repeat(valid_mask[:, np.newaxis], X.shape[1], axis=1)

    angle_diff_cost = (valid_mask * diff_angle) * vdc_weight
    angle_diff_cost = angle_diff_cost.T
    angle_diff_cost = angle_diff_cost * scores

    if min(similarity_matrix.shape):
        admissible = (
            similarity_matrix >= similarity_threshold
            if gate_before_assignment
            else similarity_matrix > similarity_threshold
        )
        a = admissible.astype(np.int32)
        if cost_conditioner is None and a.sum(1).max() == 1 and a.sum(0).max() == 1:
            matched_indices = np.stack(np.where(a), axis=1)
        else:
            if emb_cost is None:
                emb_cost = 0
            else:
                emb_cost[original_similarity <= 0] = 0
                if not aw_off:
                    emb_cost = compute_aw_max_metric(emb_cost, w_assoc_emb, bottom=aw_param)
                else:
                    emb_cost *= w_assoc_emb

            final_cost = -(similarity_matrix + angle_diff_cost + emb_cost)
            if cost_conditioner is not None:
                final_cost = cost_conditioner(final_cost)
            if cost_conditioner is not None or gate_before_assignment or not np.isfinite(similarity_matrix).all():
                final_cost = np.where(similarity_matrix >= similarity_threshold, final_cost, np.inf)
            matched_indices = solve_assignment(final_cost)
            if matched_indices.size == 0:
                matched_indices = np.empty(shape=(0, 2))

    else:
        matched_indices = np.empty(shape=(0, 2))

    unmatched_detections = []
    for d, det in enumerate(detections):
        if d not in matched_indices[:, 0]:
            unmatched_detections.append(d)
    unmatched_trackers = []
    for t, trk in enumerate(trackers):
        if t not in matched_indices[:, 1]:
            unmatched_trackers.append(t)

    # Filter out matches below the configured geometry-similarity threshold.
    matches = []
    for m in matched_indices:
        if similarity_matrix[m[0], m[1]] < similarity_threshold:
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1, 2))
    if len(matches) == 0:
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)

    return AssociationResult(
        matches=matches[:, [1, 0]],
        unmatched_tracks=np.asarray(unmatched_trackers, dtype=int),
        unmatched_dets=np.asarray(unmatched_detections, dtype=int),
        cost_matrix=1.0 - np.asarray(similarity_matrix).T,
    )
