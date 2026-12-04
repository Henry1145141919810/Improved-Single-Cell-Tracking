"""Partial-mask overlap gate plus appearance Hungarian for V70 linking.

Ordinary identity requires a pixel overlap with the previous mask. When more
than one reachable candidate exists, area / brightness / unsigned orientation
similarity rank them. Overlap-connected track groups are solved together.
"""

from __future__ import annotations

from dataclasses import dataclass

import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


MIN_INTERSECTION = 8
AREA_WEIGHT = 0.40
BRIGHTNESS_WEIGHT = 0.30
ORIENTATION_WEIGHT = 0.30
UNMATCHED_COST = 1.05
MERGE_MIN_AREA = 120


@dataclass
class MaskBlob:
    x: float
    y: float
    area: int
    brightness: float
    orientation_x: float
    orientation_y: float
    aspect_ratio: float
    needs_split: bool
    x0: int
    y0: int
    mask: np.ndarray

    @property
    def is_merge_blob(self) -> bool:
        return bool(self.needs_split) or int(self.area) >= MERGE_MIN_AREA


def mask_orientation(mask: np.ndarray) -> tuple[float, float, float]:
    """Return the PCA major-axis unit vector and aspect ratio (a/b), or (0, 0, 1.0)."""
    binary = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(binary)
    if xs.size < 3:
        return (0.0, 0.0, 1.0)
    points = np.column_stack((xs, ys)).astype(np.float64)
    centered = points - points.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / float(len(points))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    
    # eigenvalues are sorted ascending in eigh. [0] is minor variance, [1] is major variance.
    var_minor = max(eigenvalues[0], 1e-9)
    var_major = max(eigenvalues[1], 1e-9)
    aspect_ratio = float(math.sqrt(var_major / var_minor))
    
    axis = eigenvectors[:, int(np.argmax(eigenvalues))]
    norm = float(np.hypot(axis[0], axis[1]))
    if norm <= 1e-9:
        return (0.0, 0.0, 1.0)
    return (float(axis[0] / norm), float(axis[1] / norm), aspect_ratio)


def mask_intersection_pixels(first: MaskBlob, second: MaskBlob) -> int:
    """Count overlapping foreground pixels of two positioned masks."""
    first_mask = np.asarray(first.mask, dtype=bool)
    second_mask = np.asarray(second.mask, dtype=bool)
    first_h, first_w = first_mask.shape
    second_h, second_w = second_mask.shape
    x0 = max(int(first.x0), int(second.x0))
    y0 = max(int(first.y0), int(second.y0))
    x1 = min(int(first.x0) + first_w, int(second.x0) + second_w)
    y1 = min(int(first.y0) + first_h, int(second.y0) + second_h)
    if x1 <= x0 or y1 <= y0:
        return 0
    crop_first = first_mask[
        y0 - int(first.y0) : y1 - int(first.y0),
        x0 - int(first.x0) : x1 - int(first.x0),
    ]
    crop_second = second_mask[
        y0 - int(second.y0) : y1 - int(second.y0),
        x0 - int(second.x0) : x1 - int(second.x0),
    ]
    return int(np.count_nonzero(crop_first & crop_second))


def mask_nearest_distance(first: MaskBlob, second: MaskBlob) -> float:
    """Compute the minimum Euclidean distance between foreground pixels of two masks."""
    first_mask = np.asarray(first.mask, dtype=bool)
    ys1, xs1 = np.nonzero(first_mask)
    if xs1.size == 0:
        return 1e6
    pts1 = np.column_stack((xs1 + int(first.x0), ys1 + int(first.y0)))

    second_mask = np.asarray(second.mask, dtype=bool)
    ys2, xs2 = np.nonzero(second_mask)
    if xs2.size == 0:
        return 1e6
    pts2 = np.column_stack((xs2 + int(second.x0), ys2 + int(second.y0)))

    dists = cdist(pts1, pts2)
    return float(np.min(dists))


def partial_overlap(
    previous: MaskBlob,
    candidate: MaskBlob,
    next_blobs: list[MaskBlob] | None = None,
    *,
    min_intersection: int = MIN_INTERSECTION,
) -> tuple[bool, int, int]:
    """Return whether previous∩candidate is enough, plus next-frame overlap.

    Next-frame overlap is confirmation only. It cannot create a match that
    does not already overlap the previous mask.
    """
    previous_pixels = mask_intersection_pixels(previous, candidate)
    if previous_pixels < min_intersection:
        return (False, previous_pixels, 0)
    next_pixels = 0
    if next_blobs:
        next_pixels = max(
            (mask_intersection_pixels(candidate, blob) for blob in next_blobs),
            default=0,
        )
    return (True, previous_pixels, int(next_pixels))


def _ratio_similarity(first: float, second: float) -> float:
    scale = max(abs(first), abs(second), 1e-6)
    return float(max(0.0, 1.0 - abs(first - second) / scale))


def appearance_cost(
    track: MaskBlob,
    candidate: MaskBlob,
    *,
    next_overlap_pixels: int = 0,
    min_intersection: int = MIN_INTERSECTION,
    predicted_x: float | None = None,
    predicted_y: float | None = None,
    max_step_dist: float = 35.0,
) -> float:
    """Multi-factor comprehensive matching cost. Lower is better."""
    # 1. Morphological and optical similarities
    area_similarity = _ratio_similarity(float(track.area), float(candidate.area))
    brightness_similarity = _ratio_similarity(
        float(track.brightness), float(candidate.brightness)
    )
    aspect_similarity = _ratio_similarity(
        float(track.aspect_ratio), float(candidate.aspect_ratio)
    )
    
    # 2. Orientation similarity (weighted by aspect ratio reliability)
    track_norm = float(np.hypot(track.orientation_x, track.orientation_y))
    candidate_norm = float(
        np.hypot(candidate.orientation_x, candidate.orientation_y)
    )
    if track_norm <= 1e-9 or candidate_norm <= 1e-9:
        orientation_similarity = 0.5
    else:
        orientation_similarity = abs(
            (
                track.orientation_x * candidate.orientation_x
                + track.orientation_y * candidate.orientation_y
            )
            / (track_norm * candidate_norm)
        )
        
    min_aspect = min(track.aspect_ratio, candidate.aspect_ratio)
    reliability = float(np.clip((min_aspect - 1.2) / 1.3, 0.0, 1.0))
    dynamic_ori_weight = ORIENTATION_WEIGHT * reliability
    
    # 3. Kinematic Distance to Predicted Position (距离使用与预测距离之差)
    dist_sim = 1.0
    heading_sim = 1.0
    if predicted_x is not None and predicted_y is not None:
        pred_dist_err = float(np.hypot(candidate.x - predicted_x, candidate.y - predicted_y))
        dist_sim = max(0.0, 1.0 - pred_dist_err / max_step_dist)
        
        vx_pred = predicted_x - track.x
        vy_pred = predicted_y - track.y
        v_norm = float(np.hypot(vx_pred, vy_pred))
        dx_cand = candidate.x - track.x
        dy_cand = candidate.y - track.y
        cand_norm = float(np.hypot(dx_cand, dy_cand))
        if v_norm > 1.0 and cand_norm > 1.0:
            heading_sim = max(0.0, (vx_pred * dx_cand + vy_pred * dy_cand) / (v_norm * cand_norm))
        else:
            heading_sim = 1.0

    # Composite similarity
    w_area = 1.0
    w_bright = 1.2
    w_aspect = 0.6
    w_dist = 1.5
    w_heading = 0.7
    w_ori = dynamic_ori_weight
    
    total_weight = w_area + w_bright + w_aspect + w_dist + w_heading + w_ori
    composite_similarity = (
        w_area * area_similarity
        + w_bright * brightness_similarity
        + w_aspect * aspect_similarity
        + w_dist * dist_sim
        + w_heading * heading_sim
        + w_ori * orientation_similarity
    ) / max(total_weight, 1e-6)
    
    # 4. Overlap bonuses
    next_bonus = 0.0
    if next_overlap_pixels >= min_intersection:
        next_bonus = 0.08 * min(1.0, next_overlap_pixels / max(min_intersection, 1))
        
    overlap_pixels = mask_intersection_pixels(track, candidate)
    curr_overlap_bonus = 0.05 * min(1.0, overlap_pixels / 5.0) if overlap_pixels > 0 else 0.0
    
    base_cost = float(max(0.0, 1.0 - composite_similarity - next_bonus - curr_overlap_bonus))
    return base_cost


def reachable_candidates(
    previous: MaskBlob,
    candidates: list[MaskBlob],
    next_blobs: list[MaskBlob] | None = None,
    *,
    min_intersection: int = MIN_INTERSECTION,
    max_reach_dist: float = 35.0,
) -> list[tuple[int, int, int]]:
    """Return (candidate_index, previous_pixels, next_pixels) for overlapping or spatially close blobs."""
    output = []
    for index, candidate in enumerate(candidates):
        dist = math.hypot(candidate.x - previous.x, candidate.y - previous.y)
        if dist <= max_reach_dist:
            previous_pixels = mask_intersection_pixels(previous, candidate)
            next_pixels = 0
            if next_blobs:
                next_pixels = max(
                    (mask_intersection_pixels(candidate, blob) for blob in next_blobs),
                    default=0,
                )
            output.append((index, previous_pixels, int(next_pixels)))
    return output


def overlap_connected_groups(
    tracks: list[MaskBlob],
    detections: list[MaskBlob],
    *,
    min_intersection: int = MIN_INTERSECTION,
) -> list[dict]:
    """Connected components of the bipartite previous-mask / detection graph based on physical pixel overlap."""
    parent = list(range(len(tracks) + len(detections)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    edges: list[tuple[int, int, int]] = []
    for track_index, track in enumerate(tracks):
        for detection_index, detection in enumerate(detections):
            pixels = mask_intersection_pixels(track, detection)
            if pixels >= min_intersection:
                union(track_index, len(tracks) + detection_index)
                edges.append((track_index, detection_index, pixels))

    groups: dict[int, dict] = {}
    for track_index in range(len(tracks)):
        root = find(track_index)
        groups.setdefault(root, {"tracks": [], "detections": [], "edges": []})
        groups[root]["tracks"].append(track_index)
    for detection_index in range(len(detections)):
        node = len(tracks) + detection_index
        root = find(node)
        if root in groups:
            groups[root]["detections"].append(detection_index)
        else:
            groups[root] = {
                "tracks": [],
                "detections": [detection_index],
                "edges": [],
            }
    for track_index, detection_index, pixels in edges:
        groups[find(track_index)]["edges"].append(
            (track_index, detection_index, pixels)
        )
    return [groups[key] for key in sorted(groups)]


def hungarian_appearance_assignment(
    tracks: list[MaskBlob],
    detections: list[MaskBlob],
    track_indices: list[int],
    detection_indices: list[int],
    next_blobs_by_detection: dict[int, int] | None = None,
    *,
    unmatched_cost: float = UNMATCHED_COST,
    min_intersection: int = MIN_INTERSECTION,
    predicted_positions: dict[int, tuple[float, float]] | None = None,
    dynamic_thresholds: dict[int, float] | None = None,
) -> list[tuple[int, int, float]]:
    """Assign each selected track to at most one ordinary detection.

    Returns ``(track_index, detection_index, cost)``. Merge blobs are not
    capacity-one and must be handled by the caller before this solver.
    """
    if not track_indices or not detection_indices:
        return []
    costs = np.full(
        (len(track_indices), len(detection_indices) + len(track_indices)),
        1e6,
        dtype=np.float64,
    )
    next_blobs_by_detection = next_blobs_by_detection or {}
    predicted_positions = predicted_positions or {}
    dynamic_thresholds = dynamic_thresholds or {}
    
    for row, track_index in enumerate(track_indices):
        threshold = dynamic_thresholds.get(track_index, unmatched_cost)
        costs[row, len(detection_indices) + row] = threshold
        px, py = predicted_positions.get(track_index, (None, None))
        
        for column, detection_index in enumerate(detection_indices):
            costs[row, column] = appearance_cost(
                tracks[track_index],
                detections[detection_index],
                next_overlap_pixels=int(
                    next_blobs_by_detection.get(detection_index, 0)
                ),
                min_intersection=min_intersection,
                predicted_x=px,
                predicted_y=py,
            )
    rows, columns = linear_sum_assignment(costs)
    assigned = []
    for row, column in zip(rows, columns):
        if int(column) >= len(detection_indices):
            continue
        cost = float(costs[row, column])
        threshold = dynamic_thresholds.get(int(track_indices[row]), unmatched_cost)
        if cost >= threshold:
            continue
        assigned.append(
            (int(track_indices[row]), int(detection_indices[column]), cost)
        )
    return assigned


def assign_overlap_groups(
    tracks: list[MaskBlob],
    detections: list[MaskBlob],
    next_blobs: list[MaskBlob] | None = None,
    *,
    min_intersection: int = MIN_INTERSECTION,
    predicted_positions: dict[int, tuple[float, float]] | None = None,
    dynamic_thresholds: dict[int, float] | None = None,
) -> dict[str, list]:
    """Split overlap components into unique, Hungarian, shared-merge, leftover.

    ``shared`` maps a detection index to the track indices that follow it.
    ``unique`` and ``hungarian`` map a track index to a detection index.
    Tracks with no overlap are omitted; the lost-signal policy owns them.
    """
    next_overlap: dict[int, int] = {}
    if next_blobs:
        for index, detection in enumerate(detections):
            next_overlap[index] = max(
                (
                    mask_intersection_pixels(detection, blob)
                    for blob in next_blobs
                ),
                default=0,
            )

    unique: list[tuple[int, int]] = []
    hungarian: list[tuple[int, int, float]] = []
    shared: list[tuple[int, list[int]]] = []
    unmatched_tracks: list[int] = []
    unmatched_detections: list[int] = []

    for group in overlap_connected_groups(
        tracks, detections, min_intersection=min_intersection
    ):
        group_tracks = group["tracks"]
        group_detections = group["detections"]
        if not group_tracks:
            unmatched_detections.extend(group_detections)
            continue
        if not group_detections:
            unmatched_tracks.extend(group_tracks)
            continue

        merge_indices = [
            index
            for index in group_detections
            if detections[index].is_merge_blob
        ]
        ordinary_indices = [
            index
            for index in group_detections
            if index not in merge_indices
        ]

        if len(group_tracks) >= 2 and merge_indices:
            merge_index = max(
                merge_indices, key=lambda index: int(detections[index].area)
            )
            shared.append((merge_index, list(group_tracks)))
            continue

        if len(group_tracks) == 1 and len(ordinary_indices) == 1 and not merge_indices:
            unique.append((group_tracks[0], ordinary_indices[0]))
            continue

        if len(group_tracks) == 1 and len(group_detections) == 1:
            unique.append((group_tracks[0], group_detections[0]))
            continue

        assigned = hungarian_appearance_assignment(
            tracks,
            detections,
            group_tracks,
            ordinary_indices if ordinary_indices else group_detections,
            next_overlap,
            min_intersection=min_intersection,
            predicted_positions=predicted_positions,
            dynamic_thresholds=dynamic_thresholds,
        )
        taken_tracks = {track_index for track_index, _, _ in assigned}
        hungarian.extend(assigned)
        for track_index in group_tracks:
            if track_index not in taken_tracks:
                unmatched_tracks.append(track_index)

    claimed_tracks = {
        track_index
        for track_index, _ in unique
    }
    claimed_tracks.update(track_index for track_index, _, _ in hungarian)
    claimed_tracks.update(
        track_index
        for _, track_ids in shared
        for track_index in track_ids
    )
    for track_index in range(len(tracks)):
        if track_index not in claimed_tracks and track_index not in unmatched_tracks:
            unmatched_tracks.append(track_index)

    return {
        "unique": unique,
        "hungarian": hungarian,
        "shared": shared,
        "unmatched_tracks": sorted(set(unmatched_tracks)),
    }
