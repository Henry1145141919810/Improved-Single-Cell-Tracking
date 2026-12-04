"""Experiment 2: bidirectional mutual-best matching with a richer similarity matrix.

Replaces only step 3 (the per-frame Hungarian assignment) of the tracker.

Idea ("前一帧找后一帧，后一帧找前一帧，都同意才通过"):

* Forward vote  -- every track (previous frame) ranks the candidate blobs of the
  current frame and votes for its best one.
* Backward vote -- every candidate blob (current frame) ranks the tracks of the
  previous frame and votes for its best one.
* A pair is accepted only when the two votes agree (mutual best match, the
  cross-check used in feature matching).  Accepted pairs are removed and the
  vote is repeated on what remains, so a track whose first choice was taken by
  a better partner can still agree with its second choice -- but only if that
  candidate also prefers it among the remaining tracks.
* Optional ratio test in each direction (best must beat second best by a
  margin) -- off by default.

The similarity used by both votes is a weighted sum of six cues, each in [0, 1]:

  distance  1 - d / R          d = distance to the track's predicted position,
                               R = the tracker's search radius (unchanged gate d <= R)
  area      sqrt(min/max)      vs the track's median area over recent detector points
  intensity min/max            vs the track's median detector intensity (same scale)
  shape     ratio similarity of PCA aspect ratios (only when both masks are real)
  orient    |cos| of PCA major axes, weighted by how elongated both shapes are
  heading   cos between the track velocity and the displacement to the candidate
            (only when the track moves >= 3 px/frame)

A cue that cannot be measured (e.g. a split child has no real mask) is left out
and the remaining weights are renormalised.  cost = 1 - similarity; a pair is
valid only if d <= R and cost < gate (same gate value as the legacy tracker).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class MutualConfig:
    w_distance: float = 0.40
    w_area: float = 0.15
    w_intensity: float = 0.15
    w_shape: float = 0.10
    w_orient: float = 0.10
    w_heading: float = 0.10
    history: int = 5                 # recent detector points used for appearance medians
    heading_min_speed: float = 3.0   # px/frame
    gate: float = 0.70               # max cost
    ratio: float = 0.0               # 0 = off; else best_cost <= ratio * second_cost in both directions
    iterate: bool = True             # repeat the mutual vote on the remaining pairs
    # blob sources measured on the same x2-enhanced detector scale (appearance history + intensity/shape cues).
    # Default = detector only (experiment 2).  With dynamic continuation, its blobs are on the same scale.
    same_scale_sources: tuple = ("detector",)


def _ratio(a: float, b: float) -> float:
    hi = max(abs(a), abs(b), 1e-9)
    return float(min(abs(a), abs(b)) / hi)


def track_appearance(track, history: int) -> dict:
    """Median area / intensity of the track's recent *detector* observations.

    Rescue blobs (raw-frame mean intensity) and split children (no mask) are
    excluded so intensity is always compared on the detector scale.
    """
    hist = getattr(track, "_det_history", None)
    if hist is None:
        hist = []
    recent = hist[-history:]
    if recent:
        area = float(np.median([b.area for b in recent]))
        inten = float(np.median([b.brightness for b in recent]))
        shape_blob = recent[-1]
    else:
        lb = track.last_blob
        area, inten, shape_blob = float(lb.area), float(lb.brightness), None
    return {"area": area, "intensity": inten, "shape_blob": shape_blob}


def record_detector_blob(track, blob, sources=("detector",)) -> None:
    if getattr(blob, "source", "") in sources:
        if not hasattr(track, "_det_history"):
            track._det_history = []
        track._det_history.append(blob)
        if len(track._det_history) > 20:
            track._det_history.pop(0)


def pair_cues(track, app: dict, pred: tuple[float, float, float], blob, cfg: MutualConfig) -> dict | None:
    px, py, R = pred
    d = math.hypot(blob.x - px, blob.y - py)
    if d > R:
        return None
    cues: dict[str, float] = {"distance": max(0.0, 1.0 - d / max(R, 1.0))}
    cues["area"] = math.sqrt(_ratio(app["area"], blob.area))
    blob_is_detector = getattr(blob, "source", "") in cfg.same_scale_sources
    if blob_is_detector:   # intensity only on the detector scale
        cues["intensity"] = _ratio(app["intensity"], blob.brightness)
    sb = app["shape_blob"]
    if sb is not None and blob_is_detector:
        cues["shape"] = _ratio(sb.aspect_ratio, blob.aspect_ratio)
        n1 = math.hypot(sb.orientation_x, sb.orientation_y)
        n2 = math.hypot(blob.orientation_x, blob.orientation_y)
        rel = float(np.clip((min(sb.aspect_ratio, blob.aspect_ratio) - 1.2) / 1.3, 0.0, 1.0))
        if n1 > 1e-9 and n2 > 1e-9 and rel > 0:
            cos = abs((sb.orientation_x * blob.orientation_x + sb.orientation_y * blob.orientation_y) / (n1 * n2))
            cues["orient"] = cos
            cues["_orient_rel"] = rel
    speed = math.hypot(track.vx, track.vy)
    dx, dy = blob.x - track.last_real_x, blob.y - track.last_real_y
    step = math.hypot(dx, dy)
    if speed >= cfg.heading_min_speed and step > 1.0:
        cues["heading"] = max(0.0, (track.vx * dx + track.vy * dy) / (speed * step))
    cues["_d"] = d
    cues["_R"] = R
    return cues


def combine(cues: dict, cfg: MutualConfig) -> float:
    weights = {"distance": cfg.w_distance, "area": cfg.w_area, "intensity": cfg.w_intensity,
               "shape": cfg.w_shape, "orient": cfg.w_orient * cues.get("_orient_rel", 1.0),
               "heading": cfg.w_heading}
    num = den = 0.0
    for k, w in weights.items():
        if k in cues and w > 0:
            num += w * cues[k]
            den += w
    sim = num / den if den > 0 else 0.0
    return 1.0 - sim


def build_cost_matrix(live, blobs, predictions, cfg: MutualConfig):
    n, m = len(live), len(blobs)
    cost = np.full((n, m), np.inf)
    for i, t in enumerate(live):
        app = track_appearance(t, cfg.history)
        for j, b in enumerate(blobs):
            cues = pair_cues(t, app, predictions[i], b, cfg)
            if cues is None:
                continue
            c = combine(cues, cfg)
            if c < cfg.gate:
                cost[i, j] = c
    return cost


def _passes_ratio(values: np.ndarray, best_idx: int, ratio: float) -> bool:
    if ratio <= 0:
        return True
    finite = np.sort(values[np.isfinite(values)])
    if finite.size < 2:
        return True
    return values[best_idx] <= ratio * finite[1]


def mutual_best_pairs(cost: np.ndarray, ratio: float = 0.0, iterate: bool = True, col_ratio: bool = True,
                      no_veto=None, defer: bool = False, defer_first=None, stats=None,
                      defer_max_cost=None):
    """Return (pairs, rounds): pairs are (row, col) accepted by both directions.
    no_veto (11/22, optional bool array over rows): these rows (long-lost tracks) cannot block another row's claim in the
    column ratio test -- they still compete for the blob, they only lose their veto."""
    cost = cost.copy()
    pairs: list[tuple[int, int]] = []
    rounds = 0
    while True:
        rounds += 1
        found = []
        if cost.size == 0 or not np.isfinite(cost).any():
            break
        fwd = np.argmin(cost, axis=1)          # each track votes for a blob
        bwd = np.argmin(cost, axis=0)          # each blob votes for a track
        for i, j in enumerate(fwd):
            if not np.isfinite(cost[i, j]):
                continue
            if bwd[j] != i:
                continue                      # the blob prefers another track
            # col_ratio=False (11/17): a blob two tracks both want goes to the cheaper one instead of to nobody
            col = cost[:, j]
            if no_veto is not None and not no_veto[i] and no_veto.any():
                col = np.where(no_veto, np.inf, col)
            if not _passes_ratio(cost[i, :], j, ratio) or (col_ratio and not _passes_ratio(col, i, ratio)):
                continue
            found.append((i, int(j)))
        if not found:
            break
        for i, j in found:
            pairs.append((i, j))
            cost[i, :] = np.inf
            cost[:, j] = np.inf
        if not iterate:
            break
    if defer and pairs is not None:
        # 11/23 task A ("拿不准就先等，其他的选完再选它"): once the clear pairs above are taken and no further pair passes
        # the ratio test, the leftover rows / columns are paired by mutual first choice alone (no ratio test), repeated
        # until nothing new agrees. Gate is already in cost (inf = outside gate). defer_first (optional bool array over
        # rows): these rows get the leftovers first; the others join only after that stops (e.g. fresh before long-lost).
        n0 = len(pairs)
        stages = [defer_first, None] if defer_first is not None and np.any(defer_first) else [None]
        for allow in stages:
            while cost.size and np.isfinite(cost).any():
                c = cost if allow is None else np.where(np.asarray(allow)[:, None], cost, np.inf)
                if defer_max_cost is not None:          # 11/23：补选阶段不收太差的配对（例如噪点）
                    c = np.where(c <= defer_max_cost, c, np.inf)
                if not np.isfinite(c).any():
                    break
                rounds += 1
                fwd = np.argmin(c, axis=1)
                bwd = np.argmin(c, axis=0)
                found = [(i, int(j)) for i, j in enumerate(fwd) if np.isfinite(c[i, j]) and bwd[j] == i]
                if not found:
                    break
                for i, j in found:
                    pairs.append((i, j))
                    cost[i, :] = np.inf
                    cost[:, j] = np.inf
        if stats is not None:
            stats["by_defer"] = len(pairs) - n0
    return pairs, rounds


def mutual_assign(live, blobs, wall_dt, contour_pts, tracker_cfg, frame_index, cfg: MutualConfig):
    """Drop-in replacement for tracker_core.legacy_assign."""
    if not live or not blobs:
        for t in live:
            pass
        return [], {}
    predictions = [t.get_predicted_center_and_range(wall_dt, contour_pts) for t in live]
    cost = build_cost_matrix(live, blobs, predictions, cfg)
    pairs, rounds = mutual_best_pairs(cost, cfg.ratio, cfg.iterate)
    out = [(i, j, float(cost[i, j]), "mutual_match") for i, j in pairs]
    for i, j in pairs:
        record_detector_blob(live[i], blobs[j], cfg.same_scale_sources)
    # Diagnostics: how many tracks had at least one valid candidate but no agreement.
    has_cand = np.isfinite(cost).any(axis=1)
    matched_rows = {i for i, _ in pairs}
    contested = int(sum(1 for i in range(len(live)) if has_cand[i] and i not in matched_rows))
    return out, {"tracks": len(live), "with_candidate": int(has_cand.sum()),
                 "matched": len(pairs), "rejected_no_agreement": contested, "rounds": rounds}
