"""Configurable copy of run_accurate_tracking_160_withsc.run_accurate_tracking.

The default ``TrackerConfig`` reproduces the original tracker point for point
(checked by tests/test_regression.py).  Two switches exist for the experiments:

* ``rescue_enabled``  False skips step 4's local dynamic SNR rescue (experiment 1).
* ``matcher``         "legacy" = original 1-to-1 Hungarian (default);
                      "mutual" = bidirectional mutual-best matcher (experiment 2,
                      implemented in mutual_matcher.py).

Everything else (detector, split, hold/retire, swaps, seeding) is unchanged.
No globals are mutated; paths and parameters are passed in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Callable

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from detection_library import DetectorConfig, detect_frame
from overlap_mask_match_v70 import MaskBlob
from seed_local_detection_v70 import detection_to_blob, filter_blobs_in_roi

# The original tracker module is the single source of the per-track mechanics.
import run_accurate_tracking_160_withsc as legacy


@dataclass
class TrackerConfig:
    contrast_factor: float = 2.0
    min_seed_area: float = 28.0
    max_step_dist: float = 35.0          # seed isolation distance
    max_missed_frames: int = 12
    split_area: float = 95.0
    hungarian_gate: float = 0.70
    rescue_enabled: bool = True
    matcher: str = "legacy"              # "legacy" | "mutual" | "legacy_shape"
    mutual: dict = field(default_factory=dict)   # MutualConfig overrides
    mutual_velocity_fix: bool = False    # True: mutual matches also update velocity_history (exp. 2 did not)
    progress_every: int = 100
    # Continuation with a dynamic threshold: around each live track's prediction, run the
    # normal detector on a local crop with the median-intensity gate lowered to
    # cont_ratio x the track's previous brightness (never above the seed gate).  These
    # blobs can only CONTINUE tracks; seeds still need the fixed detector gate.
    dynamic_continuation: bool = False
    cont_ratio: float = 0.6
    cont_margin: int = 20
    cont_shape_filter: bool = True       # False: continuation blobs skip the detector's shape filters
    # matcher "legacy_shape": legacy cost + shape terms (aspect ratio, orientation) as similarity, not filters
    shape_weights: tuple = (0.45, 0.20, 0.15, 0.10, 0.10)   # distance, area, brightness, aspect, orientation
    # "median": original median/Otsu split for big blobs (default).
    # "canny":  decide "two worms stuck together?" with Canny edges inside the blob (canny_split.py),
    #           for big blobs AND for continuation candidates that look like a merge
    #           (inside the search radius of >= 2 tracks, or area >= merge_area_ratio x the track's last area).
    merge_split: str = "median"
    merge_area_ratio: float = 1.5
    # which candidates get the Canny check:
    #   "any":           big blobs, blobs inside >= 2 search radii, or blobs that grew (first try)
    #   "overlap_group": ONLY blobs whose mask overlaps the previous-frame masks of >= 2 tracks,
    #                    found with the existing overlap_mask_match_v70.overlap_connected_groups
    #                    (entry rule as get_overlap_entry_blob); big blobs keep the median split.
    canny_trigger: str = "any"
    # merge_split "median_dyn": median/Otsu split with no fixed gate and children only inside the
    # blob (median_split_dyn.py); applied to every big candidate (detector AND dynamic continuation).
    median_split: dict = field(default_factory=dict)
    # Strategy 1: when a track loses its worm into a blob taken by another track (the blob
    # grew >= branch_grow x that track's previous area), split into two branches:
    #   follow -- rides the merged blob and tries median_split_dyn on it every frame; a split
    #             child that the track wins (similarity < gate) confirms it.
    #   coast  -- the track itself keeps its old velocity (normal hold) and normal matching;
    #             an exclusive match confirms it.
    # The first confirmed branch is kept, the other dropped.  No confirmation within
    # branch_max_wait frames (OVERLAP_MAX_WAIT_FRAMES of the overlap-group tracker) -> normal end.
    merge_branching: bool = False
    branch_grow: float = 0.0          # >0: also require the host blob to have grown by this factor
    branch_max_wait: int = 20
    branch_confirm: str = "stable"       # "stable": both branches run, a branch wins after branch_stable_k
                                         #   consecutive exclusive real points that are not ghost-like;
                                         # "first": (previous version) first match decides
    branch_stable_k: int = 5
    branch_host_radius: float = 30.0     # px: how far a riding branch looks for its (new) host blob
    branch_host_grow: float = 0.0        # extra px per frame since the branch started (capped at 60 px total)
    branch_host_miss: int = 0            # frames a riding branch may coast without any host before it dies
    # which blobs count as a merged clump when spawning a branch:
    #   "loose":        any blob taken by another track within the lost track's search radius (first version)
    #   "merged_blob":  the two tracks were close (last real positions <= branch_close_px) AND the blob is
    #                   area > 80, or area > 50 with a low ellipse fit (IoU < 0.6) or a PCA aspect ratio
    #                   outside the single-worm range [2.5, 9.6] (5th-95th pct of single worms, area 30-50)
    branch_trigger: str = "loose"
    branch_close_px: float = 10.0        # gap between the two bodies (nearest mask pixels) in the previous frame
    branch_big_area: float = 80.0
    branch_mid_area: float = 50.0
    branch_min_iou: float = 0.6
    branch_pca_range: tuple = (2.5, 9.6)
    branch_shape_on: str = "cleaned"     # "cleaned": the detector mask after median cleanup;
                                         # "region": the whole bright region before median cleanup
                                         # (cleanup often keeps only the brighter of two touching worms)
    branch_follow_can_win: bool = True   # False = control run: branches spawn and ride, but only the coast can win
    branch_ghost_dark: float = 8.0       # ghost-like = all of the k points <= dark AND range <= flat
    branch_ghost_flat: float = 2.0
    canny: dict = field(default_factory=dict)
    cont_area_ratio: float = 0.0         # >0: area gate = cont_area_ratio x previous area (capped at the detector gate)
    cont_cand_ratio: float = 0.0         # >0: component threshold = max(3, cont_cand_ratio x gate) instead of min(8, gate)
    cont_area_floor: int = 6             # px, lowest area gate
    cont_floor: float = 6.0              # lowest gate (x2-enhanced scale) so the 0.6^n chain cannot sink into noise
    trace: bool = False                  # record per-track / per-candidate cost terms (diagnosis only)


def _tag(blob: MaskBlob, source: str) -> MaskBlob:
    blob.source = source
    return blob


def _legacy_cost_matrix(live_list, blobs, wall_dt, contour_pts, gate):
    """Exactly the original step 3 cost matrix."""
    cost_mat = np.ones((len(live_list), len(blobs)), dtype=float) * 999.0
    for r_idx, t in enumerate(live_list):
        pred_x, pred_y, search_radius = t.get_predicted_center_and_range(wall_dt, contour_pts)
        for c_idx, b in enumerate(blobs):
            dist_to_pred = math.hypot(b.x - pred_x, b.y - pred_y)
            if dist_to_pred <= search_radius:
                dist_norm = dist_to_pred / max(1.0, search_radius)
                area_ratio = min(t.last_blob.area, b.area) / max(t.last_blob.area, b.area, 1)
                if dist_to_pred <= 10.0:
                    area_cost = min(0.35, 1.0 - math.sqrt(area_ratio))
                else:
                    area_cost = 1.0 - math.sqrt(area_ratio)
                bright_ratio = min(t.last_blob.brightness, b.brightness) / max(t.last_blob.brightness, b.brightness, 1.0)
                bright_cost = 1.0 - bright_ratio
                total_c = 0.55 * dist_norm + 0.25 * area_cost + 0.20 * bright_cost
                if total_c < gate:
                    cost_mat[r_idx, c_idx] = total_c
    return cost_mat


def _has_shape(b) -> bool:
    return math.hypot(getattr(b, "orientation_x", 0.0), getattr(b, "orientation_y", 0.0)) > 1e-9 \
        and getattr(b, "source", "") != "split"


def pair_terms(t, b, px, py, R, weights=None):
    """Cost terms for track t vs blob b.  weights=None -> exact legacy terms.
    With weights (d, area, bright, aspect, orient): shape enters the similarity; when either
    side has no shape information the shape weights are dropped and the rest renormalised."""
    d = math.hypot(b.x - px, b.y - py)
    dn = d / max(1.0, R)
    ar = min(t.last_blob.area, b.area) / max(t.last_blob.area, b.area, 1)
    area_cost = min(0.35, 1.0 - math.sqrt(ar)) if d <= 10.0 else 1.0 - math.sqrt(ar)
    br = min(t.last_blob.brightness, b.brightness) / max(t.last_blob.brightness, b.brightness, 1.0)
    bright_cost = 1.0 - br
    if weights is None:
        terms = {"dist_term": 0.55 * dn, "area_term": 0.25 * area_cost, "bright_term": 0.20 * bright_cost,
                 "aspect_term": 0.0, "orient_term": 0.0}
    else:
        wd, wa, wb, wasp, wo = weights
        aspect_cost = orient_cost = 0.0
        a = t.last_blob
        if _has_shape(a) and _has_shape(b):
            aspect_cost = 1.0 - min(a.aspect_ratio, b.aspect_ratio) / max(a.aspect_ratio, b.aspect_ratio, 1e-9)
            rel = float(np.clip((min(a.aspect_ratio, b.aspect_ratio) - 1.2) / 1.3, 0.0, 1.0))
            n = math.hypot(a.orientation_x, a.orientation_y) * math.hypot(b.orientation_x, b.orientation_y)
            cos = abs(a.orientation_x * b.orientation_x + a.orientation_y * b.orientation_y) / n
            wo = wo * rel
            orient_cost = 1.0 - cos
        else:
            wasp = wo = 0.0
        tot_w = wd + wa + wb + wasp + wo
        k = (0.45 + 0.20 + 0.15 + 0.10 + 0.10) / tot_w if tot_w > 0 else 1.0
        terms = {"dist_term": k * wd * dn, "area_term": k * wa * area_cost, "bright_term": k * wb * bright_cost,
                 "aspect_term": k * wasp * aspect_cost, "orient_term": k * wo * orient_cost}
    terms["d"] = d
    terms["total"] = sum(v for kk, v in terms.items() if kk.endswith("_term"))
    return terms


def shape_assign(live_list, blobs, wall_dt, contour_pts, cfg: TrackerConfig, frame_index: int):
    """Legacy Hungarian, but shape (aspect, orientation) is a similarity term, not a filter."""
    if not live_list or not blobs:
        return [], {}
    cost_mat = np.full((len(live_list), len(blobs)), 999.0)
    for r_idx, t in enumerate(live_list):
        px, py, R = t.get_predicted_center_and_range(wall_dt, contour_pts)
        for c_idx, b in enumerate(blobs):
            if math.hypot(b.x - px, b.y - py) > R:
                continue
            tot = pair_terms(t, b, px, py, R, cfg.shape_weights)["total"]
            if tot < cfg.hungarian_gate:
                cost_mat[r_idx, c_idx] = tot
    rows, cols = linear_sum_assignment(cost_mat)
    return [(int(r), int(c), float(cost_mat[r, c]), "hungarian_match")
            for r, c in zip(rows, cols) if cost_mat[r, c] < cfg.hungarian_gate], {}


def mutual_shape_assign(live_list, blobs, wall_dt, contour_pts, cfg: TrackerConfig, frame_index: int):
    """Same similarity matrix as shape_assign, but the assignment is the bidirectional vote:
    a track and a blob are paired only if each is the other's lowest cost (repeated on the rest)."""
    from mutual_matcher import mutual_best_pairs
    if not live_list or not blobs:
        return [], {}
    cost_mat = np.full((len(live_list), len(blobs)), np.inf)
    for r_idx, t in enumerate(live_list):
        px, py, R = t.get_predicted_center_and_range(wall_dt, contour_pts)
        for c_idx, b in enumerate(blobs):
            if math.hypot(b.x - px, b.y - py) > R:
                continue
            tot = pair_terms(t, b, px, py, R, cfg.shape_weights)["total"]
            if tot < cfg.hungarian_gate:
                cost_mat[r_idx, c_idx] = tot
    pairs, rounds = mutual_best_pairs(cost_mat, cfg.mutual.get("ratio", 0.0), cfg.mutual.get("iterate", True))
    n_vote = len(pairs)
    if cfg.mutual.get("fallback_hungarian", False):
        # stage 2: tracks and blobs that never agreed are assigned by Hungarian among themselves
        used_r = {i for i, _ in pairs}; used_c = {j for _, j in pairs}
        rr = [i for i in range(len(live_list)) if i not in used_r]
        cc = [j for j in range(len(blobs)) if j not in used_c]
        if rr and cc:
            sub = cost_mat[np.ix_(rr, cc)]
            if np.isfinite(sub).any():
                big = np.where(np.isfinite(sub), sub, 1e6)
                a, b = linear_sum_assignment(big)
                pairs = pairs + [(rr[x], cc[y]) for x, y in zip(a, b) if big[x, y] < cfg.hungarian_gate]
    has = np.isfinite(cost_mat).any(axis=1)
    got = {i for i, _ in pairs}
    diag = {"tracks": len(live_list), "with_candidate": int(has.sum()), "matched": len(pairs),
            "rejected_no_agreement": int(sum(1 for i in range(len(live_list)) if has[i] and i not in got)),
            "rounds": rounds, "by_vote": n_vote, "by_fallback": len(pairs) - n_vote}
    return [(i, j, float(cost_mat[i, j]), "mutual_match") for i, j in pairs], diag


def legacy_assign(live_list, blobs, wall_dt, contour_pts, cfg: TrackerConfig, frame_index: int):
    """Return list of (track_row, blob_col, cost, stage)."""
    if not live_list or not blobs:
        return [], {}
    cost_mat = _legacy_cost_matrix(live_list, blobs, wall_dt, contour_pts, cfg.hungarian_gate)
    rows, cols = linear_sum_assignment(cost_mat)
    out = [(int(r), int(c), float(cost_mat[r, c]), "hungarian_match")
           for r, c in zip(rows, cols) if cost_mat[r, c] < cfg.hungarian_gate]
    return out, {}


def run_tracking(
    frame_paths: list[Path],
    roi: np.ndarray,
    wall: np.ndarray,
    detector_cfg: DetectorConfig,
    cfg: TrackerConfig | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """Run online tracking. Returns all tracks (unfiltered) plus diagnostics."""
    cfg = cfg or TrackerConfig()
    if cfg.matcher == "legacy":
        assign = legacy_assign
    elif cfg.matcher == "legacy_shape":
        assign = shape_assign
    elif cfg.matcher == "mutual_shape":
        assign = mutual_shape_assign
    elif cfg.matcher == "mutual":
        from mutual_matcher import MutualConfig, mutual_assign
        mcfg = MutualConfig(**cfg.mutual)
        assign = lambda live, blobs, wdt, cpts, c, f: mutual_assign(live, blobs, wdt, cpts, c, f, mcfg)
    else:
        raise ValueError(f"Unknown matcher: {cfg.matcher}")

    wall_dt = cv2.distanceTransform(1 - (wall == 255).astype(np.uint8), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours((roi > 0).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    contour_pts = [c[:, 0, :].astype(np.float64) for c in contours if len(c) > 50]

    active: dict[int, legacy.AccurateTrack] = {}
    finished: list[legacy.AccurateTrack] = []
    next_id = 0
    diag_rows: list[dict] = []
    merge_log: list[dict] = []
    followers: dict[int, dict] = {}
    next_branch_id = BRANCH_ID_BASE
    branch_log: list[dict] = []
    trace_tracks: list[dict] = []
    trace_cands: list[dict] = []
    trace_blobs: list[dict] = []
    t0 = time.time()

    for f_idx, f_path in enumerate(frame_paths):
        for t in active.values():
            t.prev_vx, t.prev_vy = t.vx, t.vy
            t.prev_real_x, t.prev_real_y = t.last_real_x, t.last_real_y
            t.prev_real_frame = t.last_real_frame

        raw = cv2.imread(str(f_path), cv2.IMREAD_GRAYSCALE)
        enh = cv2.multiply(raw, cfg.contrast_factor)
        det_res = detect_frame(enh, detector_cfg)
        blobs = [_tag(detection_to_blob(d), "detector") for d in det_res.detections]
        valid = filter_blobs_in_roi(blobs, roi, wall)

        split_candidates = [b for b in valid if getattr(b, "needs_split", False) or b.area >= cfg.split_area]
        normal = [b for b in valid if b not in split_candidates]
        expanded = []
        H, W = enh.shape[:2]
        if (cfg.merge_split == "canny" and cfg.canny_trigger == "any") or cfg.merge_split == "median_dyn":
            normal, split_candidates = normal + split_candidates, []   # big blobs go through the Canny check below
        for b in split_candidates:
            pad = 40
            x0, x1 = max(0, int(b.x - pad)), min(W, int(b.x + pad))
            y0, y1 = max(0, int(b.y - pad)), min(H, int(b.y + pad))
            children = legacy.try_local_median_cleanup_split(enh[y0:y1, x0:x1], x0, y0)
            if len(children) >= 2:
                for ch in children:
                    expanded.append(_tag(MaskBlob(
                        x=float(ch["x"]), y=float(ch["y"]), area=int(ch["area"]),
                        brightness=float(ch["brightness"]), orientation_x=0.0, orientation_y=0.0,
                        aspect_ratio=2.0, needs_split=False, x0=int(ch["x"] - 5), y0=int(ch["y"] - 5),
                        mask=np.ones((10, 10), dtype=np.uint8)), "split"))
            else:
                expanded.append(b)
        cands = normal + expanded
        live = [t for t in active.values() if not getattr(t, "riding", False)]
        prev_blob = {t.track_id: t.last_blob for t in live}
        if cfg.dynamic_continuation and live:
            cands = cands + _dynamic_continuation_blobs(live, cands, enh, roi, wall, wall_dt, contour_pts,
                                                       detector_cfg, cfg)
        if cfg.merge_split == "median_dyn":
            cands = _median_dyn_split(cands, enh, cfg, merge_log, f_idx)
        if cfg.merge_split == "canny":
            cands = _canny_merge_check(live, cands, enh, wall_dt, contour_pts, cfg, merge_log, f_idx)
        assigned: set[int] = set()
        matched: set[int] = set()

        if cfg.trace:   # snapshot before assignment changes track state
            snap = _trace_snapshot(live, cands, wall_dt, contour_pts, cfg, f_idx)
        pairs, frame_diag = assign(live, cands, wall_dt, contour_pts, cfg, f_idx)
        if cfg.trace:
            taken = {c: live[r].track_id for r, c, _, _ in pairs}
            got = {live[r].track_id: (c, cost) for r, c, cost, _ in pairs}
            for row in snap["tracks"]:
                c_cost = got.get(row["track_id"])
                row["matched_blob"] = c_cost[0] if c_cost else -1
                row["matched_cost"] = c_cost[1] if c_cost else np.nan
                trace_tracks.append(row)
            for row in snap["cands"]:
                row["taken_by"] = taken.get(row["blob"], -1)
                trace_cands.append(row)
            for c_idx, b in enumerate(cands):
                trace_blobs.append({"frame": f_idx, "blob": c_idx, "x": b.x, "y": b.y, "area": b.area,
                                    "brightness": b.brightness, "source": getattr(b, "source", ""),
                                    "taken_by": taken.get(c_idx, -1)})
        for r, c, cost, stage in pairs:
            t, b = live[r], cands[c]
            # mutual matches update the velocity history exactly like Hungarian matches
            # (the original add_point only does that for stage "hungarian_match")
            t.add_point(f_idx, b.x, b.y, b.area, b.brightness,
                        "hungarian_match" if stage == "mutual_match" and cfg.mutual_velocity_fix else stage, cost, blob=b)
            if stage == "mutual_match":
                t.points[-1]["match_stage"] = "mutual_match"
            if getattr(b, "source", "") in ("dynamic", "canny_split_dynamic", "split_dynamic"):
                t.points[-1]["match_stage"] = "dynamic_continuation"
            if getattr(b, "source", "").startswith("canny_split"):
                t.points[-1]["match_stage"] = t.points[-1]["match_stage"] + "+canny_split"   # label only; velocity logic unchanged
            matched.add(t.track_id)
            assigned.add(c)
        if frame_diag:
            frame_diag["frame"] = f_idx
            diag_rows.append(frame_diag)
        if cfg.merge_branching and cfg.branch_confirm == "first":
            _branch_step(live, active, cands, pairs, matched, assigned, prev_blob, followers, branch_log,
                         enh, wall_dt, contour_pts, cfg, f_idx)
        if cfg.merge_branching and cfg.branch_confirm == "stable":
            next_branch_id = _branch_ride_and_spawn(live, active, cands, pairs, matched, assigned, prev_blob,
                                                    branch_log, enh, wall_dt, contour_pts, cfg, f_idx, next_branch_id)

        # Step 4: rescue (optional), hold, retire -- original logic.
        to_retire = []
        claimed_rescue = []
        hung_coords = [(cands[c].x, cands[c].y) for c in assigned]
        for t in live:
            if t.track_id in matched:
                continue
            pred_x, pred_y, R = t.get_predicted_center_and_range(wall_dt, contour_pts)
            rescued = False
            if cfg.rescue_enabled:
                pad = 40
                x0, x1 = max(0, int(pred_x - pad)), min(6048, int(pred_x + pad))
                y0, y1 = max(0, int(pred_y - pad)), min(4032, int(pred_y + pad))
                local = [_tag(c, "rescue") for c in legacy.local_dynamic_rescue(raw[y0:y1, x0:x1], x0, y0)]
                claimed = hung_coords + claimed_rescue
                avail = [c for c in local if not any(math.hypot(c.x - cx, c.y - cy) < 10.0 for cx, cy in claimed)]
                speed = math.hypot(t.vx, t.vy)
                if speed >= 3.0:
                    avail = [c for c in avail if abs((c.x - pred_x) * (t.vy / speed) - (c.y - pred_y) * (t.vx / speed)) <= 16.0]
                if avail:
                    best = min(avail, key=lambda c: math.hypot(c.x - pred_x, c.y - pred_y))
                    d = math.hypot(best.x - pred_x, best.y - pred_y)
                    if d <= R:
                        t.add_point(f_idx, best.x, best.y, best.area, best.brightness, "dynamic_snr_rescue", cost=d / R, blob=best)
                        matched.add(t.track_id)
                        claimed_rescue.append((best.x, best.y))
                        rescued = True
                        for c_idx, gb in enumerate(cands):
                            if math.hypot(gb.x - best.x, gb.y - best.y) <= 25.0:
                                assigned.add(c_idx)
            if not rescued:
                if t.missed < cfg.max_missed_frames or t.track_id in followers or _has_branch(active, t.track_id):
                    t.hold_or_extrapolate_step(f_idx, wall_dt, contour_pts, "optical_fading_hold")
                else:
                    to_retire.append(t.track_id)
        for tid in to_retire:
            t = active.pop(tid)
            t.is_active = False
            finished.append(t)
        if cfg.merge_branching and cfg.branch_confirm == "stable":
            _branch_confirm(active, finished, branch_log, cfg, f_idx)

        # Step 4.5 / 4.6: swaps -- original logic.
        alist = [t for t in active.values() if t.track_id < BRANCH_ID_BASE]
        swapped: set[int] = set()
        for i in range(len(alist)):
            if alist[i].track_id in swapped:
                continue
            for j in range(i + 1, len(alist)):
                if alist[j].track_id in swapped:
                    continue
                if legacy.evaluate_and_apply_velocity_swap(alist[i], alist[j], f_idx):
                    swapped.add(alist[i].track_id)
                    swapped.add(alist[j].track_id)
                    break
        for t in alist:
            if len(t.points) == 2 and t.track_id not in swapped:
                legacy.check_backward_overlap_swap(t, active, f_idx, swapped)

        # Step 5: seeds -- original logic.
        for c_idx, b in enumerate(cands):
            if getattr(b, "source", "detector") in ("dynamic", "canny_split_dynamic", "split_dynamic"):
                continue   # dynamic-threshold blobs never seed
            if c_idx not in assigned and b.area >= cfg.min_seed_area:
                if all(math.hypot(b.x - t.private_x, b.y - t.private_y) >= cfg.max_step_dist for t in active.values()):
                    active[next_id] = legacy.AccurateTrack(next_id, f_idx, b, stage="new_free_seed")
                    next_id += 1

        if cfg.progress_every and (f_idx % cfg.progress_every == 0 or f_idx == len(frame_paths) - 1):
            fps = (f_idx + 1) / max(0.01, time.time() - t0)
            log(f"Frame {f_idx:4d}/{len(frame_paths)} | Active: {len(active):3d} | Total Tracks: {next_id:4d} | Speed: {fps:.1f} fps")

    for t in active.values():
        t.is_active = False
        finished.append(t)
    rows = [p for t in finished if t.track_id < BRANCH_ID_BASE for p in t.points]
    points = pd.DataFrame(rows, columns=["frame", "track_id", "x", "y", "local_detection_area",
                                         "local_detection_median_intensity", "match_stage",
                                         "match_cost", "point_type"])
    out = {"points": points, "total_frames": len(frame_paths),
           "diagnostics": pd.DataFrame(diag_rows), "seconds": time.time() - t0}
    out["merge_log"] = pd.DataFrame(merge_log)
    out["branch_log"] = pd.DataFrame(branch_log)
    if cfg.trace:
        out["trace_tracks"] = pd.DataFrame(trace_tracks)
        out["trace_cands"] = pd.DataFrame(trace_cands)
        out["trace_blobs"] = pd.DataFrame(trace_blobs)
    return out


def _dynamic_continuation_blobs(live, cands, enh, roi, wall, wall_dt, contour_pts, detector_cfg, cfg):
    from dataclasses import replace
    H, W = enh.shape[:2]
    extra: list[MaskBlob] = []
    for t in live:
        px, py, R = t.get_predicted_center_and_range(wall_dt, contour_pts)
        prev = float(t.last_blob.brightness)
        gate = max(cfg.cont_floor, min(detector_cfg.post_median_min_median_intensity, cfg.cont_ratio * prev))
        dcfg = replace(detector_cfg, post_median_min_median_intensity=gate, tiny_min_median_intensity=gate,
                       large_min_median_intensity=gate,
                       candidate_intensity=int(min(detector_cfg.candidate_intensity, max(1, math.floor(gate)))))
        if cfg.cont_cand_ratio > 0:
            dcfg = replace(dcfg, candidate_intensity=int(max(3, math.floor(cfg.cont_cand_ratio * gate))))
        if not cfg.cont_shape_filter:
            dcfg = replace(dcfg, enable_tiny_boundary_ellipse_filter=False, enable_candidate_solid_ratio_filter=False,
                           enable_candidate_compactness_filter=False, enable_ellipse_fill_filter=False,
                           enable_candidate_aspect_filter=False, enable_large_simple_filter=False,
                           enable_ellipse_fit_filter=False)
        if cfg.cont_area_ratio > 0:
            a_gate = int(max(cfg.cont_area_floor, min(detector_cfg.post_median_min_area,
                                                     round(cfg.cont_area_ratio * float(t.last_blob.area)))))
            dcfg = replace(dcfg, candidate_min_area=min(dcfg.candidate_min_area, a_gate), post_median_min_area=a_gate)
        half = int(R) + cfg.cont_margin
        x0, x1 = max(0, int(px) - half), min(W, int(px) + half + 1)
        y0, y1 = max(0, int(py) - half), min(H, int(py) + half + 1)
        crop = enh[y0:y1, x0:x1]
        if crop.size < 25:
            continue
        for d in detect_frame(crop, dcfg).detections:
            b = detection_to_blob(d, origin_x=x0, origin_y=y0)
            if math.hypot(b.x - px, b.y - py) > R:
                continue
            if any(math.hypot(b.x - o.x, b.y - o.y) < 6.0 for o in cands + extra):
                continue   # already a normal detection (or found for another track)
            if not filter_blobs_in_roi([b], roi, wall):
                continue
            extra.append(_tag(b, "dynamic"))
    return extra


BRANCH_ID_BASE = 10_000_000


def _has_branch(active, tid) -> bool:
    return any(getattr(t, "branch_parent", None) == tid for t in active.values())


def _shared_point(f, tid, b):
    return {"frame": f, "track_id": tid, "x": b.x, "y": b.y, "local_detection_area": b.area,
            "local_detection_median_intensity": b.brightness, "match_stage": "merge_follow",
            "match_cost": 0.0, "point_type": "merge_shared"}


def _branch_ride_and_spawn(live, active, cands, pairs, matched, assigned, prev_blob, branch_log,
                           enh, wall_dt, contour_pts, cfg, f_idx, next_id):
    """Stable-confirm version of strategy 1, part 1 (after assignment, before hold).
    Riding follow branches move with their host blob and try to come free (split / emerged);
    new follow branches are spawned for tracks that just lost their worm into another track's blob."""
    from median_split_dyn import split
    owner = {c: live[r] for r, c, _, _ in pairs}
    by_id = {t.track_id: t for t in active.values()}
    for fb in [t for t in active.values() if getattr(t, "riding", False)]:
        host_t = by_id.get(fb.host_id)
        hc = [c for c, t in owner.items() if host_t is not None and t.track_id == host_t.track_id]
        if not hc:   # host lost: nearest taken blob within the host radius, else coast a few frames, else die
            rad = min(60.0, cfg.branch_host_radius + cfg.branch_host_grow * (f_idx - fb.branch_start))
            near = [(math.hypot(cands[c].x - fb.private_x, cands[c].y - fb.private_y), c) for c in owner]
            near = [x for x in near if x[0] <= rad]
            if not near:
                fb.host_miss = getattr(fb, "host_miss", 0) + 1
                if fb.host_miss > cfg.branch_host_miss:
                    fb.riding = False; fb.dead = True
                    branch_log.append({**fb.log, "end_frame": f_idx, "result": "follow_host_lost"})
                    continue
                hv = getattr(fb, "host_v", (0.0, 0.0))
                fb.private_x, fb.private_y = fb.private_x + hv[0], fb.private_y + hv[1]
                fb.points.append({"frame": f_idx, "track_id": fb.track_id, "x": fb.private_x, "y": fb.private_y,
                                  "local_detection_area": fb.u_ref.area,
                                  "local_detection_median_intensity": fb.u_ref.brightness,
                                  "match_stage": "merge_follow_coast", "match_cost": 0.0, "point_type": "merge_shared"})
                matched.add(fb.track_id)
                continue
            hc = [min(near)[1]]
        fb.host_miss = 0
        c = hc[0]
        host, v = cands[c], owner[c]
        R = 16.0 + 40.0 * min(f_idx - fb.branch_start, 15) / 15.0
        took = None
        a = split(enh, host) if getattr(host, "mask", None) is not None else {"merged": False}
        if a["merged"]:
            kids = a["children"]
            ufake = type("Ref", (), {"last_blob": fb.u_ref, "vx": 0.0, "vy": 0.0})()
            vfake = type("Ref", (), {"last_blob": fb.v_ref, "vx": 0.0, "vy": 0.0})()
            cm = np.array([[pair_terms(ufake, k, host.x, host.y, max(R, 16.0), cfg.shape_weights)["total"] for k in kids],
                           [pair_terms(vfake, k, host.x, host.y, max(R, 16.0), cfg.shape_weights)["total"] for k in kids]])
            rr, cc = linear_sum_assignment(cm)
            asg = dict(zip(rr, cc))
            if 0 in asg and cm[0, asg[0]] < cfg.hungarian_gate:
                took = (kids[asg[0]], cm[0, asg[0]], "merge_branch_split")
                if 1 in asg and v.points and v.points[-1]["frame"] == f_idx:
                    kv = kids[asg[1]]
                    v.points[-1].update(x=kv.x, y=kv.y, local_detection_area=kv.area,
                                        local_detection_median_intensity=kv.brightness)
                    v.last_real_x, v.last_real_y, v.private_x, v.private_y = kv.x, kv.y, kv.x, kv.y
                    v.last_blob = kv
        if took is None:
            ufake = type("Ref", (), {"last_blob": fb.u_ref, "vx": 0.0, "vy": 0.0})()
            free = [(pair_terms(ufake, cands[c2], host.x, host.y, max(R, 16.0), cfg.shape_weights)["total"], c2)
                    for c2 in range(len(cands)) if c2 not in assigned and c2 != c
                    and _mask_distance(host, cands[c2].x, cands[c2].y) <= 16.0]
            free = [x for x in free if x[0] < cfg.hungarian_gate]
            if free:
                cost_f, c2 = min(free)
                took = (cands[c2], cost_f, "merge_branch_emerged")
                assigned.add(c2)
        if took is not None:
            k, cost_k, stage = took
            fb.add_point(f_idx, k.x, k.y, k.area, k.brightness, "hungarian_match", cost_k, blob=k)
            fb.points[-1]["match_stage"] = stage
            fb.riding = False                    # from now on an ordinary track (still a branch)
            matched.add(fb.track_id)
            fb.came_free = f_idx
        else:
            fb.host_v = (host.x - fb.private_x, host.y - fb.private_y)
            fb.points.append(_shared_point(f_idx, fb.track_id, host))
            fb.private_x, fb.private_y = host.x, host.y
            fb.last_real_x, fb.last_real_y, fb.last_real_frame = host.x, host.y, f_idx
            fb.missed = 0
            matched.add(fb.track_id)
            if v.points and v.points[-1]["frame"] == f_idx:
                v.last_blob = fb.v_ref           # host keeps its pre-merge appearance as reference
    # spawn
    for u in live:
        if (u.track_id in matched or u.missed != 0 or u.track_id >= BRANCH_ID_BASE
                or _has_branch(active, u.track_id)):
            continue
        px, py, R = u.get_predicted_center_and_range(wall_dt, contour_pts)
        best = None
        for c, v in owner.items():
            if v.track_id == u.track_id or v.track_id >= BRANCH_ID_BASE:
                continue
            d = _mask_distance(cands[c], px, py)
            if d > R or (best is not None and d >= best[0]):
                continue
            if cfg.branch_trigger == "merged_blob":
                vb = prev_blob.get(v.track_id)
                if vb is None or _body_gap(u.last_blob, vb) > cfg.branch_close_px:
                    continue
                if not _looks_merged(cands[c], cfg, enh):
                    continue
            best = (d, c, v)
        if best is None:
            continue
        _, c, v = best
        host = cands[c]
        fb = legacy.AccurateTrack(next_id, f_idx, host, stage="merge_follow")
        next_id += 1
        fb.points = [_shared_point(f_idx, fb.track_id, host)]
        fb.last_blob = u.last_blob                   # appearance of the swallowed worm
        fb.vx, fb.vy = u.vx, u.vy
        fb.velocity_history = list(u.velocity_history)
        fb.riding, fb.dead = True, False
        fb.branch_parent, fb.branch_start, fb.host_id = u.track_id, f_idx, v.track_id
        fb.u_ref, fb.v_ref = u.last_blob, prev_blob.get(v.track_id, v.last_blob)
        fb.log = {"track_id": u.track_id, "branch_id": fb.track_id, "host_track_id": v.track_id, "start_frame": f_idx}
        if v.points and v.points[-1]["frame"] == f_idx:
            v.last_blob = fb.v_ref
        active[fb.track_id] = fb
    return next_id


def _body_gap(a, b) -> float:
    """Distance between the nearest pixels of two blob masks (centre distance if a mask is missing)."""
    ma, mb = getattr(a, "mask", None), getattr(b, "mask", None)
    if ma is None or mb is None:
        return math.hypot(a.x - b.x, a.y - b.y)
    ya, xa = np.nonzero(np.asarray(ma, bool)); yb, xb = np.nonzero(np.asarray(mb, bool))
    if len(xa) == 0 or len(xb) == 0:
        return math.hypot(a.x - b.x, a.y - b.y)
    pa = np.column_stack([xa + a.x0, ya + a.y0]).astype(float)
    pb = np.column_stack([xb + b.x0, yb + b.y0]).astype(float)
    from scipy.spatial import cKDTree
    return float(cKDTree(pb).query(pa, k=1)[0].min())


def _looks_merged(b, cfg, enh=None) -> bool:
    if getattr(b, "mask", None) is None:
        return b.area > cfg.branch_big_area
    if cfg.branch_shape_on == "region" and enh is not None:
        from median_split_dyn import split
        m = np.asarray(split(enh, b)["mask"], bool)
    else:
        m = np.asarray(b.mask, bool)
    area = int(m.sum())
    if area > cfg.branch_big_area:
        return True
    if area <= cfg.branch_mid_area:
        return False
    from detection_library import _fallback_ellipse_fit_iou, _pca_section_aspect_ratio
    iou = _fallback_ellipse_fit_iou(m)
    pca = _pca_section_aspect_ratio(m)
    lo, hi = cfg.branch_pca_range
    return (not np.isfinite(iou) or iou < cfg.branch_min_iou) or (not np.isfinite(pca) or pca < lo or pca > hi)


def _stable(points, start, k, dark, flat) -> bool:
    """k consecutive exclusive real points ending at the last point, all after start, not ghost-like."""
    run = []
    for p in reversed(points):
        if p["frame"] <= start or p["point_type"] != "local_detection":
            break
        if run and run[-1]["frame"] - p["frame"] != 1:
            break
        run.append(p)
    if len(run) < k:
        return False
    b = [p["local_detection_median_intensity"] for p in run[:k]]
    ghost = max(b) <= dark and max(b) - min(b) <= flat
    return not ghost


def _branch_confirm(active, finished, branch_log, cfg, f_idx):
    """Stable-confirm version of strategy 1, part 2 (after hold / retire)."""
    for fb in [t for t in list(active.values()) if getattr(t, "branch_parent", None) is not None]:
        u = active.get(fb.branch_parent)
        k, dk, fl = cfg.branch_stable_k, cfg.branch_ghost_dark, cfg.branch_ghost_flat
        if getattr(fb, "dead", False) or u is None:
            active.pop(fb.track_id, None)
            if not getattr(fb, "dead", False):
                branch_log.append({**fb.log, "end_frame": f_idx, "result": "parent_gone"})
            continue
        u_ok = _stable(u.points, fb.branch_start, k, dk, fl)
        f_ok = _stable(fb.points, fb.branch_start, k, dk, fl)
        if u_ok:                                       # coast branch stable -> drop follow branch
            active.pop(fb.track_id)
            branch_log.append({**fb.log, "end_frame": f_idx, "result": "coast_confirmed"})
        elif f_ok and cfg.branch_follow_can_win:       # follow branch stable -> it becomes the track
            keep = [p for p in u.points if p["frame"] < fb.branch_start]
            for p in fb.points:
                p["track_id"] = u.track_id
            u.points = keep + fb.points
            for attr in ("last_blob", "last_real_x", "last_real_y", "last_real_frame", "private_x", "private_y",
                         "vx", "vy", "missed", "prev_vx", "prev_vy", "prev_real_x", "prev_real_y", "prev_real_frame",
                         "velocity_history"):
                setattr(u, attr, getattr(fb, attr))
            active.pop(fb.track_id)
            branch_log.append({**fb.log, "end_frame": f_idx, "result": "follow_confirmed",
                               "came_free": getattr(fb, "came_free", None)})
        elif f_idx - fb.branch_start > cfg.branch_max_wait or fb.missed >= cfg.max_missed_frames:
            active.pop(fb.track_id)
            branch_log.append({**fb.log, "end_frame": f_idx, "result": "timeout_keep_coast"})


def _mask_distance(b, x, y) -> float:
    m = getattr(b, "mask", None)
    if m is None:
        return math.hypot(b.x - x, b.y - y)
    ys, xs = np.nonzero(np.asarray(m, bool))
    if len(xs) == 0:
        return math.hypot(b.x - x, b.y - y)
    return float(np.min(np.hypot(xs + b.x0 - x, ys + b.y0 - y)))


def _release_host(fo, by_id):
    """Nothing to undo: the host's reference is refreshed by its next real match."""
    return None


def _branch_step(live, active, cands, pairs, matched, assigned, prev_blob, followers, branch_log,
                 enh, wall_dt, contour_pts, cfg, f_idx):
    """Strategy 1 (see TrackerConfig.merge_branching).  Runs after assignment, before hold."""
    from median_split_dyn import split
    owner = {c: live[r] for r, c, _, _ in pairs}            # blob index -> track that took it
    by_id = {t.track_id: t for t in live}

    # --- existing followers: resolve or advance ---
    for tid in list(followers):
        fo = followers[tid]
        u = by_id.get(tid)
        if u is None:
            branch_log.append({**fo["log"], "end_frame": f_idx, "result": "track_gone"}); _release_host(fo, by_id); followers.pop(tid); continue
        if tid in matched:
            # the track got a blob: which branch explains it better?  closer to where the follow
            # branch is (the merged blob) -> follow confirmed (worms separated without needing a cut);
            # closer to the coasting prediction -> coast confirmed.
            p = u.points[-1]
            d_follow = math.hypot(p["x"] - fo["x"], p["y"] - fo["y"])
            d_coast = math.hypot(p["x"] - fo["coast_x"], p["y"] - fo["coast_y"])
            if d_follow < d_coast:
                shared = dict(fo["path"])
                for q in u.points:
                    if q["frame"] in shared and q["point_type"] != "local_detection":
                        q["x"], q["y"] = shared[q["frame"]]
                        q["match_stage"], q["point_type"] = "merge_follow", "merge_shared"
                res = "follow_confirmed_separated"
            else:
                res = "coast_confirmed"
            branch_log.append({**fo["log"], "end_frame": f_idx, "result": res, "d_follow": d_follow, "d_coast": d_coast})
            _release_host(fo, by_id)
            followers.pop(tid); continue
        if f_idx - fo["start"] > cfg.branch_max_wait:
            branch_log.append({**fo["log"], "end_frame": f_idx, "result": "timeout"}); _release_host(fo, by_id); followers.pop(tid); continue
        # host = taken blob nearest to the follower
        R = 16.0 + 40.0 * (f_idx - fo["start"]) / 15.0
        hosts = [(math.hypot(cands[c].x - fo["x"], cands[c].y - fo["y"]), c) for c in owner
                 if owner[c].track_id != tid]
        hosts = [h for h in hosts if h[0] <= min(R, 60.0)]
        if not hosts:
            branch_log.append({**fo["log"], "end_frame": f_idx, "result": "follow_lost"}); _release_host(fo, by_id); followers.pop(tid); continue
        _, c = min(hosts)
        host, v = cands[c], owner[c]
        a = split(enh, host) if getattr(host, "mask", None) is not None else {"merged": False}
        if a["merged"]:
            kids = a["children"]
            cu = [pair_terms(u, k, fo["x"], fo["y"], max(R, 16.0), cfg.shape_weights)["total"] for k in kids]
            vt = type("Ref", (), {"last_blob": fo["v_ref"]})()
            cv = [pair_terms(vt, k, host.x, host.y, max(R, 16.0), cfg.shape_weights)["total"] for k in kids]
            cm = np.array([cu, cv])
            rr, cc = linear_sum_assignment(cm)
            ku = dict(zip(rr, cc)).get(0)
            if ku is not None and cm[0, ku] < cfg.hungarian_gate:
                k_u = kids[ku]
                k_v = kids[dict(zip(rr, cc))[1]] if 1 in dict(zip(rr, cc)) else None
                # rewrite u's coasting points since the merge with the shared follow positions
                shared = dict(fo["path"])
                for p in u.points:
                    if p["frame"] in shared and p["point_type"] != "local_detection":
                        p["x"], p["y"] = shared[p["frame"]]
                        p["match_stage"], p["point_type"] = "merge_follow", "merge_shared"
                u.add_point(f_idx, k_u.x, k_u.y, k_u.area, k_u.brightness, "hungarian_match", cm[0, ku], blob=k_u)
                u.points[-1]["match_stage"] = "merge_branch_split"
                matched.add(tid)
                if k_v is not None and v.points and v.points[-1]["frame"] == f_idx:
                    v.points[-1].update(x=k_v.x, y=k_v.y, local_detection_area=k_v.area,
                                        local_detection_median_intensity=k_v.brightness)
                    v.last_real_x, v.last_real_y = k_v.x, k_v.y
                    v.private_x, v.private_y = k_v.x, k_v.y
                    v.last_blob = k_v
                branch_log.append({**fo["log"], "end_frame": f_idx, "result": "follow_confirmed_split"})
                followers.pop(tid)
                continue
        # the worm may also come out by itself: a free (unassigned) blob right next to the host
        free = [(pair_terms(u, cands[c2], fo["x"], fo["y"], max(R, 16.0), cfg.shape_weights)["total"], c2)
                for c2 in range(len(cands)) if c2 not in assigned and c2 != c
                and _mask_distance(host, cands[c2].x, cands[c2].y) <= 16.0
                and math.hypot(cands[c2].x - fo["x"], cands[c2].y - fo["y"]) <= max(R, 16.0)]
        free = [x for x in free if x[0] < cfg.hungarian_gate]
        if free:
            cost_f, c2 = min(free)
            k_u = cands[c2]
            shared = dict(fo["path"])
            for q in u.points:
                if q["frame"] in shared and q["point_type"] != "local_detection":
                    q["x"], q["y"] = shared[q["frame"]]
                    q["match_stage"], q["point_type"] = "merge_follow", "merge_shared"
            u.add_point(f_idx, k_u.x, k_u.y, k_u.area, k_u.brightness, "hungarian_match", cost_f, blob=k_u)
            u.points[-1]["match_stage"] = "merge_branch_emerged"
            matched.add(tid)
            assigned.add(c2)
            branch_log.append({**fo["log"], "end_frame": f_idx, "result": "follow_confirmed_emerged"})
            followers.pop(tid)
            continue
        fo["x"], fo["y"] = host.x, host.y
        fo["path"].append((f_idx, (host.x, host.y)))
        # the host keeps its pre-merge appearance as reference while it carries the merged blob
        if v.points and v.points[-1]["frame"] == f_idx:
            v.last_blob = fo["v_ref"]
        fo["host_id"] = v.track_id
    # coast branch position for the next frame (where the track itself is predicted)
    for tid, fo in followers.items():
        u = by_id.get(tid)
        if u is not None:
            fo["coast_x"], fo["coast_y"], _ = u.get_predicted_center_and_range(wall_dt, contour_pts)

    # --- new branches: a track that just lost its worm into a grown blob taken by another track ---
    for u in live:
        if u.track_id in matched or u.track_id in followers or u.missed != 0:
            continue
        px, py, R = u.get_predicted_center_and_range(wall_dt, contour_pts)
        best = None
        for c, v in owner.items():
            b = cands[c]
            ref = prev_blob.get(v.track_id)
            if ref is None or v.track_id == u.track_id:
                continue
            d = _mask_distance(b, px, py)       # to the nearest pixel of the blob, not its centre
            if d <= R and (cfg.branch_grow <= 0 or b.area >= cfg.branch_grow * float(ref.area)) and (best is None or d < best[0]):
                best = (d, c, v)
        if best is None:
            continue
        _, c, v = best
        b = cands[c]
        if v.points and v.points[-1]["frame"] == f_idx:
            v.last_blob = prev_blob[v.track_id]          # freeze the host's appearance reference
        cx_, cy_, _ = u.get_predicted_center_and_range(wall_dt, contour_pts)
        followers[u.track_id] = {"start": f_idx, "x": b.x, "y": b.y, "v_ref": prev_blob[v.track_id],
                                 "coast_x": cx_, "coast_y": cy_, "host_id": v.track_id,
                                 "path": [(f_idx, (b.x, b.y))],
                                 "log": {"track_id": u.track_id, "host_track_id": v.track_id, "start_frame": f_idx,
                                         "host_area": b.area, "host_prev_area": prev_blob[v.track_id].area}}


def _median_dyn_split(cands, enh, cfg, merge_log, f_idx):
    from median_split_dyn import MedianSplitConfig, split
    mcfg = MedianSplitConfig(**cfg.median_split)
    out = []
    for b in cands:
        big = getattr(b, "needs_split", False) or b.area >= cfg.split_area
        if not big or getattr(b, "mask", None) is None:
            out.append(b)
            continue
        a = split(enh, b, mcfg)
        merge_log.append({"frame": f_idx, "x": b.x, "y": b.y, "area": b.area, "source": getattr(b, "source", ""),
                          "why": "big", "tracks_near": "", "merged": a["merged"], "children": len(a["children"])})
        if a["merged"]:
            tag = "split_dynamic" if getattr(b, "source", "") == "dynamic" else "split"
            out.extend(_tag(ch, tag) for ch in a["children"])
        else:
            out.append(b)
    return out


def _overlap_entry_blob(t, f_idx):
    """As get_overlap_entry_blob in the overlap-group tracker: real physical evidence from the previous frame only."""
    b = t.last_blob
    if t.missed or t.last_real_frame != f_idx - 1 or b is None or b.area < 14 or getattr(b, "mask", None) is None:
        return None
    return b


def _canny_merge_check(live, cands, enh, wall_dt, contour_pts, cfg, merge_log, f_idx):
    from canny_split import CannyConfig, analyse
    ccfg = CannyConfig(**cfg.canny)
    if cfg.canny_trigger == "overlap_group":
        from overlap_mask_match_v70 import overlap_connected_groups, mask_intersection_pixels, MIN_INTERSECTION
        entries = [(t, _overlap_entry_blob(t, f_idx)) for t in live]
        entries = [(t, b) for t, b in entries if b is not None]
        masked = [(c, b) for c, b in enumerate(cands) if getattr(b, "mask", None) is not None]
        groups = overlap_connected_groups([b for _, b in entries], [b for _, b in masked])
        check: dict[int, list] = {}
        for g in groups:
            if len(g["tracks"]) < 2:
                continue
            for d in g["detections"]:
                owners = [entries[ti][0] for ti, di, px in g["edges"] if di == d]
                if len(owners) >= 2:   # this blob covers the previous bodies of >= 2 tracks
                    check[masked[d][0]] = owners
        out = []
        for c_idx, b in enumerate(cands):
            if c_idx not in check:
                out.append(b)
                continue
            a = analyse(enh, b, ccfg)
            merge_log.append({"frame": f_idx, "x": b.x, "y": b.y, "area": b.area, "source": getattr(b, "source", ""),
                              "why": "overlap_group", "tracks_near": ",".join(str(t.track_id) for t in check[c_idx]),
                              "merged": a["merged"], "children": len(a["children"])})
            if a["merged"]:
                tag = "canny_split_dynamic" if getattr(b, "source", "") == "dynamic" else "canny_split"
                out.extend(_tag(ch, tag) for ch in a["children"])
            else:
                out.append(b)
        return out
    preds = [(t, *t.get_predicted_center_and_range(wall_dt, contour_pts)) for t in live]
    out = []
    for b in cands:
        near = [t for t, px, py, R in preds if math.hypot(b.x - px, b.y - py) <= R]
        big = getattr(b, "needs_split", False) or b.area >= cfg.split_area
        grew = any(b.area >= cfg.merge_area_ratio * float(t.last_blob.area) for t in near)
        if not (big or len(near) >= 2 or grew) or getattr(b, "mask", None) is None:
            out.append(b)
            continue
        a = analyse(enh, b, ccfg)
        merge_log.append({"frame": f_idx, "x": b.x, "y": b.y, "area": b.area, "source": getattr(b, "source", ""),
                          "why": "big" if big else ("2+tracks" if len(near) >= 2 else "grew"),
                          "tracks_near": ",".join(str(t.track_id) for t in near),
                          "merged": a["merged"], "children": len(a["children"])})
        if a["merged"]:
            tag = "canny_split_dynamic" if getattr(b, "source", "") == "dynamic" else "canny_split"
            out.extend(_tag(c, tag) for c in a["children"])
        else:
            out.append(b)
    return out


def _trace_snapshot(live, cands, wall_dt, contour_pts, cfg, f_idx):
    """Same terms as _legacy_cost_matrix, for every blob within 2R of each track's prediction."""
    tracks, rows = [], []
    for t in live:
        px, py, R = t.get_predicted_center_and_range(wall_dt, contour_pts)
        wd, _, _ = legacy.get_wall_tangent_and_distance(t.last_real_x, t.last_real_y, wall_dt, contour_pts)
        tracks.append({"frame": f_idx, "track_id": t.track_id, "pred_x": px, "pred_y": py, "radius": R,
                       "missed": t.missed, "vx": t.vx, "vy": t.vy, "near_wall": wd <= legacy.WALL_BUFFER_PX,
                       "ref_area": t.last_blob.area, "ref_brightness": t.last_blob.brightness,
                       "last_real_x": t.last_real_x, "last_real_y": t.last_real_y})
        for c_idx, b in enumerate(cands):
            d = math.hypot(b.x - px, b.y - py)
            if d > 2 * R:
                continue
            tm = pair_terms(t, b, px, py, R, cfg.shape_weights if cfg.matcher == "legacy_shape" else None)
            total = tm["total"]
            rows.append({"frame": f_idx, "track_id": t.track_id, "blob": c_idx, "bx": b.x, "by": b.y,
                         "area": b.area, "brightness": b.brightness, "source": getattr(b, "source", ""),
                         "aspect": getattr(b, "aspect_ratio", np.nan),
                         "d": d, "dist_term": tm["dist_term"], "area_term": tm["area_term"],
                         "bright_term": tm["bright_term"], "aspect_term": tm["aspect_term"],
                         "orient_term": tm["orient_term"], "total": total,
                         "in_radius": d <= R, "under_gate": d <= R and total < cfg.hungarian_gate})
    return {"tracks": tracks, "cands": rows}


def export_tables(points: pd.DataFrame, total_frames: int, min_points: int = 3):
    """Original export rule: tracks with >= min_points points; same column order and sorting."""
    counts = points.groupby("track_id")["frame"].transform("size")
    kept = points[counts >= min_points]
    stats = []
    for tid, g in kept.groupby("track_id", sort=False):
        f_s, f_e = int(g["frame"].iloc[0]), int(g["frame"].iloc[-1])
        dur = f_e - f_s + 1
        stats.append({"track_id": int(tid), "points": len(g), "start_frame": f_s, "end_frame": f_e,
                      "duration_frames": dur, "coverage_pct": round(dur / float(total_frames) * 100.0, 1)})
    pts = kept.sort_values(by=["frame", "track_id"])
    st = pd.DataFrame(stats, columns=["track_id", "points", "start_frame", "end_frame",
                                      "duration_frames", "coverage_pct"]).sort_values("points", ascending=False)
    return pts, st
