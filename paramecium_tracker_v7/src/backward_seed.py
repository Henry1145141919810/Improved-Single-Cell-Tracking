"""Experiment 3: backward search from every new seed (offline, after tracking).

A track that starts in the middle of the video ("new seed") is usually a worm the
detector lost earlier.  Starting at the seed, walk back one frame at a time and
look for the same worm with the NORMAL detector, run on a local crop with a
dynamic threshold, and accept a candidate by similarity to the seed.  This is not
the online SNR rescue: rescue thresholds the raw patch (bg + 2.5 std, any blob
>= 8 px, nearest wins); here every candidate passes the detector's own median
cleanup and shape filters, and the choice is by a similarity cost.

Per seed (track whose first real point is at frame s > 0):
1. Template: re-detect the seed's first ``template_points`` real points with the
   golden detector (nearest blob within 6 px) -> median area, median intensity,
   orientation / aspect ratio of the first one.
2. Head velocity: median of the first ``velocity_points`` real steps.
3. For k = 1 .. max_back (frame f = s - k):
   prediction = last accepted position - v * (frames since then) (wall-tangent
   projection near a wall, as online); search radius R = base + growth * misses / 15
   (capped at max_radius).
4. Local crop of the enhanced frame (prediction +- R + margin).  Dynamic threshold
   from the crop's background (median, noise = max(1, 1.4826 * MAD, 0.5 * std)) and the template:
     candidate_intensity  = clip(max(bg + k_cand * noise, a_cand * T_int), lo, golden)
     min median intensity = clip(max(bg + k_med  * noise, a_med  * T_int), lo, golden)
     min area             = clip(a_area * T_area, area_lo, golden)
   All other detector settings (median cleanup, size classes, shape filters) unchanged.
5. Candidates inside the ROI and within R; similarity cost
     0.50 * d/R + 0.20 * (1 - sqrt(area ratio)) + 0.15 * (1 - aspect ratio ratio)
     + 0.15 * (1 - |cos| orientation)   (orientation/aspect only when both elongated)
   best candidate accepted if cost < gate.
6. If the accepted candidate sits on another track's real point (<= claim_radius)
   the worm has run into that track -> stop (stitching may link them later).
   If nothing is accepted: miss; stop after ``max_misses`` consecutive misses.
7. Add found points (match_stage backward_seed_search). With fill_gaps=False, every miss stays empty.
   Archived variants can fill interior gaps for regression comparison.
8. Endpoint join: if the search stops because it ran into the LAST real point of
   another track, that track is the same worm's earlier fragment -> a join
   (returned in the stitching link format; stitch(..., forced=joins) applies it).
Seeds are processed longest-track first; points found for one seed are claimed
so another seed cannot take them.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
import math

import cv2
import numpy as np
import pandas as pd

from detection_library import DetectorConfig, detect_frame
from seed_local_detection_v70 import detection_to_blob, filter_blobs_in_roi

REAL = "local_detection"


@dataclass
class BackwardConfig:
    max_back: int = 30
    max_misses: int = 3
    template_points: int = 3
    velocity_points: int = 6
    base_radius: float = 16.0
    growth: float = 40.0
    fps_scale: float = 15.0
    max_radius: float = 60.0
    margin: int = 30
    wall_buffer: float = 38.0
    k_cand: float = 2.5
    a_cand: float = 0.20
    k_med: float = 3.0
    a_med: float = 0.25
    intensity_lo: float = 4.0
    a_area: float = 0.4
    area_lo: int = 8
    w_distance: float = 0.50
    w_area: float = 0.20
    w_aspect: float = 0.15
    w_orient: float = 0.15
    gate: float = 0.60
    claim_radius: float = 10.0
    contrast_factor: float = 2.0
    min_track_points: int = 2
    strong_only: bool = False    # True: only tracks born as a fixed-gate seed ("new_free_seed") start a backward search
    # Task 4: a point found after >= confirm_gap consecutive misses must be followed by confirm_n more
    # consecutive finds; otherwise those points are dropped and the search stops ("unconfirmed").
    confirm_after_gap: bool = False
    confirm_gap: int = 3
    confirm_n: int = 2
    fill_gaps: bool = True  # Compatibility with archived experiment variants.


class FrameCache:
    def __init__(self, paths, contrast: float, size: int = 64):
        self.paths, self.contrast, self.size = paths, contrast, size
        self.cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def get(self, f: int) -> np.ndarray:
        if f in self.cache:
            self.cache.move_to_end(f)
            return self.cache[f]
        raw = cv2.imread(str(self.paths[f]), cv2.IMREAD_GRAYSCALE)
        enh = cv2.multiply(raw, self.contrast)
        self.cache[f] = enh
        if len(self.cache) > self.size:
            self.cache.popitem(last=False)
        return enh


def _ratio(a, b):
    hi = max(abs(a), abs(b), 1e-9)
    return min(abs(a), abs(b)) / hi


def _detect_crop(enh, cx, cy, half, det_cfg):
    h, w = enh.shape
    x0, x1 = max(0, int(cx - half)), min(w, int(cx + half) + 1)
    y0, y1 = max(0, int(cy - half)), min(h, int(cy + half) + 1)
    crop = enh[y0:y1, x0:x1]
    if crop.size < 25:
        return [], crop
    return [detection_to_blob(d, origin_x=x0, origin_y=y0) for d in detect_frame(crop, det_cfg).detections], crop


def dynamic_config(golden: DetectorConfig, crop: np.ndarray, t_int: float, t_area: float,
                   cfg: BackwardConfig) -> DetectorConfig:
    bg = float(np.median(crop))
    c = crop.astype(np.float32)
    # robust std; background-subtracted frames are mostly 0, so also use 0.5*std as a floor
    noise = max(1.0, 1.4826 * float(np.median(np.abs(c - bg))), 0.5 * float(c.std()))
    cand = float(np.clip(max(bg + cfg.k_cand * noise, cfg.a_cand * t_int), cfg.intensity_lo, golden.candidate_intensity))
    med = float(np.clip(max(bg + cfg.k_med * noise, cfg.a_med * t_int), cfg.intensity_lo,
                        golden.post_median_min_median_intensity))
    area = int(np.clip(round(cfg.a_area * t_area), cfg.area_lo, golden.candidate_min_area))
    return replace(golden, candidate_intensity=int(math.ceil(cand)), post_median_min_median_intensity=med,
                   tiny_min_median_intensity=med, large_min_median_intensity=med,
                   candidate_min_area=area, post_median_min_area=area)


def similarity_cost(blob, template, px, py, R, cfg: BackwardConfig) -> float:
    d = math.hypot(blob.x - px, blob.y - py)
    cost = cfg.w_distance * d / R + cfg.w_area * (1.0 - math.sqrt(_ratio(template["area"], blob.area)))
    t = template["blob"]
    elongated = t is not None and min(t.aspect_ratio, blob.aspect_ratio) >= 1.5
    if elongated:
        cost += cfg.w_aspect * (1.0 - _ratio(t.aspect_ratio, blob.aspect_ratio))
        n1, n2 = math.hypot(t.orientation_x, t.orientation_y), math.hypot(blob.orientation_x, blob.orientation_y)
        cos = abs(t.orientation_x * blob.orientation_x + t.orientation_y * blob.orientation_y) / max(n1 * n2, 1e-9)
        cost += cfg.w_orient * (1.0 - cos)
    else:   # renormalise so the gate means the same thing without shape cues
        cost /= (cfg.w_distance + cfg.w_area)
        cost *= (cfg.w_distance + cfg.w_area + cfg.w_aspect + cfg.w_orient)
    return cost


def _template(frames: FrameCache, head: pd.DataFrame, golden: DetectorConfig, cfg: BackwardConfig):
    areas, ints, first_blob = [], [], None
    for r in head.itertuples(index=False):
        blobs, _ = _detect_crop(frames.get(int(r.frame)), r.x, r.y, 40, golden)
        near = [b for b in blobs if math.hypot(b.x - r.x, b.y - r.y) <= 6.0]
        if near:
            b = min(near, key=lambda b: math.hypot(b.x - r.x, b.y - r.y))
            areas.append(b.area); ints.append(b.brightness)
            first_blob = first_blob or b
    if not areas:   # fall back to the table values
        areas = list(head.local_detection_area); ints = list(head.local_detection_median_intensity)
    return {"area": float(np.median(areas)), "intensity": float(np.median(ints)), "blob": first_blob}


def backward_search(points: pd.DataFrame, frame_paths, roi, wall, golden: DetectorConfig,
                    cfg: BackwardConfig | None = None, wall_model=None, log=print):
    cfg = cfg or BackwardConfig()
    frames = FrameCache(frame_paths, cfg.contrast_factor)
    real = points[points.point_type == REAL]
    # claimed real positions per frame (all tracks)
    claimed: dict[int, list[tuple[float, float, int]]] = {}
    for r in real.itertuples(index=False):
        claimed.setdefault(int(r.frame), []).append((r.x, r.y, int(r.track_id)))

    starts = real.groupby("track_id")["frame"].min()
    sizes = real.groupby("track_id").size()
    seeds = [t for t in starts.index if starts[t] > 0 and sizes[t] >= cfg.min_track_points]
    if cfg.strong_only:
        first_stage = real.sort_values("frame").groupby("track_id")["match_stage"].first()
        seeds = [t for t in seeds if first_stage.get(t) == "new_free_seed"]
    seeds.sort(key=lambda t: -sizes[t])
    new_rows, events, met_events = [], [], []
    for n_done, tid in enumerate(seeds):
        tr = real[real.track_id == tid].sort_values("frame")
        head = tr.head(max(cfg.template_points, cfg.velocity_points + 1))
        tmpl = _template(frames, head.head(cfg.template_points), golden, cfg)
        f, x, y = head.frame.to_numpy(float), head.x.to_numpy(float), head.y.to_numpy(float)
        df = np.diff(f)
        vx = float(np.median(np.diff(x) / df)) if len(df) else 0.0
        vy = float(np.median(np.diff(y) / df)) if len(df) else 0.0
        s = int(tr.frame.iloc[0])
        lx, ly, lf = float(tr.x.iloc[0]), float(tr.y.iloc[0]), s
        found, misses, stop = [], 0, "max_back"
        pending = None   # (index in found where an unconfirmed run starts, finds still needed)
        for k in range(1, cfg.max_back + 1):
            fr = s - k
            if fr < 0:
                stop = "frame0"; break
            dt = lf - fr
            bvx, bvy = vx, vy
            if wall_model is not None:
                tan = wall_model.near_wall_tangent(lx, ly, cfg.wall_buffer)
                if tan is not None:
                    vt = vx * tan[0] + vy * tan[1]
                    bvx, bvy = vt * tan[0], vt * tan[1]
            px, py = lx - bvx * dt, ly - bvy * dt
            R = min(cfg.max_radius, cfg.base_radius + cfg.growth * misses / cfg.fps_scale)
            enh = frames.get(fr)
            h, w = enh.shape
            x0, x1 = max(0, int(px - R - cfg.margin)), min(w, int(px + R + cfg.margin) + 1)
            y0, y1 = max(0, int(py - R - cfg.margin)), min(h, int(py + R + cfg.margin) + 1)
            crop = enh[y0:y1, x0:x1]
            best, met = None, None
            if crop.size >= 25:
                dcfg = dynamic_config(golden, crop, tmpl["intensity"], tmpl["area"], cfg)
                blobs = [detection_to_blob(d, origin_x=x0, origin_y=y0) for d in detect_frame(crop, dcfg).detections]
                blobs = filter_blobs_in_roi(blobs, roi, wall)
                for b in blobs:
                    if math.hypot(b.x - px, b.y - py) > R:
                        continue
                    c = similarity_cost(b, tmpl, px, py, R, cfg)
                    if c >= cfg.gate:
                        continue
                    owner = next((o for (ox, oy, o) in claimed.get(fr, []) if o != tid
                                  and math.hypot(ox - b.x, oy - b.y) <= cfg.claim_radius), None)
                    if owner is not None:
                        if met is None or c < met[0]:
                            met = (c, owner)
                    elif best is None or c < best[0]:
                        best = (c, b)
            if best is None and met is not None:
                # the only similar worm here is already another track -> ran into it
                stop = "met_track"
                met_events.append({"track_id": int(tid), "frame": fr, "met_track_id": int(met[1])})
                break
            if best is None:
                misses += 1
                if pending is not None:
                    del found[pending[0]:]
                    stop = "unconfirmed"; break
                if misses > cfg.max_misses:
                    stop = "misses"; break
                continue
            c, b = best
            if cfg.confirm_after_gap:
                if pending is not None:
                    pending = None if pending[1] <= 1 else (pending[0], pending[1] - 1)
                elif misses >= cfg.confirm_gap:
                    pending = (len(found), cfg.confirm_n)
            # update velocity with the new backward step (forward-time convention)
            step_dt = lf - fr
            nvx, nvy = (lx - b.x) / step_dt, (ly - b.y) / step_dt
            vx, vy = 0.5 * vx + 0.5 * nvx, 0.5 * vy + 0.5 * nvy
            found.append((fr, b, c))
            lx, ly, lf, misses = b.x, b.y, fr, 0
        if pending is not None:   # search ended (max_back / frame 0) before confirmation
            del found[pending[0]:]
        # rows: found points + interpolation between them
        rows = []
        chain = [(s, float(tr.x.iloc[0]), float(tr.y.iloc[0]), None)] + [(fr, b.x, b.y, (b, c)) for fr, b, c in found]
        for (fa, xa, ya, _), (fb, xb, yb, info) in zip(chain[:-1], chain[1:]):
            b, c = info
            rows.append({"frame": fb, "track_id": int(tid), "x": xb, "y": yb, "local_detection_area": int(b.area),
                         "local_detection_median_intensity": float(b.brightness),
                         "match_stage": "backward_seed_search", "match_cost": float(c), "point_type": REAL})
            claimed.setdefault(fb, []).append((xb, yb, int(tid)))
            if not cfg.fill_gaps:
                continue
            for j in range(fb + 1, fa):
                wgt = (j - fb) / (fa - fb)
                rows.append({"frame": j, "track_id": int(tid), "x": xb + wgt * (xa - xb), "y": yb + wgt * (ya - yb),
                             "local_detection_area": int(b.area), "local_detection_median_intensity": float(b.brightness),
                             "match_stage": "backward_seed_search", "match_cost": float(c),
                             "point_type": "backward_interp"})
        new_rows += rows
        events.append({"track_id": int(tid), "seed_frame": s, "found": len(found),
                       "new_start": found[-1][0] if found else s, "stop": stop})
        if log and (n_done + 1) % 100 == 0:
            log(f"backward search: {n_done + 1}/{len(seeds)} seeds")
    out = pd.concat([points, pd.DataFrame(new_rows, columns=points.columns)], ignore_index=True) if new_rows else points.copy()
    out = out.sort_values(["track_id", "frame"]).reset_index(drop=True)
    dup = out.duplicated(["track_id", "frame"]).sum()
    if dup:
        raise RuntimeError(f"backward search produced {dup} duplicate (track, frame) points")
    met = pd.DataFrame(met_events, columns=["track_id", "frame", "met_track_id"])
    seeds_df = pd.DataFrame(events)
    return out, {"seeds": seeds_df, "met": met, "joins": endpoint_joins(out, met, seeds_df)}


def endpoint_joins(points: pd.DataFrame, met: pd.DataFrame, seeds: pd.DataFrame) -> pd.DataFrame:
    """Backward search that walked straight into the LAST real point of another track
    (the earlier fragment of the same worm) -> a join earlier->seed, in the stitching
    link format.  At most one join per source and per target."""
    cols = ["source_track_id", "target_track_id", "source_end_frame", "target_start_frame",
            "gap_frames", "distance", "used_stationary", "radius", "cost"]
    if met.empty:
        return pd.DataFrame(columns=cols)
    real = points[points.point_type == REAL]
    last = real.groupby("track_id")["frame"].max()
    first = real.groupby("track_id")["frame"].min()
    pos = real.set_index(["track_id", "frame"])[["x", "y"]]
    rows, used_src = [], set()
    for m in met.itertuples(index=False):
        if last.get(m.met_track_id) != m.frame or m.met_track_id in used_src:
            continue
        ts = int(first[m.track_id])
        if ts <= m.frame:
            continue
        a, b = pos.loc[(m.met_track_id, m.frame)], pos.loc[(m.track_id, ts)]
        used_src.add(m.met_track_id)
        rows.append({"source_track_id": int(m.met_track_id), "target_track_id": int(m.track_id),
                     "source_end_frame": int(m.frame), "target_start_frame": ts, "gap_frames": ts - int(m.frame),
                     "distance": float(np.hypot(a.x - b.x, a.y - b.y)), "used_stationary": False,
                     "radius": np.nan, "cost": 0.0})
    return pd.DataFrame(rows, columns=cols)
