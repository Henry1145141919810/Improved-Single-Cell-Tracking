"""Task 4: forward search from every track end (mirror of backward_seed.backward_search).

From a track's last real point, walk forward one frame at a time with the same local dynamic-threshold
detector, template (from the track's LAST template_points real points), similarity cost, gate, miss
limit and 2-frame confirmation as the backward search.  Found points extend the track (match_stage
forward_end_search). With fill_gaps=False, missed frames stay empty.  If the walk runs into the FIRST real point
of another track, that is the same worm's later fragment -> a forward join (stitching link format).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from backward_seed import BackwardConfig, FrameCache, _template, dynamic_config, similarity_cost
from detection_library import detect_frame
from seed_local_detection_v70 import detection_to_blob, filter_blobs_in_roi

REAL = "local_detection"


def forward_search(points: pd.DataFrame, frame_paths, roi, wall, golden, cfg: BackwardConfig | None = None,
                   wall_model=None, log=print, max_fwd: int | None = None):
    cfg = cfg or BackwardConfig()
    max_fwd = max_fwd or cfg.max_back
    n_frames = len(frame_paths)
    frames = FrameCache(frame_paths, cfg.contrast_factor)
    real = points[points.point_type == REAL]
    claimed: dict[int, list[tuple[float, float, int]]] = {}
    for r in real.itertuples(index=False):
        claimed.setdefault(int(r.frame), []).append((r.x, r.y, int(r.track_id)))
    ends = real.groupby("track_id")["frame"].max()
    first = real.groupby("track_id")["frame"].min()
    sizes = real.groupby("track_id").size()
    sources = [t for t in ends.index if ends[t] < n_frames - 1 and sizes[t] >= cfg.min_track_points]
    sources.sort(key=lambda t: -sizes[t])
    new_rows, events, joins = [], [], []
    used_targets = set()
    for n_done, tid in enumerate(sources):
        tr = real[real.track_id == tid].sort_values("frame")
        tail = tr.tail(max(cfg.template_points, cfg.velocity_points + 1))
        tmpl = _template(frames, tail.tail(cfg.template_points), golden, cfg)
        f, x, y = tail.frame.to_numpy(float), tail.x.to_numpy(float), tail.y.to_numpy(float)
        df = np.diff(f)
        vx = float(np.median(np.diff(x) / df)) if len(df) else 0.0
        vy = float(np.median(np.diff(y) / df)) if len(df) else 0.0
        e = int(tr.frame.iloc[-1])
        lx, ly, lf = float(tr.x.iloc[-1]), float(tr.y.iloc[-1]), e
        found, misses, stop, pending, met = [], 0, "max_fwd", None, None
        for k in range(1, max_fwd + 1):
            fr = e + k
            if fr >= n_frames:
                stop = "last_frame"; break
            dt = fr - lf
            bvx, bvy = vx, vy
            if wall_model is not None:
                tan = wall_model.near_wall_tangent(lx, ly, cfg.wall_buffer)
                if tan is not None:
                    vt = vx * tan[0] + vy * tan[1]
                    bvx, bvy = vt * tan[0], vt * tan[1]
            px, py = lx + bvx * dt, ly + bvy * dt
            R = min(cfg.max_radius, cfg.base_radius + cfg.growth * misses / cfg.fps_scale)
            enh = frames.get(fr)
            h, w = enh.shape
            x0, x1 = max(0, int(px - R - cfg.margin)), min(w, int(px + R + cfg.margin) + 1)
            y0, y1 = max(0, int(py - R - cfg.margin)), min(h, int(py + R + cfg.margin) + 1)
            crop = enh[y0:y1, x0:x1]
            best, hit = None, None
            if crop.size >= 25:
                dcfg = dynamic_config(golden, crop, tmpl["intensity"], tmpl["area"], cfg)
                blobs = filter_blobs_in_roi([detection_to_blob(d, origin_x=x0, origin_y=y0)
                                             for d in detect_frame(crop, dcfg).detections], roi, wall)
                for b in blobs:
                    if math.hypot(b.x - px, b.y - py) > R:
                        continue
                    c = similarity_cost(b, tmpl, px, py, R, cfg)
                    if c >= cfg.gate:
                        continue
                    owner = next((o for (ox, oy, o) in claimed.get(fr, []) if o != tid
                                  and math.hypot(ox - b.x, oy - b.y) <= cfg.claim_radius), None)
                    if owner is not None:
                        if hit is None or c < hit[0]:
                            hit = (c, owner)
                    elif best is None or c < best[0]:
                        best = (c, b)
            if best is None and hit is not None:
                stop, met = "met_track", (fr, hit[1])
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
            sdt = fr - lf
            nvx, nvy = (b.x - lx) / sdt, (b.y - ly) / sdt
            vx, vy = 0.5 * vx + 0.5 * nvx, 0.5 * vy + 0.5 * nvy
            found.append((fr, b, c))
            lx, ly, lf, misses = b.x, b.y, fr, 0
        if pending is not None:
            del found[pending[0]:]
        chain = [(e, float(tr.x.iloc[-1]), float(tr.y.iloc[-1]), None)] + [(fr, b.x, b.y, (b, c)) for fr, b, c in found]
        for (fa, xa, ya, _), (fb, xb, yb, info) in zip(chain[:-1], chain[1:]):
            b, c = info
            new_rows.append({"frame": fb, "track_id": int(tid), "x": xb, "y": yb, "local_detection_area": int(b.area),
                             "local_detection_median_intensity": float(b.brightness),
                             "match_stage": "forward_end_search", "match_cost": float(c), "point_type": REAL})
            claimed.setdefault(fb, []).append((xb, yb, int(tid)))
            if not cfg.fill_gaps:
                continue
            for j in range(fa + 1, fb):
                wgt = (j - fa) / (fb - fa)
                new_rows.append({"frame": j, "track_id": int(tid), "x": xa + wgt * (xb - xa),
                                 "y": ya + wgt * (yb - ya), "local_detection_area": int(b.area),
                                 "local_detection_median_intensity": float(b.brightness),
                                 "match_stage": "forward_end_search", "match_cost": float(c),
                                 "point_type": "forward_interp"})
        # a join only when the walk ran into the FIRST real point of the other track
        if met is not None and first.get(met[1]) == met[0] and met[1] not in used_targets:
            used_targets.add(met[1])
            end_f = found[-1][0] if found else e
            ex, ey = (found[-1][1].x, found[-1][1].y) if found else (float(tr.x.iloc[-1]), float(tr.y.iloc[-1]))
            t0 = real[(real.track_id == met[1]) & (real.frame == met[0])].iloc[0]
            joins.append({"source_track_id": int(tid), "target_track_id": int(met[1]),
                          "source_end_frame": int(end_f), "target_start_frame": int(met[0]),
                          "gap_frames": int(met[0] - end_f), "distance": float(math.hypot(t0.x - ex, t0.y - ey)),
                          "used_stationary": False, "radius": np.nan, "cost": 0.0})
        events.append({"track_id": int(tid), "end_frame": e, "found": len(found),
                       "new_end": found[-1][0] if found else e, "stop": stop,
                       "met_track_id": met[1] if met else -1})
        if log and (n_done + 1) % 200 == 0:
            log(f"forward search: {n_done + 1}/{len(sources)} ends")
    if new_rows:
        nr = pd.DataFrame(new_rows, columns=points.columns)
        # tracks keep extrapolated (non-real) rows after their last real point; forward points replace them
        key_new = set(zip(nr.track_id.astype(int), nr.frame.astype(int)))
        old_key = list(zip(points.track_id.astype(int), points.frame.astype(int)))
        drop = np.array([k in key_new for k in old_key]) & (points.point_type != REAL).to_numpy()
        out = pd.concat([points[~drop], nr], ignore_index=True)
    else:
        out = points.copy()
    out = out.sort_values(["track_id", "frame"]).reset_index(drop=True)
    dup = out.duplicated(["track_id", "frame"]).sum()
    if dup:
        raise RuntimeError(f"forward search produced {dup} duplicate (track, frame) points")
    cols = ["source_track_id", "target_track_id", "source_end_frame", "target_start_frame", "gap_frames",
            "distance", "used_stationary", "radius", "cost"]
    return out, {"ends": pd.DataFrame(events), "joins": pd.DataFrame(joins, columns=cols)}


def stationary_joins(points: pd.DataFrame, max_gap: int = 90, max_dist: float = 8.0, still_px: float = 1.5,
                     still_steps: int = 5, taken_sources=(), taken_targets=()) -> pd.DataFrame:
    """A source whose last still_steps real steps are all < still_px px/frame and a target that starts within
    max_dist px of the source end, after it, within max_gap frames -> a join (nearest in time first)."""
    real = points[points.point_type == REAL].sort_values(["track_id", "frame"])
    first = real.groupby("track_id").first()
    rows, used_t = [], set(taken_targets)
    for tid, g in real.groupby("track_id"):
        if tid in taken_sources or len(g) < still_steps + 1:
            continue
        t = g.tail(still_steps + 1)
        step = np.hypot(np.diff(t.x), np.diff(t.y)) / np.diff(t.frame)
        if not (step < still_px).all():
            continue
        e = t.iloc[-1]
        c = first[(first.frame > e.frame) & (first.frame - e.frame <= max_gap)]
        c = c[np.hypot(c.x - e.x, c.y - e.y) <= max_dist]
        c = c[~c.index.isin(used_t) & (c.index != tid)]
        if len(c):
            k = (c.frame - e.frame).idxmin()
            used_t.add(k)
            rows.append({"source_track_id": int(tid), "target_track_id": int(k), "source_end_frame": int(e.frame),
                         "target_start_frame": int(c.loc[k].frame), "gap_frames": int(c.loc[k].frame - e.frame),
                         "distance": float(np.hypot(c.loc[k].x - e.x, c.loc[k].y - e.y)),
                         "used_stationary": True, "radius": np.nan, "cost": 0.0})
    cols = ["source_track_id", "target_track_id", "source_end_frame", "target_start_frame", "gap_frames",
            "distance", "used_stationary", "radius", "cost"]
    return pd.DataFrame(rows, columns=cols)
