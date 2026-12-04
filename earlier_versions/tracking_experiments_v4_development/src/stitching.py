"""Experiment 1: offline gap closing ("stitching") on tracker output.

Input/output are DataFrames with the tracker's point columns
(frame, track_id, x, y, local_detection_area, local_detection_median_intensity,
match_stage, match_cost, point_type).  Nothing inside the online tracker is used
or changed, except that the prediction reuses the same wall-tangent rule.

Algorithm
1. Fragments: for every track drop its trailing extrapolated points; the end is
   the last real point, the start the first real point.  Tracks with no real
   point are discarded.
2. End state: velocity = median of the last ``velocity_points`` real-point steps
   (px/frame, frame-gap normalised); appearance = median area / intensity of the
   last ``appearance_points`` real points.  Start state: the same over the first
   real points.
3. Candidate link end(A) -> start(B) when 1 <= g <= max_gap, where
   g = start_frame(B) - end_frame(A) (frames elapsed).
   Prediction after g frames uses the online rule: near a wall the velocity is
   projected on the wall tangent.  d = min(distance to prediction, distance to
   the end position itself) so a worm that stopped can also be reconnected.
   Gate: d <= R(g) = base_radius + growth * (g - 1) / fps_scale  (online search
   radius formula with missed = g - 1), and the transverse guard (<= 16 px from
   the motion line) when the end speed >= 3 px/frame.
4. Cost = w_d * d/R + w_a * (1 - sqrt(area ratio)) + w_i * (1 - intensity ratio)
          + w_g * (g - 1)/max_gap.  Valid if cost < gate.
5. Global assignment: Hungarian on ends x starts with one private "no link"
   column per end (cost = gate), so every end and every start is used at most once.
6. Merge chains (A->B->C) into the first track id; insert linearly interpolated
   points for the missing frames (point_type ``stitched_interp``,
   match_stage ``offline_stitch``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

REAL = "local_detection"


@dataclass
class StitchConfig:
    max_gap: int = 30                 # frames (2 s at 15 fps)
    velocity_points: int = 6
    appearance_points: int = 5
    base_radius: float = 16.0         # px, online radius at missed = 0
    growth_wall: float = 40.0         # px per fps_scale frames near a wall
    growth_open: float = 35.0
    fps_scale: float = 15.0
    wall_buffer: float = 38.0
    max_radius: float = 80.0
    max_radius_wall: float = 0.0      # >0: separate cap near a wall (tangent mode); open water keeps max_radius
    transverse_max: float = 16.0
    transverse_min_speed: float = 3.0
    w_distance: float = 0.55
    w_area: float = 0.15
    w_intensity: float = 0.15
    w_gap: float = 0.15
    gate: float = 0.70
    min_fragment_points: int = 1      # real points a fragment needs to take part
    # wall_mode "tangent": Euclidean distance to the wall-tangent prediction (default).
    # wall_mode "perimeter": when BOTH the end and the start are within wall_buffer of
    # the same channel boundary ring, distance = arc length along that ring
    # (ported from the old offline_wall_stitch, without the dipole monopole evidence).
    occupancy_px: float = 0.0         # >0: reject a link with gap > occupancy_min_gap if another track's real point
    occupancy_min_gap: int = 10       #     comes within occupancy_px of the source end or target start during the gap
    overlap_frames: int = 0           # >0: every source may be taken over by a target that started up to
                                      # this many frames BEFORE the source's end (no strict end-before-start)
    wall_mode: str = "tangent"
    perim_flat_growth: float = 12.0   # px of arc allowed per frame of gap (flat band)
    perim_flat_max: float = 150.0
    perim_exp_scale: float = 25.0     # beyond the band the distance term grows exponentially
    perim_max: float = 450.0


def _fragments(points: pd.DataFrame, cfg: StitchConfig) -> pd.DataFrame:
    rows = []
    for tid, g in points.sort_values(["track_id", "frame"]).groupby("track_id", sort=True):
        real = g[g["point_type"] == REAL]
        if len(real) < cfg.min_fragment_points:
            continue
        fr = real["frame"].to_numpy(int)
        xs, ys = real["x"].to_numpy(float), real["y"].to_numpy(float)
        area = real["local_detection_area"].to_numpy(float)
        inten = real["local_detection_median_intensity"].to_numpy(float)

        def vel(sel):
            if sel.sum() < 2:
                return 0.0, 0.0
            f, x, y = fr[sel], xs[sel], ys[sel]
            df = np.diff(f).astype(float)
            ok = df > 0
            if not ok.any():
                return 0.0, 0.0
            vx = np.diff(x)[ok] / df[ok]
            vy = np.diff(y)[ok] / df[ok]
            return float(np.median(vx)), float(np.median(vy))

        k = cfg.velocity_points + 1
        tail = np.zeros(len(fr), bool); tail[-k:] = True
        head = np.zeros(len(fr), bool); head[:k] = True
        evx, evy = vel(tail)
        svx, svy = vel(head)
        a = cfg.appearance_points
        rows.append({
            "track_id": int(tid), "n_real": len(real),
            "start_frame": int(fr[0]), "start_x": xs[0], "start_y": ys[0],
            "end_frame": int(fr[-1]), "end_x": xs[-1], "end_y": ys[-1],
            "end_vx": evx, "end_vy": evy, "start_vx": svx, "start_vy": svy,
            "end_area": float(np.median(area[-a:])), "end_intensity": float(np.median(inten[-a:])),
            "start_area": float(np.median(area[:a])), "start_intensity": float(np.median(inten[:a])),
        })
    return pd.DataFrame(rows)


def _ratio(a: float, b: float) -> float:
    hi = max(abs(a), abs(b), 1e-9)
    return min(abs(a), abs(b)) / hi


class WallModel:
    """Distance-to-wall and nearest wall tangent, as in the online tracker."""

    def __init__(self, wall_dt: np.ndarray | None, contour_pts: list[np.ndarray] | None):
        self.wall_dt = wall_dt
        self.contours = contour_pts or []

    def project(self, x: float, y: float):
        """Nearest boundary ring: (ring index, arc position, perimeter, projection error)."""
        if not self.contours:
            return None
        if not hasattr(self, "_rings"):
            self._rings = []
            for pts in self.contours:
                closed = np.vstack([pts, pts[:1]])
                seg = np.hypot(np.diff(closed[:, 0]), np.diff(closed[:, 1]))
                self._rings.append((pts, np.concatenate([[0.0], np.cumsum(seg[:-1])]), float(seg.sum())))
        best = None
        for i, (pts, cum, per) in enumerate(self._rings):
            d = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
            k = int(np.argmin(d))
            if best is None or d[k] < best[3]:
                best = (i, float(cum[k]), per, float(d[k]))
        return best

    @staticmethod
    def arc_distance(a, b) -> float:
        if a is None or b is None or a[0] != b[0]:
            return math.inf
        f = abs(a[1] - b[1])
        return min(f, a[2] - f)

    def near_wall_tangent(self, x: float, y: float, buffer: float):
        if self.wall_dt is None or not self.contours:
            return None
        import run_accurate_tracking_160_withsc as legacy
        d, tx, ty = legacy.get_wall_tangent_and_distance(x, y, self.wall_dt, self.contours)
        return (tx, ty) if d <= buffer else None


def candidate_links(frags: pd.DataFrame, cfg: StitchConfig, wall: WallModel | None = None) -> pd.DataFrame:
    wall = wall or WallModel(None, None)
    out = []
    by_start = frags.sort_values("start_frame")
    starts = by_start[["track_id", "start_frame", "start_x", "start_y", "start_area",
                       "start_intensity"]].to_numpy(object)
    sframes = by_start["start_frame"].to_numpy(int)
    start_proj = ({int(r.track_id): wall.project(r.start_x, r.start_y) for r in frags.itertuples(index=False)}
                  if cfg.wall_mode == "perimeter" else {})
    for e in frags.itertuples(index=False):
        lo = np.searchsorted(sframes, e.end_frame + 1, side="left")
        hi = np.searchsorted(sframes, e.end_frame + cfg.max_gap, side="right")
        if lo >= hi:
            continue
        tangent = wall.near_wall_tangent(e.end_x, e.end_y, cfg.wall_buffer)
        vx, vy = e.end_vx, e.end_vy
        if tangent is not None:
            vt = vx * tangent[0] + vy * tangent[1]
            vx, vy = vt * tangent[0], vt * tangent[1]
        speed = math.hypot(e.end_vx, e.end_vy)
        perim = cfg.wall_mode == "perimeter" and tangent is not None
        end_proj = wall.project(e.end_x, e.end_y) if perim else None
        for sid, sf, sx, sy, sa, si in starts[lo:hi]:
            if int(sid) == e.track_id:
                continue
            g = int(sf) - e.end_frame
            if perim:
                sp = start_proj.get(int(sid))
                if sp is not None and sp[3] <= cfg.wall_buffer:
                    arc = wall.arc_distance(end_proj, sp)
                    if arc > cfg.perim_max:
                        continue
                    flat = min(cfg.perim_flat_max, max(cfg.base_radius, cfg.perim_flat_growth * g))
                    excess = max(0.0, arc - flat)
                    dist_term = min(arc, flat) / flat + math.expm1(min(excess / cfg.perim_exp_scale, 20.0))
                    cost = (cfg.w_distance * dist_term
                            + cfg.w_area * (1.0 - math.sqrt(_ratio(e.end_area, sa)))
                            + cfg.w_intensity * (1.0 - _ratio(e.end_intensity, si))
                            + cfg.w_gap * (g - 1) / max(cfg.max_gap, 1))
                    if cost < cfg.gate:
                        out.append({"source_track_id": e.track_id, "target_track_id": int(sid),
                                    "source_end_frame": e.end_frame, "target_start_frame": int(sf),
                                    "gap_frames": g, "distance": arc, "used_stationary": False,
                                    "radius": flat, "cost": cost, "mode": "perimeter"})
                    continue
                # start not on a wall -> ordinary tangent rule below
            px, py = e.end_x + vx * g, e.end_y + vy * g
            d_pred = math.hypot(sx - px, sy - py)
            d_stay = math.hypot(sx - e.end_x, sy - e.end_y)
            d = min(d_pred, d_stay)
            growth = cfg.growth_wall if tangent is not None else cfg.growth_open
            cap = cfg.max_radius_wall if (tangent is not None and cfg.max_radius_wall > 0) else cfg.max_radius
            R = min(cap, cfg.base_radius + growth * (g - 1) / cfg.fps_scale)
            if d > R:
                continue
            if speed >= cfg.transverse_min_speed and d_pred <= d_stay:
                perp = abs((sx - px) * (e.end_vy / speed) - (sy - py) * (e.end_vx / speed))
                if perp > cfg.transverse_max:
                    continue
            cost = (cfg.w_distance * d / R
                    + cfg.w_area * (1.0 - math.sqrt(_ratio(e.end_area, sa)))
                    + cfg.w_intensity * (1.0 - _ratio(e.end_intensity, si))
                    + cfg.w_gap * (g - 1) / max(cfg.max_gap, 1))
            if cost < cfg.gate:
                out.append({"source_track_id": e.track_id, "target_track_id": int(sid),
                            "source_end_frame": e.end_frame, "target_start_frame": int(sf),
                            "gap_frames": g, "distance": d, "used_stationary": d_stay < d_pred,
                            "radius": R, "cost": cost, "mode": "wall_tangent" if tangent is not None else "open"})
    return pd.DataFrame(out, columns=["source_track_id", "target_track_id", "source_end_frame",
                                      "target_start_frame", "gap_frames", "distance",
                                      "used_stationary", "radius", "cost", "mode"])


def flexible_candidates(points: pd.DataFrame, frags: pd.DataFrame, flex: dict, cfg: StitchConfig,
                        wall: WallModel | None = None, max_join_lag: int = 3) -> pd.DataFrame:
    """Strategy 2b: for a ghost-trimmed source, do not require "disappear, then appear".
    A target that started up to flex[source] frames BEFORE the source's end may take over:
    compare the source's end with the target's position 1..max_join_lag frames after that end."""
    wall = wall or WallModel(None, None)
    real = points[points.point_type == REAL]
    by_tid = {int(t): g.set_index("frame") for t, g in real.groupby("track_id")}
    fr = frags.set_index("track_id")
    out = []
    for sid, ov in flex.items():
        if sid not in fr.index:
            continue
        e = fr.loc[sid]
        ef = int(e.end_frame)
        near_wall = wall.near_wall_tangent(e.end_x, e.end_y, cfg.wall_buffer) is not None
        growth = cfg.growth_wall if near_wall else cfg.growth_open
        for tid, t in fr.iterrows():
            if tid == sid or not (ef - ov <= int(t.start_frame) <= ef):
                continue
            g = by_tid.get(int(tid))
            if g is None:
                continue
            nxt = [j for j in range(ef + 1, ef + max_join_lag + 1) if j in g.index]
            if not nxt:
                continue
            j = nxt[0]
            q = g.loc[j]
            k = j - ef
            cap = cfg.max_radius_wall if (near_wall and cfg.max_radius_wall > 0) else cfg.max_radius
            R = min(cap, cfg.base_radius + growth * (k - 1) / cfg.fps_scale)
            d = math.hypot(q.x - e.end_x, q.y - e.end_y)
            if d > R:
                continue
            cost = (cfg.w_distance * d / R
                    + cfg.w_area * (1.0 - math.sqrt(_ratio(e.end_area, q.local_detection_area)))
                    + cfg.w_intensity * (1.0 - _ratio(e.end_intensity, q.local_detection_median_intensity))
                    + cfg.w_gap * (k - 1) / max(cfg.max_gap, 1))
            if cost < cfg.gate:
                out.append({"source_track_id": int(sid), "target_track_id": int(tid), "source_end_frame": ef,
                            "target_start_frame": int(j), "gap_frames": k, "distance": d, "used_stationary": False,
                            "radius": R, "cost": cost, "mode": "flex_overlap",
                            "target_first_frame": int(t.start_frame)})
    return pd.DataFrame(out)


def _occupancy_filter(points, frags, cands, cfg):
    """Space strict for long gaps: if another track's real point passes close to where the source
    ended (or the target starts) during the gap, the spot was not 'empty' -> identity unsafe, drop."""
    from scipy.spatial import cKDTree
    real = points[points.point_type == REAL]
    by_frame = {int(f): (g[["x", "y"]].to_numpy(float), g.track_id.to_numpy(int)) for f, g in real.groupby("frame")}
    fr = frags.set_index("track_id")
    keep = []
    for r in cands.itertuples(index=False):
        if r.gap_frames <= cfg.occupancy_min_gap:
            keep.append(True); continue
        e, t = fr.loc[r.source_track_id], fr.loc[r.target_track_id]
        spots = np.array([[e.end_x, e.end_y], [t.start_x, t.start_y]])
        busy = False
        for f in range(int(r.source_end_frame) + 1, int(r.target_start_frame)):
            xy_ids = by_frame.get(f)
            if xy_ids is None:
                continue
            xy, ids = xy_ids
            m = (ids != r.source_track_id) & (ids != r.target_track_id)
            if not m.any():
                continue
            d = np.min(np.hypot(xy[m][:, None, 0] - spots[None, :, 0], xy[m][:, None, 1] - spots[None, :, 1]))
            if d <= cfg.occupancy_px:
                busy = True; break
        keep.append(not busy)
    return cands[np.array(keep, bool)].reset_index(drop=True)


def solve_links(cands: pd.DataFrame, cfg: StitchConfig) -> pd.DataFrame:
    if cands.empty:
        return cands
    src = sorted(cands["source_track_id"].unique())
    dst = sorted(cands["target_track_id"].unique())
    si = {t: i for i, t in enumerate(src)}
    di = {t: i for i, t in enumerate(dst)}
    big = 1e6
    cost = np.full((len(src), len(dst) + len(src)), big)
    for r in range(len(src)):
        cost[r, len(dst) + r] = cfg.gate
    lookup = {}
    for k, row in cands.iterrows():
        r, c = si[row.source_track_id], di[row.target_track_id]
        if row.cost < cost[r, c]:
            cost[r, c] = row.cost
            lookup[(r, c)] = k
    rows, cols = linear_sum_assignment(cost)
    chosen = [lookup[(r, c)] for r, c in zip(rows, cols) if c < len(dst) and (r, c) in lookup]
    return cands.loc[chosen].sort_values("target_start_frame").reset_index(drop=True)


def apply_links(points: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    if links.empty:
        return points.copy()
    nxt = dict(zip(links.source_track_id, links.target_track_id))
    prev = dict(zip(links.target_track_id, links.source_track_id))

    def root(t):
        seen = set()
        while t in prev and t not in seen:
            seen.add(t)
            t = prev[t]
        return t

    out = points.copy()
    # Drop the extrapolated tail of every linked source (after its last real point).
    last_real = out[out.point_type == REAL].groupby("track_id")["frame"].max()
    tail = out.track_id.isin(nxt.keys()) & (out.frame > out.track_id.map(last_real)) & (out.point_type != REAL)
    out = out[~tail]
    if "mode" in links:
        for row in links[links["mode"] == "flex_overlap"].itertuples(index=False):
            # the target took over while the source was still alive: keep the source up to its end,
            # drop the target's points before the join frame
            out = out[~((out.track_id == row.target_track_id) & (out.frame < row.target_start_frame))]
    fills = []
    for row in links.itertuples(index=False):
        a = out[(out.track_id == row.source_track_id) & (out.frame == row.source_end_frame)].iloc[0]
        b = out[(out.track_id == row.target_track_id) & (out.frame == row.target_start_frame)].iloc[0]
        g = row.target_start_frame - row.source_end_frame
        for k in range(1, g):
            w = k / g
            fills.append({"frame": row.source_end_frame + k, "track_id": row.source_track_id,
                          "x": a.x + w * (b.x - a.x), "y": a.y + w * (b.y - a.y),
                          "local_detection_area": a.local_detection_area,
                          "local_detection_median_intensity": a.local_detection_median_intensity,
                          "match_stage": "offline_stitch", "match_cost": row.cost,
                          "point_type": "stitched_interp"})
    if fills:
        out = pd.concat([out, pd.DataFrame(fills)], ignore_index=True)
    out["original_track_id"] = out["track_id"]
    out["track_id"] = out["track_id"].map(lambda t: root(int(t)))
    return out.sort_values(["track_id", "frame"]).reset_index(drop=True)


def stitch(points: pd.DataFrame, cfg: StitchConfig | None = None, wall: WallModel | None = None,
           forced: pd.DataFrame | None = None, flex: dict | None = None):
    """forced: links decided elsewhere (e.g. backward-seed endpoint joins); applied as is,
    and their ends / starts are removed from the candidate pool.
    flex: {source_track_id: max_overlap_frames} for ghost-trimmed sources (no strict end-before-start)."""
    cfg = cfg or StitchConfig()
    frags = _fragments(points, cfg)
    cands = candidate_links(frags, cfg, wall)
    if cfg.overlap_frames > 0:
        flex = dict(flex or {})
        for t in frags.track_id:
            flex[int(t)] = max(flex.get(int(t), 0), cfg.overlap_frames)
    if flex:
        fc = flexible_candidates(points, frags, flex, cfg, wall)
        if not fc.empty:
            cands = pd.concat([cands, fc], ignore_index=True)
    if cfg.occupancy_px > 0 and not cands.empty:
        cands = _occupancy_filter(points, frags, cands, cfg)
    if forced is not None and not forced.empty:
        cands = cands[~cands.source_track_id.isin(forced.source_track_id)
                      & ~cands.target_track_id.isin(forced.target_track_id)]
    links = solve_links(cands, cfg)
    if forced is not None and not forced.empty:
        links = pd.concat([forced.assign(forced=True), links.assign(forced=False)], ignore_index=True)
        links = links.sort_values("target_start_frame").reset_index(drop=True)
    merged = apply_links(points, links)
    dup = merged.duplicated(["track_id", "frame"]).sum()
    if dup:
        raise RuntimeError(f"stitching produced {dup} duplicate (track, frame) points")
    return merged, {"fragments": frags, "candidates": cands, "links": links}
