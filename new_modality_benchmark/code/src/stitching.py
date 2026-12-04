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
6. Merge chains (A->B->C) into the first track id. With fill_gaps=False, the intervening frames stay empty.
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
    stay_max_speed: float = 0.0       # 11/21 > 0: the "stayed put" hypothesis (d_stay) is only allowed when the source end
                                      # AND the target start move slower than this (px/frame).  Full-length 1722-1741: a
                                      # duplicate track was stitched by d_stay to a seed that started at 13 px/frame ->
                                      # 20 stitched points standing on empty background
    stay_min_gap: int = 0             # stay_max_speed applies only to gaps >= this many frames
    # 11/23 深夜 bug 修复（默认 0 = 关）：flex 接法（目标比源早开始）原来不检查目标接上之前是不是同一只虫，会把另一只虫的
    # 真实点删掉（W1/W2 各 2 次目标之前离源 35-160 px）。> 0：重叠帧里目标和源的距离中位数 > 这个值就不接
    flex_same_worm_px: float = 0.0
    wall_mode: str = "tangent"
    perim_flat_growth: float = 12.0   # px of arc allowed per frame of gap (flat band)
    perim_flat_max: float = 150.0
    perim_exp_scale: float = 25.0     # beyond the band the distance term grows exponentially
    perim_max: float = 450.0
    fill_gaps: bool = True  # Compatibility with archived experiment variants.
    # 11/26 y 拼接三项结构漏洞修复（默认全关，保持历史逐字节一致）：
    # 1) fair_radius_norm: d 通过门限 R 后，代价分母用温和扩张尺度 R_norm，不再让久断碎段因 R 大而获得更低代价
    # 2) stub_gap_scale: >0 时短碎段 (n_real < 12) 最大可跨空白不超过 max(8, stub_gap_scale * n_real)，防止 6 点碎段跨 24 帧抢长轨
    # 3) w_direction: >0 时对有显著速度的首尾片段加入运动方向一致性代价，拦住横穿/逆向错接
    # 4) flex_max_step_px: >0 时限制 flex_overlap 重叠交接处的单帧平均步长，消除拼接引入的 >25 px 大跳
    fair_radius_norm: bool = False
    stub_gap_scale: float = 0.0
    w_direction: float = 0.0
    flex_max_step_px: float = 0.0
    stay_open_only: bool = False      # True: stay_max_speed / w_direction 仅在开放水域 (tangent is None) 生效，不误砍近墙撞墙停驻重连
    stay_transverse_guard: bool = False
    # 11/27 T1a (all off by default). Scales come from scene_scale at run time (body_L, speed_v0).
    # wall_mode "mixture": every link is scored as a mixture of a wall-following hypothesis (perimeter arc / wall
    # tangent) and an open-water hypothesis; the wall prior w = exp(-phi / (wall_decay_L * L)) decays smoothly with the
    # roi-contour distance phi of both ends; cost = -tau * log(w * exp(-c_wall / tau) + (1 - w) * exp(-c_open / tau)).
    body_L: float = 0.0
    speed_v0: float = 0.0
    wall_decay_L: float = 8.9
    mixture_tau: float = 0.1
    perim_true_dist: bool = False     # perimeter distance = max(arc, straight line), the arc collapses at island tips
    crossing_check: bool = False      # a link whose segment dips into the island uses the geodesic distance in the ROI
    crossing_depth_L: float = 0.5
    stay_side_k: float = 0.0          # >0: stay hypothesis needs sideways displacement <= k * max(L, v * sqrt(gap))
    rev_gate: str = ""                # "min" / "max": forced reverse joins must pass the own-speed gate (sides combined)
    rev_gate_kv: float = 2.5
    rev_gate_kL: float = 1.0
    # 11/29 第四轮（默认关）：墙边 / 周长拼接的方向检查。源末端与目标起始都在动（速度 >= reversal_min_speed px/帧，各自
    # 至少 3 个真实点）、运动方向几乎相反（cos < reversal_cos）、且目标起点离源终点超过 reversal_min_disp px 时不接：
    # 窄通道里迎面错过的两只虫最常被这样接错（人工金标准 8 错 1 对）。原地掉头（位移小）仍可接。
    # reversal_repair=False：这类候选直接去掉再求解；True：先照常求解，只拆掉结果里的这类拼接，其余拼接不动，
    # 空出来的端点只在仍然空闲的端点之间重新配对（不抢已经接好的拼接）
    reversal_min_speed: float = 0.0
    reversal_cos: float = -0.8
    reversal_min_disp: float = 10.0
    reversal_repair: bool = False
    reversal_relink: bool = True      # 修复模式下空出的端点是否重新配对（False：只拆不补）
    # 11/29 第四轮（默认关）：墙边"停住"假设只给看起来停下的虫：源末端与目标起始速度都 > stay_wall_min_speed 且
    # 停留位移 > stay_wall_px 时不用 d_stay（开放水域已有 stay_max_speed）
    stay_wall_min_speed: float = 0.0
    stay_wall_px: float = 10.0


def _fragments(points: pd.DataFrame, cfg: StitchConfig) -> pd.DataFrame:
    real_all = points[points["point_type"] == REAL]
    lin_col = "online_track_id" if "online_track_id" in real_all.columns else "track_id"
    lin_counts = real_all.groupby(lin_col).size().to_dict()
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
        lin_key = real[lin_col].iloc[-1]
        lin_n = int(lin_counts.get(lin_key, len(real)))
        rows.append({
            "track_id": int(tid), "n_real": len(real), "lineage_real": max(len(real), lin_n),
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
    """Distance-to-wall and nearest wall tangent, as in the online tracker.
    phi (optional): signed distance to the roi boundary, positive inside, from roi_mask only."""

    def __init__(self, wall_dt: np.ndarray | None, contour_pts: list[np.ndarray] | None,
                 phi: np.ndarray | None = None):
        self.wall_dt = wall_dt
        self.contours = contour_pts or []
        self.phi = phi

    def phi_at(self, x: float, y: float) -> float:
        h, w = self.phi.shape
        return float(self.phi[int(np.clip(round(y), 0, h - 1)), int(np.clip(round(x), 0, w - 1))])

    def tangent_at(self, x: float, y: float):
        import run_accurate_tracking_160_withsc as legacy
        _, tx, ty = legacy.get_wall_tangent_and_distance(x, y, self.phi, self.contours)
        return tx, ty

    def crossing_depth(self, x0: float, y0: float, x1: float, y1: float) -> float:
        """How far the straight segment dips outside the ROI beyond its own endpoints (px)."""
        n = max(2, int(math.ceil(math.hypot(x1 - x0, y1 - y0))) + 1)
        h, w = self.phi.shape
        xs = np.clip(np.rint(np.linspace(x0, x1, n)), 0, w - 1).astype(int)
        ys = np.clip(np.rint(np.linspace(y0, y1, n)), 0, h - 1).astype(int)
        ph = self.phi[ys, xs]
        return max(0.0, -float(ph.min())) - max(0.0, -float(min(ph[0], ph[-1])))

    def geodesic(self, x0: float, y0: float, x1: float, y1: float, step: int = 2) -> float:
        """Shortest path length inside the ROI (px), on a grid coarsened by `step`."""
        from skimage.graph import MCP_Geometric
        pad = 40 + int(0.5 * math.hypot(x1 - x0, y1 - y0))
        h, w = self.phi.shape
        left, top = max(0, int(min(x0, x1)) - pad), max(0, int(min(y0, y1)) - pad)
        right, bottom = min(w, int(max(x0, x1)) + pad + 1), min(h, int(max(y0, y1)) + pad + 1)
        inside = self.phi[top:bottom:step, left:right:step] > 0
        cost = np.where(inside, 1.0, np.inf)
        a = (min(cost.shape[0] - 1, int(round((y0 - top) / step))), min(cost.shape[1] - 1, int(round((x0 - left) / step))))
        b = (min(cost.shape[0] - 1, int(round((y1 - top) / step))), min(cost.shape[1] - 1, int(round((x1 - left) / step))))
        cost[a] = cost[b] = 1.0
        dist, _ = MCP_Geometric(cost).find_costs([a], [b])
        return float(dist[b]) * step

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

    def ring_frame(self, x: float, y: float, w: int = 5):
        """Nearest boundary ring, the unit tangent there (oriented along the ring's point order) and the distance."""
        if self.project(x, y) is None:
            return None
        best = None
        for i, (pts, _, _) in enumerate(self._rings):
            d = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
            k = int(np.argmin(d))
            if best is None or d[k] < best[3]:
                best = (i, k, pts, float(d[k]))
        i, k, pts, dist = best
        n = len(pts)
        tx, ty = pts[(k + w) % n] - pts[(k - w) % n]
        norm = math.hypot(tx, ty) or 1.0
        return i, tx / norm, ty / norm, dist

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


def _path_len(wall: WallModel, cfg: StitchConfig, x0, y0, x1, y1) -> float:
    """Straight-line distance, or the geodesic one inside the ROI when the segment cuts through the island."""
    d = math.hypot(x1 - x0, y1 - y0)
    if cfg.crossing_check and wall.phi is not None and d <= cfg.perim_max:
        if wall.crossing_depth(x0, y0, x1, y1) > max(2.0, cfg.crossing_depth_L * cfg.body_L):
            return max(d, wall.geodesic(x0, y0, x1, y1))
    return d


def _stay_side_ok(cfg: StitchConfig, ex, ey, sx, sy, g, speed_end, speed_start, direction) -> bool:
    """direction: unit vector the sideways offset is measured against (wall tangent or motion); None = whole offset."""
    dx, dy = sx - ex, sy - ey
    side = abs(dx * direction[1] - dy * direction[0]) if direction is not None else math.hypot(dx, dy)
    return side <= cfg.stay_side_k * max(cfg.body_L, max(speed_end, speed_start) * math.sqrt(g))


def _ring_cos(wall: WallModel | None, cfg: StitchConfig, ex, ey, evx, evy, sx, sy, svx, svy, es, ss):
    """Cosine between the two velocities, each written in the frame of the wall next to it (tangent along the ring's
    point order, normal to its left). On a straight wall this is the plain cosine; when both ends lie next to the
    same ring it no longer reads a worm that follows the wall round an island tip or a bend as a reversal."""
    plain = (evx * svx + evy * svy) / (es * ss)
    if wall is None or not wall.contours:
        return plain
    a, b = wall.ring_frame(ex, ey), wall.ring_frame(sx, sy)
    if a is None or b is None or a[0] != b[0] or max(a[3], b[3]) > cfg.wall_buffer:
        return plain
    ue, ne = evx * a[1] + evy * a[2], -evx * a[2] + evy * a[1]
    us, ns = svx * b[1] + svy * b[2], -svx * b[2] + svy * b[1]
    return (ue * us + ne * ns) / (es * ss)


def reversal_mask(links: pd.DataFrame, frags: pd.DataFrame, cfg: StitchConfig, wall: WallModel | None = None) -> np.ndarray:
    """True for wall / perimeter links whose two ends move in nearly opposite directions along the wall with a real
    displacement between them (see reversal_*). Velocities are the fragments' end / start velocities used for
    prediction; directions are compared in the local wall frame (_ring_cos)."""
    if cfg.reversal_min_speed <= 0 or links.empty:
        return np.zeros(len(links), bool)
    fr = frags.set_index("track_id")
    e = fr.loc[links.source_track_id.astype(int)]
    s = fr.loc[links.target_track_id.astype(int)]
    evx, evy, svx, svy = e.end_vx.to_numpy(float), e.end_vy.to_numpy(float), s.start_vx.to_numpy(float), s.start_vy.to_numpy(float)
    ex, ey, sx, sy = e.end_x.to_numpy(float), e.end_y.to_numpy(float), s.start_x.to_numpy(float), s.start_y.to_numpy(float)
    es, ss = np.hypot(evx, evy), np.hypot(svx, svy)
    disp = np.hypot(sx - ex, sy - ey)
    ok = ((links["mode"].isin(["wall_tangent", "perimeter"])).to_numpy() & (e.n_real.to_numpy() >= 3) & (s.n_real.to_numpy() >= 3)
          & (np.minimum(es, ss) >= cfg.reversal_min_speed) & (disp > cfg.reversal_min_disp))
    out = np.zeros(len(links), bool)
    for i in np.flatnonzero(ok):
        out[i] = _ring_cos(wall, cfg, ex[i], ey[i], evx[i], evy[i], sx[i], sy[i], svx[i], svy[i], es[i], ss[i]) < cfg.reversal_cos
    return out


def candidate_links(frags: pd.DataFrame, cfg: StitchConfig, wall: WallModel | None = None) -> pd.DataFrame:
    wall = wall or WallModel(None, None)
    if cfg.wall_mode == "mixture":
        if cfg.reversal_min_speed > 0 or cfg.stay_wall_min_speed > 0:
            raise ValueError("reversal_* / stay_wall_* are only implemented for wall_mode 'tangent' / 'perimeter'")
        return candidate_links_mixture(frags, cfg, wall)
    out = []
    by_start = frags.sort_values("start_frame")
    starts = by_start[["track_id", "start_frame", "start_x", "start_y", "start_area",
                       "start_intensity", "start_vx", "start_vy", "n_real"]].to_numpy(object)
    sspeed = dict(zip(frags["track_id"].astype(int), np.hypot(frags["start_vx"], frags["start_vy"])))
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
        for sid, sf, sx, sy, sa, si, svx, svy, sn_real in starts[lo:hi]:
            if int(sid) == e.track_id:
                continue
            g = int(sf) - e.end_frame
            if cfg.stub_gap_scale > 0 and e.lineage_real < 12 and g > max(8, int(round(cfg.stub_gap_scale * e.n_real))):
                continue
            if perim:
                sp = start_proj.get(int(sid))
                if sp is not None and sp[3] <= cfg.wall_buffer:
                    arc = wall.arc_distance(end_proj, sp)
                    if cfg.perim_true_dist and math.isfinite(arc):
                        arc = max(arc, _path_len(wall, cfg, e.end_x, e.end_y, sx, sy))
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
            if cfg.crossing_check:
                detour = _path_len(wall, cfg, e.end_x, e.end_y, sx, sy) - d_stay
                if detour > 0:
                    d_stay += detour
                    d_pred += detour
            if cfg.stay_side_k > 0:
                direction = tangent if tangent is not None else (
                    (e.end_vx / speed, e.end_vy / speed) if speed >= cfg.transverse_min_speed else None)
                if not _stay_side_ok(cfg, e.end_x, e.end_y, sx, sy, g, speed, sspeed.get(int(sid), 0.0), direction):
                    d_stay = math.inf
            if cfg.stay_max_speed > 0 and g >= cfg.stay_min_gap and max(speed, sspeed.get(int(sid), 0.0)) > cfg.stay_max_speed:
                if not cfg.stay_open_only or tangent is None:
                    d_stay = math.inf
                elif cfg.stay_transverse_guard:
                    perp_s = abs((sx - e.end_x) * (-tangent[1]) + (sy - e.end_y) * tangent[0])
                    if perp_s > max(cfg.transverse_max, 22.0):
                        d_stay = math.inf
            if cfg.stay_transverse_guard and math.isfinite(d_stay) and tangent is None and speed >= cfg.transverse_min_speed:
                perp_s = abs((sx - e.end_x) * (e.end_vy / speed) - (sy - e.end_y) * (e.end_vx / speed))
                if perp_s > cfg.transverse_max:
                    d_stay = math.inf
            if (cfg.stay_wall_min_speed > 0 and tangent is not None and math.isfinite(d_stay) and d_stay > cfg.stay_wall_px
                    and min(speed, sspeed.get(int(sid), 0.0)) > cfg.stay_wall_min_speed):
                d_stay = math.inf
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
            denom_r = (cfg.base_radius + 0.35 * max(0.0, R - cfg.base_radius)) if cfg.fair_radius_norm else R
            dir_term = 0.0
            if cfg.w_direction > 0 and (not cfg.stay_open_only or tangent is None):
                t_sp = math.hypot(float(svx), float(svy))
                if speed >= 2.2 and t_sp >= 2.2 and sn_real >= 3 and e.n_real >= 3:
                    cos_v = (vx * float(svx) + vy * float(svy)) / max(1e-6, math.hypot(vx, vy) * t_sp)
                    if tangent is None and cos_v < -0.35:
                        continue
                    dir_term = cfg.w_direction * 0.5 * (1.0 - max(-1.0, min(1.0, cos_v)))
            cost = (cfg.w_distance * d / max(denom_r, 1.0)
                    + cfg.w_area * (1.0 - math.sqrt(_ratio(e.end_area, sa)))
                    + cfg.w_intensity * (1.0 - _ratio(e.end_intensity, si))
                    + cfg.w_gap * (g - 1) / max(cfg.max_gap, 1)
                    + dir_term)
            if cost < cfg.gate:
                out.append({"source_track_id": e.track_id, "target_track_id": int(sid),
                            "source_end_frame": e.end_frame, "target_start_frame": int(sf),
                            "gap_frames": g, "distance": d, "used_stationary": d_stay < d_pred,
                            "radius": R, "cost": cost, "mode": "wall_tangent" if tangent is not None else "open"})
    return pd.DataFrame(out, columns=["source_track_id", "target_track_id", "source_end_frame",
                                      "target_start_frame", "gap_frames", "distance",
                                      "used_stationary", "radius", "cost", "mode"])


def wall_weight(wall: WallModel, cfg: StitchConfig, x: float, y: float) -> float:
    return math.exp(-max(wall.phi_at(x, y), 0.0) / (cfg.wall_decay_L * cfg.body_L))


def candidate_links_mixture(frags: pd.DataFrame, cfg: StitchConfig, wall: WallModel) -> pd.DataFrame:
    """Wall-following and open-water hypotheses for every link, mixed with a smooth wall prior (see StitchConfig)."""
    if wall.phi is None or cfg.body_L <= 0:
        raise ValueError("wall_mode='mixture' needs WallModel.phi and StitchConfig.body_L")
    tau = cfg.mixture_tau
    out = []
    by_start = frags.sort_values("start_frame")
    starts = by_start[["track_id", "start_frame", "start_x", "start_y", "start_area",
                       "start_intensity", "start_vx", "start_vy", "n_real"]].to_numpy(object)
    sspeed = dict(zip(frags["track_id"].astype(int), np.hypot(frags["start_vx"], frags["start_vy"])))
    sframes = by_start["start_frame"].to_numpy(int)
    sinfo = {int(r.track_id): (wall.project(r.start_x, r.start_y), wall_weight(wall, cfg, r.start_x, r.start_y))
             for r in frags.itertuples(index=False)}
    open_cap = cfg.max_radius
    for e in frags.itertuples(index=False):
        lo = np.searchsorted(sframes, e.end_frame + 1, side="left")
        hi = np.searchsorted(sframes, e.end_frame + cfg.max_gap, side="right")
        if lo >= hi:
            continue
        w_end = wall_weight(wall, cfg, e.end_x, e.end_y)
        end_proj = wall.project(e.end_x, e.end_y)
        speed = math.hypot(e.end_vx, e.end_vy)
        motion = (e.end_vx / speed, e.end_vy / speed) if speed >= cfg.transverse_min_speed else None
        for sid, sf, sx, sy, sa, si, svx, svy, sn_real in starts[lo:hi]:
            if int(sid) == e.track_id:
                continue
            g = int(sf) - e.end_frame
            if cfg.stub_gap_scale > 0 and e.lineage_real < 12 and g > max(8, int(round(cfg.stub_gap_scale * e.n_real))):
                continue
            sp, w_start = sinfo[int(sid)]
            w = math.sqrt(w_end * w_start)
            look = (cfg.w_area * (1.0 - math.sqrt(_ratio(e.end_area, sa)))
                    + cfg.w_intensity * (1.0 - _ratio(e.end_intensity, si))
                    + cfg.w_gap * (g - 1) / max(cfg.max_gap, 1))
            straight = math.hypot(sx - e.end_x, sy - e.end_y)
            path = _path_len(wall, cfg, e.end_x, e.end_y, sx, sy)
            detour = max(0.0, path - straight)

            c_wall, d_wall, r_wall = math.inf, math.nan, math.nan
            arc = wall.arc_distance(end_proj, sp)
            if math.isfinite(arc):
                if cfg.perim_true_dist:
                    arc = max(arc, path)
                if arc <= cfg.perim_max:
                    flat = min(cfg.perim_flat_max, max(cfg.base_radius, cfg.perim_flat_growth * g))
                    excess = max(0.0, arc - flat)
                    c_wall = cfg.w_distance * (min(arc, flat) / flat + math.expm1(min(excess / cfg.perim_exp_scale, 20.0))) + look
                    d_wall, r_wall = arc, flat

            c_open, d_open, r_open, stayed = math.inf, math.nan, math.nan, False
            px, py = e.end_x + e.end_vx * g, e.end_y + e.end_vy * g
            d_pred = math.hypot(sx - px, sy - py) + detour
            d_stay = path
            t_speed = sspeed.get(int(sid), 0.0)
            if cfg.stay_max_speed > 0 and g >= cfg.stay_min_gap and max(speed, t_speed) > cfg.stay_max_speed:
                d_stay = math.inf
            if cfg.stay_side_k > 0 and math.isfinite(d_stay):
                if not _stay_side_ok(cfg, e.end_x, e.end_y, sx, sy, g, speed, t_speed, motion):
                    d_stay = math.inf
            elif cfg.stay_transverse_guard and math.isfinite(d_stay) and motion is not None:
                if abs((sx - e.end_x) * motion[1] - (sy - e.end_y) * motion[0]) > cfg.transverse_max:
                    d_stay = math.inf
            d = min(d_pred, d_stay)
            R = min(open_cap, cfg.base_radius + cfg.growth_open * (g - 1) / cfg.fps_scale)
            ok = d <= R
            if ok and motion is not None and d_pred <= d_stay:
                ok = abs((sx - px) * motion[1] - (sy - py) * motion[0]) <= cfg.transverse_max
            dir_term = 0.0
            if ok and cfg.w_direction > 0:
                t_sp = math.hypot(float(svx), float(svy))
                if speed >= 2.2 and t_sp >= 2.2 and sn_real >= 3 and e.n_real >= 3:
                    cos_v = (e.end_vx * float(svx) + e.end_vy * float(svy)) / max(1e-6, speed * t_sp)
                    ok = cos_v >= -0.35
                    dir_term = cfg.w_direction * 0.5 * (1.0 - max(-1.0, min(1.0, cos_v)))
            if ok:
                denom_r = (cfg.base_radius + 0.35 * max(0.0, R - cfg.base_radius)) if cfg.fair_radius_norm else R
                c_open = cfg.w_distance * d / max(denom_r, 1.0) + look + dir_term
                d_open, r_open, stayed = d, R, d_stay < d_pred

            a = math.log(w) - c_wall / tau if (math.isfinite(c_wall) and w > 0) else -math.inf
            b = math.log1p(-w) - c_open / tau if (math.isfinite(c_open) and w < 1) else -math.inf
            if a == b == -math.inf:
                continue
            m = max(a, b)
            cost = -tau * (m + math.log(math.exp(a - m) + math.exp(b - m)))
            if cost < cfg.gate:
                wall_wins = a >= b
                out.append({"source_track_id": e.track_id, "target_track_id": int(sid),
                            "source_end_frame": e.end_frame, "target_start_frame": int(sf),
                            "gap_frames": g, "distance": d_wall if wall_wins else d_open,
                            "used_stationary": (not wall_wins) and stayed,
                            "radius": r_wall if wall_wins else r_open, "cost": cost,
                            "mode": "mix_wall" if wall_wins else "mix_open", "wall_weight": w})
    return pd.DataFrame(out, columns=["source_track_id", "target_track_id", "source_end_frame",
                                      "target_start_frame", "gap_frames", "distance",
                                      "used_stationary", "radius", "cost", "mode", "wall_weight"])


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
    import os as _os
    fast2 = _os.environ.get("FAST2") == "1"
    if fast2:   # 11/24: pre-filter targets by start frame (vectorised); same rows in the same order, checks below unchanged
        _st = fr.start_frame.to_numpy(float)
    for sid, ov in (flex or {}).items():
        if sid not in fr.index:
            continue
        e = fr.loc[sid]
        ef = int(e.end_frame)
        if cfg.wall_mode == "mixture":
            w_e = wall_weight(wall, cfg, e.end_x, e.end_y)
            near_wall = False
            growth = cfg.growth_open + w_e * (cfg.growth_wall - cfg.growth_open)
            flex_cap = cfg.max_radius + w_e * (max(cfg.max_radius_wall, cfg.max_radius) - cfg.max_radius)
        else:
            near_wall = wall.near_wall_tangent(e.end_x, e.end_y, cfg.wall_buffer) is not None
            growth = cfg.growth_wall if near_wall else cfg.growth_open
            flex_cap = cfg.max_radius_wall if (near_wall and cfg.max_radius_wall > 0) else cfg.max_radius
        cand_fr = fr
        if fast2:
            _si = np.trunc(_st)
            cand_fr = fr[(_si >= ef - ov) & (_si <= ef)]
        for tid, t in cand_fr.iterrows():
            if tid == sid or not (ef - ov <= int(t.start_frame) <= ef):
                continue
            g = by_tid.get(int(tid))
            if g is None:
                continue
            nxt = [j for j in range(ef + 1, ef + max_join_lag + 1) if j in g.index]
            if not nxt:
                continue
            if cfg.flex_same_worm_px > 0 and int(sid) in by_tid:
                sg = by_tid[int(sid)]
                com = sg.index.intersection(g.index[g.index <= ef])
                if len(com) and float(np.median(np.hypot(sg.loc[com, "x"].to_numpy(float) - g.loc[com, "x"].to_numpy(float),
                                                         sg.loc[com, "y"].to_numpy(float) - g.loc[com, "y"].to_numpy(float)))) > cfg.flex_same_worm_px:
                    continue
            j = nxt[0]
            q = g.loc[j]
            k = j - ef
            R = min(flex_cap, cfg.base_radius + growth * (k - 1) / cfg.fps_scale)
            d = math.hypot(q.x - e.end_x, q.y - e.end_y)
            if cfg.crossing_check:
                d = _path_len(wall, cfg, e.end_x, e.end_y, q.x, q.y)
            if d > R:
                continue
            if cfg.flex_max_step_px > 0 and d / max(1, k) > cfg.flex_max_step_px:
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


def apply_links(points: pd.DataFrame, links: pd.DataFrame, *, fill_gaps: bool = True) -> pd.DataFrame:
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
    if fill_gaps:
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
    dropped = cands.iloc[:0]
    if cfg.reversal_min_speed > 0 and not cands.empty:
        bad = reversal_mask(cands, frags, cfg, wall)
        first = solve_links(cands, cfg)
        drop = reversal_mask(first, frags, cfg, wall)
        dropped = first[drop]
        if cfg.reversal_repair:
            keep = first[~drop]
            free = cands[~bad & ~cands.source_track_id.isin(keep.source_track_id)
                         & ~cands.target_track_id.isin(keep.target_track_id)]
            extra = solve_links(free, cfg) if cfg.reversal_relink else free.iloc[:0]
            links = pd.concat([keep, extra], ignore_index=True)
            links = links.sort_values("target_start_frame").reset_index(drop=True)
        else:
            links = solve_links(cands[~bad], cfg)
    else:
        links = solve_links(cands, cfg)
    if forced is not None and not forced.empty:
        links = pd.concat([forced.assign(forced=True), links.assign(forced=False)], ignore_index=True)
        links = links.sort_values("target_start_frame").reset_index(drop=True)
    merged = apply_links(points, links, fill_gaps=cfg.fill_gaps)
    dup = merged.duplicated(["track_id", "frame"]).sum()
    n_resolved = 0
    if dup and forced is not None and not forced.empty:
        # forced (forward / stationary / backward) joins can leave a few overlapping non-real points;
        # keep a real point over an interpolated one, otherwise the first.
        pr = (merged.point_type != REAL).astype(int)
        merged = (merged.assign(_pr=pr).sort_values(["track_id", "frame", "_pr"])
                  .drop_duplicates(["track_id", "frame"]).drop(columns="_pr").reset_index(drop=True))
        n_resolved = int(dup)
        dup = merged.duplicated(["track_id", "frame"]).sum()
    if dup:
        raise RuntimeError(f"stitching produced {dup} duplicate (track, frame) points")
    # reversal_dropped: links of the unfiltered solution that the direction check removes (same meaning in both modes)
    return merged, {"fragments": frags, "candidates": cands, "links": links, "dup_resolved": n_resolved,
                    "reversal_dropped": len(dropped), "reversal_links": dropped}
