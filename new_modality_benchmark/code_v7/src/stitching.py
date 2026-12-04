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
    # 12/02 Layer-2 离线拼接两项通用修复（默认关）：
    # perim_chord_fallback: 近墙周长模式不丢弃水域内直线/切向路径（弯道内侧切弯弧长远大于真实弦长时取更优者）
    # midpoint_velocity: 首尾同向移动时用恒加速中点速度 0.5*(v_end+v_start) 对称外推，自然适配空白期加减速
    perim_chord_fallback: bool = False
    midpoint_velocity: bool = False
    # 12/02 r5_v5（默认关）：
    # wall_slide_physical: 同步在线物理贴墙规则，仅当朝墙游且进入体长 L 范围时才投影到墙切向（远离墙时保留原速度）
    # speed_scaled_radius: 同向前行时纵向搜索半径与周长宽容带按虫速自然缩放，保持横向严格约束（消除 30/60 悬崖与 12px/f 硬顶）
    wall_slide_physical: bool = False
    speed_scaled_radius: bool = False
    # 12/02 r5_v6（默认关）：
    # soft_stitch: 无量纲连续横向代价替换 16px 硬门 + 取消中点/缩放半径双端 2px/f 硬门槛 +
    # 周长与直线模式统一连续方向/反向惩罚 + 按局部竞争与走廊稀疏度平滑放宽接回容忍度
    soft_stitch: bool = False
    strong_stitch: bool = False       # soft_stitch=True 时有效：True 允许极近距多进多出平局歧义按全局最优配对放行；False 为严格身份档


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

        def vel_local(at_start: bool):
            if len(fr) < 3:
                return 0.0, 0.0
            f3 = fr[:3] if at_start else fr[-3:]
            x3 = xs[:3] if at_start else xs[-3:]
            y3 = ys[:3] if at_start else ys[-3:]
            d0, d1 = int(f3[1] - f3[0]), int(f3[2] - f3[1])
            if not (1 <= d0 <= 2 and 1 <= d1 <= 2):
                return 0.0, 0.0
            v0x, v0y = (x3[1] - x3[0]) / d0, (y3[1] - y3[0]) / d0
            v1x, v1y = (x3[2] - x3[1]) / d1, (y3[2] - y3[1]) / d1
            if v0x * v1x + v0y * v1y <= 0.0:
                return 0.0, 0.0
            return float(0.5 * (v0x + v1x)), float(0.5 * (v0y + v1y))

        k = cfg.velocity_points + 1
        tail = np.zeros(len(fr), bool); tail[-k:] = True
        head = np.zeros(len(fr), bool); head[:k] = True
        evx, evy = vel(tail)
        svx, svy = vel(head)
        a = cfg.appearance_points
        lin_key = real[lin_col].iloc[-1]
        lin_n = int(lin_counts.get(lin_key, len(real)))
        row = {
            "track_id": int(tid), "n_real": len(real), "lineage_real": max(len(real), lin_n),
            "start_frame": int(fr[0]), "start_x": xs[0], "start_y": ys[0],
            "end_frame": int(fr[-1]), "end_x": xs[-1], "end_y": ys[-1],
            "end_vx": evx, "end_vy": evy, "start_vx": svx, "start_vy": svy,
            "end_area": float(np.median(area[-a:])), "end_intensity": float(np.median(inten[-a:])),
            "start_area": float(np.median(area[:a])), "start_intensity": float(np.median(inten[:a])),
        }
        if cfg.soft_stitch:
            elvx, elvy = vel_local(at_start=False)
            slvx, slvy = vel_local(at_start=True)
            row["end_vx_loc"], row["end_vy_loc"] = elvx, elvy
            row["start_vx_loc"], row["start_vy_loc"] = slvx, slvy
        rows.append(row)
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

    def wall_dist_at(self, x: float, y: float) -> float:
        if self.wall_dt is not None:
            h, w = self.wall_dt.shape
            ix, iy = int(round(x)), int(round(y))
            return float(self.wall_dt[iy, ix]) if (0 <= ix < w and 0 <= iy < h) else 0.0
        if self.phi is not None:
            return max(0.0, self.phi_at(x, y))
        return math.inf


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


def _own_speed_loss(dist: float, gap: int, speed_e: float, speed_s: float, n_e: int, n_s: int,
                    v0: float, L: float) -> float:
    """Continuous dimensionless penalty when displacement exceeds the worm's own recent speed envelope
    (2.0 * v_eff * gap + 1.5 * L). Short fragments (<3 pts) shrink smoothly toward scene v0, and long
    gaps allow smooth acceleration from rest up toward typical swimming speed."""
    g_use = max(1, int(gap))
    ve = speed_e if n_e >= 3 else (n_e * speed_e + 2.0 * v0) / (n_e + 2.0)
    vs = speed_s if n_s >= 3 else (n_s * speed_s + 2.0 * v0) / (n_s + 2.0)
    v_accel = 0.7 * v0 * (g_use / (g_use + 18.0))
    v_own = max(ve, vs, v_accel)
    env = 2.0 * v_own * g_use + 1.5 * L
    if dist <= env:
        return 0.0
    ex = (dist - env) / max(L, 1.0)
    return 0.20 * ex * ex


def _soft_dir_loss(evx: float, evy: float, svx: float, svy: float, dx: float, dy: float,
                   v0: float, L: float, e_n: int, s_n: int, wall_mode: bool = False) -> tuple[float, float]:
    """Dimensionless smooth direction alignment and continuous reversal penalty (zero when stationary)."""
    e_sp = math.hypot(evx, evy)
    t_sp = math.hypot(svx, svy)
    dist = math.hypot(dx, dy)
    v_ref = max(0.35 * v0, 1e-3)
    w_e = (e_sp / (e_sp + v_ref)) if e_n >= 2 else 0.0
    w_s = (t_sp / (t_sp + v_ref)) if s_n >= 2 else 0.0
    align_v, rev_v, rev_d = 0.0, 0.0, 0.0
    if e_sp > 1e-6 and t_sp > 1e-6 and e_n >= 2 and s_n >= 2:
        cos_v = max(-1.0, min(1.0, (evx * svx + evy * svy) / (e_sp * t_sp)))
        align_v = 0.22 * (w_e * w_s) * 0.5 * (1.0 - cos_v)
        if cos_v < 0.0:
            rev_v = (0.85 if wall_mode else 1.25) * (w_e * w_s) * (cos_v * cos_v)
    if dist > 1.5 * L:
        d_scale = 0.45 if wall_mode else 0.90
        if e_sp > 1e-6 and e_n >= 2:
            cos_de = max(-1.0, min(1.0, (dx * evx + dy * evy) / (dist * e_sp)))
            if cos_de < 0.0:
                rev_d += d_scale * w_e * (cos_de * cos_de)
        if t_sp > 1e-6 and s_n >= 2:
            cos_ds = max(-1.0, min(1.0, (dx * svx + dy * svy) / (dist * t_sp)))
            if cos_ds < 0.0:
                rev_d += d_scale * w_s * (cos_ds * cos_ds)
    return align_v + rev_v + rev_d, rev_v + rev_d


def candidate_links(frags: pd.DataFrame, cfg: StitchConfig, wall: WallModel | None = None) -> pd.DataFrame:
    wall = wall or WallModel(None, None)
    if cfg.wall_mode == "mixture":
        return candidate_links_mixture(frags, cfg, wall)
    out = []
    cand_gate = (cfg.gate + 0.32) if cfg.soft_stitch else cfg.gate
    v0_use = cfg.speed_v0 if cfg.speed_v0 > 0 else 6.56
    by_start = frags.sort_values("start_frame")
    starts = by_start[["track_id", "start_frame", "start_x", "start_y", "start_area",
                       "start_intensity", "start_vx", "start_vy", "n_real"]].to_numpy(object)
    start_loc = (
        dict(zip(frags["track_id"].astype(int), zip(frags["start_vx_loc"].to_numpy(float), frags["start_vy_loc"].to_numpy(float))))
        if (cfg.soft_stitch and "start_vx_loc" in frags.columns) else {}
    )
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
        evx_raw, evy_raw = float(e.end_vx), float(e.end_vy)
        if cfg.soft_stitch and hasattr(e, "end_vx_loc"):
            _elvx, _elvy = float(e.end_vx_loc), float(e.end_vy_loc)
            _elsp = math.hypot(_elvx, _elvy)
            _esp0 = math.hypot(evx_raw, evy_raw)
            if _elsp > 0.25 * v0_use and _esp0 > 1e-6 and (_elvx * evx_raw + _elvy * evy_raw) < 0.3 * _elsp * _esp0:
                evx_raw, evy_raw = _elvx, _elvy
        vx_base, vy_base = evx_raw, evy_raw
        if not cfg.wall_slide_physical and tangent is not None:
            vt = vx_base * tangent[0] + vy_base * tangent[1]
            vx_base, vy_base = vt * tangent[0], vt * tangent[1]
        d_end_wall = wall.wall_dist_at(e.end_x, e.end_y) if (cfg.wall_slide_physical and tangent is not None) else math.inf
        d1_wall = wall.wall_dist_at(e.end_x + evx_raw, e.end_y + evy_raw) if (cfg.wall_slide_physical and tangent is not None) else math.inf
        L_body = cfg.body_L if cfg.body_L > 0 else math.sqrt(max(float(e.end_area), 16.0))
        speed = math.hypot(evx_raw, evy_raw)
        perim = cfg.wall_mode == "perimeter" and tangent is not None
        end_proj = wall.project(e.end_x, e.end_y) if perim else None
        for sid, sf, sx, sy, sa, si, svx, svy, sn_real in starts[lo:hi]:
            if int(sid) == e.track_id:
                continue
            g = int(sf) - e.end_frame
            if cfg.stub_gap_scale > 0 and e.lineage_real < 12 and g > max(8, int(round(cfg.stub_gap_scale * e.n_real))):
                continue
            svx_use, svy_use = float(svx), float(svy)
            if cfg.soft_stitch:
                _sl = start_loc.get(int(sid))
                if _sl is not None:
                    _slsp = math.hypot(_sl[0], _sl[1])
                    _ssp0 = math.hypot(svx_use, svy_use)
                    if _slsp > 0.25 * v0_use and _ssp0 > 1e-6 and (_sl[0] * svx_use + _sl[1] * svy_use) < 0.3 * _slsp * _ssp0:
                        svx_use, svy_use = _sl[0], _sl[1]
            vx, vy = vx_base, vy_base
            wall_sliding = (tangent is not None) if not cfg.wall_slide_physical else False
            if cfg.wall_slide_physical and tangent is not None and d1_wall < d_end_wall:
                d_free_w = wall.wall_dist_at(e.end_x + evx_raw * g, e.end_y + evy_raw * g)
                if min(d1_wall, d_free_w) <= L_body:
                    vt = vx * tangent[0] + vy * tangent[1]
                    vx, vy = vt * tangent[0], vt * tangent[1]
                    wall_sliding = True
            perim_row = None
            if perim:
                sp = start_proj.get(int(sid))
                if sp is not None and sp[3] <= cfg.wall_buffer:
                    arc = wall.arc_distance(end_proj, sp)
                    if cfg.perim_true_dist and math.isfinite(arc):
                        arc = max(arc, _path_len(wall, cfg, e.end_x, e.end_y, sx, sy))
                    if arc <= cfg.perim_max:
                        if cfg.speed_scaled_radius:
                            _vp = max(speed, math.hypot(svx_use, svy_use), cfg.speed_v0)
                            _pg = max(cfg.perim_flat_growth, 1.5 * _vp)
                            flat = min(cfg.perim_flat_max, max(cfg.base_radius, _pg * g))
                        else:
                            flat = min(cfg.perim_flat_max, max(cfg.base_radius, cfg.perim_flat_growth * g))
                        excess = max(0.0, arc - flat)
                        dist_term = min(arc, flat) / flat + math.expm1(min(excess / cfg.perim_exp_scale, 20.0))
                        p_dir, p_rev = 0.0, 0.0
                        if cfg.soft_stitch and arc > 4.0 * L_body and g <= 45:
                            # Near-wall resting/re-emergence (small arc) may freely turn around;
                            # only penalize fast long-arc wrong-way steals (e.g. T396->T447).
                            _pd, _pr = _soft_dir_loss(
                                evx_raw, evy_raw, svx_use, svy_use,
                                sx - e.end_x, sy - e.end_y, v0_use, L_body, e.n_real, int(sn_real), wall_mode=True,
                            )
                            _arc_w = min(1.0, (arc - 4.0 * L_body) / (4.0 * L_body))
                            p_dir, p_rev = _arc_w * _pd, _arc_w * _pr
                        p_spd = 0.0
                        if cfg.soft_stitch:
                            p_spd = _own_speed_loss(
                                arc, g, speed, math.hypot(svx_use, svy_use), e.n_real, int(sn_real), v0_use, L_body
                            )
                        cost = (cfg.w_distance * dist_term
                                + cfg.w_area * (1.0 - math.sqrt(_ratio(e.end_area, sa)))
                                + cfg.w_intensity * (1.0 - _ratio(e.end_intensity, si))
                                + cfg.w_gap * (g - 1) / max(cfg.max_gap, 1)
                                + p_dir
                                + p_spd)
                        if cost < cand_gate:
                            perim_row = {"source_track_id": e.track_id, "target_track_id": int(sid),
                                         "source_end_frame": e.end_frame, "target_start_frame": int(sf),
                                         "gap_frames": g, "distance": arc, "used_stationary": False,
                                         "radius": flat, "cost": cost, "mode": "perimeter"}
                            if cfg.soft_stitch:
                                perim_row["rev_penalty"] = p_rev
                                perim_row["detour"] = 0.0
                    if not cfg.perim_chord_fallback:
                        if perim_row is not None:
                            out.append(perim_row)
                        continue
                # start not on a wall (or perim_chord_fallback) -> also evaluate direct/tangent rule below
            px, py = e.end_x + vx * g, e.end_y + vy * g
            pred_vx, pred_vy = evx_raw, evy_raw
            d_pred = math.hypot(sx - px, sy - py)
            d_stay = math.hypot(sx - e.end_x, sy - e.end_y)
            detour = 0.0
            if cfg.crossing_check:
                detour = max(0.0, _path_len(wall, cfg, e.end_x, e.end_y, sx, sy) - d_stay)
                if detour > 0:
                    d_stay += detour
                    d_pred += detour
            d_phys = d_stay
            _t_sp_cur = math.hypot(svx_use, svy_use)
            if cfg.soft_stitch:
                _v_plaus = max(speed, _t_sp_cur, v0_use)
                _phys_max = max(6.0 * L_body, 2.5 * _v_plaus * g + 3.0 * L_body)
                if d_phys > _phys_max:
                    d_pred = math.inf
                    d_stay = math.inf
            if cfg.midpoint_velocity and sn_real >= 2 and e.n_real >= 2 and math.isfinite(d_pred):
                _t_sp = _t_sp_cur
                _e_sp = math.hypot(vx, vy)
                if cfg.soft_stitch:
                    _v_lo = 0.15 * v0_use
                    _both_mv = (_e_sp >= _v_lo) and (_t_sp >= _v_lo)
                    _any_mv = (_e_sp >= _v_lo) or (_t_sp >= _v_lo)
                    _ok_m = _any_mv and ((not _both_mv) or ((vx * svx_use + vy * svy_use) / (_e_sp * _t_sp) > 0.25))
                    if _ok_m:
                        _mvx, _mvy = 0.5 * (vx + svx_use), 0.5 * (vy + svy_use)
                        if (sx - e.end_x) * _mvx + (sy - e.end_y) * _mvy >= 0.0:
                            _pmx, _pmy = e.end_x + _mvx * g, e.end_y + _mvy * g
                            _d_mid = math.hypot(sx - _pmx, sy - _pmy) + detour
                            if _d_mid < d_pred:
                                d_pred = _d_mid
                                px, py = _pmx, _pmy
                                pred_vx, pred_vy = _mvx, _mvy
                elif _e_sp >= 2.0 and _t_sp >= 2.0:
                    _cos_m = (vx * svx_use + vy * svy_use) / (_e_sp * _t_sp)
                    if _cos_m > 0.5:
                        _mvx, _mvy = 0.5 * (vx + svx_use), 0.5 * (vy + svy_use)
                        _pmx, _pmy = e.end_x + _mvx * g, e.end_y + _mvy * g
                        _d_mid = math.hypot(sx - _pmx, sy - _pmy) + detour
                        if _d_mid < d_pred:
                            d_pred = _d_mid
                            px, py = _pmx, _pmy
                            pred_vx, pred_vy = _mvx, _mvy
            if cfg.stay_side_k > 0:
                direction = tangent if tangent is not None else (
                    (evx_raw / speed, evy_raw / speed) if speed >= cfg.transverse_min_speed else None)
                if not _stay_side_ok(cfg, e.end_x, e.end_y, sx, sy, g, speed, _t_sp_cur, direction):
                    d_stay = math.inf
            if cfg.stay_max_speed > 0 and g >= cfg.stay_min_gap and max(speed, _t_sp_cur) > cfg.stay_max_speed:
                if not cfg.stay_open_only or tangent is None:
                    d_stay = math.inf
                elif cfg.stay_transverse_guard:
                    perp_s = abs((sx - e.end_x) * (-tangent[1]) + (sy - e.end_y) * tangent[0])
                    if perp_s > max(cfg.transverse_max, 22.0):
                        d_stay = math.inf
            if cfg.stay_transverse_guard and math.isfinite(d_stay) and tangent is None and speed >= cfg.transverse_min_speed:
                perp_s = abs((sx - e.end_x) * (evy_raw / speed) - (sy - e.end_y) * (evx_raw / speed))
                if perp_s > cfg.transverse_max:
                    d_stay = math.inf
            growth = cfg.growth_wall if tangent is not None else cfg.growth_open
            cap = cfg.max_radius_wall if (tangent is not None and cfg.max_radius_wall > 0) else cfg.max_radius
            R = min(cap, cfg.base_radius + growth * (g - 1) / cfg.fps_scale)
            R_stay = R
            denom_r_stay = None
            if cfg.soft_stitch and tangent is None and math.isfinite(d_stay) and g >= 10:
                # Open-water slow-drifting worm fading out over a long gap (e.g. X01 T1->T560):
                # drift radius scales smoothly with own speed and gap instead of freezing at 30 px.
                _v_dr = max(speed, _t_sp_cur, 0.25 * v0_use)
                R_stay = min(12.0 * L_body, max(R, cfg.base_radius + 0.5 * _v_dr * g))
                denom_r_stay = min(R_stay, cfg.base_radius + 0.5 * _v_dr * min(g, 18))
            R_pred = R
            denom_r_pred = None
            if cfg.speed_scaled_radius and sn_real >= 2 and e.n_real >= 2:
                _e_sp_a = math.hypot(vx, vy)
                _t_sp_a = _t_sp_cur
                _psp_a = math.hypot(pred_vx, pred_vy)
                if cfg.soft_stitch:
                    _v_lo = 0.15 * v0_use
                    _both_a = (_e_sp_a >= _v_lo) and (_t_sp_a >= _v_lo)
                    _any_a = (_e_sp_a >= _v_lo) or (_t_sp_a >= _v_lo)
                    if _any_a and _psp_a >= 0.5 * _v_lo:
                        _cos_ok = (not _both_a) or ((vx * svx_use + vy * svy_use) / (_e_sp_a * _t_sp_a) > 0.25)
                        _fwd_a = (sx - e.end_x) * pred_vx + (sy - e.end_y) * pred_vy
                        if _cos_ok and _fwd_a > 0.0:
                            _v_eff = max(_e_sp_a, _t_sp_a, v0_use)
                            _base_r = max(cfg.base_radius, 3.0 * L_body + 1.0 * _v_eff)
                            _long_cap = max(cfg.max_radius, cfg.max_radius_wall, 15.0 * L_body)
                            R_pred = min(_long_cap, max(R, _base_r + 0.65 * _v_eff * (g - 1)))
                            denom_r_pred = min(R_pred, max(cfg.base_radius, 3.0 * L_body + 0.8 * _v_eff) + 0.55 * _v_eff * min(g - 1, 6))
                elif _e_sp_a >= 2.0 and _t_sp_a >= 2.0 and _psp_a >= 2.0:
                    _cos_a = (vx * svx_use + vy * svy_use) / (_e_sp_a * _t_sp_a)
                    _fwd_a = (sx - e.end_x) * pred_vx + (sy - e.end_y) * pred_vy
                    if _cos_a > 0.5 and _fwd_a > 0.0:
                        _v_eff = max(_e_sp_a, _t_sp_a, cfg.speed_v0)
                        _long_cap = max(cfg.max_radius, cfg.max_radius_wall, 60.0)
                        R_pred = min(_long_cap, max(R, cfg.base_radius + 0.5 * _v_eff * g))
                        denom_r_pred = min(R_pred, cfg.base_radius + 0.5 * _v_eff * min(g, 6))
            if (not cfg.soft_stitch) and cfg.perim_chord_fallback and speed >= cfg.transverse_min_speed and d_pred <= R_pred:
                _psp = max(math.hypot(pred_vx, pred_vy), 1e-6)
                if abs((sx - px) * (pred_vy / _psp) - (sy - py) * (pred_vx / _psp)) > cfg.transverse_max:
                    d_pred = math.inf
            pred_ok = d_pred <= R_pred
            stay_ok = d_stay <= R_stay
            direct_ok = pred_ok or stay_ok
            use_stay = stay_ok and (not pred_ok or d_stay < d_pred)
            d = d_stay if use_stay else d_pred
            R_eff = R_stay if use_stay else R_pred
            if (not cfg.soft_stitch) and direct_ok and not cfg.perim_chord_fallback and speed >= cfg.transverse_min_speed and not use_stay:
                _psp = max(math.hypot(pred_vx, pred_vy), 1e-6)
                perp = abs((sx - px) * (pred_vy / _psp) - (sy - py) * (pred_vx / _psp))
                if perp > cfg.transverse_max:
                    direct_ok = False
            direct_row = None
            if direct_ok:
                denom_r = (cfg.base_radius + 0.35 * max(0.0, R - cfg.base_radius)) if cfg.fair_radius_norm else R_eff
                if not use_stay and denom_r_pred is not None:
                    denom_r = max(denom_r, denom_r_pred)
                elif use_stay and denom_r_stay is not None:
                    denom_r = max(denom_r, denom_r_stay)
                dir_term = 0.0
                trans_loss = 0.0
                speed_loss = 0.0
                rev_pen = 0.0
                if cfg.soft_stitch:
                    speed_loss = _own_speed_loss(
                        d_phys, g, speed, _t_sp_cur, e.n_real, int(sn_real), v0_use, L_body
                    )
                    if not use_stay:
                        _psp = math.hypot(pred_vx, pred_vy)
                        if _psp > 1e-6:
                            perp = abs((sx - px) * (pred_vy / _psp) - (sy - py) * (pred_vx / _psp))
                            _v_tr = max(speed, _t_sp_cur, v0_use)
                            sigma_perp = max(2.5 * L_body, 1.5 * L_body + 0.5 * _v_tr * math.sqrt(g))
                            w_tr = _psp / (_psp + 0.4 * v0_use)
                            r_p = perp / max(sigma_perp, 1.0)
                            trans_loss = w_tr * (0.08 * (r_p * r_p) + 0.22 * (max(0.0, r_p - 1.0) ** 2))
                        dir_term, rev_pen = _soft_dir_loss(
                            evx_raw, evy_raw, svx_use, svy_use,
                            sx - e.end_x, sy - e.end_y, v0_use, L_body, e.n_real, int(sn_real), wall_mode=False,
                        )
                    else:
                        # Near-wall resting/re-emergence (<= 4.0*L) may freely turn around;
                        # open-water or large-offset (> 4.0*L) hops smoothly retain direction/reversal penalty.
                        _stay_dw = 1.0 if tangent is None else min(1.0, max(0.0, (d_stay - 4.0 * L_body) / (3.0 * L_body)))
                        if _stay_dw > 0.0:
                            _sd, _sr = _soft_dir_loss(
                                evx_raw, evy_raw, svx_use, svy_use,
                                sx - e.end_x, sy - e.end_y, v0_use, L_body, e.n_real, int(sn_real),
                                wall_mode=(tangent is not None),
                            )
                            dir_term, rev_pen = _stay_dw * _sd, _stay_dw * _sr
                elif cfg.w_direction > 0 and (not cfg.stay_open_only or not wall_sliding):
                    t_sp = math.hypot(float(svx), float(svy))
                    if speed >= 2.2 and t_sp >= 2.2 and sn_real >= 3 and e.n_real >= 3:
                        cos_v = (vx * float(svx) + vy * float(svy)) / max(1e-6, math.hypot(vx, vy) * t_sp)
                        if (not wall_sliding) and cos_v < -0.35:
                            direct_ok = False
                        else:
                            dir_term = cfg.w_direction * 0.5 * (1.0 - max(-1.0, min(1.0, cos_v)))
                if direct_ok:
                    cost = (cfg.w_distance * d / max(denom_r, 1.0)
                            + cfg.w_area * (1.0 - math.sqrt(_ratio(e.end_area, sa)))
                            + cfg.w_intensity * (1.0 - _ratio(e.end_intensity, si))
                            + cfg.w_gap * (g - 1) / max(cfg.max_gap, 1)
                            + dir_term
                            + trans_loss
                            + speed_loss)
                    if cost < cand_gate:
                        direct_row = {"source_track_id": e.track_id, "target_track_id": int(sid),
                                      "source_end_frame": e.end_frame, "target_start_frame": int(sf),
                                      "gap_frames": g, "distance": d, "used_stationary": use_stay,
                                      "radius": R_eff, "cost": cost, "mode": "wall_tangent" if tangent is not None else "open"}
                        if cfg.soft_stitch:
                            direct_row["rev_penalty"] = rev_pen
                            direct_row["detour"] = detour
            if perim_row is not None and direct_row is not None:
                out.append(perim_row if perim_row["cost"] <= direct_row["cost"] else direct_row)
            elif perim_row is not None:
                out.append(perim_row)
            elif direct_row is not None:
                out.append(direct_row)
    cols = ["source_track_id", "target_track_id", "source_end_frame",
            "target_start_frame", "gap_frames", "distance",
            "used_stationary", "radius", "cost", "mode"]
    if cfg.soft_stitch:
        cols += ["rev_penalty", "detour"]
    return pd.DataFrame(out, columns=cols)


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


def _clean_tail_frame(g: pd.DataFrame) -> int:
    """Return the last clean real frame of a track, rolling back a short unstabilized non-mutual
    dying tail (<=8 weak points after a multi-frame gap dt>=2, or <=5 weak trailing points after
    the last mutual_match)."""
    fr = g.index.to_numpy(int)
    if len(fr) == 0:
        return -1
    if "match_stage" not in g.columns:
        return int(fr[-1])
    st = g["match_stage"].to_numpy(object)
    mm = np.flatnonzero(st == "mutual_match")
    if len(mm) == 0:
        return int(fr[-1])
    last_mm = int(mm[-1])
    tail_n = len(fr) - 1 - last_mm
    if tail_n == 0:
        return int(fr[-1])
    tail_f = fr[last_mm:]
    if (np.diff(tail_f) >= 2).any() and tail_n <= 8:
        g_idx = int(np.flatnonzero(np.diff(tail_f) >= 2)[0])
        return int(fr[last_mm + g_idx])
    if tail_n <= 5:
        return int(fr[last_mm])
    return int(fr[-1])


def _clean_head_frame(g: pd.DataFrame) -> int:
    """First non-reverse_track frame of a track (falls back to earliest frame)."""
    fr = g.index.to_numpy(int)
    if len(fr) == 0:
        return -1
    if "match_stage" not in g.columns:
        return int(fr[0])
    st = g["match_stage"].to_numpy(object)
    nr = np.flatnonzero(st != "reverse_track")
    return int(fr[int(nr[0])]) if len(nr) else int(fr[0])


def _vel_slice(g: pd.DataFrame, max_steps: int = 6, from_start: bool = True) -> tuple[float, float]:
    if len(g) < 2:
        return 0.0, 0.0
    sub = g.iloc[:max_steps + 1] if from_start else g.iloc[-(max_steps + 1):]
    f = sub.index.to_numpy(float)
    x = sub["x"].to_numpy(float)
    y = sub["y"].to_numpy(float)
    df = np.diff(f)
    ok = df > 0
    if not ok.any():
        return 0.0, 0.0
    return float(np.median(np.diff(x)[ok] / df[ok])), float(np.median(np.diff(y)[ok] / df[ok]))


def _soft_overlap_candidates(points: pd.DataFrame, frags: pd.DataFrame, flex: dict, cfg: StitchConfig,
                             wall: WallModel) -> pd.DataFrame:
    """Dimensionless velocity-extrapolated short-overlap & dying-tail rollback candidates (soft_stitch=True)."""
    real = points[points.point_type == REAL].sort_values(["track_id", "frame"])
    by_tid = {int(t): g.set_index("frame") for t, g in real.groupby("track_id", sort=False)}
    fr = frags.set_index("track_id")
    L = cfg.body_L if cfg.body_L > 0 else 6.2
    v0 = cfg.speed_v0 if cfg.speed_v0 > 0 else 6.56
    cand_gate = cfg.gate + 0.32
    clean_end = {tid: _clean_tail_frame(g) for tid, g in by_tid.items()}
    clean_start = {tid: _clean_head_frame(g) for tid, g in by_tid.items()}
    tids_all = list(fr.index)
    t_sf_arr = np.array([int(fr.at[t, "start_frame"]) for t in tids_all], dtype=int)
    t_csf_arr = np.array([clean_start.get(int(t), int(fr.at[t, "start_frame"])) for t in tids_all], dtype=int)
    t_ef_arr = np.array([int(fr.at[t, "end_frame"]) for t in tids_all], dtype=int)
    out = []
    for sid, ov in (flex or {}).items():
        sid = int(sid)
        if sid not in fr.index or sid not in by_tid:
            continue
        sg = by_tid[sid]
        ef = int(fr.at[sid, "end_frame"])
        s_cln = clean_end.get(sid, ef)
        has_dying_tail = s_cln < ef
        ov_win = max(int(ov), 25)
        # Candidate targets: either raw start overlaps source end within ov_win, OR source has a
        # dying tail whose rollback opens a clean short gap to target within 15 frames.
        hi_sf = ef + (15 if has_dying_tail else 0)
        mask = (t_sf_arr >= s_cln - ov_win) & (t_sf_arr <= hi_sf) & (t_ef_arr > ef)
        for idx in np.flatnonzero(mask):
            tid = int(tids_all[idx])
            if tid == sid or tid not in by_tid:
                continue
            tg = by_tid[tid]
            t_sf = int(t_sf_arr[idx])
            t_csf = int(t_csf_arr[idx])
            # Only handle cases standard candidate_links did NOT cover cleanly (overlap or dying-tail rollback)
            if (not has_dying_tail) and t_sf > ef:
                continue
            # Choose clean handoff frame f_cut on source:
            # if target's non-reverse start is strictly after source's clean end, strip dying tail & reverse overlap;
            # else hand off at source's clean end (or raw end if no dying tail).
            if t_csf > s_cln:
                f_cut = s_cln
            else:
                f_cut = s_cln if has_dying_tail else ef
            if f_cut not in sg.index:
                continue
            # First frame of target strictly after f_cut (prefer non-reverse point when reverse head overlapped)
            t_after = tg.index[tg.index > f_cut]
            if len(t_after) == 0:
                continue
            j = int(t_after[0])
            k = j - f_cut
            if k <= 0 or k > 20:
                continue
            # Require target to meaningfully continue after handoff
            if int(tg.index[-1]) - j < 2:
                continue
            # Compute clean velocities on source (up to f_cut) and target (from j onward)
            sg_pre = sg.loc[:f_cut]
            tg_post = tg.loc[j:]
            evx, evy = _vel_slice(sg_pre, cfg.velocity_points, from_start=False)
            svx, svy = _vel_slice(tg_post, cfg.velocity_points, from_start=True)
            esp, ssp = math.hypot(evx, evy), math.hypot(svx, svy)
            v_eff = max(esp, ssp, v0)
            # If non-reverse real points of source and target STILL overlap <= f_cut, verify proximity
            if t_csf <= f_cut:
                tg_nr = tg.loc[t_csf:f_cut]
                com = sg_pre.index.intersection(tg_nr.index)
                if len(com):
                    med_ov = float(np.median(np.hypot(
                        sg_pre.loc[com, "x"].to_numpy(float) - tg_nr.loc[com, "x"].to_numpy(float),
                        sg_pre.loc[com, "y"].to_numpy(float) - tg_nr.loc[com, "y"].to_numpy(float),
                    )))
                    if med_ov > max(4.5 * L, 1.8 * v_eff):
                        continue
            ex, ey = float(sg.at[f_cut, "x"]), float(sg.at[f_cut, "y"])
            qx, qy = float(tg.at[j, "x"]), float(tg.at[j, "y"])
            dx, dy = qx - ex, qy - ey
            d_raw = math.hypot(dx, dy)
            detour = 0.0
            if cfg.crossing_check:
                detour = max(0.0, _path_len(wall, cfg, ex, ey, qx, qy) - d_raw)
            d_stay = d_raw + detour
            # Own-speed plausibility
            if d_stay > max(6.0 * L, 2.5 * v_eff * k + 3.0 * L):
                continue
            # Velocity + midpoint prediction across k frames
            px, py = ex + evx * k, ey + evy * k
            pred_vx, pred_vy = evx, evy
            d_pred = math.hypot(qx - px, qy - py) + detour
            v_lo = 0.15 * v0
            if (esp >= v_lo or ssp >= v_lo) and ((esp < v_lo or ssp < v_lo) or (evx * svx + evy * svy) > 0.25 * esp * ssp):
                mvx, mvy = 0.5 * (evx + svx), 0.5 * (evy + svy)
                if dx * mvx + dy * mvy >= 0.0:
                    d_mid = math.hypot(qx - (ex + mvx * k), qy - (ey + mvy * k)) + detour
                    if d_mid < d_pred:
                        d_pred = d_mid
                        px, py = ex + mvx * k, ey + mvy * k
                        pred_vx, pred_vy = mvx, mvy
            R_pred = min(max(cfg.max_radius, cfg.max_radius_wall, 15.0 * L),
                         max(cfg.base_radius, 3.0 * L + 1.0 * v_eff) + 0.65 * v_eff * (k - 1))
            d_use = min(d_pred, d_stay)
            if d_use > R_pred:
                continue
            use_stay = d_stay < d_pred
            dir_term, rev_pen = _soft_dir_loss(
                evx, evy, svx, svy, dx, dy, v0, L, len(sg_pre), len(tg_post), wall_mode=False,
            )
            # Strict direction guard on overlaps (avoid merging crossing/opposite worms!)
            if rev_pen > 0.18:
                continue
            trans_loss = 0.0
            if not use_stay:
                psp = math.hypot(pred_vx, pred_vy)
                if psp > 1e-6:
                    perp = abs((qx - px) * (pred_vy / psp) - (qy - py) * (pred_vx / psp))
                    sigma_p = max(2.5 * L, 1.5 * L + 0.5 * v_eff * math.sqrt(k))
                    r_p = perp / max(sigma_p, 1.0)
                    trans_loss = (psp / (psp + 0.4 * v0)) * (0.08 * r_p * r_p + 0.22 * max(0.0, r_p - 1.0) ** 2)
            e_area = float(np.median(sg_pre["local_detection_area"].to_numpy(float)[-cfg.appearance_points:]))
            e_int = float(np.median(sg_pre["local_detection_median_intensity"].to_numpy(float)[-cfg.appearance_points:]))
            t_area = float(np.median(tg_post["local_detection_area"].to_numpy(float)[:cfg.appearance_points]))
            t_int = float(np.median(tg_post["local_detection_median_intensity"].to_numpy(float)[:cfg.appearance_points]))
            denom_r = max(cfg.base_radius, 3.0 * L + 0.8 * v_eff) + 0.55 * v_eff * min(k - 1, 6)
            speed_loss = _own_speed_loss(d_stay, k, esp, ssp, len(sg_pre), len(tg_post), v0, L)
            cost = (cfg.w_distance * d_use / max(denom_r, 1.0)
                    + cfg.w_area * (1.0 - math.sqrt(_ratio(e_area, t_area)))
                    + cfg.w_intensity * (1.0 - _ratio(e_int, t_int))
                    + cfg.w_gap * (k - 1) / max(cfg.max_gap, 1)
                    + dir_term
                    + trans_loss
                    + speed_loss)
            if cost < cand_gate:
                out.append({
                    "source_track_id": sid, "target_track_id": tid,
                    "source_end_frame": int(f_cut), "target_start_frame": int(j),
                    "gap_frames": int(k), "distance": float(d_use), "used_stationary": bool(use_stay),
                    "radius": float(R_pred), "cost": float(cost), "mode": "flex_overlap",
                    "target_first_frame": int(t_sf), "rev_penalty": float(rev_pen), "detour": float(detour),
                })
    return pd.DataFrame(out)


def flexible_candidates(points: pd.DataFrame, frags: pd.DataFrame, flex: dict, cfg: StitchConfig,
                        wall: WallModel | None = None, max_join_lag: int = 3) -> pd.DataFrame:
    """Strategy 2b: for a ghost-trimmed source, do not require "disappear, then appear".
    A target that started up to flex[source] frames BEFORE the source's end may take over:
    compare the source's end with the target's position 1..max_join_lag frames after that end."""
    wall = wall or WallModel(None, None)
    if cfg.soft_stitch:
        return _soft_overlap_candidates(points, frags, flex, cfg, wall)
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


def _apply_sparsity_gate(points: pd.DataFrame, frags: pd.DataFrame, cands: pd.DataFrame, cfg: StitchConfig) -> pd.DataFrame:
    """Particle-conservation sparsity acceptance for soft_stitch: unbroken passing tracks are already
    accounted for and do NOT create identity ambiguity. Only competing unmatched endpoints (n_comp)
    reduce the uniqueness bonus; 1-in-1-out pairs keep the full credit even in dense traffic."""
    if cands.empty:
        return cands
    L = cfg.body_L if cfg.body_L > 0 else 6.2
    src_deg = cands.groupby("source_track_id")["target_track_id"].nunique().to_dict()
    tgt_deg = cands.groupby("target_track_id")["source_track_id"].nunique().to_dict()
    raw_costs, eff_costs, bonuses, n_comps = [], [], [], []
    for r in cands.itertuples(index=False):
        sid, tid = int(r.source_track_id), int(r.target_track_id)
        nc = max(0, src_deg.get(sid, 1) - 1) + max(0, tgt_deg.get(tid, 1) - 1)
        rev_pen = float(getattr(r, "rev_penalty", 0.0))
        if not math.isfinite(rev_pen):
            rev_pen = 0.0
        detour = float(getattr(r, "detour", 0.0))
        if not math.isfinite(detour):
            detour = 0.0
        rev_factor = max(0.0, 1.0 - rev_pen / 0.15)
        detour_ok = detour <= 0.5 * L
        if detour_ok and rev_factor > 0.0:
            bonus = 0.32 * rev_factor / (1.0 + nc)
        else:
            bonus = 0.0
        rc = float(r.cost)
        ec = rc - bonus
        raw_costs.append(rc)
        eff_costs.append(ec)
        bonuses.append(bonus)
        n_comps.append(nc)
    out = cands.copy()
    out["raw_cost"] = raw_costs
    out["sparsity_bonus"] = bonuses
    out["n_comp"] = n_comps
    out["cost"] = eff_costs
    return out[out["cost"] < cfg.gate].reset_index(drop=True)


def _solve_links_with_margin(cands: pd.DataFrame, cfg: StitchConfig) -> pd.DataFrame:
    """Global Hungarian joint assignment with exact bipartite connected-component swap-margin audit.
    - Conserved 1-in-1-out pairs (no competing real endpoints): joint_margin = inf (always accepted).
    - Multi-in-multi-out pairs: solve 2nd-best joint assignment in the connected component with the
      chosen edge forbidden. Only when another real competing edge steps in with near-equal total
      cost (swap margin < 0.08, excluding multi-frame reverse_tail_handoff) is the link flagged as
      an ambiguous swap:
        * strong_stitch=False (strict identity mode): reject ambiguous near-tie swaps.
        * strong_stitch=True (strong stitch mode): keep globally optimal pairing and tag margin."""
    if cands.empty:
        return cands
    src = sorted(cands["source_track_id"].unique())
    dst = sorted(cands["target_track_id"].unique())
    si = {t: i for i, t in enumerate(src)}
    di = {t: i for i, t in enumerate(dst)}
    n_s, n_d = len(src), len(dst)
    big = 1e6
    cost = np.full((n_s, n_d + n_s), big)
    for r in range(n_s):
        cost[r, n_d + r] = cfg.gate
    lookup = {}
    adj_s = [[] for _ in range(n_s)]
    adj_d = [[] for _ in range(n_d)]
    for k, row in cands.iterrows():
        r, c = si[row.source_track_id], di[row.target_track_id]
        if row.cost < cost[r, c]:
            if cost[r, c] >= big:
                adj_s[r].append(c)
                adj_d[c].append(r)
            cost[r, c] = row.cost
            lookup[(r, c)] = k
    rows, cols = linear_sum_assignment(cost)
    chosen_rc = [(r, c, lookup[(r, c)]) for r, c in zip(rows, cols) if c < n_d and (r, c) in lookup]
    if not chosen_rc:
        return cands.iloc[0:0].copy()

    # Build bipartite connected components on real edges
    comp_s = [-1] * n_s
    comp_d = [-1] * n_d
    components = []
    for r0 in range(n_s):
        if comp_s[r0] != -1 or not adj_s[r0]:
            continue
        cid = len(components)
        rs_c, ds_c = [], []
        q_s, q_d = [r0], []
        comp_s[r0] = cid
        while q_s or q_d:
            while q_s:
                u = q_s.pop()
                rs_c.append(u)
                for v in adj_s[u]:
                    if comp_d[v] == -1:
                        comp_d[v] = cid
                        q_d.append(v)
            while q_d:
                v = q_d.pop()
                ds_c.append(v)
                for u in adj_d[v]:
                    if comp_s[u] == -1:
                        comp_s[u] = cid
                        q_s.append(u)
        components.append((rs_c, ds_c))

    # Precompute optimal component cost for each component
    comp_sub = {}
    for cid, (rs_c, ds_c) in enumerate(components):
        if len(rs_c) <= 1 and len(ds_c) <= 1:
            continue
        ns_c, nd_c = len(rs_c), len(ds_c)
        sub = np.full((ns_c, nd_c + ns_c), big)
        for i, r in enumerate(rs_c):
            sub[i, nd_c + i] = cfg.gate
            for j, c in enumerate(ds_c):
                if cost[r, c] < big:
                    sub[i, j] = cost[r, c]
        rr, cc = linear_sum_assignment(sub)
        opt_c = float(sub[rr, cc].sum())
        r_map = {r: i for i, r in enumerate(rs_c)}
        c_map = {c: j for j, c in enumerate(ds_c)}
        comp_sub[cid] = (sub, opt_c, r_map, c_map, nd_c)

    keep_idx, margins, amb_flags = [], [], []
    MARGIN_MIN = 0.08
    for r, c, k in chosen_rc:
        cid = comp_s[r]
        mode = str(cands.at[k, "mode"]) if "mode" in cands.columns else ""
        if cid not in comp_sub or (len(adj_s[r]) <= 1 and len(adj_d[c]) <= 1):
            margin = math.inf
            is_amb = False
        else:
            sub, opt_c, r_map, c_map, nd_c = comp_sub[cid]
            ri, cj = r_map[r], c_map[c]
            saved = sub[ri, cj]
            sub[ri, cj] = big
            ar, ac = linear_sum_assignment(sub)
            alt_c = float(sub[ar, ac].sum())
            sub[ri, cj] = saved
            # Check if a REAL competing edge stepped in for either r or c
            r_took_real = int(ac[ri]) < nd_c
            c_taken_by_real = any(int(c_val) == cj for c_val in ac)
            if not (r_took_real or c_taken_by_real):
                margin = math.inf
                is_amb = False
            else:
                margin = max(0.0, alt_c - opt_c)
                is_amb = (margin < MARGIN_MIN) and (mode != "reverse_tail_handoff")
        if cfg.strong_stitch or (not is_amb):
            keep_idx.append(k)
            margins.append(margin)
            amb_flags.append(is_amb)

    if not keep_idx:
        return cands.iloc[0:0].copy()
    res = cands.loc[keep_idx].copy()
    res["joint_margin"] = margins
    res["is_ambiguous_swap"] = amb_flags
    return res.sort_values("target_start_frame").reset_index(drop=True)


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
        for row in links[links["mode"].isin(["flex_overlap", "reverse_tail_handoff"])].itertuples(index=False):
            # Keep source up through its clean handoff frame (dropping any dying tail > source_end_frame)
            # and drop target's overlapping head points before target_start_frame.
            out = out[~((out.track_id == row.source_track_id) & (out.frame > row.source_end_frame))]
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
           forced: pd.DataFrame | None = None, flex: dict | None = None,
           extra_cands: pd.DataFrame | None = None):
    """forced: links decided elsewhere (e.g. backward-seed endpoint joins); applied as is,
    and their ends / starts are removed from the candidate pool.
    flex: {source_track_id: max_overlap_frames} for ghost-trimmed sources (no strict end-before-start).
    extra_cands: optional pre-scored candidate links (e.g. reverse near-tail multi-frame handoffs)
    that compete fairly in Hungarian global assignment."""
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
    if extra_cands is not None and not extra_cands.empty:
        cands = pd.concat([cands, extra_cands], ignore_index=True)
    if cfg.occupancy_px > 0 and not cands.empty:
        cands = _occupancy_filter(points, frags, cands, cfg)
    if forced is not None and not forced.empty:
        cands = cands[~cands.source_track_id.isin(forced.source_track_id)
                      & ~cands.target_track_id.isin(forced.target_track_id)]
    if cfg.soft_stitch and not cands.empty:
        cands = _apply_sparsity_gate(points, frags, cands, cfg)
    links = _solve_links_with_margin(cands, cfg) if cfg.soft_stitch else solve_links(cands, cfg)
    if forced is not None and not forced.empty:
        forced_aug = forced.assign(forced=True)
        if cfg.soft_stitch:
            forced_aug = forced_aug.assign(joint_margin=math.inf, is_ambiguous_swap=False)
        links = pd.concat([forced_aug, links.assign(forced=False)], ignore_index=True)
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
    return merged, {"fragments": frags, "candidates": cands, "links": links, "dup_resolved": n_resolved}
