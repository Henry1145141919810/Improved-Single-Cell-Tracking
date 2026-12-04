"""自适应跨帧偶极子（Dipole）局部补检：复用第二版 dipole_tracking.py 的 detect_dipoles 正负极配对，
仅在孤立活跃轨迹（远离其他轨迹交汇区 >=28 px）失配时于原图局部窗口补检。

物理约束：
1. 避开重合与慢速区：如 V2 经验所示，偶极子不擅长多虫重合与静止虫；若 28 px 内存在任何其他活跃轨迹（含外推中），立即退让。
2. 自适应跨步 f_ref = t - k (2 <= k <= 6)，使预测位移 >= 14 px（跨开虫体避免高帧率头尾自消），静止亮纤维 100% 抵消。
3. 必须由 detect_dipoles 全局配对产出同一条 DipoleObservation：离开极贴合 f_ref 历史真点，到达极贴合当前预测，
   且偶极子自身位移方向与轨迹运动方向高度一致（cos >= 0.82），彻底杜绝反向交汇邻虫串号。
"""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from dipole_tracking import DipoleConfig, detect_dipoles
from overlap_mask_match_v70 import MaskBlob, mask_orientation


_BASE_DIPOLE_CFG = DipoleConfig(
    object_is_bright=True,
    diff_threshold=4.5,
    normalize_global_brightness=True,
    min_lobe_area=10,
    max_lobe_area=600,
    max_lobes_per_sign=40,
    min_pair_distance=8.0,
    max_pair_distance=52.0,
    min_area_similarity=0.25,
    min_mass_similarity=0.20,
    distance_weight=0.65,
    area_weight=0.10,
    mass_weight=0.25,
    shape_weight=0.0,
    min_pair_confidence=0.35,
    observation_merge_distance=6.0,
)


def find_dipole_continuation(
    track,
    f_idx: int,
    pred_x: float,
    pred_y: float,
    radius: float,
    read_raw,
    roi: np.ndarray,
    wall_dt: np.ndarray,
    taken_xy: list[tuple[float, float]],
    iso_px: float = 15.0,
    contrast_factor: float = 2.0,
    crowd_xy: list[tuple[float, float]] | None = None,
) -> tuple[MaskBlob, int, float] | None:
    """若孤立运动轨迹在原图跨步差中形成严格配对且自对准的偶极子，返回 (MaskBlob, stride_k, step_cost)。"""
    if read_raw is None or f_idx < 2:
        return None
    if getattr(track, "_probation", False) or getattr(track, "riding", False):
        return None
    if track.missed > 2:
        return None
    H, W = roi.shape[:2]
    pxi, pyi = min(W - 1, max(0, int(round(pred_x)))), min(H - 1, max(0, int(round(pred_y))))
    if wall_dt[pyi, pxi] <= 10.0 or roi[pyi, pxi] == 0:
        return None

    # 交汇/拥挤区完全退让：28 px 内有任何其他活跃轨迹预测或实测点，绝不启用偶极子补检
    if crowd_xy and any(math.hypot(pred_x - cx, pred_y - cy) < 28.0 for cx, cy in crowd_xy):
        return None

    real_pts = [p for p in track.points[-12:] if p.get("point_type") == "local_detection"]
    if len(real_pts) < 5:
        return None
    recent_vecs = [
        ((q2["x"] - q1["x"]) / max(1, q2["frame"] - q1["frame"]),
         (q2["y"] - q1["y"]) / max(1, q2["frame"] - q1["frame"]))
        for q1, q2 in zip(real_pts[-5:-1], real_pts[-4:])
        if 1 <= q2["frame"] - q1["frame"] <= 3
    ]
    if not recent_vecs:
        return None
    vx_m = float(np.median([v[0] for v in recent_vecs]))
    vy_m = float(np.median([v[1] for v in recent_vecs]))
    v_med = math.hypot(vx_m, vy_m)
    if v_med < 3.0:
        return None

    by_f = {int(p["frame"]): p for p in real_pts}
    p_ref = None
    for k in range(2, 7):
        cand_p = by_f.get(f_idx - k)
        if cand_p is None:
            continue
        disp = math.hypot(pred_x - cand_p["x"], pred_y - cand_p["y"])
        if 14.0 <= disp <= 48.0:
            p_ref = cand_p
            break
    if p_ref is None:
        return None

    f_ref = int(p_ref["frame"])
    rx, ry = float(p_ref["x"]), float(p_ref["y"])
    exp_dx, exp_dy = pred_x - rx, pred_y - ry
    exp_dist = math.hypot(exp_dx, exp_dy)
    if exp_dist < 12.0:
        return None

    try:
        im_cur = read_raw(f_idx)
        im_prv = read_raw(f_ref)
    except Exception:
        return None
    if im_cur is None or im_prv is None or im_cur.shape != im_prv.shape:
        return None

    mx, my = 0.5 * (rx + pred_x), 0.5 * (ry + pred_y)
    pad = int(max(46.0, 0.5 * exp_dist + 26.0))
    bx0, by0 = max(0, int(mx) - pad), max(0, int(my) - pad)
    bx1, by1 = min(W, int(mx) + pad + 1), min(H, int(my) + pad + 1)
    if bx1 - bx0 < 20 or by1 - by0 < 20:
        return None

    dcfg = replace(
        _BASE_DIPOLE_CFG,
        min_pair_distance=max(8.0, 0.55 * exp_dist),
        max_pair_distance=min(54.0, 1.50 * exp_dist + 4.0),
    )
    observations, diff, _, _ = detect_dipoles(
        im_prv[by0:by1, bx0:bx1], im_cur[by0:by1, bx0:bx1], f_idx, f_ref, dcfg
    )
    if not observations:
        return None

    gate_r = min(14.0, 0.75 * max(12.0, radius))
    min_clear = max(20.0, float(iso_px))
    dt_last = max(1, f_idx - int(track.last_real_frame))
    max_step_rate = min(16.0, max(9.0, 1.8 * v_med))

    valid = []
    for obs in observations:
        dep, arr = obs.departure, obs.arrival
        if dep.area < 10 or arr.area < 10 or dep.peak < 5.5 or arr.peak < 5.5:
            continue
        dx_ref = math.hypot(dep.x + bx0 - rx, dep.y + by0 - ry)
        if dx_ref > 6.5:
            continue
        ax, ay = float(arr.x + bx0), float(arr.y + by0)
        axi, ayi = int(round(ax)), int(round(ay))
        if not (0 <= axi < W and 0 <= ayi < H) or roi[ayi, axi] == 0 or wall_dt[ayi, axi] <= 8.0:
            continue
        d_pred = math.hypot(ax - pred_x, ay - pred_y)
        if d_pred > gate_r:
            continue
        step_last = math.hypot(ax - track.last_real_x, ay - track.last_real_y)
        if step_last / dt_last > max_step_rate:
            continue
        # 偶极子自身方向必须与轨迹自身运动方向强自对准（cos >= 0.82）
        cos_v = (obs.direction_x * vx_m + obs.direction_y * vy_m) / max(1e-6, v_med)
        if cos_v < 0.82:
            continue
        if not (0.60 * exp_dist <= obs.pair_distance <= 1.45 * exp_dist):
            continue
        if any(math.hypot(ax - tx, ay - ty) < min_clear for tx, ty in taken_xy):
            continue
        if crowd_xy and any(math.hypot(ax - cx, ay - cy) < 24.0 for cx, cy in crowd_xy):
            continue
        valid.append((d_pred, obs, ax, ay))

    if len(valid) != 1:
        return None

    d_pred, obs, ax, ay = valid[0]
    ab = obs.arrival
    lx0, ly0, lw, lh = ab.bbox_x, ab.bbox_y, ab.bbox_width, ab.bbox_height
    sub_diff = diff[ly0:ly0 + lh, lx0:lx0 + lw]
    cm = (sub_diff >= dcfg.diff_threshold).astype(np.uint8)
    if cm.sum() < 6:
        return None
    ox, oy, ar = mask_orientation(cm.astype(bool))
    pos_vals = sub_diff[cm > 0] * float(contrast_factor)
    br_enh = float(max(8.0, np.median(pos_vals)))
    blob = MaskBlob(
        x=ax,
        y=ay,
        area=int(ab.area),
        brightness=br_enh,
        orientation_x=ox,
        orientation_y=oy,
        aspect_ratio=ar,
        needs_split=False,
        x0=int(bx0 + lx0),
        y0=int(by0 + ly0),
        mask=cm,
    )
    blob.source = "dipole_cont"
    return blob, f_idx - f_ref, round(d_pred / max(radius, 1.0), 3)
