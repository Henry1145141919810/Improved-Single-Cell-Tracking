"""事件前状态注入与局部检测缓存工具：把已跑好的全长事件前轨迹状态直接传入 run_tracking，秒级验证单个事件。"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import run_accurate_tracking_160_withsc as legacy
from overlap_mask_match_v70 import MaskBlob
from recursive_split import RecursiveSplitConfig
from tracker_core import TrackerConfig, _frame_cands, mem_update, _mem_init


def _make_approx_blob(x: float, y: float, area: float, bright: float, source: str = "detector") -> MaskBlob:
    r = max(2, int(round(math.sqrt(max(area, 4.0) / math.pi))))
    d = 2 * r + 1
    yy, xx = np.ogrid[:d, :d]
    mask = ((xx - r) ** 2 + (yy - r) ** 2 <= r * r).astype(np.uint8)
    b = MaskBlob(
        x=float(x),
        y=float(y),
        area=int(max(1, round(area))),
        brightness=float(bright),
        orientation_x=1.0,
        orientation_y=0.0,
        aspect_ratio=2.5,
        needs_split=False,
        x0=int(round(x)) - r,
        y0=int(round(y)) - r,
        mask=mask,
    )
    b.source = source
    return b


def get_cached_window_cands(
    frame_paths: list[Path],
    start_abs: int,
    n_frames: int,
    detector_cfg,
    cfg: TrackerConfig,
    roi: np.ndarray,
    wall: np.ndarray,
    cache_dir: Path,
) -> dict[int, bytes]:
    """按帧缓存窗口内与轨迹状态无关的全帧检测候选 _frame_cands，改匹配/回溯时零重复检测。"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    det_cfg = replace(detector_cfg, **cfg.det_raw) if cfg.det_raw else detector_cfg
    rs_cfg = RecursiveSplitConfig(**cfg.recursive_split) if cfg.detector_recursive == "on" else None
    sig_str = repr((det_cfg, rs_cfg, cfg.contrast_factor, cfg.detector_recursive, cfg.rs_piece_gate,
                    cfg.rs_piece_min_area, cfg.rs_min_raw_area, cfg.fiber_reject, cfg.split_area,
                    cfg.merge_split, cfg.canny_trigger))
    sig = hashlib.md5(sig_str.encode("utf-8")).hexdigest()[:12]
    sub_dir = cache_dir / f"cands_{sig}"
    sub_dir.mkdir(parents=True, exist_ok=True)

    out: dict[int, bytes] = {}
    for rel_f in range(n_frames):
        abs_f = start_abs + rel_f
        fp = sub_dir / f"f{abs_f:04d}.pkl"
        if fp.exists():
            out[rel_f] = fp.read_bytes()
        else:
            raw = cv2.imread(str(frame_paths[abs_f]), cv2.IMREAD_GRAYSCALE)
            enh = cv2.multiply(raw, cfg.contrast_factor)
            _, cands, rs_rep, rows = _frame_cands(raw, enh, rel_f, det_cfg, rs_cfg, cfg, roi, wall)
            # Store rows with relative frame normalized on load
            data = pickle.dumps((cands, rs_rep, rows), protocol=pickle.HIGHEST_PROTOCOL)
            fp.write_bytes(data)
            out[rel_f] = data
    return out


def build_injected_state(
    online_df: pd.DataFrame,
    os_log_df: pd.DataFrame | None,
    frame_paths: list[Path],
    start_abs: int,
    n_frames: int,
    detector_cfg,
    cfg: TrackerConfig,
    roi: np.ndarray,
    wall: np.ndarray,
    cache_dir: Path,
    hist_len: int = 65,
) -> dict:
    """从已跑好的全长 online_points.csv.gz 构建 start_abs 帧开跑前的精确在线状态。
    所有历史帧号平移为 rel_f = abs_f - start_abs (< 0)，使得窗口内 f_idx=0..n-1 的时间差与全长完全一致。
    """
    legacy.SEARCH_BASE = float(cfg.search_base_radius)
    wall_dt = cv2.distanceTransform(1 - (wall == 255).astype(np.uint8), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours((roi > 0).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    contour_pts = [c[:, 0, :].astype(np.float64) for c in contours if len(c) > 50]

    # Preload real blobs on start_abs - 1 (and start_abs - 2) so last_blob has exact mask/orientation/aspect!
    recent_cands: dict[int, list[MaskBlob]] = {}
    if start_abs >= 1:
        pre_s = max(0, start_abs - 3)
        pre_n = start_abs - pre_s
        pre_pk = get_cached_window_cands(frame_paths, pre_s, pre_n, detector_cfg, cfg, roi, wall, cache_dir)
        for k_rel, bbytes in pre_pk.items():
            cands_, _, _ = pickle.loads(bbytes)
            recent_cands[pre_s + k_rel] = cands_

    def _match_real_blob(abs_f: int, x: float, y: float, area: float, bright: float, stage: str) -> MaskBlob:
        src = "pos_split" if "pos_split" in str(stage) else ("dynamic" if "dynamic" in str(stage) else "detector")
        if abs_f in recent_cands:
            near = [(math.hypot(b.x - x, b.y - y), b) for b in recent_cands[abs_f]]
            if near:
                d_min, b_best = min(near, key=lambda z: z[0])
                if d_min <= 2.5:
                    return b_best
        return _make_approx_blob(x, y, area, bright, source=src)

    # Identify tracks that are still alive entering start_abs:
    # A track is alive entering start_abs iff it has a row at start_abs - 1 AND was not retired at the end of start_abs - 1
    # (i.e. either it has rows at >= start_abs in the full run, OR its missed count at start_abs - 1 < cfg.max_missed_frames).
    alive_at_prev = set(online_df.loc[online_df.frame == start_abs - 1, "track_id"].astype(int))
    alive_at_curr = set(online_df.loc[online_df.frame >= start_abs, "track_id"].astype(int))
    keep_tids = sorted(alive_at_prev & alive_at_curr) if start_abs > 0 else []

    max_born_before = int(online_df.loc[online_df.frame < start_abs, "track_id"].max()) if (online_df.frame < start_abs).any() else -1
    next_id = max(max_born_before + 1, (max(keep_tids) + 1) if keep_tids else 0)

    sub_hist = online_df[online_df.track_id.isin(keep_tids) & (online_df.frame < start_abs) & (online_df.frame >= start_abs - hist_len)]
    active: dict[int, legacy.AccurateTrack] = {}

    for tid, g in sub_hist.groupby("track_id", sort=True):
        tid = int(tid)
        g = g.sort_values("frame")
        real_rows = g[g.point_type == "local_detection"]
        if real_rows.empty:
            continue
        first_real_idx = real_rows.index[0]
        g = g.loc[first_real_idx:]  # start from a real point
        rows = list(g.itertuples(index=False))
        r0 = rows[0]
        rel0 = int(r0.frame) - start_abs
        b0 = _match_real_blob(int(r0.frame), float(r0.x), float(r0.y),
                              float(r0.local_detection_area), float(r0.local_detection_median_intensity), str(r0.match_stage))
        t = legacy.AccurateTrack(tid, rel0, b0, stage=str(r0.match_stage))
        t.points[-1]["match_cost"] = float(r0.match_cost) if pd.notna(r0.match_cost) else 0.0
        if cfg.memory_ref or cfg.memory_sim:
            _mem_init(t)

        for r in rows[1:]:
            rel_f = int(r.frame) - start_abs
            t.prev_vx, t.prev_vy = t.vx, t.vy
            t.prev_real_x, t.prev_real_y, t.prev_real_frame = t.last_real_x, t.last_real_y, t.last_real_frame
            st_str = str(r.match_stage)
            if r.point_type == "local_detection":
                b = _match_real_blob(int(r.frame), float(r.x), float(r.y),
                                     float(r.local_detection_area), float(r.local_detection_median_intensity), st_str)
                frz = (t.vx, t.vy, list(t.velocity_history)) if (cfg.split_freeze_velocity and st_str.startswith("pos_split")) else None
                vel_stage = "hungarian_match" if (st_str in ("mutual_match", "backtrack_free", "fast_reacquire") and cfg.mutual_velocity_fix) else st_str
                cost_val = float(r.match_cost) if pd.notna(r.match_cost) else 0.0
                t.add_point(rel_f, float(r.x), float(r.y), float(r.local_detection_area),
                            float(r.local_detection_median_intensity), vel_stage, cost_val, blob=b)
                t.points[-1]["match_stage"] = st_str
                if frz is not None:
                    t.vx, t.vy, t.velocity_history = frz
                if (cfg.memory_ref or cfg.memory_sim) and not (cfg.overlap_mem_skip and st_str.startswith("pos_split")):
                    mem_update(t, b, cfg)
            else:
                t.hold_or_extrapolate_step(rel_f, wall_dt, contour_pts, st_str)
                t.private_x, t.private_y = float(r.x), float(r.y)
                t.points[-1]["x"], t.points[-1]["y"] = float(r.x), float(r.y)
        active[tid] = t

    # Build dim_seed 2-frame history (start_abs - 2, start_abs - 1)
    dim_hist = []
    det_cfg = replace(detector_cfg, **cfg.det_raw) if cfg.det_raw else detector_cfg
    for af in (start_abs - 2, start_abs - 1):
        if af < 0:
            continue
        raw = cv2.imread(str(frame_paths[af]), cv2.IMREAD_GRAYSCALE)
        enh = cv2.multiply(raw, cfg.contrast_factor)
        n_cc, lab, st, cen = cv2.connectedComponentsWithStats((enh >= det_cfg.candidate_intensity).astype(np.uint8), connectivity=8)
        vis = []
        for l_i in range(1, n_cc):
            a_i = st[l_i, cv2.CC_STAT_AREA]
            if a_i < cfg.dim_area[0] or a_i > 4 * cfg.dim_area[1]:
                continue
            X0, Y0, W_, H_ = st[l_i, :4]
            v = enh[Y0:Y0 + H_, X0:X0 + W_][lab[Y0:Y0 + H_, X0:X0 + W_] == l_i]
            if float(np.median(v[v >= np.percentile(v, 90)])) < cfg.dim_top10:
                continue
            vis.append((float(cen[l_i][0]), float(cen[l_i][1])))
        dim_hist.append(np.array(vis).reshape(-1, 2))

    # Recent overlap_split_log rows shifted to relative frames
    os_rows = []
    if os_log_df is not None and not os_log_df.empty:
        sub_os = os_log_df[(os_log_df.frame >= start_abs - hist_len) & (os_log_df.frame < start_abs)].copy()
        if not sub_os.empty:
            sub_os["frame"] = sub_os["frame"].astype(int) - start_abs
            os_rows = sub_os.to_dict("records")

    cands_by_f = get_cached_window_cands(frame_paths, start_abs, n_frames, detector_cfg, cfg, roi, wall, cache_dir)
    # Fix rows frame index inside cached cands_by_f
    fixed_cands = {}
    for rel_f, pk_bytes in cands_by_f.items():
        cands_, rep_, rows_ = pickle.loads(pk_bytes)
        for r_ in rows_:
            r_["frame"] = rel_f
        fixed_cands[rel_f] = pickle.dumps((cands_, rep_, rows_), protocol=pickle.HIGHEST_PROTOCOL)

    return {
        "active": active,
        "next_id": next_id,
        "dim_hist": dim_hist,
        "os_log": os_rows,
        "cands_by_f": fixed_cands,
    }
