"""Strategy 2a: find "ghost" segments (a track that sits at the dynamic-threshold floor
with no variation) and cut the track back to where it first went dark.

A ghost run: >= min_run consecutive real points (of a track) whose brightness is
<= dark_level and whose brightness range (max - min) inside every window of
min_run points is <= flat_range.  These are points found only because the
continuation gate sank to its floor; the image there is noise or halo.

Trim start: walk back from the start of the ghost run while the brightness stays
<= near_level ("first time it got dark to around the threshold").  Everything
from the trim start to the end of the ghost run is removed (real and extrapolated
points).  If the track has more points after the ghost run, they become a new
track id (original_track_id keeps the old one) so stitching can reconnect them.

Returns (points, ghosts) where ghosts lists trimmed segments:
track_id, trim_start, ghost_start, ghost_end, removed_points, remainder_track_id.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

REAL = "local_detection"


@dataclass
class GhostConfig:
    min_run: int = 8
    dark_level: float = 8.0     # x2-enhanced scale; continuation gate floor is 6
    flat_range: float = 2.0
    near_level: float = 9.0
    # 11/18 switches (defaults = the original rule):
    # window_stat "max": every point of the window <= dark_level (original).
    #             "median": the window's median <= dark_level and its max <= window_max -> occasional brighter points
    #             (e.g. 10) no longer break a ghost run (track 87 in W1, frames 75-87).
    window_stat: str = "max"
    window_max: float = 10.0
    # area switch: a run is only cut when the median area of the dark stretch is <= area_max (None = off);
    # protects big, dim, out-of-focus real worms (e.g. track 165, area 106-155).
    area_max: float | None = None
    # 11/18 motion/speck rule (stronger ghost interception, with speed).  A window of min_run real points is
    # ALSO a ghost window when
    #   (random walk: direction persistence < mr_persist_max and speed CV > mr_cv_min) and (area <= mr_small_area or
    #    brightness <= mr_dim_bright)          -- ghosts hop between specks; real worms swim straight (persistence ~1)
    #   or (median area <= speck_area and median brightness <= speck_bright)   -- tiny specks whatever their sparkle
    # W2 check: catches 84% of hand-labelled false windows (brightness rule alone 38%), 0 of bright worm windows
    # (slow worms included).  Trim start then walks back over dark (<= near_level) OR small (<= walk_small_area) points.
    motion_rule: bool = False
    mr_persist_max: float = 0.5
    mr_cv_min: float = 0.35
    mr_small_area: float = 15.0
    mr_dim_bright: float = 12.0
    speck_area: float = 12.0
    speck_bright: float = 15.0
    walk_small_area: float = 15.0
    # 11/23 深夜 bug 修复（默认 0 = 关）：随机游走 / 碎点规则和往回剪用的"面积"是清理后面积（只有原始块的约 0.43 倍），
    # 切分子块的面积是模板帧的清理后面积，所以头亮的虫、贴着别的虫的虫会被当成小碎点剪掉（W1 剪掉的随机游走点里
    # 22-33% 下面是像虫的块）。> 0：这几条规则改看点下面的原始连通块（x2 后 >= 8）面积，窗口中位 >= 这个值就不是 ghost；
    # 往回剪的"小"要求清理后面积 <= walk_small_area 并且原始块面积 < 这个值（原始块只能让点免剪，不会多剪）。亮度平坦规则不变。需要 trim_ghosts(..., raw_fn=...)
    motion_raw_area: float = 0.0
    # 11/24 夜（思路：形状和速度方差大、天天乱跳的，速度为零且信号弱的，可以切掉；用窗口方差）。默认关。
    # 开了以后分两遍：第一遍就是原来的规则（结果和不开时完全一样），第二遍只用窗口方差在剩下的点上剪。
    # 窗口 = min_run 个真实点：
    #   乱跳：面积变异系数 > var_area_cv 且 速度变异系数 > var_sp_cv 且 直线度（净位移 / 路程）< var_straight
    #         （直线度挡住“质心在虫头虫尾之间跳、但整体在往前游”的亮虫：W2 轨道 28 / 27 直线度 0.93 / 0.84）
    #   不动且弱：速度中位 < still_speed 且 亮度中位 < still_bright
    # 第二遍不走原始块免剪、不看 area_max、不往回走：从第一个命中的点剪到最后一个命中的点。
    var_contact_guard: bool = False
    var_rule: bool = False
    var_area_cv: float = 0.35
    var_sp_cv: float = 0.5
    var_straight: float = 0.5
    still_speed: float = 1.5
    still_bright: float = 15.0
    var_only: bool = False      # 内部用：第二遍
    # 复合条件（单一条件容易误伤，要多个条件复合）：必须“下面没有自己的虫大小的块”（原始块中位 < var_raw_area，
    # 或者大多数帧 var_ride_px 内有别的轨道的真实点 = 骑在别人身上），再加上下面 5 条里至少 var_k 条：
    # 面积方差大、速度方差大、直线度低、亮度弱（< still_bright）、几乎不动（< still_speed）
    var_composite: bool = True
    var_raw_area: float = 40.0
    var_ride_px: float = 12.0
    var_det_area: float = 50.0      # 没块 还要求检测面积中位数也小（暗而散的真虫中心像素可能取不到 raw 连通块，但检测面积有 100+）
    var_ride_older: bool = True     # 两条骑在一起时只算后出生的那条在“骑”，老的那条不算（避免两条一起剪掉、把虫丢了）
    var_k: int = 3
    # 11/24 深夜 纯 bug 修复（默认关 = 原行为）：“骑”的判定有两处实现错误
    #   1. 种子逆向轨道在剪幽灵时 frame 列是各自的逆向时间 tau（= seed_frame - 绝对帧），原来按 frame 分组比较，
    #      等于拿不同绝对帧的点互相比。开了以后按绝对帧（有 seed_frame 列时 = seed_frame - frame）分组。
    #   2. “更早出生”原来用剪完后的轨道号算：老轨道被第一遍剪断后，剩余段算“新出生”。开了以后按原轨道（original_track_id）
    #      最早出现的时间算；逆向轨道在共同时钟（-绝对帧）上比，seed_frame 大的更老。
    var_ride_fix: bool = False
    # 11/26 t 快照（默认关）：方差剪前核查 clean up 前原图局部亮斑与慢虫步长——贴原图暗斑持续慢游的真暗虫免剪，单帧偏离错点单独剔除
    var_raw_spot_guard: bool = False
    var_peak_motion_guard: bool = False
    # 11/26 y 快照（默认关）：按 44 号第六节用去离群绝对差分取代百分比 CV（乱跳看像素绝对加速度与面积绝对差，不动看净位移与弱信号）
    var_abs_rule: bool = False
    var_abs_hop_step: float = 2.35
    var_abs_acc: float = 2.2
    var_abs_darea: float = 7.0
    # 11/27 修复（默认关）：平坦暗剪 orig 对持续高直线度定向游动的大暗虫段（如 195@#469..#486）豁免误剪，并限制往回倒退吞掉正常运动段
    orig_motion_guard: bool = False


GHOST_LOOSE = dict(window_stat="median", window_max=10.0, flat_range=4.0, near_level=10.0)   # catches more ghosts


def _motion_ghost(a, b, x, y, f, cfg) -> bool:
    ma, mb = np.median(a), np.median(b)
    if ma <= cfg.speck_area and mb <= cfg.speck_bright:
        return True
    if not (ma <= cfg.mr_small_area or mb <= cfg.mr_dim_bright):
        return False
    dx, dy = np.diff(x), np.diff(y); st = np.hypot(dx, dy); sp = st / np.maximum(1, np.diff(f))
    hd = np.arctan2(dy, dx); ok = (st[1:] >= 1) & (st[:-1] >= 1)
    pers = float(np.mean(np.cos(np.diff(hd))[ok])) if ok.any() else 1.0
    cv = float(np.std(sp) / max(0.3, np.mean(sp)))
    return pers < cfg.mr_persist_max and cv > cfg.mr_cv_min


def _var_ghost(a, b, x, y, f, cfg, ra=None, ride=None) -> bool:
    dx, dy = np.diff(x), np.diff(y)
    dt = np.maximum(1.0, np.diff(f))
    st = np.hypot(dx, dy); sp = st / dt
    straight = float(np.hypot(x[-1] - x[0], y[-1] - y[0]) / max(st.sum(), 1e-6))
    if cfg.var_abs_rule:
        sp_med = float(np.median(sp))
        b_med = float(np.median(b))
        a_med = float(np.median(a))
        ra_med = float(np.median(ra)) if ra is not None else None
        if cfg.var_composite:
            noblob = (ra_med is not None and ra_med < cfg.var_raw_area and a_med < cfg.var_det_area) or (
                ride is not None and np.mean(ride) > 0.5
            )
            if not noblob:
                return False
            # 具有充足自身原始块与检测面积支撑的慢虫（如 43号#22/#24前段途经邻虫），不因临时靠近邻轨误判为无块寄生
            if ra_med is not None and ra_med >= 2.0 * cfg.var_raw_area and a_med >= cfg.var_det_area and sp_med <= cfg.var_abs_hop_step:
                return False
        vx, vy = dx / dt, dy / dt
        acc = np.hypot(np.diff(vx), np.diff(vy))
        rob_acc = float(np.median(np.sort(acc)[:-1])) if len(acc) >= 3 else (float(np.median(acc)) if len(acc) else 0.0)
        da = np.abs(np.diff(a))
        rob_da = float(np.median(np.sort(da)[:-1])) if len(da) >= 3 else (float(np.median(da)) if len(da) else 0.0)
        net = float(np.hypot(x[-1] - x[0], y[-1] - y[0]))
        # 1) 不动且弱：几乎无净位移且亮度/面积均微弱（保护 #17 亮慢虫与 #23 有原图块支撑的慢真虫）
        if sp_med < cfg.still_speed and net < 6.0 and b_med <= 11.5 and a_med <= 16.0 and (ra_med is None or ra_med < 28.0):
            return True
        # 2) 乱跳 / 沿静止划痕跳动：步长达到跳动门槛，且像素绝对加速度、面积绝对跳变、低直线度/暗弱满足复合条件（不除以均值）；
        #    未骑在更老轨身上且连续逐帧高速匀速直游（sp_med >= 6.0, straight >= 0.95, rob_acc <= 0.38*sp_med）的真虫豁免误剪
        if sp_med >= cfg.var_abs_hop_step:
            is_riding = ride is not None and float(np.mean(ride)) > 0.5
            if (
                not is_riding
                and sp_med >= 6.0
                and straight >= 0.95
                and rob_acc <= 0.45 * sp_med
                and float(np.median(dt)) <= 1.5
            ):
                return False
            if straight >= 0.78 and rob_da <= cfg.var_abs_darea:
                return False
            signs = (
                int(rob_acc > cfg.var_abs_acc)
                + int(rob_da > cfg.var_abs_darea)
                + int(straight < cfg.var_straight or b_med < cfg.still_bright)
            )
            if signs >= 2:
                return True
            if b_med < cfg.still_bright and rob_acc > 1.45 and straight < 0.68:
                return True
        return False
    area_cv = float(np.std(a) / max(np.mean(a), 1.0)); sp_cv = float(np.std(sp) / max(np.mean(sp), 0.3))
    if cfg.var_composite:
        noblob = (ra is not None and np.median(ra) < cfg.var_raw_area and np.median(a) < cfg.var_det_area) or (ride is not None and np.mean(ride) > 0.5)
        if not noblob:
            return False
        k = int(area_cv > cfg.var_area_cv) + int(sp_cv > cfg.var_sp_cv) + int(straight < cfg.var_straight) + \
            int(np.median(b) < cfg.still_bright) + int(np.median(sp) < cfg.still_speed)
        return k >= cfg.var_k
    if np.median(sp) < cfg.still_speed and np.median(b) < cfg.still_bright:
        return True
    return area_cv > cfg.var_area_cv and sp_cv > cfg.var_sp_cv and straight < cfg.var_straight


def _raw_areas(real, raw_fn):
    """lazy raw-component area per real point (absolute = relative frame index; tau-space tracks carry seed_frame)"""
    fa = (real.seed_frame - real.frame).to_numpy(int) if "seed_frame" in real else real.frame.to_numpy(int)
    xs, ys = real.x.to_numpy(float), real.y.to_numpy(float)
    cache = {}
    def get(i):
        if i not in cache:
            cache[i] = float(raw_fn(int(fa[i]), xs[i], ys[i]))
        return cache[i]
    return get


def _raw_spot_peak(raw_img: np.ndarray, x: float, y: float, radius: float = 9.0, bg_patch: np.ndarray | None = None, min_snr_floor: float = 0.85) -> tuple[float, float] | None:
    """在 clean up 前原图局部寻找高于背景噪声的平滑亮峰（若提供时序背景 bg_patch 则先减除静止纤维/划痕），返回离 (x, y) 最近的峰中心。"""
    import cv2
    pad = int(radius) + 19
    x0, y0 = max(0, int(x - pad)), max(0, int(y - pad))
    x1, y1 = min(raw_img.shape[1], int(x + pad + 1)), min(raw_img.shape[0], int(y + pad + 1))
    patch = raw_img[y0:y1, x0:x1].astype(np.float32)
    if min(patch.shape, default=0) < 7:
        return None
    if bg_patch is not None and bg_patch.shape == patch.shape:
        diff = np.maximum(0.0, patch - bg_patch)
        sm = cv2.GaussianBlur(diff, (0, 0), 2.2)
        bg = float(np.median(sm))
        noise = max(0.15, 1.4826 * float(np.median(np.abs(sm - bg))))
        peaks = (sm >= cv2.dilate(sm, np.ones((7, 7), np.uint8))) & (sm >= bg + max(min_snr_floor, 3.0 * noise))
        min_disk_area = 12
        rel_thr = 0.38
    else:
        sm = cv2.GaussianBlur(patch, (0, 0), 2.5)
        bg = float(np.median(sm))
        noise = max(0.18, 1.4826 * float(np.median(np.abs(sm - bg))))
        peaks = (sm >= cv2.dilate(sm, np.ones((7, 7), np.uint8))) & (sm >= bg + max(1.0, 3.2 * noise))
        min_disk_area = 4
        rel_thr = 0.45
    cnt, _, _, centers = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))
    if cnt <= 1:
        return None
    best = 99.0
    peak = None
    yy, xx = np.ogrid[:patch.shape[0], :patch.shape[1]]
    for cx, cy in centers[1:]:
        if np.hypot(cx + x0 - x, cy + y0 - y) > radius + 3.0:
            continue
        strength = float(sm[round(cy), round(cx)] - bg)
        disk = ((xx - cx) ** 2 + (yy - cy) ** 2 <= 64) & (sm >= bg + max(0.42, rel_thr * strength))
        if int(disk.sum()) < min_disk_area:
            continue
        w = (sm - bg) * disk
        w_sum = float(w.sum())
        if w_sum <= 0:
            continue
        lx = x0 + float((xx * w).sum()) / w_sum
        ly = y0 + float((yy * w).sum()) / w_sum
        d = float(np.hypot(lx - x, ly - y))
        if d < best:
            best = d
            peak = (lx, ly)
    return peak


def _temporal_spot_peak(raw_img_fn, abs_f: int, x: float, y: float, radius: float = 9.0) -> tuple[float, float] | None:
    """利用前后帧（±9, ±18）25分位构建局部时序静态背景，彻底抹除静止纤维与固定反光，仅保留真实移动中的离焦暗虫峰。"""
    cur = raw_img_fn(int(abs_f))
    pad = int(radius) + 19
    x0, y0 = max(0, int(x - pad)), max(0, int(y - pad))
    x1, y1 = min(cur.shape[1], int(x + pad + 1)), min(cur.shape[0], int(y + pad + 1))
    patches = [cur[y0:y1, x0:x1].astype(np.float32)]
    for off in (-18, -9, 9, 18):
        fn_f = max(0, int(abs_f) + off)
        try:
            im = raw_img_fn(fn_f)
            if im is not None and im.shape == cur.shape:
                patches.append(im[y0:y1, x0:x1].astype(np.float32))
        except Exception:
            pass
    bg_p = np.percentile(np.stack(patches, axis=0), 25, axis=0) if len(patches) >= 3 else None
    return _raw_spot_peak(cur, x, y, radius=radius, bg_patch=bg_p)


def _temporal_spot_distance(raw_img_fn, frame: int, x: float, y: float, radius: float = 9.0) -> float:
    peak = _temporal_spot_peak(raw_img_fn, frame, x, y, radius)
    return float(np.hypot(peak[0] - x, peak[1] - y)) if peak is not None else 99.0


def find_ghost_runs(real: pd.DataFrame, cfg: GhostConfig, raw_fn=None, ride=None, evidence=None, deferred=None, raw_img_fn=None):
    """real: one track's real points sorted by frame -> list of (i0, i1) index ranges (inclusive)."""
    b = real.local_detection_median_intensity.to_numpy(float)
    n = len(b)
    good = np.zeros(n, bool)
    use_raw = cfg.motion_raw_area > 0 and raw_fn is not None
    ra = _raw_areas(real, raw_fn) if use_raw else None
    if cfg.motion_rule or cfg.orig_motion_guard:
        a_ = real.local_detection_area.to_numpy(float); x_ = real.x.to_numpy(float); y_ = real.y.to_numpy(float)
        f_ = real.frame.to_numpy(float)
    for i in range(0, n - cfg.min_run + 1):
        w = b[i:i + cfg.min_run]
        if cfg.window_stat == "median":
            dark = np.median(w) <= cfg.dark_level and w.max() <= cfg.window_max
        else:
            dark = w.max() <= cfg.dark_level
        if dark and w.max() - w.min() <= cfg.flat_range:
            if cfg.orig_motion_guard:
                W0 = cfg.min_run
                dx_o = np.diff(x_[i:i + W0]); dy_o = np.diff(y_[i:i + W0])
                dt_o = np.maximum(1.0, np.diff(f_[i:i + W0]))
                st_o = np.hypot(dx_o, dy_o)
                net_o = float(np.hypot(x_[i + W0 - 1] - x_[i], y_[i + W0 - 1] - y_[i]))
                str_o = net_o / max(float(st_o.sum()), 1e-6)
                med_ao = float(np.median(a_[i:i + W0]))
                if (
                    net_o >= 18.0
                    and str_o >= 0.78
                    and med_ao >= 32.0
                    and float(dt_o.max()) <= 4.0
                    and (ra is None or np.median([ra(k) for k in range(i, i + W0)]) >= 35.0)
                ):
                    continue
            good[i:i + cfg.min_run] = True
        elif cfg.motion_rule and _motion_ghost(a_[i:i + cfg.min_run], w, x_[i:i + cfg.min_run], y_[i:i + cfg.min_run],
                                               f_[i:i + cfg.min_run], cfg):
            if use_raw and np.median([ra(k) for k in range(i, i + cfg.min_run)]) >= cfg.motion_raw_area:
                continue                      # a worm-sized raw component under the points: not a speck / hop
            good[i:i + cfg.min_run] = True
    if cfg.var_only:          # 第二遍：只看窗口方差
        good[:] = False
        if n >= cfg.min_run:
            a_ = real.local_detection_area.to_numpy(float); x_ = real.x.to_numpy(float); y_ = real.y.to_numpy(float)
            f_ = real.frame.to_numpy(float); W = cfg.min_run
            rr = _raw_areas(real, raw_fn) if (cfg.var_composite and raw_fn is not None) else None
            fa_abs = (real.seed_frame - real.frame).to_numpy(int) if "seed_frame" in real else real.frame.to_numpy(int)
            peaks = {}
            raw_protected = np.zeros(n, dtype=bool)

            def spot(j):
                if j not in peaks:
                    peak = _temporal_spot_peak(raw_img_fn, int(fa_abs[j]), float(x_[j]), float(y_[j]))
                    peaks[j] = peak if peak is not None and np.hypot(peak[0] - x_[j], peak[1] - y_[j]) <= 4.5 else None
                return peaks[j]

            flagged = []
            sp_cap = 6.5
            for i in range(0, n - W + 1):
                ra_w = np.array([rr(j) for j in range(i, i + W)]) if rr is not None else None
                rd_w = ride[i:i + W] if ride is not None else None
                if _var_ghost(a_[i:i + W], b[i:i + W], x_[i:i + W], y_[i:i + W], f_[i:i + W], cfg, ra_w, rd_w):
                    if cfg.var_raw_spot_guard:
                        dt_w = np.maximum(1.0, np.diff(f_[i:i + W]))
                        vx_w = np.diff(x_[i:i + W]) / dt_w
                        vy_w = np.diff(y_[i:i + W]) / dt_w
                        sp_w = np.hypot(vx_w, vy_w)
                        med_sp = float(np.median(sp_w))
                        acc_w = np.hypot(np.diff(vx_w), np.diff(vy_w)) if len(vx_w) >= 2 else np.zeros(1)
                        med_acc = float(np.median(acc_w))
                        # 1) 自身具有显著单虫/大虫原始块面积且步长平缓（如 43号#22/#24 慢大虫途经邻虫），免除 var 误剪
                        if med_sp < 2.6 and ra_w is not None and float(np.median(ra_w)) >= 80.0 and n >= 12:
                            continue
                        # 2) clean up 前时序背景减除原图核验：未骑在更老轨身上、加速度平缓（非噪点乱跳）、且绝大多数点紧贴真实移动中的离焦暗斑峰
                        not_riding = rd_w is None or float(np.mean(rd_w)) <= 0.5
                        lo_ctx, hi_ctx = max(0, i - 4), min(n - 1, i + W + 3)
                        ctx_span = float(np.max(np.hypot(x_[lo_ctx:hi_ctx + 1] - x_[lo_ctx], y_[lo_ctx:hi_ctx + 1] - y_[lo_ctx])))
                        if raw_img_fn is not None and not_riding and med_sp <= sp_cap and ctx_span >= 8.0:
                            if med_acc <= 3.8 or cfg.var_peak_motion_guard:
                                supported = [j for j in range(i, i + W) if spot(j) is not None]
                                if len(supported) >= int(np.ceil(0.75 * W)):
                                    if cfg.var_peak_motion_guard and "seed_frame" not in real:
                                        xy = np.asarray([spot(j) for j in supported])
                                        step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
                                        dt = np.diff(f_[supported])
                                        net = np.linalg.norm(xy[-1] - xy[0])
                                        directed = (max(dt) <= 4 and net >= max(8.0, 0.55 * step.sum())
                                                    and np.quantile(step / dt, 0.9) <= sp_cap)
                                        if med_acc <= 3.8 or directed:
                                            raw_protected[supported] = True
                                            continue
                                    elif med_acc <= 3.8:
                                        continue
                    if evidence:
                        flagged.append(i)
                    else:
                        good[i:i + W] = True
            if flagged:
                # A clean sliding window must not erase the protection of an overlapping
                # contact window. Disjoint windows can still cut later on the same track.
                contaminated = np.zeros(n, dtype=bool)
                events = np.array(sorted(evidence), dtype=int)
                tid = int(real.track_id.iloc[0])
                original_tid = int(real.original_track_id.iloc[0])
                seed_frame = int(real.seed_frame.iloc[0]) if "seed_frame" in real else None
                for i in flagged:
                    lo, hi = np.searchsorted(events, [f_[i], f_[i + W - 1] + 1])
                    if lo == hi:
                        continue
                    contaminated[i:i + W] = True
                    if deferred is not None:
                        hits = events[lo:hi]
                        deferred.append(dict(track_id=tid, original_track_id=original_tid, seed_frame=seed_frame,
                                             start=int(f_[i]), end=int(f_[i + W - 1]),
                                             clock="seed_tau" if "seed_frame" in real else "tracker",
                                             evidence=";".join(f"{f}:{','.join(sorted(evidence[f]))}" for f in hits)))
                for i in flagged:
                    if not contaminated[i:i + W].any():
                        good[i:i + W] = True
            good[raw_protected] = False
    runs, i = [], 0
    while i < n:
        if good[i]:
            j = i
            while j + 1 < n and good[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


class ContactEvidence:
    """Online overlap diagnostics indexed in the tracker's own clock and identity space."""

    def __init__(self, events):
        self.by_track = {}
        boxes = []
        if events is None:
            raise ValueError("Contact guard requires the online overlap log")
        for row in events.itertuples(index=False):
            members = str(row.tracks).split(";")
            if len(members) < 2:
                continue
            frame = int(row.frame)
            source = f"{row.action}[{'/'.join(members)}]"
            for member in members:
                self.by_track.setdefault(int(member), {}).setdefault(frame, set()).add(source)
            if np.isfinite(row.x0):
                boxes.append((frame, row.x0, row.y0, row.x0 + row.w, row.y0 + row.h, source))
        boxes.sort(key=lambda box: box[0])
        self.frames = np.array([box[0] for box in boxes], dtype=int)
        self.bounds = np.array([box[1:5] for box in boxes], dtype=float).reshape(-1, 4)
        self.actions = np.array([box[5] for box in boxes])

    def evidence(self, real):
        if real.empty:
            return {}
        if "seed_frame" in real:
            # Seed-reverse IDs differ from online IDs. Compare observed positions in
            # logged component boxes at seed_frame - tau, using only real samples.
            tau = real.frame.to_numpy(int)
            seed = int(real.seed_frame.iloc[0])
            lo, hi = self.frames.searchsorted([seed - tau[-1], seed - tau[0] + 1])
            times = seed - self.frames[lo:hi]
            idx = tau.searchsorted(times)
            x, y = real.x.to_numpy()[idx], real.y.to_numpy()[idx]
            x0, y0, x1, y1 = self.bounds[lo:hi].T
            match = (tau[idx] == times) & (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
            result = {}
            for t, action in zip(times[match], self.actions[lo:hi][match]):
                result.setdefault(int(t), set()).add(action)
            return result
        col = "online_track_id" if "online_track_id" in real else "original_track_id"
        return self.by_track.get(int(real[col].iloc[0]), {})


def trim_ghosts(points: pd.DataFrame, cfg: GhostConfig | None = None, raw_fn=None, contacts=None, deferred=None, raw_img_fn=None):
    cfg = cfg or GhostConfig()
    if cfg.var_rule and not cfg.var_only:        # 两遍：原规则 + 窗口方差（第一遍和不开时完全一样）
        from dataclasses import replace as _rp
        p1, g1 = trim_ghosts(points, _rp(cfg, var_rule=False), raw_fn)
        p2, g2 = trim_ghosts(p1, _rp(cfg, var_only=True, motion_rule=False, area_max=None), raw_fn, contacts, deferred, raw_img_fn=raw_img_fn)
        g2 = g2.assign(rule="var")
        return p2, pd.concat([g1.assign(rule="orig"), g2], ignore_index=True)
    use_raw = cfg.motion_raw_area > 0 and raw_fn is not None
    out = points.copy()
    if "original_track_id" not in out:
        out["original_track_id"] = out["track_id"]
    if out.empty:   # 12/01 new-modality benchmark: nothing left to trim (an earlier pass removed every point)
        return out, pd.DataFrame(columns=["track_id", "segment_track_id", "trim_start", "ghost_start", "ghost_end",
                                          "removed_points", "remainder_track_id"])
    next_id = int(out.track_id.max()) + 1
    drop = np.zeros(len(out), bool)
    logs = []
    ride_of = None
    if cfg.var_only and cfg.var_composite:      # 骑在别人身上：同一帧 var_ride_px 内有别的轨道的真实点（按帧向量化，一次算完）
        allreal = out[out.point_type == REAL]
        ride_of = pd.Series(False, index=allreal.index)
        if cfg.var_ride_fix:
            if "seed_frame" in allreal:      # 逆向轨道：绝对帧 = seed_frame - tau；共同时钟 = -绝对帧
                absf = (allreal.seed_frame - allreal.frame).astype(int)
                clock = -absf
            else:
                absf = allreal.frame.astype(int); clock = absf
            lin = allreal.original_track_id
            lin_born = clock.groupby(lin).min()
            born = pd.Series(lin_born.loc[lin].to_numpy(), index=allreal.track_id.to_numpy()).groupby(level=0).min()
            groups = allreal.groupby(absf.to_numpy())
        else:
            born = allreal.groupby("track_id").frame.min()
            groups = allreal.groupby("frame")
        for f_, q in groups:
            if len(q) < 2:
                continue
            xy = q[["x", "y"]].to_numpy(float); tt = q.track_id.to_numpy()
            d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
            near = (d < cfg.var_ride_px) & (tt[:, None] != tt[None, :])
            if cfg.var_ride_fix:             # 同一条原轨道的两段（剪断后的剩余段）互相不算骑
                lt = q.original_track_id.to_numpy()
                near &= lt[:, None] != lt[None, :]
            if cfg.var_ride_older:
                st = born.loc[tt].to_numpy()
                older = (st[None, :] < st[:, None]) | ((st[None, :] == st[:, None]) & (tt[None, :] < tt[:, None]))
                near &= older
            ride_of.loc[q.index] = near.any(axis=1)
    for tid, g in out.groupby("track_id", sort=True):
        g = g.sort_values("frame")
        real = g[g.point_type == REAL]
        ride = ride_of.loc[real.index].to_numpy() if ride_of is not None else None
        evidence = None
        if cfg.var_only and cfg.var_contact_guard:
            if contacts is None:
                raise ValueError("Missing overlap evidence for variance trim")
            evidence = contacts.evidence(real)
        runs = find_ghost_runs(real, cfg, raw_fn, ride, evidence, deferred, raw_img_fn=raw_img_fn)
        if cfg.var_only and cfg.var_raw_spot_guard and raw_img_fn is not None and "seed_frame" not in real and len(real) >= 8:
            # 对受原图保护保留的暗虫段，单独剔除无原图峰值支撑的单帧离群错跳点（不打断轨道身份）
            rx, ry, rf = real.x.to_numpy(float), real.y.to_numpy(float), real.frame.to_numpy(int)
            rb = real.local_detection_median_intensity.to_numpy(float)
            in_run = np.zeros(len(real), bool)
            for i0_, i1_ in runs:
                in_run[i0_:i1_ + 1] = True
            for j in range(1, len(real) - 1):
                if in_run[j] or rb[j] >= cfg.still_bright:
                    continue
                if rf[j + 1] - rf[j - 1] <= 5:
                    alpha = (rf[j] - rf[j - 1]) / max(1, rf[j + 1] - rf[j - 1])
                    ix_p = rx[j - 1] + alpha * (rx[j + 1] - rx[j - 1])
                    iy_p = ry[j - 1] + alpha * (ry[j + 1] - ry[j - 1])
                    if np.hypot(rx[j] - ix_p, ry[j] - iy_p) > 7.5:
                        if _temporal_spot_distance(raw_img_fn, int(rf[j]), rx[j], ry[j]) > 7.5:
                            drop[out.index.get_loc(real.index[j])] = True
        if not runs:
            continue
        ra = _raw_areas(real, raw_fn) if use_raw else None
        # raw check can only spare points, never add: "small" = cleaned area small AND (with motion_raw) raw component small
        small = (lambda j: area[j] <= cfg.walk_small_area and ra(j) < cfg.motion_raw_area) if use_raw \
            else (lambda j: area[j] <= cfg.walk_small_area)
        frames = real.frame.to_numpy(int)
        b = real.local_detection_median_intensity.to_numpy(float)
        area = real.local_detection_area.to_numpy(float)
        cur_tid = tid
        seg_start_frame = int(g.frame.min())
        for i0, i1 in runs:
            k = i0
            if cfg.var_only:
                pass                  # 第二遍：从第一个命中的点剪，不往回走
            elif cfg.motion_rule:      # window medians blur the boundary: start at the first point that is itself dark/small
                bad = lambda j: b[j] <= cfg.near_level or small(j)
                while k < i1 and not bad(k):
                    k += 1
            while not cfg.var_only and k - 1 >= 0 and (b[k - 1] <= cfg.near_level or (cfg.motion_rule and small(k - 1))):
                if (
                    cfg.orig_motion_guard
                    and area[k - 1] >= 38.0
                    and k >= 3
                    and np.hypot(real.x.iloc[k] - real.x.iloc[k - 3], real.y.iloc[k] - real.y.iloc[k - 3]) >= 10.0
                ):
                    break
                k -= 1
            if cfg.area_max is not None and np.median(area[k:i1 + 1]) > cfg.area_max:
                continue   # area switch: big dim blob -> probably an out-of-focus worm, keep it
            trim_start, ghost_end = int(frames[k]), int(frames[i1])
            nxt = frames[i1 + 1] if i1 + 1 < len(frames) else None
            cut_hi = int(nxt) - 1 if nxt is not None else int(g.frame.max())
            sel = (out.track_id == cur_tid) & (out.frame >= trim_start) & (out.frame <= cut_hi)
            drop |= sel.to_numpy()
            rem_id = None
            bridge_same_id = False
            if cfg.var_only and cfg.var_peak_motion_guard and "seed_frame" not in real and k > 0 and nxt is not None:
                dt_br = int(nxt) - int(frames[k - 1])
                if 1 <= dt_br <= 10:
                    sp_br = float(np.hypot(real.x.iloc[i1 + 1] - real.x.iloc[k - 1],
                                           real.y.iloc[i1 + 1] - real.y.iloc[k - 1])) / dt_br
                    if sp_br <= 6.5:
                        bridge_same_id = True
            if nxt is not None and not bridge_same_id:
                rem_id = next_id
                next_id += 1
                later = (out.track_id == cur_tid) & (out.frame > cut_hi)
                out.loc[later, "track_id"] = rem_id
            logs.append({"track_id": int(tid), "segment_track_id": int(cur_tid), "trim_start": trim_start,
                         "ghost_start": int(frames[i0]), "ghost_end": ghost_end, "removed_points": int(sel.sum()),
                         "remainder_track_id": rem_id})
            if rem_id is not None:
                cur_tid = rem_id
    out = out[~drop].sort_values(["track_id", "frame"]).reset_index(drop=True)
    return out, pd.DataFrame(logs, columns=["track_id", "segment_track_id", "trim_start", "ghost_start", "ghost_end",
                                            "removed_points", "remainder_track_id"])
