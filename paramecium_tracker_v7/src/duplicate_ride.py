"""Prune persistent duplicate observations (>8 consecutive frames on one worm) using pre-cleanup raw frames
and physical merge-separation evolution rules."""
from collections import defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from detection_library import _convex_fill_ratio
from frame_index import frame_index


def raw_frame_reader(raw_dir, roi_dir, start=0):
    crop = json.loads((roi_dir / "roi_crop.json").read_text(encoding="utf-8"))
    y0, y1, x0, x1 = crop["source_bounds_yx"]
    shape = tuple(crop["output_shape"])
    frames = frame_index(raw_dir)

    @lru_cache(maxsize=16)
    def read(frame):
        path = frames.get(start + frame)
        if path is None:
            raise FileNotFoundError(f"Raw frame {start + frame} not found in {raw_dir}")
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is not None and image.shape == shape:
            return image
        if image is None or image.shape[0] < y1 or image.shape[1] < x1:
            raise ValueError(f"Expected an uncropped frame before cleanup: {path}")
        image = image[y0:y1, x0:x1]
        if image.shape != shape:
            raise ValueError(f"Unexpected raw crop shape: {path}")
        return image

    return read


def _local_peaks(raw: np.ndarray, center: tuple[float, float], radius: float = 16.0):
    cx, cy = center
    pad = int(radius) + 16
    x0, y0 = max(0, int(cx - pad)), max(0, int(cy - pad))
    patch = raw[y0:int(cy + pad + 1), x0:int(cx + pad + 1)].astype(np.float32)
    if min(patch.shape, default=0) < 7:
        return []
    sm = cv2.GaussianBlur(patch, (0, 0), 2.8)
    bg = float(np.median(sm))
    noise = max(0.18, 1.4826 * float(np.median(np.abs(sm - bg))))
    peaks = (sm >= cv2.dilate(sm, np.ones((9, 9), np.uint8))) & (sm >= bg + max(1.1, 3.8 * noise))
    cnt, _, _, centers = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))
    found = []
    yy, xx = np.ogrid[:patch.shape[0], :patch.shape[1]]
    for px, py in centers[1:]:
        if np.hypot(px + x0 - cx, py + y0 - cy) > radius:
            continue
        strength = float(sm[round(py), round(px)] - bg)
        mask = ((xx - px) ** 2 + (yy - py) ** 2 <= 64) & (sm >= bg + 0.45 * strength)
        w = (sm - bg) * mask
        if w.sum() <= 0:
            continue
        loc = np.array([x0 + float((xx * w).sum() / w.sum()), y0 + float((yy * w).sum() / w.sum())])
        found.append((loc, strength, int(mask.sum())))
    return found


def raw_relation(raw, a, b, contrast, threshold):
    xs = np.rint([a.x, b.x]).astype(int)
    ys = np.rint([a.y, b.y]).astype(int)
    x0, y0 = max(0, xs.min() - 14), max(0, ys.min() - 14)
    patch = raw[y0:ys.max() + 15, x0:xs.max() + 15]
    if patch.size == 0:
        return 0
    _, labels = cv2.connectedComponents(
        (cv2.multiply(patch, contrast) >= threshold).astype(np.uint8), connectivity=8
    )
    H, W = labels.shape
    ids = labels[np.clip(ys - y0, 0, H - 1), np.clip(xs - x0, 0, W - 1)]
    if 0 in ids:
        return 0
    return 1 if ids[0] == ids[1] else -1


def _frame_pair_state(raw: np.ndarray, a, b, contrast: float, threshold: int):
    """返回 (state, raw_area, fill):
    state = +1 表示同一单虫/合并单斑共骑，-1 表示 clean up 前原图有明确两个独立虫峰，0 表示不确定/弱背景。
    """
    pa = np.array([float(a.x), float(a.y)])
    pb = np.array([float(b.x), float(b.y)])
    center = 0.5 * (pa + pb)
    peaks = _local_peaks(raw, center, 17.0)
    if len(peaks) >= 2:
        ds = np.array([[np.linalg.norm(pa - p[0]), np.linalg.norm(pb - p[0])] for p in peaks])
        i, j = int(np.argmin(ds[:, 0])), int(np.argmin(ds[:, 1]))
        if i != j and max(ds[i, 0], ds[j, 1]) <= 6.5 and np.linalg.norm(peaks[i][0] - peaks[j][0]) >= 8.0:
            return -1, 0, 1.0

    # Measure raw foreground component around center
    x0, y0 = max(0, int(center[0]) - 24), max(0, int(center[1]) - 24)
    patch = raw[y0:int(center[1]) + 25, x0:int(center[0]) + 25]
    fg = (cv2.multiply(patch, contrast) >= threshold).astype(np.uint8)
    n_cc, lab, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    H, W = lab.shape
    ya, xa = np.clip(int(round(pa[1])) - y0, 0, H - 1), np.clip(int(round(pa[0])) - x0, 0, W - 1)
    yb, xb = np.clip(int(round(pb[1])) - y0, 0, H - 1), np.clip(int(round(pb[0])) - x0, 0, W - 1)
    la, lb = int(lab[ya, xa]), int(lab[yb, xb])
    if la > 0 and la == lb:
        comp_mask = lab == la
        area = int(st[la, cv2.CC_STAT_AREA])
        fill = float(_convex_fill_ratio(comp_mask)) if area >= 15 else 1.0
        return 1, area, fill
    if la > 0 and lb > 0 and la != lb and np.linalg.norm(pa - pb) >= 9.0:
        return -1, 0, 1.0
    if len(peaks) == 1 and max(np.linalg.norm(pa - peaks[0][0]), np.linalg.norm(pb - peaks[0][0])) <= 9.0:
        return 1, int(peaks[0][2]), 1.0
    return 0, 0, 1.0


def _contiguous_runs(frames: list[int]) -> list[np.ndarray]:
    if not frames:
        return []
    arr = np.asarray(sorted(frames), dtype=int)
    return list(np.split(arr, np.flatnonzero(np.diff(arr) != 1) + 1))


def _diff_flux(img, pts, contrast, threshold):
    """total brightness of the union of the detection-gate components holding the given points (background-removed
    frame), or nan when none of the points is on a component"""
    xs = [int(round(p[0])) for p in pts]; ys = [int(round(p[1])) for p in pts]
    x0, y0 = max(0, min(xs) - 40), max(0, min(ys) - 40)
    patch = img[y0:max(ys) + 41, x0:max(xs) + 41]
    if patch.size == 0:
        return float("nan")
    _, lab = cv2.connectedComponents((cv2.multiply(patch, contrast) >= threshold).astype(np.uint8), connectivity=8)
    H, W = lab.shape
    ks = set()
    for x, y in zip(xs, ys):
        win = lab[max(0, y - y0 - 2):y - y0 + 3, max(0, x - x0 - 2):x - x0 + 3]
        ks.update(int(k) for k in win[win > 0].ravel())
    if not ks:
        return float("nan")
    return float(patch[np.isin(lab, list(ks))].astype(np.float64).sum())


def trim_duplicate_rides(points, split_log, read_raw, contrast, threshold, radius, max_missed,
                         *, parallel_worm_guard: bool = False, read_diff=None):
    """两轨连续骑同一只虫超过 8 帧（>=9帧）：
    仅当满足完整物理合体-分离演化（① 进入前两独立虫靠近合成为可切分大斑；② 退出时大斑变形可切开后逐渐分成两独立虫；
    ③ 分出虫确认不是后续与第三只虫相遇导致）时保留；否则剪除重复段，保留物理延续轨。
    """
    points = points.reset_index(drop=True)
    if points.empty:
        return points, pd.DataFrame(columns=[
            "kept_online", "removed_online", "start_frame", "end_frame",
            "shared_raw_frames", "points_removed", "reason"
        ])

    id_col = "track_id"
    online_of = points.drop_duplicates(id_col).set_index(id_col)["online_track_id"].to_dict() if "online_track_id" in points else {}

    rows = list(points.itertuples())
    tracks: dict[int, dict[int, object]] = defaultdict(dict)
    by_frame: dict[int, pd.DataFrame] = {int(f): g for f, g in points.groupby("frame")}
    by_pair: dict[tuple[int, int], dict[int, tuple[object, object]]] = defaultdict(dict)

    for r in rows:
        tracks[int(r.track_id)][int(r.frame)] = r

    for f, g in by_frame.items():
        if len(g) < 2:
            continue
        near = cKDTree(g[["x", "y"]].to_numpy(float)).query_pairs(float(radius), output_type="ndarray")
        ix = g.index.to_numpy()
        for i, j in near:
            ra, rb = rows[ix[i]], rows[ix[j]]
            a, b = (int(ra.track_id), int(rb.track_id))
            if a > b:
                a, b, ra, rb = b, a, rb, ra
            by_pair[(a, b)][int(f)] = (ra, rb)

    # Index split_log frames where a large component was split
    split_frames_by_online_pair: dict[tuple[int, int], set[int]] = defaultdict(set)
    if split_log is not None and not split_log.empty and "action" in split_log:
        for ev in split_log.loc[split_log.action.eq("split")].itertuples():
            oids = sorted(int(v) for v in str(ev.tracks).split(";") if v.strip().isdigit())
            if len(oids) == 2:
                split_frames_by_online_pair[(oids[0], oids[1])].add(int(ev.frame))

    def _third_worm_near(f_lo: int, f_hi: int, center_xy: np.ndarray, pair_ids: set[int]) -> bool:
        """检查分离帧前后是否有第三条外部轨道靠近交互（若有，双峰可能是后续新相遇所致）。"""
        for ff in range(f_lo, f_hi + 1):
            gf = by_frame.get(ff)
            if gf is None:
                continue
            others = gf[~gf.track_id.isin(pair_ids)]
            if others.empty:
                continue
            d = np.hypot(others.x.to_numpy(float) - center_xy[0], others.y.to_numpy(float) - center_xy[1])
            if (d <= 26.0).any():
                return True
        return False

    proposals = []
    for (a, b), pair_frames in sorted(by_pair.items()):
        fs = sorted(pair_frames)
        if len(fs) <= 8:
            continue
        ta, tb = tracks[a], tracks[b]
        oa, ob = int(online_of.get(a, a)), int(online_of.get(b, b))
        opair = (min(oa, ob), max(oa, ob))

        for episode in np.split(np.asarray(fs, int), np.flatnonzero(np.diff(fs) > max_missed + 1) + 1):
            if len(episode) <= 8:
                continue
            ep_start, ep_end = int(episode[0]), int(episode[-1])
            state_map: dict[int, int] = {}
            area_map: dict[int, int] = {}
            fill_map: dict[int, float] = {}

            pad_pre = 10 if parallel_worm_guard else 4
            pad_post = 12 if parallel_worm_guard else 8
            for f in range(max(0, ep_start - pad_pre), ep_end + pad_post):
                ra, rb = ta.get(f), tb.get(f)
                if ra is None or rb is None:
                    continue
                dist_ab = float(np.hypot(ra.x - rb.x, ra.y - rb.y))
                if dist_ab <= radius:
                    st, ar, fl = _frame_pair_state(read_raw(f), ra, rb, contrast, threshold)
                    state_map[f] = st
                    area_map[f] = ar
                    fill_map[f] = fl
                else:
                    # 间距 > radius 时，需确认原图上两边确实各有独立亮峰或独立前景连通块支撑
                    im = read_raw(f)
                    ok_a = any(np.linalg.norm(p[0] - [ra.x, ra.y]) <= 7.0 for p in _local_peaks(im, (ra.x, ra.y), 10.0))
                    ok_b = any(np.linalg.norm(p[0] - [rb.x, rb.y]) <= 7.0 for p in _local_peaks(im, (rb.x, rb.y), 10.0))
                    if ok_a and ok_b:
                        state_map[f] = -1
                    elif parallel_worm_guard and raw_relation(im, ra, rb, contrast, threshold) == -1:
                        state_map[f] = -1

            shared_frames = [f for f, s in state_map.items() if s == 1 and ep_start <= f <= ep_end]
            for run in _contiguous_runs(shared_frames):
                if len(run) <= 8:   # 严格要求连续超过 8 帧（>= 9 帧）
                    continue
                s, e = int(run[0]), int(run[-1])

                # 核验原则 1 & 2：是否真实的“两独立虫靠近 -> 合为可切分大斑 -> 大斑变形可切开 -> 逐渐分离（且非第三虫新相遇）”
                # (a) 进入前两独立虫靠近证据
                pre_common = [f for f in range(s - 12, s) if f in ta and f in tb]
                pre_dists = [float(np.hypot(ta[f].x - tb[f].x, ta[f].y - tb[f].y)) for f in pre_common]
                approached = (
                    len(pre_dists) >= 2
                    and max(pre_dists) >= 14.0
                    and pre_dists[-1] < pre_dists[0]
                ) or any(state_map.get(f) == -1 for f in range(s - 5, s))

                # (b) 合体期间大斑可切分证据（面积显著大于单虫或有 pos_split 大块记录）
                run_areas = [area_map[f] for f in run if area_map.get(f, 0) > 0]
                q75_area = float(np.percentile(run_areas, 75)) if run_areas else 0.0
                has_split_ev = bool(split_frames_by_online_pair.get(opair, set()) & set(range(s, e + 3))) or any(
                    str(ta[f].match_stage).startswith("pos_split") or str(tb[f].match_stage).startswith("pos_split")
                    for f in run
                )
                merged_clump = q75_area >= 135.0 and has_split_ev

                # (c) 退出时大斑变形 + 逐渐分离成两个独立虫（且排除第三虫相遇）
                sep_frames = [f for f in range(e + 1, e + 8) if state_map.get(f) == -1]
                gradual_sep = False
                if len(sep_frames) >= 2:
                    f_sep0 = sep_frames[0]
                    end_center = np.array([0.5 * (ta[e].x + tb[e].x), 0.5 * (ta[e].y + tb[e].y)])
                    third_party = _third_worm_near(e - 3, f_sep0 + 3, end_center, {a, b})
                    deformed = any(fill_map.get(f, 1.0) < 0.84 or area_map.get(f, 0) >= 130 for f in range(max(s, e - 3), e + 1))
                    sep_dists = [float(np.hypot(ta[f].x - tb[f].x, tb[f].y - ta[f].y)) for f in sep_frames if f in ta and f in tb]
                    widening = len(sep_dists) >= 2 and max(sep_dists) >= 14.0 and sep_dists[-1] >= sep_dists[0] - 1.5
                    if not third_party and (deformed or has_split_ev) and widening:
                        gradual_sep = True

                true_merge_and_split = approached and merged_clump and gradual_sep

                # 决定保留哪条轨：优先看退出后独立实测延续帧数，其次看进入前独立实测历史
                def _continuity_score(tid: int):
                    tr = tracks[tid]
                    after = sum(ep_end < f <= ep_end + 25 for f in tr)
                    before = sum(ep_start - 30 <= f < ep_start for f in tr)
                    non_split = sum(1 for f in range(ep_start - 15, ep_end + 15) if f in tr and not str(tr[f].match_stage).startswith("pos_split"))
                    return (after, non_split, before, -tid)

                winner, loser = sorted((a, b), key=_continuity_score, reverse=True)
                if parallel_worm_guard and not true_merge_and_split:
                    tr_w, tr_l = tracks[winner], tracks[loser]
                    indep_pre = sum(
                        1 for f in range(s - 20, s)
                        if f in tr_l and (f not in tr_w or math.hypot(tr_w[f].x - tr_l[f].x, tr_w[f].y - tr_l[f].y) >= 14.0)
                    )
                    indep_post = sum(
                        1 for f in range(e + 1, e + 26)
                        if f in tr_l and (f not in tr_w or math.hypot(tr_w[f].x - tr_l[f].x, tr_w[f].y - tr_l[f].y) >= 14.0)
                    )
                    med_dist = float(np.median([math.hypot(ta[f].x - tb[f].x, ta[f].y - tb[f].y) for f in run]))
                    loser_bri = float(np.median([
                        float(getattr(tr_l[f], "local_detection_median_intensity", 0.0) or 0.0) for f in run
                    ]))
                    if (
                        (indep_pre >= 6 and indep_post >= 6 and q75_area >= 150.0)
                        or (med_dist >= 9.5 and q75_area >= 185.0 and loser_bri >= 22.0 and (indep_pre >= 6 or indep_post >= 6))
                        or (med_dist >= 9.5 and q75_area >= 220.0 and loser_bri >= 24.0)
                    ):
                        true_merge_and_split = True
                if read_diff is not None and not true_merge_and_split:
                    # 11/30 round 5: brightness is conserved when two worms overlap in the background-removed frame.
                    # Each track's mass = its latest clean observation before the run (real, not a split child, not in
                    # the other track's component); at up to 5 run frames compare the shared blob's total brightness
                    # with one body vs both bodies (log error).  Mostly 'both' = two worms travelling together, not a
                    # parasite: keep both (module 7 used to need an observed separation, so co-travelling pairs that
                    # never separated were cut).
                    masses = []
                    for tid, oth in ((a, b), (b, a)):
                        m_ = float("nan")
                        for f in range(s - 1, s - 21, -1):
                            r_ = tracks[tid].get(f)
                            if r_ is None or str(r_.match_stage).startswith("pos_split"):
                                continue
                            o_ = tracks[oth].get(f)
                            pts_ = [(r_.x, r_.y)]
                            fl_ = _diff_flux(read_diff(f), pts_, contrast, threshold)
                            if o_ is not None and np.isfinite(fl_):
                                both_ = _diff_flux(read_diff(f), pts_ + [(o_.x, o_.y)], contrast, threshold)
                                if both_ > fl_ + 1e-6:      # the other worm is a separate component: clean
                                    m_ = fl_; break
                                continue
                            if np.isfinite(fl_):
                                m_ = fl_; break
                        masses.append(m_)
                    # the two hypotheses must be separable: a member with almost no brightness of its own (a noise
                    # track riding a worm) cannot be told apart by flux, so the original rule decides.  The margin is
                    # twice the frame-to-frame flux jitter of single worms measured on this video (~0.10 in log).
                    separable = (all(np.isfinite(masses)) and min(masses) > 0
                                 and math.log((masses[0] + masses[1]) / max(masses)) > 2 * 0.10)
                    if separable:
                        votes = []
                        for f in run[np.linspace(0, len(run) - 1, min(5, len(run))).astype(int)]:
                            F_ = _diff_flux(read_diff(int(f)), [(ta[int(f)].x, ta[int(f)].y), (tb[int(f)].x, tb[int(f)].y)],
                                            contrast, threshold)
                            if np.isfinite(F_) and F_ > 0:
                                e_two = abs(math.log(F_ / (masses[0] + masses[1])))
                                e_one = min(abs(math.log(F_ / masses[0])), abs(math.log(F_ / masses[1])))
                                votes.append(e_two < e_one)
                        if votes and sum(votes) * 2 > len(votes):
                            true_merge_and_split = True
                proposals.append((winner, loser, s, e, true_merge_and_split))

    removed_indices = set()
    protected_indices = set()
    records = []

    for winner, loser, s, e, keep_both in sorted(proposals, key=lambda proposal: proposal[3] - proposal[2], reverse=True):
        if keep_both:
            continue
        tw, tl = tracks[winner], tracks[loser]
        # 删除范围与连续的逐帧共骑证据一致。相邻帧只用于判断分离。
        dup_frames = range(s, e + 1)
        cand_rm = {tl[f].Index for f in dup_frames}
        cand_kp = {tw[f].Index for f in dup_frames}
        if (cand_kp & removed_indices) or (cand_rm & (protected_indices | removed_indices)):
            continue
        n_consec = len(dup_frames)
        kept_online = int(online_of.get(winner, winner))
        removed_online = int(online_of.get(loser, loser))
        removed_indices.update(cand_rm)
        protected_indices.update(cand_kp)
        records.append(dict(
            kept_online=kept_online,
            removed_online=removed_online,
            start_frame=int(dup_frames[0]),
            end_frame=int(dup_frames[-1]),
            shared_raw_frames=n_consec,
            points_removed=len(cand_rm),
            reason=f"剪除_连续{n_consec}帧(#{s}-#{e})未真分离",
        ))

    columns = ["kept_online", "removed_online", "start_frame", "end_frame", "shared_raw_frames", "points_removed", "reason"]
    return points.drop(index=list(removed_indices)), pd.DataFrame(records, columns=columns)
