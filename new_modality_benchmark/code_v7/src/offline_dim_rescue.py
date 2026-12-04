"""Two-Tier Self-Calibrated Offline Dim-Worm Rescue (default OFF).

Pipeline order (proven by full 2,067-frame A/B so short fragments never hijack long online endpoints):
  1. SelfCalibDimModel: calibrated directly from this video's own confirmed non-suspicious
     dynamic_continuation dim frames vs unoccupied ROI background fluctuations on 4 dimensionless
     features [log1p(area/L^2), log1p(flux/L^2), log(peak_ratio), log(aspect)].
  2. Tier 2A (bridge_dim_gaps): targeted bidirectional (+1 / -1) dim-bridge across remaining
     breakpoints after Tier-1 global stitching, with whole-component exclusion, endpoint direction
     consistency, gap-scaled multi-frame lock, and full-chain max-step speed + wall guards.
  3. Tier 2B (track_residual_dim_worms): unoccupied-space residual dim / small-bright worm tracking
     with symmetric backward extension so dim worms missed by the main bright detector are recovered
     in both temporal directions without interfering with any Tier-1 / Tier-2A track.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture

from stitching import WallModel, _soft_dir_loss


@dataclass
class OfflineDimConfig:
    enabled: bool = False
    bridge_gaps: bool = True
    track_residual: bool = True
    max_walk: int = 155
    max_missed: int = 12
    res_max_missed: int = 6
    res_min_points: int = 8
    res_min_span_L: float = 2.0
    res_min_mean_llr: float = 0.40
    res_backward_max_walk: int = 80
    strong_mode: bool = False
    contrast_factor: float = 2.0


def _patch_geom(L: float):
    r_in = max(4, int(round(1.1 * L)))
    r_o1 = max(r_in + 2, int(round(1.6 * L)))
    r_o2 = max(r_o1 + 3, int(round(2.6 * L)))
    yy, xx = np.mgrid[-r_o2:r_o2 + 1, -r_o2:r_o2 + 1]
    rr = np.hypot(xx, yy)
    m_in = rr <= r_in
    m_ring = (rr >= r_o1) & (rr <= r_o2)
    return r_in, r_o1, r_o2, m_in, m_ring


def blob_feats_fast(enh: np.ndarray, sm_full: np.ndarray, cx: float, cy: float, L: float, geom):
    """4D dimensionless shape/contrast descriptor reusing precomputed sigma=1 smooth frame."""
    _, _, r_o2, m_in, m_ring = geom
    H, W = enh.shape[:2]
    ix, iy = int(round(cx)), int(round(cy))
    x0, x1 = ix - r_o2, ix + r_o2 + 1
    y0, y1 = iy - r_o2, iy + r_o2 + 1
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        return None
    patch = enh[y0:y1, x0:x1].astype(np.float32)
    ring = patch[m_ring]
    bg = float(np.median(ring))
    bg_p90 = float(np.percentile(ring, 90))
    sm = sm_full[y0:y1, x0:x1] - bg
    in_vals = sm[m_in]
    top5 = float(np.partition(in_vals, max(0, len(in_vals) - 5))[-5:].mean())
    pr = (top5 + 0.1) / max(bg_p90 - bg + 1.0, 1.0)
    m = (sm >= 3.5).astype(np.uint8)
    _, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    c_lbl = int(lab[r_o2, r_o2])
    if c_lbl == 0:
        sub_l = lab[r_o2 - 2:r_o2 + 3, r_o2 - 2:r_o2 + 3]
        nz = sub_l[sub_l > 0]
        c_lbl = int(nz[0]) if len(nz) else 0
    if c_lbl == 0:
        return None
    area = int(st[c_lbl, cv2.CC_STAT_AREA])
    cm = (lab == c_lbl)
    ws = np.maximum(0.0, sm[cm])
    wsum = float(ws.sum())
    if wsum <= 1e-6 or area < 3:
        return None
    ys, xs = np.nonzero(cm)
    mx, my = float((xs * ws).sum() / wsum), float((ys * ws).sum() / wsum)
    cxx = float(((xs - mx) ** 2 * ws).sum() / wsum) + 0.25
    cyy = float(((ys - my) ** 2 * ws).sum() / wsum) + 0.25
    cxy = float(((xs - mx) * (ys - my) * ws).sum() / wsum)
    tr = cxx + cyy
    det = max(0.0, (cxx - cyy) ** 2 + 4 * cxy * cxy)
    l1 = 0.5 * (tr + math.sqrt(det))
    l2 = max(0.25, 0.5 * (tr - math.sqrt(det)))
    asp = math.sqrt(l1 / l2)
    return [math.log1p(area / (L * L)), math.log1p(wsum / (L * L)), math.log(max(pr, 0.1)), math.log(asp)]


class SelfCalibDimModel:
    """Video-self-calibrated Real-Dim-Worm vs Background-Noise density-ratio scorer."""

    def __init__(self, L: float, contrast_factor: float = 2.0):
        self.L = float(L)
        self.contrast_factor = float(contrast_factor)
        self.geom = _patch_geom(self.L)
        self.g_pos: GaussianMixture | None = None
        self.g_neg: GaussianMixture | None = None
        self.auc: float = 0.0
        self.n_pos: int = 0
        self.n_neg: int = 0

    def _enhance(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        enh = np.clip(raw.astype(np.float32) * self.contrast_factor, 0, 255).astype(np.uint8)
        sm = cv2.GaussianBlur(enh.astype(np.float32), (0, 0), 1.0)
        return enh, sm

    def fit(self, confirmed_pts: pd.DataFrame, ghost_windows: pd.DataFrame | None,
            read_diff, roi: np.ndarray) -> "SelfCalibDimModel":
        real = confirmed_pts[confirmed_pts.point_type == "local_detection"]
        if real.empty:
            return self
        tlens = real.groupby("track_id").size()
        long_tids = set(tlens[tlens >= 80].index)
        if not long_tids:
            long_tids = set(tlens[tlens >= max(5, int(tlens.median()))].index)
        dim_cont = real[(real.track_id.isin(long_tids))
                        & (real.match_stage == "dynamic_continuation")
                        & (real.local_detection_median_intensity < 18.0)].copy()
        if ghost_windows is not None and len(ghost_windows) and "online_track_id" in dim_cont.columns:
            clean_gw = ghost_windows[(~ghost_windows.ghost_flag) & (ghost_windows.score < -1.0)]
            clean_set = {(int(r.track_id), int((r.f0 + r.f1) // 2)) for r in clean_gw.itertuples(index=False)}
            mask_clean = [((int(o), int(f)) in clean_set) for o, f in zip(dim_cont.online_track_id, dim_cont.frame)]
            if sum(mask_clean) >= 30:
                dim_cont = dim_cont[mask_clean]
        if len(dim_cont) < 20:
            # Graceful fallback for short/synthetic clips: use dimmest 30% of confirmed real detections
            q30 = float(real.local_detection_median_intensity.quantile(0.30))
            dim_cont = real[real.local_detection_median_intensity <= max(q30, 18.0)].copy()

        sample_frames = sorted(dim_cont.frame.unique())
        step = max(1, len(sample_frames) // 80)
        sample_frames = sample_frames[::step]
        by_f_all = {int(f): g[["x", "y"]].to_numpy(float) for f, g in real.groupby("frame", sort=False)}
        pos_X, neg_X = [], []
        rng = np.random.default_rng(42)
        for fi in sample_frames:
            raw = read_diff(int(fi))
            if raw is None:
                continue
            enh, sm_full = self._enhance(raw)
            for r in dim_cont[dim_cont.frame == fi].itertuples(index=False):
                ft = blob_feats_fast(enh, sm_full, float(r.x), float(r.y), self.L, self.geom)
                if ft is not None:
                    pos_X.append(ft)
            n_cc, _, st_cc, cen_cc = cv2.connectedComponentsWithStats(((sm_full >= 3.5) & (roi > 0)).astype(np.uint8), 8)
            occ = by_f_all.get(int(fi), np.zeros((0, 2)))
            idxs = list(range(1, n_cc))
            rng.shuffle(idxs)
            got_neg = 0
            for ci in idxs:
                a = int(st_cc[ci, cv2.CC_STAT_AREA])
                if a < 6 or a > 400:
                    continue
                gx, gy = float(cen_cc[ci][0]), float(cen_cc[ci][1])
                if len(occ) and float(np.hypot(occ[:, 0] - gx, occ[:, 1] - gy).min()) < 4.0 * self.L:
                    continue
                ft = blob_feats_fast(enh, sm_full, gx, gy, self.L, self.geom)
                if ft is not None:
                    neg_X.append(ft)
                    got_neg += 1
                    if got_neg >= 8:
                        break

        self.n_pos, self.n_neg = len(pos_X), len(neg_X)
        if self.n_pos < 8 or self.n_neg < 8:
            return self
        pos_arr, neg_arr = np.asarray(pos_X, float), np.asarray(neg_X, float)
        k_pos = 2 if self.n_pos >= 30 else 1
        k_neg = 2 if self.n_neg >= 30 else 1
        self.g_pos = GaussianMixture(n_components=k_pos, covariance_type="full", reg_covar=1e-3, random_state=0).fit(pos_arr)
        self.g_neg = GaussianMixture(n_components=k_neg, covariance_type="full", reg_covar=1e-3, random_state=0).fit(neg_arr)
        X_all = np.vstack([pos_arr, neg_arr])
        y_all = np.concatenate([np.ones(len(pos_arr)), np.zeros(len(neg_arr))])
        llr = self.g_pos.score_samples(X_all) - self.g_neg.score_samples(X_all)
        self.auc = float(roc_auc_score(y_all, llr))
        return self

    @property
    def ready(self) -> bool:
        return self.g_pos is not None and self.g_neg is not None

    def score_batch(self, feats_arr: np.ndarray) -> np.ndarray:
        if not self.ready or len(feats_arr) == 0:
            return np.zeros(len(feats_arr), dtype=np.float64)
        return self.g_pos.score_samples(feats_arr) - self.g_neg.score_samples(feats_arr)


def local_dim_candidates(enh: np.ndarray, sm_full: np.ndarray, roi: np.ndarray,
                         cx: float, cy: float, R: float, occ_xy,
                         dim_model: SelfCalibDimModel, L: float,
                         smooth_thr: float = 3.8, min_llr: float = -0.8):
    """Self-calibrated local dim candidates with whole-component exclusion for occupied tracks."""
    H, W = enh.shape[:2]
    rad = int(math.ceil(R)) + 10
    x0, x1 = max(0, int(round(cx)) - rad), min(W, int(round(cx)) + rad + 1)
    y0, y1 = max(0, int(round(cy)) - rad), min(H, int(round(cy)) + rad + 1)
    if x1 - x0 < 9 or y1 - y0 < 9:
        return []
    roi_c = roi[y0:y1, x0:x1] > 0
    crop_enh = enh[y0:y1, x0:x1].astype(np.float32)
    bg_vals = crop_enh[roi_c]
    bg = float(np.median(bg_vals)) if bg_vals.size > 20 else 0.0
    sm_c = sm_full[y0:y1, x0:x1] - bg
    mask = roi_c & (sm_c >= smooth_thr)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return []
    ch, cw = mask.shape
    banned = set()
    if occ_xy:
        touch_r = int(round(1.5 * L))
        for ox, oy in occ_xy:
            lx, ly = int(round(ox)) - x0, int(round(oy)) - y0
            if -touch_r <= lx < cw + touch_r and -touch_r <= ly < ch + touch_r:
                xa, xb = max(0, lx - touch_r), min(cw, lx + touch_r + 1)
                ya, yb = max(0, ly - touch_r), min(ch, ly + touch_r + 1)
                for lb in np.unique(lab[ya:yb, xa:xb]):
                    if lb > 0:
                        banned.add(int(lb))

    cands_info, cands_feats = [], []
    min_occ_d = 2.2 * L
    for i in range(1, n):
        if i in banned:
            continue
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < 6 or area > 420:
            continue
        bx0, by0, bw, bh = st[i, :4]
        sub_m = (lab[by0:by0 + bh, bx0:bx0 + bw] == i)
        sub_w = np.maximum(0.0, sm_c[by0:by0 + bh, bx0:bx0 + bw]) * sub_m
        wsum = float(sub_w.sum())
        if wsum <= 1e-6:
            continue
        ys, xs = np.mgrid[by0:by0 + bh, bx0:bx0 + bw]
        gx = x0 + float((xs * sub_w).sum() / wsum)
        gy = y0 + float((ys * sub_w).sum() / wsum)
        d_c = math.hypot(gx - cx, gy - cy)
        if d_c > R:
            continue
        if occ_xy and any(math.hypot(gx - ox, gy - oy) < min_occ_d for ox, oy in occ_xy):
            continue
        ft = blob_feats_fast(enh, sm_full, gx, gy, L, dim_model.geom)
        if ft is None:
            continue
        raw_vals = crop_enh[by0:by0 + bh, bx0:bx0 + bw][sub_m]
        sm_vals = sm_c[by0:by0 + bh, bx0:bx0 + bw][sub_m]
        cands_info.append((gx, gy, area, float(np.median(raw_vals)), float(sm_vals.max()), d_c))
        cands_feats.append(ft)
    if not cands_feats:
        return []
    llrs = dim_model.score_batch(np.asarray(cands_feats, float))
    return [(*info, float(llr)) for info, llr in zip(cands_info, llrs) if llr >= min_llr]


def bridge_dim_gaps(pts: pd.DataFrame, dim_model: SelfCalibDimModel, roi: np.ndarray,
                    wall: WallModel, read_diff, L: float, v0: float, total_frames: int,
                    cfg: OfflineDimConfig, out_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tier 2A: Targeted bidirectional (+1 / -1) self-calibrated dim-worm bridging across
    dangling endpoints after Tier-1 global stitching."""
    if not dim_model.ready or pts.empty:
        return pts, pd.DataFrame()

    real = pts[pts.point_type == "local_detection"].sort_values(["track_id", "frame"]).reset_index(drop=True)
    by_tid = {int(t): g.sort_values("frame").reset_index(drop=True) for t, g in real.groupby("track_id", sort=False)}
    by_frame = defaultdict(list)
    for r in real.itertuples(index=False):
        by_frame[int(r.frame)].append((int(r.track_id), float(r.x), float(r.y)))

    ends, starts = {}, {}
    for tid, g in by_tid.items():
        sf, ef = int(g.frame.iloc[0]), int(g.frame.iloc[-1])
        if ef < total_frames - 10:
            k = min(5, len(g))
            df = max(1, int(g.frame.iloc[-1] - g.frame.iloc[-k]))
            ends[tid] = dict(tid=tid, f=ef, x=float(g.x.iloc[-1]), y=float(g.y.iloc[-1]),
                             vx=float(g.x.iloc[-1] - g.x.iloc[-k]) / df,
                             vy=float(g.y.iloc[-1] - g.y.iloc[-k]) / df, n=len(g))
        if sf > 10:
            k = min(5, len(g))
            df = max(1, int(g.frame.iloc[k - 1] - g.frame.iloc[0]))
            starts[tid] = dict(tid=tid, f=sf, x=float(g.x.iloc[0]), y=float(g.y.iloc[0]),
                               vx=float(g.x.iloc[k - 1] - g.x.iloc[0]) / df,
                               vy=float(g.y.iloc[k - 1] - g.y.iloc[0]) / df, n=len(g),
                               head_pts=[(int(r.frame), float(r.x), float(r.y)) for r in g.head(6).itertuples(index=False)])

    if not ends or not starts:
        return pts, pd.DataFrame()

    starts_by_f = defaultdict(list)
    for tid, s in starts.items():
        for hf, hx, hy in s["head_pts"]:
            starts_by_f[hf].append((tid, hx, hy))
    ends_by_f = defaultdict(list)
    for tid in ends:
        for r in by_tid[tid].tail(6).itertuples(index=False):
            ends_by_f[int(r.frame)].append((tid, float(r.x), float(r.y)))

    fwd_hits, fwd_trajs = [], {}
    bwd_hits, bwd_trajs = [], {}
    max_walk, max_missed = int(cfg.max_walk), int(cfg.max_missed)

    for direction in (+1, -1):
        frame_iter = range(0, total_frames) if direction == 1 else range(total_frames - 1, -1, -1)
        seed_map = ends if direction == 1 else starts
        tgt_by_f = starts_by_f if direction == 1 else ends_by_f
        tgt_meta = starts if direction == 1 else ends
        spawn_at = defaultdict(list)
        for info in seed_map.values():
            spawn_at[info["f"]].append(info)
        hits_out = fwd_hits if direction == 1 else bwd_hits
        trajs_out = fwd_trajs if direction == 1 else bwd_trajs
        active = []

        for f in frame_iter:
            if active:
                raw = read_diff(f)
                if raw is not None:
                    enh, sm_full = dim_model._enhance(raw)
                else:
                    enh, sm_full = None, None
                occ_all = by_frame.get(f, [])
                tgt_here = tgt_by_f.get(f, [])
                next_active = []
                for w in active:
                    steps = abs(f - w["f0"])
                    if steps > max_walk:
                        continue
                    damp = 0.85 ** w["missed"]
                    px = w["x"] + direction * w["vx"] * damp
                    py = w["y"] + direction * w["vy"] * damp
                    sp = math.hypot(w["vx"], w["vy"])
                    R = min(4.5 * L, max(2.4 * L, 1.5 * sp + 1.8 * L) + 0.5 * L * w["missed"])
                    df_last = abs(f - w["last_f"])
                    max_step = min(22.0 * df_last, max(2.8 * L, 1.8 * max(sp, 0.55 * v0) * df_last + 1.2 * L))

                    hit_tgt, best_hd = None, 1e9
                    for t_tid, tx, ty in tgt_here:
                        if t_tid == w["tid"]:
                            continue
                        d_step = math.hypot(tx - w["x"], ty - w["y"])
                        d_pred = math.hypot(tx - px, ty - py)
                        if d_step > max_step or min(d_pred, d_step) > 2.0 * L:
                            continue
                        if wall.phi is not None and wall.crossing_depth(w["x"], w["y"], tx, ty) > 2.0:
                            continue
                        tm = tgt_meta.get(t_tid)
                        if tm is not None:
                            if direction == 1:
                                _, rev_p = _soft_dir_loss(w["vx"], w["vy"], tm["vx"], tm["vy"],
                                                          tx - w["x"], ty - w["y"], v0, L,
                                                          max(3, len(w["pts"]) + 2), tm["n"], wall_mode=False)
                            else:
                                _, rev_p = _soft_dir_loss(tm["vx"], tm["vy"], w["vx"], w["vy"],
                                                          w["x"] - tx, w["y"] - ty, v0, L,
                                                          tm["n"], max(3, len(w["pts"]) + 2), wall_mode=False)
                            if rev_p > 0.25:
                                continue
                        if min(d_pred, d_step) < best_hd:
                            best_hd = min(d_pred, d_step)
                            hit_tgt = (t_tid, tx, ty, d_step)
                    if hit_tgt is not None:
                        t_tid, tx, ty, d_step = hit_tgt
                        s_id, d_id = (w["tid"], t_tid) if direction == 1 else (t_tid, w["tid"])
                        hits_out.append(dict(src=s_id, tgt=d_id, via="fwd" if direction == 1 else "bwd",
                                             meet_f=f, hit_dist=d_step, pts=list(w["pts"])))
                        continue

                    best_c, best_sc = None, 1e9
                    if enh is not None:
                        occ_xy = [(ox, oy) for otid, ox, oy in occ_all
                                  if otid != w["tid"] and abs(ox - px) < R + 30 and abs(oy - py) < R + 30]
                        cands = local_dim_candidates(enh, sm_full, roi, px, py, R, occ_xy, dim_model, L)
                        if sp > 1.5:
                            cands_s = local_dim_candidates(enh, sm_full, roi, w["x"], w["y"], min(R, 2.8 * L), occ_xy, dim_model, L)
                            for cs in cands_s:
                                if all(math.hypot(cs[0] - c[0], cs[1] - c[1]) > 4.0 for c in cands):
                                    cands.append(cs)
                        for gx, gy, area, med_int, peak, _, bllr in cands:
                            step_d = math.hypot(gx - w["x"], gy - w["y"])
                            if step_d > max_step:
                                continue
                            if wall.phi is not None and wall.crossing_depth(w["x"], w["y"], gx, gy) > 2.0:
                                continue
                            dp = math.hypot(gx - px, gy - py)
                            sc = min(dp, step_d + 0.4 * L) / max(L, 1.0) - 0.12 * min(max(bllr, -1.0), 5.0)
                            if sc < best_sc:
                                best_sc = sc
                                best_c = (gx, gy, area, med_int, peak, bllr)

                    if best_c is not None:
                        gx, gy, area, med_int, peak, bllr = best_c
                        nvx = (gx - w["x"]) / max(1, df_last) * direction
                        nvy = (gy - w["y"]) / max(1, df_last) * direction
                        w["vx"] = 0.55 * w["vx"] + 0.45 * nvx
                        w["vy"] = 0.55 * w["vy"] + 0.45 * nvy
                        w["x"], w["y"], w["last_f"], w["missed"] = gx, gy, f, 0
                        w["pts"].append((f, gx, gy, area, peak, med_int, bllr))
                        trajs_out[w["tid"]][f] = (gx, gy, area, peak, med_int, bllr, w["vx"], w["vy"])
                        next_active.append(w)
                    else:
                        w["missed"] += 1
                        if w["missed"] <= max_missed:
                            w["x"], w["y"] = px, py
                            next_active.append(w)
                active = next_active

            for info in spawn_at.get(f, []):
                trajs_out[info["tid"]] = {}
                active.append(dict(tid=info["tid"], f0=f, last_f=f, x=info["x"], y=info["y"],
                                   vx=info["vx"], vy=info["vy"], missed=0, pts=[]))

    bwd_by_f = defaultdict(list)
    for t_tid, mp in bwd_trajs.items():
        for fi, vals in mp.items():
            bwd_by_f[fi].append((t_tid, vals[0], vals[1], vals[6], vals[7]))

    shared_frames = defaultdict(list)
    for s_tid, mp in fwd_trajs.items():
        for fi, (fx, fy, fa, fpk, fmi, fllr, fvx, fvy) in mp.items():
            for t_tid, bx, by, bvx, bvy in bwd_by_f.get(fi, []):
                if t_tid == s_tid or starts[t_tid]["f"] <= ends[s_tid]["f"]:
                    continue
                d = math.hypot(fx - bx, fy - by)
                if d <= 1.5 * L:
                    fsp, bsp = math.hypot(fvx, fvy), math.hypot(bvx, bvy)
                    cos_v = (fvx * bvx + fvy * bvy) / (fsp * bsp) if (fsp > 1.5 and bsp > 1.5) else 1.0
                    if cos_v >= -0.2:
                        shared_frames[(s_tid, t_tid)].append((fi, d, cos_v))

    mid_props = []
    for (s_tid, t_tid), hits in shared_frames.items():
        ef, sf = ends[s_tid]["f"], starts[t_tid]["f"]
        gap = sf - ef
        min_lock = max(3, int(round(0.10 * gap))) if gap >= 30 else (3 if gap >= 8 else (2 if gap >= 4 else 1))
        if len(hits) < min_lock:
            continue
        hits.sort(key=lambda z: z[0])
        mid_f, mid_d, _ = hits[len(hits) // 2]
        f_pts = [(ff, *vv[:6]) for ff, vv in sorted(fwd_trajs[s_tid].items()) if ef < ff <= mid_f]
        b_pts = [(ff, *vv[:6]) for ff, vv in sorted(bwd_trajs[t_tid].items()) if mid_f < ff < sf]
        mid_props.append(dict(src=s_tid, tgt=t_tid, via="mid_lock", meet_f=mid_f,
                              lock_frames=len(hits), hit_dist=mid_d, pts=f_pts + b_pts))

    raw_props = []
    for p in fwd_hits + bwd_hits + mid_props:
        s_tid, t_tid = p["src"], p["tgt"]
        if s_tid not in ends or t_tid not in starts:
            continue
        gs, gt = by_tid[s_tid], by_tid[t_tid]
        ef, sf = ends[s_tid]["f"], starts[t_tid]["f"]
        src_cut = int(p["meet_f"]) if (p["via"] == "bwd" and p["meet_f"] < ef) else ef
        tgt_cut = int(p["meet_f"]) if (p["via"] == "fwd" and p["meet_f"] > sf) else sf
        gs_c, gt_c = gs[gs.frame <= src_cut], gt[gt.frame >= tgt_cut]
        if len(gs_c) < 2 or len(gt_c) < 2:
            continue
        src_cut, tgt_cut = int(gs_c.frame.iloc[-1]), int(gt_c.frame.iloc[0])
        gap = tgt_cut - src_cut
        if gap <= 0 or gap > max_walk:
            continue
        bpts = sorted([pt for pt in p["pts"] if src_cut < pt[0] < tgt_cut], key=lambda z: z[0])
        ex, ey = float(gs_c.x.iloc[-1]), float(gs_c.y.iloc[-1])
        sx, sy = float(gt_c.x.iloc[0]), float(gt_c.y.iloc[0])
        chain_f = [src_cut] + [int(q[0]) for q in bpts] + [tgt_cut]
        chain_x = [ex] + [float(q[1]) for q in bpts] + [sx]
        chain_y = [ey] + [float(q[2]) for q in bpts] + [sy]
        dfs = np.diff(chain_f)
        if np.any(dfs <= 0) or np.any(dfs > max_missed + 1):
            continue
        steps = np.hypot(np.diff(chain_x), np.diff(chain_y))
        sps = steps / dfs
        if float(sps.max()) > 22.0:
            continue
        if wall.phi is not None:
            if any(wall.crossing_depth(chain_x[i], chain_y[i], chain_x[i + 1], chain_y[i + 1]) > 2.0
                   for i in range(len(dfs))):
                continue
        n_obs = len(bpts)
        hit_ratio = n_obs / max(1, gap - 1) if gap > 1 else 1.0
        mean_dim_llr = float(np.mean([q[6] for q in bpts])) if bpts else 1.0
        if gap >= 5 and (n_obs < 3 or hit_ratio < 0.45 or mean_dim_llr < 0.25):
            continue
        net_d = math.hypot(sx - ex, sy - ey)
        path_l = float(steps.sum())
        tort = path_l / max(net_d, 3.0 * L)
        if gap > 60 and tort > 7.5 and path_l > 300.0:
            continue
        score = (1.0 - min(1.0, hit_ratio)) + 0.12 * (float(sps.max()) / 22.0) - 0.06 * min(mean_dim_llr, 4.0) \
                + 0.06 * max(0.0, tort - 2.5) + 0.12 * (gap / max_walk)
        if p["via"] == "mid_lock":
            score -= 0.08 * min(1.0, p.get("lock_frames", 0) / 8.0)
        raw_props.append(dict(
            src=s_tid, tgt=t_tid, via=p["via"], src_cut=src_cut, tgt_cut=tgt_cut,
            gap=gap, n_hits=n_obs, hit_ratio=round(hit_ratio, 2), mean_dim_llr=round(mean_dim_llr, 2),
            lock_frames=p.get("lock_frames", 0), max_sp=round(float(sps.max()), 1),
            tort=round(tort, 2), score=round(score, 3), pts=bpts,
        ))

    best_by_pair = {}
    for p in raw_props:
        key = (p["src"], p["tgt"])
        if key not in best_by_pair or p["score"] < best_by_pair[key]["score"]:
            best_by_pair[key] = p
    props = list(best_by_pair.values())

    chosen = []
    if props:
        srcs = sorted({p["src"] for p in props})
        tgts = sorted({p["tgt"] for p in props})
        si = {s: i for i, s in enumerate(srcs)}
        ti = {t: i for i, t in enumerate(tgts)}
        big = 1e6
        M = np.full((len(srcs), len(tgts) + len(srcs)), big)
        for i in range(len(srcs)):
            M[i, len(tgts) + i] = 0.72
        lut = {}
        for p in props:
            r, c = si[p["src"]], ti[p["tgt"]]
            if p["score"] < M[r, c]:
                M[r, c] = p["score"]
                lut[(r, c)] = p
        rr, cc = linear_sum_assignment(M)
        opt_total = float(M[rr, cc].sum())
        for r, c in zip(rr, cc):
            if c < len(tgts) and (r, c) in lut:
                p = lut[(r, c)]
                has_comp = (np.sum(M[r, :len(tgts)] < big) > 1) or (np.sum(M[:, c] < big) > 1)
                margin, is_amb = math.inf, False
                if has_comp:
                    saved = M[r, c]
                    M[r, c] = big
                    _, ac = linear_sum_assignment(M)
                    alt_total = float(M[np.arange(len(srcs)), ac].sum())
                    M[r, c] = saved
                    if int(ac[r]) < len(tgts) or any(int(v) == c for v in ac):
                        margin = max(0.0, alt_total - opt_total)
                        is_amb = margin < 0.08
                p["margin"] = round(margin, 3) if math.isfinite(margin) else 999.0
                p["is_amb"] = is_amb
                if cfg.strong_mode or (not is_amb):
                    chosen.append(p)

    prev = {p["tgt"]: p["src"] for p in chosen}

    def root(tid):
        seen = set()
        while tid in prev and tid not in seen:
            seen.add(tid)
            tid = prev[tid]
        return tid

    out_pts = pts.copy()
    bridge_rows = []
    for p in chosen:
        s_tid, t_tid = p["src"], p["tgt"]
        out_pts = out_pts[~((out_pts.track_id == s_tid) & (out_pts.frame > p["src_cut"]))]
        out_pts = out_pts[~((out_pts.track_id == t_tid) & (out_pts.frame < p["tgt_cut"]))]
        for ff, gx, gy, area, peak, med_int, bllr in p["pts"]:
            bridge_rows.append({
                "frame": int(ff), "track_id": int(s_tid), "x": float(gx), "y": float(gy),
                "local_detection_area": float(area),
                "local_detection_median_intensity": float(med_int),
                "match_stage": "offline_dim_bridge", "match_cost": float(p["score"]),
                "point_type": "local_detection",
                "original_track_id": int(s_tid), "online_track_id": int(s_tid),
            })
    if bridge_rows:
        bdf = pd.DataFrame(bridge_rows)
        for c in out_pts.columns:
            if c not in bdf.columns:
                bdf[c] = np.nan
        out_pts = pd.concat([out_pts, bdf[out_pts.columns]], ignore_index=True)
    out_pts["track_id"] = out_pts["track_id"].map(lambda t: root(int(t)))
    out_pts = out_pts.sort_values(["track_id", "frame"]).drop_duplicates(["track_id", "frame"], keep="first").reset_index(drop=True)

    bmeta = pd.DataFrame([{k: v for k, v in p.items() if k != "pts"} for p in chosen])
    if out_dir is not None:
        bmeta.to_csv(Path(out_dir) / "offline_dim_bridges.csv", index=False)
    return out_pts, bmeta


def track_residual_dim_worms(pts: pd.DataFrame, dim_model: SelfCalibDimModel, roi: np.ndarray,
                             wall: WallModel, read_diff, L: float, v0: float, total_frames: int,
                             cfg: OfflineDimConfig) -> tuple[pd.DataFrame, int, int]:
    """Tier 2B: Track unoccupied-space residual dim/small-bright worms forward AND symmetrically
    extend confirmed residual tracks backward in time (zero interference with Tier-1 / Tier-2A)."""
    if not dim_model.ready or total_frames <= 0:
        return pd.DataFrame(), 0, 0

    real_base = pts[pts.point_type == "local_detection"]
    by_f_occ = {int(f): g[["x", "y"]].to_numpy(float) for f, g in real_base.groupby("frame", sort=False)}
    next_id = (int(pts.track_id.max()) if len(pts) else 0) + 10000
    active, finished = [], []
    H, W = roi.shape[:2]
    roi_pos = roi > 0
    touch_r = int(round(1.5 * L))
    min_occ_d = 2.0 * L
    max_missed = int(cfg.res_max_missed)

    # Forward pass across unoccupied ROI
    for fi in range(total_frames):
        raw = read_diff(fi)
        if raw is None:
            continue
        enh, sm = dim_model._enhance(raw)
        occ = by_f_occ.get(fi, np.zeros((0, 2)))
        mask = roi_pos & (sm >= 3.5)
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        banned = set()
        if n > 1 and len(occ):
            for ox, oy in occ:
                lx, ly = int(round(ox)), int(round(oy))
                xa, xb = max(0, lx - touch_r), min(W, lx + touch_r + 1)
                ya, yb = max(0, ly - touch_r), min(H, ly + touch_r + 1)
                if xa < xb and ya < yb:
                    for lb in np.unique(lab[ya:yb, xa:xb]):
                        if lb > 0:
                            banned.add(int(lb))

        cand_info, cand_feats = [], []
        for i in range(1, n):
            if i in banned:
                continue
            area = int(st[i, cv2.CC_STAT_AREA])
            if area < 6 or area > 420:
                continue
            bx0, by0, bw, bh = st[i, :4]
            sub_m = (lab[by0:by0 + bh, bx0:bx0 + bw] == i)
            sub_w = np.maximum(0.0, sm[by0:by0 + bh, bx0:bx0 + bw]) * sub_m
            wsum = float(sub_w.sum())
            if wsum <= 1e-6:
                continue
            ys, xs = np.mgrid[by0:by0 + bh, bx0:bx0 + bw]
            gx = float((xs * sub_w).sum() / wsum)
            gy = float((ys * sub_w).sum() / wsum)
            if len(occ) and float(np.hypot(occ[:, 0] - gx, occ[:, 1] - gy).min()) < min_occ_d:
                continue
            ft = blob_feats_fast(enh, sm, gx, gy, L, dim_model.geom)
            if ft is None:
                continue
            raw_vals = enh[by0:by0 + bh, bx0:bx0 + bw][sub_m]
            cand_info.append((gx, gy, area, float(np.median(raw_vals)), float(sm[by0:by0 + bh, bx0:bx0 + bw][sub_m].max())))
            cand_feats.append(ft)

        blobs = []
        if cand_feats:
            llrs = dim_model.score_batch(np.asarray(cand_feats, float))
            for info, llr in zip(cand_info, llrs):
                if llr >= 0.0:
                    blobs.append((*info, float(llr)))

        matched_t, matched_b = set(), set()
        if active and blobs:
            big = 1e6
            M = np.full((len(active), len(blobs) + len(active)), big)
            for i in range(len(active)):
                M[i, len(blobs) + i] = 1.0
            for i, tr in enumerate(active):
                df = fi - tr["last_f"]
                damp = 0.85 ** tr["missed"]
                px = tr["x"] + tr["vx"] * df * damp
                py = tr["y"] + tr["vy"] * df * damp
                sp = math.hypot(tr["vx"], tr["vy"])
                R = min(4.5 * L, max(2.2 * L, 1.8 * sp * df + 1.8 * L) + 0.5 * L * tr["missed"])
                max_step = min(22.0 * df, max(2.8 * L, 2.0 * max(sp, 0.55 * v0) * df + 1.2 * L))
                for j, (bx, by, ba, bmi, bpk, bllr) in enumerate(blobs):
                    d_step = math.hypot(bx - tr["x"], by - tr["y"])
                    d_pred = math.hypot(bx - px, by - py)
                    d_use = min(d_pred, d_step + 0.35 * L)
                    if d_step > max_step or d_use > R:
                        continue
                    if wall.phi is not None and wall.crossing_depth(tr["x"], tr["y"], bx, by) > 2.0:
                        continue
                    cost = d_use / max(R, 1.0)
                    if cost < 1.0:
                        M[i, j] = cost
            rr, cc = linear_sum_assignment(M)
            for r, c in zip(rr, cc):
                if c < len(blobs) and M[r, c] < 1.0:
                    matched_t.add(r)
                    matched_b.add(c)
                    tr = active[r]
                    bx, by, ba, bmi, bpk, bllr = blobs[c]
                    df = fi - tr["last_f"]
                    nvx, nvy = (bx - tr["x"]) / max(1, df), (by - tr["y"]) / max(1, df)
                    if len(tr["pts"]) >= 2:
                        tr["vx"] = 0.55 * tr["vx"] + 0.45 * nvx
                        tr["vy"] = 0.55 * tr["vy"] + 0.45 * nvy
                    else:
                        tr["vx"], tr["vy"] = nvx, nvy
                    tr["x"], tr["y"], tr["last_f"], tr["missed"] = bx, by, fi, 0
                    tr["pts"].append((fi, bx, by, ba, bmi, bpk, bllr, "offline_residual_dim"))

        still_active = []
        for i, tr in enumerate(active):
            if i in matched_t:
                still_active.append(tr)
            else:
                tr["missed"] += 1
                if tr["missed"] <= max_missed:
                    still_active.append(tr)
                else:
                    finished.append(tr)
        active = still_active

        for j, (bx, by, ba, bmi, bpk, bllr) in enumerate(blobs):
            if j in matched_b or bllr < 0.25:
                continue
            active.append(dict(
                tid=next_id, x=bx, y=by, vx=0.0, vy=0.0, last_f=fi, missed=0,
                pts=[(fi, bx, by, ba, bmi, bpk, bllr, "offline_residual_dim")],
            ))
            next_id += 1

    # Filter to confirmed moving residual dim tracks
    confirmed = []
    for tr in finished + active:
        tpts = tr["pts"]
        if len(tpts) < cfg.res_min_points:
            continue
        xs = np.array([p[1] for p in tpts])
        ys = np.array([p[2] for p in tpts])
        llrs = np.array([p[6] for p in tpts])
        span = math.hypot(float(xs.max() - xs.min()), float(ys.max() - ys.min()))
        if span < cfg.res_min_span_L * L or float(llrs.mean()) < cfg.res_min_mean_llr:
            continue
        confirmed.append(tr)

    if not confirmed:
        return pd.DataFrame(), 0, 0

    # Symmetric backward extension on confirmed residual dim tracks (single reverse sweep!)
    occ_bwd = defaultdict(list)
    for fi, arr in by_f_occ.items():
        for ox, oy in arr:
            occ_bwd[fi].append((-1, float(ox), float(oy)))
    for tr in confirmed:
        for p in tr["pts"]:
            occ_bwd[int(p[0])].append((int(tr["tid"]), float(p[1]), float(p[2])))

    spawn_bwd = defaultdict(list)
    tr_by_tid = {}
    for tr in confirmed:
        tr_by_tid[tr["tid"]] = tr
        tpts = tr["pts"]
        sf = int(tpts[0][0])
        if sf > 1 and cfg.res_backward_max_walk > 0:
            k = min(5, len(tpts))
            df = max(1, int(tpts[k - 1][0] - tpts[0][0]))
            vx = (tpts[k - 1][1] - tpts[0][1]) / df
            vy = (tpts[k - 1][2] - tpts[0][2]) / df
            spawn_bwd[sf].append(dict(tid=tr["tid"], f0=sf, last_f=sf, x=tpts[0][1], y=tpts[0][2],
                                      vx=vx, vy=vy, missed=0, bwd_pts=[]))

    bwd_added = 0
    bwd_active = []
    for fi in range(total_frames - 1, -1, -1):
        if bwd_active:
            raw = read_diff(fi)
            enh, sm = dim_model._enhance(raw) if raw is not None else (None, None)
            occ_all = occ_bwd.get(fi, [])
            next_b = []
            for w in bwd_active:
                if abs(fi - w["f0"]) > cfg.res_backward_max_walk:
                    continue
                damp = 0.85 ** w["missed"]
                px = w["x"] - w["vx"] * damp
                py = w["y"] - w["vy"] * damp
                sp = math.hypot(w["vx"], w["vy"])
                R = min(4.2 * L, max(2.2 * L, 1.5 * sp + 1.6 * L) + 0.4 * L * w["missed"])
                df_last = abs(fi - w["last_f"])
                max_step = min(22.0 * df_last, max(2.6 * L, 1.8 * max(sp, 0.55 * v0) * df_last + 1.2 * L))
                best_c, best_sc = None, 1e9
                if enh is not None:
                    occ_xy = [(ox, oy) for otid, ox, oy in occ_all
                              if otid != w["tid"] and abs(ox - px) < R + 30 and abs(oy - py) < R + 30]
                    cands = local_dim_candidates(enh, sm, roi, px, py, R, occ_xy, dim_model, L, min_llr=0.0)
                    for gx, gy, area, med_int, peak, _, bllr in cands:
                        step_d = math.hypot(gx - w["x"], gy - w["y"])
                        if step_d > max_step:
                            continue
                        if wall.phi is not None and wall.crossing_depth(w["x"], w["y"], gx, gy) > 2.0:
                            continue
                        dp = math.hypot(gx - px, gy - py)
                        sc = min(dp, step_d + 0.4 * L) / max(L, 1.0) - 0.12 * min(max(bllr, 0.0), 5.0)
                        if sc < best_sc:
                            best_sc = sc
                            best_c = (gx, gy, area, med_int, peak, bllr)
                if best_c is not None:
                    gx, gy, area, med_int, peak, bllr = best_c
                    nvx = (w["x"] - gx) / max(1, df_last)
                    nvy = (w["y"] - gy) / max(1, df_last)
                    w["vx"] = 0.55 * w["vx"] + 0.45 * nvx
                    w["vy"] = 0.55 * w["vy"] + 0.45 * nvy
                    w["x"], w["y"], w["last_f"], w["missed"] = gx, gy, fi, 0
                    pt_rec = (fi, gx, gy, area, med_int, peak, bllr, "offline_residual_dim_bwd")
                    w["bwd_pts"].append(pt_rec)
                    occ_bwd[fi].append((w["tid"], gx, gy))
                    next_b.append(w)
                else:
                    w["missed"] += 1
                    if w["missed"] <= max_missed:
                        w["x"], w["y"] = px, py
                        next_b.append(w)
            bwd_active = next_b
        for w in spawn_bwd.get(fi, []):
            bwd_active.append(w)
        # Attach finished backward points when walkers retire or at fi==0
        if fi == 0:
            for w in bwd_active:
                if w["bwd_pts"]:
                    tr_by_tid[w["tid"]]["pts"] = list(reversed(w["bwd_pts"])) + tr_by_tid[w["tid"]]["pts"]
                    bwd_added += len(w["bwd_pts"])
    # Also collect backward points from walkers that stopped before fi==0
    for sf_list in spawn_bwd.values():
        for w in sf_list:
            if w["bwd_pts"] and tr_by_tid[w["tid"]]["pts"][0][0] > w["bwd_pts"][-1][0]:
                tr_by_tid[w["tid"]]["pts"] = list(reversed(w["bwd_pts"])) + tr_by_tid[w["tid"]]["pts"]
                bwd_added += len(w["bwd_pts"])

    rows = []
    for tr in confirmed:
        for fi, bx, by, ba, bmi, bpk, bllr, stage in tr["pts"]:
            rows.append({
                "frame": int(fi), "track_id": int(tr["tid"]),
                "x": float(bx), "y": float(by),
                "local_detection_area": float(ba),
                "local_detection_median_intensity": float(bmi),
                "match_stage": stage, "match_cost": 0.0,
                "point_type": "local_detection",
                "original_track_id": int(tr["tid"]),
                "online_track_id": int(tr["tid"]),
            })
    return pd.DataFrame(rows), len(confirmed), bwd_added


def apply_offline_dim_rescue(pts: pd.DataFrame, ghost_windows: pd.DataFrame | None,
                             roi: np.ndarray, wall: WallModel, read_diff,
                             L: float, v0: float, total_frames: int,
                             cfg: OfflineDimConfig, out_dir: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Run Tier 2A (self-calibrated dim-gap bridging) + Tier 2B (unoccupied residual dim tracking
    with symmetric backward extension) cleanly on top of Tier-1 stitched tracks."""
    info = {
        "dim_model_auc": 0.0,
        "dim_bridges": 0,
        "dim_bridge_pts": 0,
        "dim_residual_tracks": 0,
        "dim_residual_pts": 0,
        "dim_residual_bwd_pts": 0,
    }
    if not cfg.enabled or pts.empty:
        return pts, info

    model = SelfCalibDimModel(L, contrast_factor=cfg.contrast_factor).fit(pts, ghost_windows, read_diff, roi)
    info["dim_model_auc"] = round(model.auc, 4)
    if not model.ready:
        return pts, info

    out_pts = pts.copy()
    if cfg.bridge_gaps:
        out_pts, bmeta = bridge_dim_gaps(out_pts, model, roi, wall, read_diff, L, v0, total_frames, cfg, out_dir=out_dir)
        info["dim_bridges"] = int(len(bmeta))
        info["dim_bridge_pts"] = int(bmeta["n_hits"].sum()) if len(bmeta) and "n_hits" in bmeta else 0

    if cfg.track_residual:
        res_df, n_res_tr, n_bwd = track_residual_dim_worms(out_pts, model, roi, wall, read_diff, L, v0, total_frames, cfg)
        info["dim_residual_tracks"] = int(n_res_tr)
        info["dim_residual_pts"] = int(len(res_df))
        info["dim_residual_bwd_pts"] = int(n_bwd)
        if len(res_df):
            for c in out_pts.columns:
                if c not in res_df.columns:
                    res_df[c] = np.nan
            out_pts = pd.concat([out_pts, res_df[out_pts.columns]], ignore_index=True)
            out_pts = out_pts.sort_values(["track_id", "frame"]).drop_duplicates(["track_id", "frame"], keep="first").reset_index(drop=True)
        if out_dir is not None:
            res_df.to_csv(Path(out_dir) / "offline_residual_dim_tracks.csv.gz", index=False)

    return out_pts, info
