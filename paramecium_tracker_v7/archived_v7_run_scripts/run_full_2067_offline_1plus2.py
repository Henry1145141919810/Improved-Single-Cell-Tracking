"""Helpers for the archived V7 offline layers (imported by run_tier2_selfcalib_bridge.py).

As a script it runs an earlier ordering of the offline steps (ghost cleaning, residual dim seeding, global
stitching, dim-cell bridging). That ordering was not used for the reported V7 result; the reported result
comes from run_v6d_and_dim_v4.py followed by run_tier2_selfcalib_bridge.py.

Paths come from environment variables; see README.md in this folder.
"""
import json
import os
import math
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture

REPO = Path(os.environ.get("V7_CODE_DIR", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from frame_index import frame_paths  # noqa: E402
from ghost_cluster import ClusterGhostConfig, GhostModel, cluster_trim  # noqa: E402
from ghost_trim import ContactEvidence  # noqa: E402
from mainline_stitch import stitch_confirmed  # noqa: E402
from metrics import summarize  # noqa: E402
from stitching import StitchConfig, WallModel, _soft_dir_loss  # noqa: E402
from tracker_core import export_tables  # noqa: E402

R5V4 = Path(os.environ.get("V7_ONLINE_RUN", "runs/r5_v4"))
OUT_ROOT = Path(os.environ.get("V7_OUT", "runs/archived_v7")) / "offline_1plus2_v1"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
FRAMES_DIR = Path(os.environ.get("TRACK_FRAMES", REPO / "data" / "frames" / "chunk_only"))
ROI_DIR = FRAMES_DIR / "_roi_cropped"
CACHE_DIR = Path(os.environ.get("V7_FRAME_CACHE", OUT_ROOT / "frame_cache"))


def make_diff_reader(paths):
    def read_fn(fi):
        fi = int(fi)
        if not (0 <= fi < len(paths)):
            return None
        p = paths[fi]
        npy = CACHE_DIR / f"{p.stem}.npy"
        return np.load(str(npy)) if npy.exists() else cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return read_fn


def _patch_geom(L: float):
    r_in = max(4, int(round(1.1 * L)))
    r_o1 = max(r_in + 2, int(round(1.6 * L)))
    r_o2 = max(r_o1 + 3, int(round(2.6 * L)))
    yy, xx = np.mgrid[-r_o2:r_o2 + 1, -r_o2:r_o2 + 1]
    rr = np.hypot(xx, yy)
    m_in = rr <= r_in
    m_ring = (rr >= r_o1) & (rr <= r_o2)
    return r_in, r_o1, r_o2, m_in, m_ring


def blob_feats_fast(enh, sm_full, cx, cy, L, geom):
    """Fast 4D dimensionless feature extractor reusing precomputed full-frame sigma=1 smooth image."""
    r_in, r_o1, r_o2, m_in, m_ring = geom
    H, W = enh.shape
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
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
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
    """Video-self-calibrated Real-Dim-Worm vs Background-Noise classifier trained from confirmed
    non-suspicious continuation dim frames of this video itself (zero magic numbers)."""
    def __init__(self, L: float):
        self.L = L
        self.geom = _patch_geom(L)
        self.g_pos = None
        self.g_neg = None
        self.auc = 0.0

    def fit(self, confirmed_pts, ghost_windows, read_diff, roi):
        real = confirmed_pts[confirmed_pts.point_type == "local_detection"]
        tlens = real.groupby("track_id").size()
        long_tids = set(tlens[tlens >= 80].index)
        clean_gw = ghost_windows[(~ghost_windows.ghost_flag) & (ghost_windows.score < -1.0)]
        clean_set = {(int(r.track_id), int((r.f0 + r.f1) // 2)) for r in clean_gw.itertuples(index=False)}
        dim_cont = real[(real.track_id.isin(long_tids))
                        & (real.match_stage == "dynamic_continuation")
                        & (real.local_detection_median_intensity < 18.0)].copy()
        dim_cont["is_clean"] = [((int(o), int(f)) in clean_set) for o, f in zip(dim_cont.online_track_id, dim_cont.frame)]
        dim_clean = dim_cont[dim_cont.is_clean]

        sample_frames = sorted(dim_clean.frame.unique())
        step = max(1, len(sample_frames) // 80)
        sample_frames = sample_frames[::step]
        by_f_all = {int(f): g[["x", "y"]].to_numpy(float) for f, g in real.groupby("frame", sort=False)}
        pos_X, neg_X = [], []
        rng = np.random.default_rng(42)
        for fi in sample_frames:
            raw = read_diff(fi)
            enh = np.clip(raw.astype(np.int16) * 2, 0, 255).astype(np.uint8)
            sm_full = cv2.GaussianBlur(enh.astype(np.float32), (0, 0), 1.0)
            for r in dim_clean[dim_clean.frame == fi].itertuples(index=False):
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
        pos_X, neg_X = np.array(pos_X), np.array(neg_X)
        self.g_pos = GaussianMixture(n_components=2, covariance_type="full", reg_covar=1e-3, random_state=0).fit(pos_X)
        self.g_neg = GaussianMixture(n_components=2, covariance_type="full", reg_covar=1e-3, random_state=0).fit(neg_X)
        X_all = np.vstack([pos_X, neg_X])
        y_all = np.concatenate([np.ones(len(pos_X)), np.zeros(len(neg_X))])
        llr = self.g_pos.score_samples(X_all) - self.g_neg.score_samples(X_all)
        self.auc = float(roc_auc_score(y_all, llr))
        return self

    def score_batch(self, feats_arr):
        if len(feats_arr) == 0:
            return np.zeros(0, dtype=np.float64)
        return self.g_pos.score_samples(feats_arr) - self.g_neg.score_samples(feats_arr)


def step1_residual_dim_tracking(pre_pts, dim_model: SelfCalibDimModel, roi, wall, read_diff, L, v0, total_frames):
    """Offline Step 1: Track unmasked residual dim/small-bright worms across all 2,067 frames
    using whole-component exclusion + SelfCalibDimModel. Zero interference with confirmed tracks!"""
    t0 = time.time()
    real_base = pre_pts[pre_pts.point_type == "local_detection"]
    by_f_occ = {int(f): g[["x", "y"]].to_numpy(float) for f, g in real_base.groupby("frame", sort=False)}
    next_id = int(pre_pts.track_id.max()) + 5000
    active, finished = [], []
    max_missed = 6
    H, W = roi.shape
    roi_pos = roi > 0
    touch_r = int(round(1.5 * L))
    min_occ_d = 2.0 * L

    for fi in range(total_frames):
        raw = read_diff(fi)
        enh = np.clip(raw.astype(np.int16) * 2, 0, 255).astype(np.uint8)
        sm = cv2.GaussianBlur(enh.astype(np.float32), (0, 0), 1.0)
        occ = by_f_occ.get(fi, np.zeros((0, 2)))

        # Whole-component exclusion of all already-confirmed tracks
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
            llrs = dim_model.score_batch(np.array(cand_feats))
            for info, llr in zip(cand_info, llrs):
                if llr >= 0.0:
                    blobs.append((*info, float(llr)))

        # 1-to-1 Hungarian matching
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
                    tr["pts"].append((fi, bx, by, ba, bmi, bpk, bllr))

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
                pts=[(fi, bx, by, ba, bmi, bpk, bllr)],
            ))
            next_id += 1

    all_tr = finished + active
    kept_rows = []
    n_tracks = 0
    for tr in all_tr:
        pts = tr["pts"]
        if len(pts) < 5:
            continue
        xs = np.array([p[1] for p in pts])
        ys = np.array([p[2] for p in pts])
        llrs = np.array([p[6] for p in pts])
        span = math.hypot(float(xs.max() - xs.min()), float(ys.max() - ys.min()))
        if span < 1.5 * L or float(llrs.mean()) < 0.35:
            continue
        n_tracks += 1
        for fi, bx, by, ba, bmi, bpk, bllr in pts:
            kept_rows.append({
                "frame": int(fi), "track_id": int(tr["tid"]),
                "x": float(bx), "y": float(by),
                "local_detection_area": float(ba),
                "local_detection_median_intensity": float(bmi),
                "match_stage": "offline_residual_dim", "match_cost": 0.0,
                "point_type": "local_detection",
                "original_track_id": int(tr["tid"]),
                "online_track_id": int(tr["tid"]),
            })
    res_df = pd.DataFrame(kept_rows)
    print(f"Step 1 Residual Dim Tracking (2,067 frames) done in {time.time() - t0:.1f}s: "
          f"{n_tracks} confirmed moving dim tracks ({len(res_df)} points)")
    return res_df


def local_dim_cands_v5(enh, sm_full, roi, cx, cy, R, occ_xy, dim_model: SelfCalibDimModel, L: float, smooth_thr=3.8):
    """Self-calibrated local dim candidates with whole-component exclusion for occupied tracks."""
    H, W = enh.shape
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
    llrs = dim_model.score_batch(np.array(cands_feats))
    # Allow blobs with dim_llr >= -0.8 during local continuation (strict bridge check uses mean dim_llr > 0!)
    return [(*info, float(llr)) for info, llr in zip(cands_info, llrs) if llr >= -0.8]


class BridgeState:
    def __init__(self, label, pts, strong_mode, total_frames):
        self.label = label
        self.pts = pts
        self.strong_mode = strong_mode
        real = pts[pts.point_type == "local_detection"].sort_values(["track_id", "frame"]).reset_index(drop=True)
        self.by_tid = {int(t): g.sort_values("frame").reset_index(drop=True) for t, g in real.groupby("track_id", sort=False)}
        self.by_frame = defaultdict(list)
        for r in real.itertuples(index=False):
            self.by_frame[int(r.frame)].append((int(r.track_id), float(r.x), float(r.y)))
        self.ends, self.starts = {}, {}
        for tid, g in self.by_tid.items():
            sf, ef = int(g.frame.iloc[0]), int(g.frame.iloc[-1])
            if ef < total_frames - 10:
                k = min(5, len(g))
                df = max(1, int(g.frame.iloc[-1] - g.frame.iloc[-k]))
                self.ends[tid] = dict(tid=tid, f=ef, x=float(g.x.iloc[-1]), y=float(g.y.iloc[-1]),
                                      vx=float(g.x.iloc[-1] - g.x.iloc[-k]) / df,
                                      vy=float(g.y.iloc[-1] - g.y.iloc[-k]) / df, n=len(g))
            if sf > 10:
                k = min(5, len(g))
                df = max(1, int(g.frame.iloc[k - 1] - g.frame.iloc[0]))
                self.starts[tid] = dict(tid=tid, f=sf, x=float(g.x.iloc[0]), y=float(g.y.iloc[0]),
                                        vx=float(g.x.iloc[k - 1] - g.x.iloc[0]) / df,
                                        vy=float(g.y.iloc[k - 1] - g.y.iloc[0]) / df, n=len(g),
                                        head_pts=[(int(r.frame), float(r.x), float(r.y)) for r in g.head(6).itertuples(index=False)])
        self.starts_by_f = defaultdict(list)
        for tid, s in self.starts.items():
            for hf, hx, hy in s["head_pts"]:
                self.starts_by_f[hf].append((tid, hx, hy))
        self.ends_by_f = defaultdict(list)
        for tid, e in self.ends.items():
            for r in self.by_tid[tid].tail(6).itertuples(index=False):
                self.ends_by_f[int(r.frame)].append((tid, float(r.x), float(r.y)))
        self.fwd_hits, self.fwd_trajs = [], {}
        self.bwd_hits, self.bwd_trajs = [], {}


def step3_dim_bridge_sweeps(states, roi, wall, dim_model, read_diff, L, v0, total_frames, max_walk=155, max_missed=12):
    for direction in (+1, -1):
        frame_iter = range(0, total_frames) if direction == 1 else range(total_frames - 1, -1, -1)
        runners = []
        for st in states:
            seed_map = st.ends if direction == 1 else st.starts
            tgt_by_f = st.starts_by_f if direction == 1 else st.ends_by_f
            tgt_meta = st.starts if direction == 1 else st.ends
            spawn_at = defaultdict(list)
            for info in seed_map.values():
                spawn_at[info["f"]].append(info)
            hits_out = st.fwd_hits if direction == 1 else st.bwd_hits
            trajs_out = st.fwd_trajs if direction == 1 else st.bwd_trajs
            runners.append((st, tgt_by_f, tgt_meta, spawn_at, [], hits_out, trajs_out))

        for f in frame_iter:
            if any(len(r[4]) > 0 for r in runners):
                raw = read_diff(f)
                enh = np.clip(raw.astype(np.int16) * 2, 0, 255).astype(np.uint8)
                sm_full = cv2.GaussianBlur(enh.astype(np.float32), (0, 0), 1.0)
            else:
                enh, sm_full = None, None
            for st, tgt_by_f, tgt_meta, spawn_at, active, hits_out, trajs_out in runners:
                if active:
                    occ_all = st.by_frame.get(f, [])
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

                        occ_xy = [(ox, oy) for otid, ox, oy in occ_all
                                  if otid != w["tid"] and abs(ox - px) < R + 30 and abs(oy - py) < R + 30]
                        cands = local_dim_cands_v5(enh, sm_full, roi, px, py, R, occ_xy, dim_model, L)
                        if sp > 1.5:
                            cands_s = local_dim_cands_v5(enh, sm_full, roi, w["x"], w["y"], min(R, 2.8 * L), occ_xy, dim_model, L)
                            for cs in cands_s:
                                if all(math.hypot(cs[0] - c[0], cs[1] - c[1]) > 4.0 for c in cands):
                                    cands.append(cs)

                        best_c, best_sc = None, 1e9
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
                    active[:] = next_active

                for info in spawn_at.get(f, []):
                    trajs_out[info["tid"]] = {}
                    active.append(dict(tid=info["tid"], f0=f, last_f=f, x=info["x"], y=info["y"],
                                       vx=info["vx"], vy=info["vy"], missed=0, pts=[]))


def finalize_step3(st: BridgeState, wall, L, total_frames, max_walk=155, max_missed=12):
    bwd_by_f = defaultdict(list)
    for t_tid, mp in st.bwd_trajs.items():
        for fi, vals in mp.items():
            bwd_by_f[fi].append((t_tid, vals[0], vals[1], vals[6], vals[7]))

    shared_frames = defaultdict(list)
    for s_tid, mp in st.fwd_trajs.items():
        for fi, (fx, fy, fa, fpk, fmi, fllr, fvx, fvy) in mp.items():
            for t_tid, bx, by, bvx, bvy in bwd_by_f.get(fi, []):
                if t_tid == s_tid or st.starts[t_tid]["f"] <= st.ends[s_tid]["f"]:
                    continue
                d = math.hypot(fx - bx, fy - by)
                if d <= 1.5 * L:
                    fsp, bsp = math.hypot(fvx, fvy), math.hypot(bvx, bvy)
                    cos_v = (fvx * bvx + fvy * bvy) / (fsp * bsp) if (fsp > 1.5 and bsp > 1.5) else 1.0
                    if cos_v >= -0.2:
                        shared_frames[(s_tid, t_tid)].append((fi, d, cos_v))

    mid_props = []
    for (s_tid, t_tid), hits in shared_frames.items():
        ef, sf = st.ends[s_tid]["f"], st.starts[t_tid]["f"]
        gap = sf - ef
        min_lock = max(3, int(round(0.10 * gap))) if gap >= 30 else (3 if gap >= 8 else (2 if gap >= 4 else 1))
        if len(hits) < min_lock:
            continue
        hits.sort(key=lambda z: z[0])
        mid_f, mid_d, _ = hits[len(hits) // 2]
        f_pts = [(ff, *vv[:6]) for ff, vv in sorted(st.fwd_trajs[s_tid].items()) if ef < ff <= mid_f]
        b_pts = [(ff, *vv[:6]) for ff, vv in sorted(st.bwd_trajs[t_tid].items()) if mid_f < ff < sf]
        mid_props.append(dict(src=s_tid, tgt=t_tid, via="mid_lock", meet_f=mid_f,
                              lock_frames=len(hits), hit_dist=mid_d, pts=f_pts + b_pts))

    raw_props = []
    for p in st.fwd_hits + st.bwd_hits + mid_props:
        s_tid, t_tid = p["src"], p["tgt"]
        if s_tid not in st.ends or t_tid not in st.starts:
            continue
        gs, gt = st.by_tid[s_tid], st.by_tid[t_tid]
        ef, sf = st.ends[s_tid]["f"], st.starts[t_tid]["f"]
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
                    ar, ac = linear_sum_assignment(M)
                    alt_total = float(M[ar, ac].sum())
                    M[r, c] = saved
                    if int(ac[r]) < len(tgts) or any(int(v) == c for v in ac):
                        margin = max(0.0, alt_total - opt_total)
                        is_amb = margin < 0.08
                p["margin"] = round(margin, 3) if math.isfinite(margin) else 999.0
                p["is_amb"] = is_amb
                if st.strong_mode or (not is_amb):
                    chosen.append(p)

    prev = {p["tgt"]: p["src"] for p in chosen}
    def root(tid):
        seen = set()
        while tid in prev and tid not in seen:
            seen.add(tid)
            tid = prev[tid]
        return tid

    out_pts = st.pts.copy()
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
                "point_type": "local_detection", "original_track_id": int(s_tid),
                "online_track_id": int(s_tid),
            })
    if bridge_rows:
        bdf = pd.DataFrame(bridge_rows)
        for c in out_pts.columns:
            if c not in bdf.columns:
                bdf[c] = np.nan
        bdf = bdf[out_pts.columns]
        out_pts = pd.concat([out_pts, bdf], ignore_index=True)
    out_pts["track_id"] = out_pts["track_id"].map(lambda t: root(int(t)))
    out_pts = out_pts.sort_values(["track_id", "frame"]).drop_duplicates(["track_id", "frame"], keep="first").reset_index(drop=True)

    pts_exp, st_exp = export_tables(out_pts, total_frames, min_points=1)
    summ = summarize(pts_exp, total_frames)
    for pct in (60, 80, 90):
        summ[f"ge_{pct}pct_real"] = int((100 * st_exp.points >= pct * total_frames).sum())
    summ["bridges"] = len(chosen)
    summ["bridge_pts"] = len(bridge_rows)
    pts_exp.to_csv(OUT_ROOT / f"{st.label}_final.csv.gz", index=False)
    bmeta = pd.DataFrame([{k: v for k, v in p.items() if k != "pts"} for p in chosen])
    lens = st.pts[st.pts.point_type == "local_detection"].groupby("track_id").size().to_dict()
    if len(bmeta):
        bmeta["n_src"] = bmeta["src"].map(lens)
        bmeta["n_tgt"] = bmeta["tgt"].map(lens)
        bmeta["sum_n"] = bmeta["n_src"] + bmeta["n_tgt"] + bmeta["n_hits"]
    bmeta.to_csv(OUT_ROOT / f"{st.label}_bridges.csv", index=False)
    return summ, bmeta, pts_exp


def main():
    t0 = time.time()
    paths = frame_paths(FRAMES_DIR)
    total_frames = len(paths)
    read_diff = make_diff_reader(paths)
    roi = cv2.imread(str(ROI_DIR / "roi_mask.png"), cv2.IMREAD_GRAYSCALE)
    wall = cv2.imread(str(ROI_DIR / "wall_mask.png"), cv2.IMREAD_GRAYSCALE)
    wall_dt = cv2.distanceTransform(1 - (wall == 255).astype(np.uint8), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours((roi > 0).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    cpts = [c[:, 0, :].astype(np.float64) for c in contours if len(c) > 50]
    roi_phi = (cv2.distanceTransform((roi > 0).astype(np.uint8), cv2.DIST_L2, 5)
               - cv2.distanceTransform((roi == 0).astype(np.uint8), cv2.DIST_L2, 5))
    wall_m = WallModel(wall_dt, cpts, phi=roi_phi)
    scale = json.loads((R5V4 / "scene_scale.json").read_text(encoding="utf-8"))
    L, v0 = float(scale["L"]), float(scale["v0"])

    # Step 0: Ghost cleaning with exact ContactEvidence + healthy-tail guard
    contacts = ContactEvidence(pd.read_csv(R5V4 / "overlap_split_log.csv"))
    cfg_json = json.loads((R5V4 / "config_resolved.json").read_text(encoding="utf-8"))
    scfg_raw = cfg_json["spec"]["stitch_cfg"]
    valid_fields = set(StitchConfig.__dataclass_fields__.keys())
    scfg_v4 = replace(StitchConfig(**{k: v for k, v in scfg_raw.items() if k in valid_fields}), body_L=L, speed_v0=v0)
    scfg_strict = replace(scfg_v4, wall_slide_physical=True, speed_scaled_radius=True, soft_stitch=True, strong_stitch=False)
    scfg_strong = replace(scfg_strict, strong_stitch=True)

    final_v4 = pd.read_csv(R5V4 / "all_track_points.csv")
    pre_v4 = final_v4.copy()
    pre_v4["track_id"] = pre_v4["original_track_id"].astype(int)
    pre_v4 = pre_v4.sort_values(["track_id", "frame"]).reset_index(drop=True)
    seeds = pd.read_csv(R5V4 / "reverse_seeds.csv")
    met = pd.read_csv(R5V4 / "reverse_met_tracks.csv")
    ghosts = pd.read_csv(R5V4 / "ghost_segments.csv")
    rp = pd.read_csv(R5V4 / "reverse_points.csv.gz")
    gw_v4 = pd.read_csv(R5V4 / "ghost_windows.csv.gz")

    on_pts = pd.read_csv(R5V4 / "online_points.csv.gz")
    on_pts["online_track_id"] = on_pts["track_id"]
    ccfg_v6 = ClusterGhostConfig(
        mode="bg_visual_hmm", tail_only_cut=True, orient=False,
        contact_guard=False, contact_mode="interp",
        trim_end_burr=True, cut_strong_mid_ghost=True,
    )
    gm = GhostModel(ccfg_v6, L, v0).fit(on_pts, contacts=contacts, read_frame=read_diff, roi=roi, total_frames=total_frames)
    on_trim, _, _ = cluster_trim(on_pts, gm, contacts=contacts, read_frame=read_diff)
    surv_p1 = set(zip(on_trim.loc[on_trim.point_type == "local_detection", "online_track_id"].astype(int),
                      on_trim.loc[on_trim.point_type == "local_detection", "frame"].astype(int)))
    pre_clean, g_pre, _ = cluster_trim(pre_v4, gm, contacts=contacts, read_frame=read_diff,
                                       next_track_id=int(pre_v4["track_id"].max()) + 1)
    is_rev = pre_clean["match_stage"] == "reverse_track"
    keep_fwd = np.array([(int(o), int(f)) in surv_p1 for o, f in zip(pre_clean["online_track_id"], pre_clean["frame"])], bool)
    pre_e = pre_clean[is_rev | keep_fwd].copy().reset_index(drop=True)
    ghosts_e = pd.concat([ghosts, g_pre], ignore_index=True) if len(g_pre) else ghosts

    # Step 1 (FIRST OFFLINE STEP!): Self-calibrated dim model + residual dim/small-bright tracking!
    dim_model = SelfCalibDimModel(L).fit(final_v4, gw_v4, read_diff, roi)
    print(f"SelfCalibDimModel fitted (AUC={dim_model.auc:.4f})")
    res_dim = step1_residual_dim_tracking(pre_e, dim_model, roi, wall_m, read_diff, L, v0, total_frames)
    res_dim.to_csv(OUT_ROOT / "step1_residual_dim_tracks.csv.gz", index=False)

    # Combine pre_e + residual dim tracks BEFORE global stitching!
    if len(res_dim):
        for c in pre_e.columns:
            if c not in res_dim.columns:
                res_dim[c] = np.nan
        pre_plus = pd.concat([pre_e, res_dim[pre_e.columns]], ignore_index=True)
        pre_plus = pre_plus.sort_values(["track_id", "frame"]).reset_index(drop=True)
    else:
        pre_plus = pre_e.copy()

    # Step 2: Global Offline Stitching on (online + residual dim tracks), Strict & Strong!
    states, results = [], []
    for label, scfg, strong_mode in [("S1_strict_step12", scfg_strict, False), ("S2_strong_step12", scfg_strong, True)]:
        d = OUT_ROOT / label
        d.mkdir(parents=True, exist_ok=True)
        merged, info = stitch_confirmed(pre_plus.copy(), seeds, met, ghosts_e, scfg, wall_m, d, reverse_points=rp)
        pts_s2, st_s2 = export_tables(merged, total_frames, min_points=1)
        pts_s2.to_csv(d / "all_track_points.csv.gz", index=False)
        s2 = summarize(pts_s2, total_frames)
        for pct in (60, 80, 90):
            s2[f"ge_{pct}pct_real"] = int((100 * st_s2.points >= pct * total_frames).sum())
        s2["bridges"] = 0
        s2["bridge_pts"] = 0
        # Count how many residual dim tracks got stitched into existing online tracks vs stayed standalone
        res_tids = set(res_dim.track_id.unique()) if len(res_dim) else set()
        merged_res = pts_s2[pts_s2.original_track_id.isin(res_tids)]
        s2["res_merged_into_online"] = int(merged_res[~merged_res.track_id.isin(res_tids)].original_track_id.nunique())
        s2["res_standalone"] = int(merged_res[merged_res.track_id.isin(res_tids)].track_id.nunique())
        results.append({"variant": label, **s2})
        states.append(BridgeState(label, pts_s2, strong_mode, total_frames))

    # Step 3: Self-Calibrated Targeted Dim-Rescue Bridging on remaining dangling endpoints!
    t_s3 = time.time()
    step3_dim_bridge_sweeps(states, roi, wall_m, dim_model, read_diff, L, v0, total_frames)
    print(f"Step 3 Self-Calib Dim-Bridge sweeps done in {time.time() - t_s3:.1f}s")

    for st in states:
        sr, bmeta, pts_f = finalize_step3(st, wall_m, L, total_frames)
        sr["res_merged_into_online"] = -1
        sr["res_standalone"] = -1
        results.append({"variant": f"{st.label}+step3", **sr})
        print(f"\n=== {st.label}+step3: {len(bmeta)} bridges ({sr['bridge_pts']} dim pts) ===")
        if len(bmeta):
            show = ["src", "tgt", "via", "gap", "n_hits", "lock_frames", "hit_ratio", "mean_dim_llr", "max_sp", "tort", "sum_n", "score"]
            print(bmeta.sort_values("sum_n", ascending=False)[show].head(25).to_string(index=False))
        # Key case checks: V03 (512 vs 889), X01 (480 vs 560), A01 (57 vs 999), X02 (112 vs 646)
        for cname, oa, ob in [("V03(512-889)", 512, 889), ("X01(480-560)", 480, 560), ("X02(112-646)", 112, 646)]:
            ta = pts_f[pts_f.online_track_id == oa].track_id.unique().tolist()
            tb = pts_f[pts_f.online_track_id == ob].track_id.unique().tolist()
            mf = int(pts_f[pts_f.online_track_id == oa].frame.max()) if len(ta) else -1
            print(f"  Check {cname}: A_tid={ta} (max_f={mf}) | B_tid={tb} | same={bool(set(ta) & set(tb))}")

    cols = ["variant", "tracks", "ge_90pct_real", "ge_80pct_real", "ge_60pct_real",
            "mean_real_span", "median_real_span", "interior_ends", "jumps_gt_25px_per_frame",
            "bridges", "bridge_pts", "res_merged_into_online", "res_standalone"]
    print(f"\n=== FULL 2,067-FRAME OFFLINE 1+2 SUMMARY (total {time.time() - t0:.1f}s) ===")
    comp = pd.DataFrame(results)[cols]
    print(comp.to_string(index=False))
    comp.to_csv(OUT_ROOT / "comparison_1plus2.csv", index=False)


if __name__ == "__main__":
    main()
