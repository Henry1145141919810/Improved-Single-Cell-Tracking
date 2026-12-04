"""Ghost segments from an anchored one-class density over window features (replaces the ghost_trim rule layers).

A window is `window` consecutive real points of one track. Its features are dimensionless:
  shape   Var_t[(a_{t+1} - a_t) / (dt * (a_{t+1} + a_t) / 2)]      area change rate (0 for a steady blob, round or not)
  step    Var_t[s_{t+1} - s_t] / L^2,  s_t = |p_{t+1} - p_t| / dt   step-length change (0 for a still worm)
  bright  log median(B / B0[match_stage])                            brightness relative to its detection path
  area    log median(A / A0[match_stage])
Variance features are log1p-scaled by their anchor median; every feature is then centred and scaled by the anchor
median / MAD. The density of real worms is a Gaussian mixture fitted on anchor windows (all points mutual_match);
a window's ghost score is its negative log density. A track enters a ghost run after `enter_k` consecutive windows
scoring above the anchors' `q_hi` quantile, the run extends both ways while the score stays above the `q_lo`
quantile, and windows that overlap a logged two-track contact never count (contacts are left to episode_swap and
duplicate_ride). A point is cut when the window centred on it is in the run (runs reaching a track end take the end
points too); the remainder after a cut gets a new track id. Output keeps the ghost_trim contract.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.mixture import GaussianMixture

from kinematics import end_speed, plausible

REAL = "local_detection"
FEATURES = ("shape", "step", "bright", "area")
SEGMENT_COLUMNS = ["track_id", "segment_track_id", "trim_start", "ghost_start", "ghost_end", "removed_points",
                   "remainder_track_id"]


@dataclass
class ClusterGhostConfig:
    window: int = 8
    enter_k: int = 4
    q_hi: float = 0.99
    q_lo: float = 0.95
    components: int = 3
    features: tuple = FEATURES
    anchor: str = "mutual"          # "mutual": all points mutual_match; "established": every window of long mostly-mutual tracks
    established_min_points: int = 200
    norm: str = "stage"             # "stage": B0, A0 per detection path; "global": one B0, A0 from mutual_match points
    contact_guard: bool = True
    max_anchor_windows: int = 40000
    random_state: int = 0
    # 11/29 round4 C (default off): 5th feature = weighted variance of unsigned axis changes.
    # Needs point columns aspect_ratio and orientation (RECORD_SHAPE=1). Turn on with GHOST_ORIENT=1
    # at the run_experiments call site, or pass orient=True. q_hi / q_lo / enter_k stay as given.
    orient: bool = False
    # 11/30 round 5 (default "" = off): "interp" -- at logged two-track contact frames the window features use x, y,
    # area and brightness linearly interpolated over the track's own non-contact points (merging / splitting no longer
    # inflates the shape / step variances), and every window is still scored (a ghost riding through a contact can
    # still be caught; the guard would skip it).  Only the features change; cuts apply to the real points.
    # 32 labelled segments on t2_final: 25/32 (no handling 23/32, guard 18-19/32).  Use with contact_guard=False.
    contact_mode: str = ""
    # 12/01 round 5 (default "oneclass" = legacy): "bg_visual_hmm" -- self-calibrated Background-vs-Real Visual+Motion
    # 2-class EM + 2-state HMM. Calibrates P(log_pr, img_ncc, log_wander | Background) directly from empty-ROI
    # noise-peak-chasing walks on uncleaned frames (zero labels, zero thresholds, zero quantiles), updates a multi-comp
    # Real GMM via EM (covering bright, dim/defocused, and stationary worms), and runs Viterbi decoding. When
    # tail_only_cut=True, head/tail ghost runs are cut while mid-track ghost runs are flagged without splitting the
    # track ID unless pre/post segments fail dimensionless own-speed continuity (kinematics.plausible).
    mode: str = "oneclass"
    tail_only_cut: bool = True
    bg_samples: int = 500
    bg_components: int = 2
    em_iters: int = 5
    hmm_iters: int = 5
    # 12/02 r5_v6 (default False = legacy): trim sparse non-mutual boundary burrs immediately adjacent to a
    # confirmed head/tail ghost cut (points still inside the last ghost window or bridged by multi-frame gaps dt>1
    # before continuous real tracking resumes).
    trim_end_burr: bool = False
    # 12/02 r5_v6b (default False = legacy): cut sustained high-confidence middle ghost bridges (>= W windows
    # with strong BG/Real log-likelihood ratio >= 2.0, or opposing pre/post velocities) so Module 8 global
    # stitching can reassign the post-ghost real segment cleanly instead of letting a ghost bridge steal it.
    cut_strong_mid_ghost: bool = False


def _stage_medians(real: pd.DataFrame, column: str) -> dict:
    """Median per detection path; key None holds the overall median, used for paths not seen when fitting."""
    out = real.groupby("match_stage")[column].median().to_dict()
    out[None] = float(real[column].median())
    return out


def _w_axis(ar: np.ndarray) -> np.ndarray:
    """w(a) = (a^2-1)/(a^2+1) for a>1, else 0. Circular or non-finite axes contribute nothing."""
    ar = np.asarray(ar, float)
    ok = np.isfinite(ar) & (ar > 1.0)
    out = np.zeros(ar.shape, float)
    a = ar[ok]
    out[ok] = (a * a - 1.0) / (a * a + 1.0)
    return out


def _robust_orient_var(dth: np.ndarray, omega: np.ndarray) -> float:
    """Weighted variance about the mean after dropping the single largest turn.

    Steps with omega == 0 do not enter. After the drop, fewer than 3 steps -> 0
    (equivalently: fewer than 4 steps before the drop).
    """
    keep = omega > 0
    if int(keep.sum()) < 4:
        return 0.0
    dth, omega = dth[keep], omega[keep]
    drop = int(np.argmax(dth))
    dth = np.delete(dth, drop)
    omega = np.delete(omega, drop)
    sw = float(omega.sum())
    if sw <= 0 or dth.size < 3:
        return 0.0
    mu = float(np.dot(omega, dth) / sw)
    return float(np.dot(omega, (dth - mu) ** 2) / sw)


def _orient_windows(real: pd.DataFrame, window: int, v0: float) -> np.ndarray:
    """One orientation-change variance per window of `window` real points.

    Delta theta is the unsigned axis change in [0, pi/2] (axis period pi).
    Step weight is min of the two ends' w(a). Motion weight is s/(s+v0).
    A step with dt != 1, a missing axis, or a non-finite aspect does not enter.
    No aspect_ratio / orientation columns -> all zeros (this dimension has no evidence).
    """
    n = len(real)
    nwin = n - window + 1
    if nwin <= 0:
        return np.empty(0)
    if "aspect_ratio" not in real.columns or "orientation" not in real.columns:
        return np.zeros(nwin)
    ar = real.aspect_ratio.to_numpy(float)
    th = real.orientation.to_numpy(float)
    has = np.isfinite(ar) & np.isfinite(th)
    ox = np.where(has, np.cos(th), 0.0)
    oy = np.where(has, np.sin(th), 0.0)
    frame = real.frame.to_numpy(float)
    dt = np.diff(frame)
    step = np.hypot(np.diff(real.x.to_numpy(float)), np.diff(real.y.to_numpy(float))) / np.maximum(dt, 1.0)
    both = has[:-1] & has[1:] & (dt == 1)
    dth = np.zeros(n - 1)
    if both.any():
        cross = np.abs(ox[:-1] * oy[1:] - oy[:-1] * ox[1:])
        dot = np.abs(ox[:-1] * ox[1:] + oy[:-1] * oy[1:])
        dth[both] = np.arctan2(cross[both], dot[both])
    ww = np.minimum(_w_axis(ar[:-1]), _w_axis(ar[1:]))
    v0 = float(v0) if v0 is not None and np.isfinite(v0) else float("nan")
    if not np.isfinite(v0) or v0 < 0:
        raise ValueError("orientation feature needs a finite non-negative v0")
    motion = step / (step + v0)
    omega = np.where(both, ww * motion, 0.0)
    D = sliding_window_view(dth, window - 1)
    O = sliding_window_view(omega, window - 1)
    return np.array([_robust_orient_var(D[j], O[j]) for j in range(nwin)])


def _interp_contacts(real: pd.DataFrame, contacts) -> pd.DataFrame:
    """one track's real points with x, y, area, brightness at logged contact frames replaced by linear
    interpolation over its own non-contact points (unchanged when there are no contacts, or only contacts)"""
    if contacts is None or real.empty:
        return real
    cf = contacts.evidence(real)
    if not cf:
        return real
    fr = real.frame.to_numpy(int)
    hit = np.isin(fr, np.fromiter(cf, dtype=int))
    if not hit.any() or hit.all():
        return real
    g = real.copy()
    for col in ("x", "y", "local_detection_area", "local_detection_median_intensity"):
        v = g[col].to_numpy(float).copy()
        v[hit] = np.interp(fr[hit], fr[~hit], v[~hit])
        g[col] = v
    return g


def _track_windows(real: pd.DataFrame, cfg: ClusterGhostConfig, L: float, b0: dict, a0: dict, v0=None):
    """Raw features (n_windows x 4, or x 5 when cfg.orient) and the anchor flag of one track."""
    W = cfg.window
    n = len(real)
    if n < W:
        return np.empty((0, 5 if cfg.orient else 4)), np.empty(0, bool)
    f = real.frame.to_numpy(float)
    x, y = real.x.to_numpy(float), real.y.to_numpy(float)
    a = real.local_detection_area.to_numpy(float)
    b = real.local_detection_median_intensity.to_numpy(float)
    stage = real.match_stage.to_numpy(object)
    dt = np.maximum(np.diff(f), 1.0)
    s = np.hypot(np.diff(x), np.diff(y)) / dt
    rate = np.diff(a) / (dt * np.maximum((a[1:] + a[:-1]) / 2.0, 1.0))
    ds = np.diff(s)
    b_rel = b / np.array([max(b0.get(st, b0[None]), 1e-6) for st in stage])
    a_rel = a / np.array([max(a0.get(st, a0[None]), 1e-6) for st in stage])
    shape = sliding_window_view(rate, W - 1).var(axis=1)
    step = sliding_window_view(ds, W - 2).var(axis=1) / (L * L)
    bright = np.log(np.maximum(np.median(sliding_window_view(b_rel, W), axis=1), 1e-6))
    area = np.log(np.maximum(np.median(sliding_window_view(a_rel, W), axis=1), 1e-6))
    anchor = sliding_window_view(stage == "mutual_match", W).all(axis=1)
    F = np.column_stack([shape, step, bright, area])
    if not cfg.orient:
        return F, anchor
    return np.column_stack([F, _orient_windows(real, W, v0)]), anchor


def _visual_geom(L: float):
    """Dimensionless visual patch geometry scaled purely by body length L."""
    r_in = max(2, int(round(0.75 * L)))
    r_o1 = max(r_in + 2, int(round(1.6 * L)))
    r_o2 = max(r_o1 + 3, int(round(3.0 * L)))
    r_p = max(4, int(round(1.6 * L)))
    yy, xx = np.ogrid[-r_o2:r_o2 + 1, -r_o2:r_o2 + 1]
    rr2 = xx * xx + yy * yy
    m_in = rr2 <= r_in * r_in
    m_ring = (rr2 >= r_o1 * r_o1) & (rr2 <= r_o2 * r_o2)
    n_in_top = max(5, int(m_in.sum()) // 4)
    k_rg90 = int(round(0.90 * (int(m_ring.sum()) - 1)))
    off_p = r_o2 - r_p
    sz_p = 2 * r_p + 1
    return r_in, r_o1, r_o2, r_p, m_in, m_ring, n_in_top, k_rg90, off_p, sz_p


def _compute_visual_cues(real: pd.DataFrame, read_frame, L: float, img_frames: np.ndarray | None = None):
    """Single-pass frame-by-frame computation of dimensionless peak_ratio and adjacent-frame img_ncc
    on uncleaned frames. Returns (peak_ratio, img_ncc) aligned to `real` row order."""
    n = len(real)
    peak_ratio = np.full(n, np.nan, dtype=np.float32)
    img_ncc = np.full(n, np.nan, dtype=np.float32)
    if n == 0:
        return peak_ratio, img_ncc
    _, _, r_o2, _, m_in, m_ring, n_in_top, k_rg90, off_p, sz_p = _visual_geom(L)
    if img_frames is None:
        img_frames = real["frame"].to_numpy(int)
    else:
        img_frames = np.asarray(img_frames, dtype=int)
    tids_all = real["track_id"].to_numpy(int)
    xs_all = real["x"].to_numpy(float)
    ys_all = real["y"].to_numpy(float)
    order = np.argsort(img_frames, kind="mergesort")
    sorted_f = img_frames[order]
    splits = np.flatnonzero(np.diff(sorted_f)) + 1
    groups = np.split(order, splits)
    prev_patch = {}
    for pos_idx in groups:
        f_int = int(img_frames[pos_idx[0]])
        if f_int < 0:
            continue
        try:
            im = read_frame(f_int)
        except (IndexError, KeyError):
            continue
        if im is None:
            continue
        h_img, w_img = im.shape[:2]
        padded = np.pad(im.astype(np.float32), r_o2, mode="constant", constant_values=0.0)
        xs = np.clip(np.rint(xs_all[pos_idx]).astype(int), 0, w_img - 1)
        ys = np.clip(np.rint(ys_all[pos_idx]).astype(int), 0, h_img - 1)
        tids = tids_all[pos_idx]
        for idx, tid, xi, yi in zip(pos_idx, tids, xs, ys):
            patch = padded[yi:yi + 2 * r_o2 + 1, xi:xi + 2 * r_o2 + 1]
            in_v = patch[m_in]
            rg_v = patch[m_ring]
            in_top = float(np.partition(in_v, len(in_v) - n_in_top)[-n_in_top:].mean())
            rg_p90 = float(np.partition(rg_v, k_rg90)[k_rg90])
            peak_ratio[idx] = (in_top + 1e-3) / max(rg_p90 + 1.0, 1.0)
            p_sm = patch[off_p:off_p + sz_p, off_p:off_p + sz_p]
            p0 = p_sm - float(p_sm.mean())
            nrm = float(np.linalg.norm(p0))
            prev = prev_patch.get(int(tid))
            if prev is not None and 0 < f_int - prev[0] <= 2 and nrm > 1e-6 and prev[2] > 1e-6:
                img_ncc[idx] = float(np.sum(prev[1] * p0) / (prev[2] * nrm))
            prev_patch[int(tid)] = (f_int, p0, nrm)
    return peak_ratio, img_ncc


def _sample_bg_peak_walks(real: pd.DataFrame, read_frame, roi, L: float, W: int,
                          n_frames: int, n_samples: int, random_state: int) -> np.ndarray:
    """Self-calibrate background ghost distribution by running W-frame local noise-peak-chasing walks
    inside empty ROI regions (>= 4*L from any real track). Returns (N, 3) array of
    [log(peak_ratio), img_ncc, log1p(wander / L)]."""
    _, _, r_o2, _, m_in, m_ring, n_in_top, k_rg90, off_p, sz_p = _visual_geom(L)
    sr = max(4, int(round(2.0 * L)))
    rng = np.random.default_rng(random_state)
    im0 = read_frame(0)
    h_img, w_img = im0.shape[:2]
    roi_mask = np.ones((h_img, w_img), dtype=bool) if roi is None else (np.asarray(roi) > 0)
    roi_inner = roi_mask.copy()
    if 2 * r_o2 < h_img and 2 * r_o2 < w_img:
        roi_inner[:r_o2, :] = False
        roi_inner[-r_o2:, :] = False
        roi_inner[:, :r_o2] = False
        roi_inner[:, -r_o2:] = False
    ry, rx = np.nonzero(roi_inner)
    if len(rx) == 0:
        ry, rx = np.nonzero(roi_mask)
    by_f_xy = {int(f): (g["x"].to_numpy(float), g["y"].to_numpy(float))
               for f, g in real.groupby("frame", sort=False)}
    max_start = max(0, int(n_frames) - W)
    n_starts = min(25, max_start + 1)
    lo_s = min(20, max_start) if max_start >= 40 else 0
    hi_s = max(lo_s, max_start - (20 if max_start >= 40 else 0))
    sample_starts = np.unique(np.linspace(lo_s, hi_s, n_starts).round().astype(int))
    per_start = max(1, int(math.ceil(n_samples / max(len(sample_starts), 1))))
    bg_feats = []
    for f0 in sample_starts:
        ims = []
        ok_frames = True
        for k in range(W):
            im_k = read_frame(int(f0 + k))
            if im_k is None:
                ok_frames = False
                break
            ims.append(np.pad(im_k.astype(np.float32), r_o2, mode="constant", constant_values=0.0))
        if not ok_frames:
            continue
        fx_, fy_ = by_f_xy.get(int(f0), (np.empty(0), np.empty(0)))
        n_try = min(len(rx), max(3 * per_start, 60))
        pts_idx = rng.choice(len(rx), size=n_try, replace=(len(rx) < n_try))
        got = 0
        for min_dist_mult in (4.0, 2.0, 0.0):
            min_d2 = (min_dist_mult * L) ** 2
            for pi in pts_idx:
                if got >= per_start:
                    break
                x0_, y0_ = float(rx[pi]), float(ry[pi])
                if min_d2 > 0 and len(fx_) and float(np.min((fx_ - x0_) ** 2 + (fy_ - y0_) ** 2)) < min_d2:
                    continue
                prs, nccs, wxs, wys = [], [], [], []
                prev_p = None
                wx, wy = x0_, y0_
                for k in range(W):
                    ix0 = int(np.clip(round(wx), 0, w_img - 1))
                    iy0 = int(np.clip(round(wy), 0, h_img - 1))
                    y_lo = max(0, iy0 + r_o2 - sr)
                    y_hi = min(ims[k].shape[0], iy0 + r_o2 + sr + 1)
                    x_lo = max(0, ix0 + r_o2 - sr)
                    x_hi = min(ims[k].shape[1], ix0 + r_o2 + sr + 1)
                    win_s = ims[k][y_lo:y_hi, x_lo:x_hi]
                    sm_s = cv2.blur(win_s, (3, 3))
                    dy_m, dx_m = np.unravel_index(int(np.argmax(sm_s)), sm_s.shape)
                    wx = float(np.clip(x_lo - r_o2 + dx_m, 0, w_img - 1))
                    wy = float(np.clip(y_lo - r_o2 + dy_m, 0, h_img - 1))
                    wxs.append(wx)
                    wys.append(wy)
                    xi = int(np.clip(round(wx), 0, w_img - 1))
                    yi = int(np.clip(round(wy), 0, h_img - 1))
                    patch = ims[k][yi:yi + 2 * r_o2 + 1, xi:xi + 2 * r_o2 + 1]
                    in_v, rg_v = patch[m_in], patch[m_ring]
                    in_top = float(np.partition(in_v, len(in_v) - n_in_top)[-n_in_top:].mean())
                    rg_p90 = float(np.partition(rg_v, k_rg90)[k_rg90])
                    prs.append((in_top + 1e-3) / max(rg_p90 + 1.0, 1.0))
                    p_sm = patch[off_p:off_p + sz_p, off_p:off_p + sz_p]
                    p0 = p_sm - float(p_sm.mean())
                    nrm = float(np.linalg.norm(p0))
                    if prev_p is not None and nrm > 1e-6 and prev_p[1] > 1e-6:
                        nccs.append(float(np.sum(prev_p[0] * p0) / (prev_p[1] * nrm)))
                    elif prev_p is not None:
                        nccs.append(0.0)
                    prev_p = (p0, nrm)
                wxs_a, wys_a = np.asarray(wxs), np.asarray(wys)
                path_bg = float(np.hypot(np.diff(wxs_a), np.diff(wys_a)).sum())
                net_bg = float(math.hypot(wxs_a[-1] - wxs_a[0], wys_a[-1] - wys_a[0]))
                w_bg = math.log1p(max(path_bg - net_bg, 0.0) / L)
                bg_feats.append((math.log(max(float(np.median(prs)), 1e-3)),
                                 float(np.median(nccs)) if nccs else 0.0, w_bg))
                got += 1
            if got >= per_start:
                break
    return np.asarray(bg_feats, dtype=float)


def _track_visual_windows(real: pd.DataFrame, pr: np.ndarray, nc: np.ndarray,
                          W: int, L: float, contacts=None, interp: bool = False) -> np.ndarray:
    """Build (n_windows, 3) features [log(peak_ratio), img_ncc, log1p(wander / L)] for one track."""
    n = len(real)
    if n < W:
        return np.empty((0, 3), dtype=float)
    feat_g = _interp_contacts(real, contacts) if (interp and contacts is not None) else real
    x, y = feat_g["x"].to_numpy(float), feat_g["y"].to_numpy(float)
    step_len = np.hypot(np.diff(x), np.diff(y))
    Xw, Yw = sliding_window_view(x, W), sliding_window_view(y, W)
    net_d = np.hypot(Xw[:, -1] - Xw[:, 0], Yw[:, -1] - Yw[:, 0])
    path_d = sliding_window_view(step_len, W - 1).sum(axis=1)
    log_w = np.log1p(np.maximum(path_d - net_d, 0.0) / L)
    pr_a = np.asarray(pr, dtype=float)
    if not np.isfinite(pr_a).all():
        fv_pr = float(np.nanmedian(pr_a)) if np.isfinite(pr_a).any() else 1.0
        pr_a = np.where(np.isfinite(pr_a), pr_a, fv_pr)
    nc_a = np.asarray(nc, dtype=float)
    if not np.isfinite(nc_a).all():
        fv_nc = float(np.nanmedian(nc_a)) if np.isfinite(nc_a).any() else 0.5
        nc_a = np.where(np.isfinite(nc_a), nc_a, fv_nc)
    log_pr = np.log(np.maximum(np.median(sliding_window_view(pr_a, W), axis=1), 1e-3))
    med_nc = np.median(sliding_window_view(nc_a, W), axis=1)
    return np.column_stack([log_pr, med_nc, log_w])


def _baum_welch_2state(tracks_ll, pi_g: float, iters: int = 5):
    """Learn shared 2-state HMM (0=Real, 1=Ghost) transition matrix A_tr and initial distribution pi0."""
    A_tr = np.array([[0.99, 0.01], [0.05, 0.95]], dtype=float)
    pi0 = np.array([1.0 - pi_g, pi_g], dtype=float)
    for _ in range(max(1, iters)):
        xi_sum = np.full((2, 2), 1e-3)
        pi_sum = np.full(2, 1e-3)
        logA = np.log(np.maximum(A_tr, 1e-12))
        logPi = np.log(np.maximum(pi0, 1e-12))
        for lr, lg in tracks_ll:
            T = len(lr)
            if T < 2:
                continue
            em = np.column_stack([lr, lg])
            alpha = np.empty((T, 2))
            alpha[0] = logPi + em[0]
            for t in range(1, T):
                m0 = max(alpha[t - 1, 0] + logA[0, 0], alpha[t - 1, 1] + logA[1, 0])
                m1 = max(alpha[t - 1, 0] + logA[0, 1], alpha[t - 1, 1] + logA[1, 1])
                alpha[t, 0] = m0 + math.log(
                    math.exp(alpha[t - 1, 0] + logA[0, 0] - m0) + math.exp(alpha[t - 1, 1] + logA[1, 0] - m0)
                ) + em[t, 0]
                alpha[t, 1] = m1 + math.log(
                    math.exp(alpha[t - 1, 0] + logA[0, 1] - m1) + math.exp(alpha[t - 1, 1] + logA[1, 1] - m1)
                ) + em[t, 1]
            beta = np.zeros((T, 2))
            for t in range(T - 2, -1, -1):
                for si in (0, 1):
                    v0 = logA[si, 0] + em[t + 1, 0] + beta[t + 1, 0]
                    v1 = logA[si, 1] + em[t + 1, 1] + beta[t + 1, 1]
                    mv = max(v0, v1)
                    beta[t, si] = mv + math.log(math.exp(v0 - mv) + math.exp(v1 - mv))
            mT = max(alpha[-1, 0], alpha[-1, 1])
            ll_T = mT + math.log(math.exp(alpha[-1, 0] - mT) + math.exp(alpha[-1, 1] - mT))
            pi_sum += np.exp(alpha[0] + beta[0] - ll_T)
            for si in (0, 1):
                for sj in (0, 1):
                    xi_sum[si, sj] += float(
                        np.sum(np.exp(alpha[:-1, si] + logA[si, sj] + em[1:, sj] + beta[1:, sj] - ll_T))
                    )
        A_tr = xi_sum / xi_sum.sum(axis=1, keepdims=True)
        pi0 = pi_sum / pi_sum.sum()
    return A_tr, pi0


def _viterbi_2state(lr: np.ndarray, lg: np.ndarray, logA: np.ndarray, logPi: np.ndarray) -> np.ndarray:
    T = len(lr)
    if T == 0:
        return np.empty(0, dtype=int)
    em = np.column_stack([lr, lg])
    if T == 1:
        return np.array([int(np.argmax(logPi + em[0]))], dtype=int)
    dp = np.empty((T, 2))
    ptr = np.zeros((T, 2), dtype=int)
    dp[0] = logPi + em[0]
    for t in range(1, T):
        for sj in (0, 1):
            c0 = dp[t - 1, 0] + logA[0, sj]
            c1 = dp[t - 1, 1] + logA[1, sj]
            if c0 >= c1:
                dp[t, sj] = c0 + em[t, sj]
                ptr[t, sj] = 0
            else:
                dp[t, sj] = c1 + em[t, sj]
                ptr[t, sj] = 1
    st = np.empty(T, dtype=int)
    st[-1] = int(np.argmax(dp[-1]))
    for t in range(T - 2, -1, -1):
        st[t] = ptr[t + 1, st[t + 1]]
    return st


def _cues_sig(real: pd.DataFrame):
    return (
        real["track_id"].to_numpy(int),
        real["frame"].to_numpy(int),
        real["x"].to_numpy(float),
        real["y"].to_numpy(float),
    )


class GhostModel:
    def __init__(self, cfg: ClusterGhostConfig, L: float, v0=None):
        self.cfg, self.L = cfg, L
        self.v0 = None if v0 is None else float(v0)
        if cfg.orient and "orient" not in cfg.features:
            cfg.features = tuple(cfg.features) + ("orient",)
        names = ("shape", "step", "bright", "area", "orient")
        self.cols = [names.index(c) for c in cfg.features]
        self._cached_cues = None

    def fit(self, points: pd.DataFrame, contacts=None, read_frame=None, roi=None, total_frames: int | None = None):
        if self.cfg.mode == "bg_visual_hmm":
            return self._fit_bg_visual_hmm(points, contacts=contacts, read_frame=read_frame,
                                           roi=roi, total_frames=total_frames)
        real = points[points.point_type == REAL]
        interp = self.cfg.contact_mode == "interp" and contacts is not None
        if self.cfg.norm == "global":
            sure = real[real.match_stage == "mutual_match"]
            self.b0 = {None: float(sure.local_detection_median_intensity.median())}
            self.a0 = {None: float(sure.local_detection_area.median())}
        else:
            self.b0 = _stage_medians(real, "local_detection_median_intensity")
            self.a0 = _stage_medians(real, "local_detection_area")
        feats, anchors = [], []
        for _, g in real.sort_values(["track_id", "frame"]).groupby("track_id", sort=False):
            F, anc = _track_windows(_interp_contacts(g, contacts) if interp else g, self.cfg, self.L, self.b0, self.a0, self.v0)
            if self.cfg.anchor == "established":
                anc = np.full(len(F), len(g) >= self.cfg.established_min_points
                              and (g.match_stage == "mutual_match").mean() >= 0.5)
            feats.append(F)
            anchors.append(anc)
        F, anc = np.vstack(feats), np.concatenate(anchors)
        A = F[anc]
        nfeat = F.shape[1]
        var_cols = list(range(min(2, nfeat))) + ([4] if nfeat > 4 else [])
        self.var_scale = np.ones(nfeat)
        for k in var_cols:
            med = float(np.median(A[:, k]))
            self.var_scale[k] = med if med > 0 else 1e-6
        Z = self._transform_raw(A)
        self.center = np.median(Z, axis=0)
        self.spread = 1.4826 * np.median(np.abs(Z - self.center), axis=0)
        self.spread[self.spread <= 0] = 1.0
        X = self._standardise(Z)
        rng = np.random.default_rng(self.cfg.random_state)
        if len(X) > self.cfg.max_anchor_windows:
            X = X[rng.choice(len(X), self.cfg.max_anchor_windows, replace=False)]
        self.gmm = GaussianMixture(self.cfg.components, covariance_type="full", n_init=3,
                                   random_state=self.cfg.random_state).fit(X)
        anchor_scores = -self.gmm.score_samples(self._standardise(self._transform_raw(A)))
        self.hi = float(np.quantile(anchor_scores, self.cfg.q_hi))
        self.lo = float(np.quantile(anchor_scores, self.cfg.q_lo))
        self.n_windows, self.n_anchor = len(F), int(anc.sum())
        return self

    def _fit_bg_visual_hmm(self, points: pd.DataFrame, contacts=None, read_frame=None,
                           roi=None, total_frames: int | None = None):
        if read_frame is None:
            raise ValueError("ClusterGhostConfig(mode='bg_visual_hmm') requires read_frame")
        cfg = self.cfg
        W = cfg.window
        real = points[points.point_type == REAL].copy()
        interp = cfg.contact_mode == "interp" and contacts is not None
        n_frames = int(total_frames) if total_frames is not None else (int(real["frame"].max()) + 1 if len(real) else W)
        pr, nc = _compute_visual_cues(real, read_frame, self.L)
        self._cached_cues = (_cues_sig(real), pr, nc)
        BG = _sample_bg_peak_walks(real, read_frame, roi, self.L, W, n_frames,
                                   cfg.bg_samples, cfg.random_state)
        n_bg_comp = min(cfg.bg_components, max(1, len(BG) // 10))
        self.gmm_bg = GaussianMixture(
            n_components=n_bg_comp, covariance_type="full", n_init=3,
            reg_covar=1e-4, random_state=cfg.random_state,
        ).fit(BG)
        self.n_bg_walks = len(BG)
        real_idx = real.assign(_pr=pr, _nc=nc).sort_values(["track_id", "frame"])
        all_V, lengths = [], []
        for _, g in real_idx.groupby("track_id", sort=False):
            V = _track_visual_windows(g, g["_pr"].to_numpy(), g["_nc"].to_numpy(),
                                      W, self.L, contacts=contacts, interp=interp)
            if len(V):
                all_V.append(V)
                lengths.append(len(V))
        V_all = np.vstack(all_V) if all_V else np.empty((0, 3), dtype=float)
        self.n_windows = len(V_all)
        self.n_anchor = len(V_all)
        rng = np.random.default_rng(cfg.random_state)
        n_real_comp = min(cfg.components, max(1, len(V_all) // 10))
        max_sub = max(60000, cfg.max_anchor_windows)
        ll_bg = self.gmm_bg.score_samples(V_all)
        ll_bg_self = self.gmm_bg.score_samples(BG)
        # Initialize Real GMM strictly outside the empty-ROI background core so a Real component
        # cannot latch onto the background noise cluster before EM separates them.
        init_mask = ll_bg < float(np.percentile(ll_bg_self, 10))
        init_idx = np.flatnonzero(init_mask)
        if len(init_idx) < max(20, 5 * n_real_comp):
            init_idx = np.flatnonzero(ll_bg < float(np.median(ll_bg)))
        if len(init_idx) < max(20, 5 * n_real_comp):
            init_idx = np.arange(len(V_all))
        if len(init_idx) > max_sub:
            init_idx = rng.choice(init_idx, max_sub, replace=False)
        self.gmm_real = GaussianMixture(
            n_components=n_real_comp, covariance_type="full", n_init=3,
            reg_covar=1e-4, random_state=cfg.random_state,
        ).fit(V_all[init_idx])
        ll_real = self.gmm_real.score_samples(V_all)
        pi_g = 0.02
        for it in range(max(1, cfg.em_iters)):
            a_r = math.log(max(1.0 - pi_g, 1e-9)) + ll_real
            a_g = math.log(max(pi_g, 1e-9)) + ll_bg
            m_ab = np.maximum(a_r, a_g)
            r_g = np.exp(a_g - (m_ab + np.log(np.exp(a_r - m_ab) + np.exp(a_g - m_ab))))
            pi_g = float(np.clip(r_g.mean(), 1e-4, 0.3))
            real_idx_arr = np.flatnonzero(r_g < 0.5)
            if len(real_idx_arr) >= max(20, 5 * n_real_comp):
                pick = (rng.choice(real_idx_arr, max_sub, replace=False)
                        if len(real_idx_arr) > max_sub else real_idx_arr)
                self.gmm_real = GaussianMixture(
                    n_components=n_real_comp, covariance_type="full", n_init=2,
                    reg_covar=1e-4, random_state=cfg.random_state + it,
                ).fit(V_all[pick])
                ll_real = self.gmm_real.score_samples(V_all)
        self.pi_g = pi_g
        tracks_ll = []
        off = 0
        for nw in lengths:
            tracks_ll.append((ll_real[off:off + nw], ll_bg[off:off + nw]))
            off += nw
        self.A_tr, self.pi0 = _baum_welch_2state(tracks_ll, pi_g, iters=cfg.hmm_iters)
        self.b0, self.a0, self.hi, self.lo = {}, {}, 0.0, 0.0
        return self

    def get_visual_cues(self, real: pd.DataFrame, read_frame, img_frames: np.ndarray | None = None):
        """Return cached (peak_ratio, img_ncc) if `real` matches fit input, else compute on demand."""
        if img_frames is None and self._cached_cues is not None:
            sig, pr, nc = self._cached_cues
            cur = _cues_sig(real)
            if len(cur[0]) == len(sig[0]) and all(np.array_equal(a, b) for a, b in zip(cur, sig)):
                return pr, nc
        return _compute_visual_cues(real, read_frame, self.L, img_frames=img_frames)

    def _transform_raw(self, F):
        Z = F.copy()
        nfeat = F.shape[1]
        for k in list(range(min(2, nfeat))) + ([4] if nfeat > 4 else []):
            Z[:, k] = np.log1p(F[:, k] / self.var_scale[k])
        return Z

    def _standardise(self, Z):
        return ((Z - self.center) / self.spread)[:, self.cols]

    def score(self, F):
        """Negative log density; windows with a non-finite feature score -inf (never ghost)."""
        out = np.full(len(F), -np.inf)
        if len(F) == 0:
            return out
        X = self._standardise(self._transform_raw(F))
        ok = np.isfinite(X).all(axis=1)
        if ok.any():
            out[ok] = -self.gmm.score_samples(X[ok])
        return out

    def summary(self) -> dict:
        if self.cfg.mode == "bg_visual_hmm":
            return {
                "mode": "bg_visual_hmm",
                "windows": self.n_windows,
                "bg_walks": self.n_bg_walks,
                "pi_ghost": float(self.pi_g),
                "A_tr": self.A_tr.tolist(),
                "pi0": self.pi0.tolist(),
                "real_weights": self.gmm_real.weights_.tolist(),
                "real_means": self.gmm_real.means_.tolist(),
                "bg_weights": self.gmm_bg.weights_.tolist(),
                "bg_means": self.gmm_bg.means_.tolist(),
            }
        return {"windows": self.n_windows, "anchor_windows": self.n_anchor, "score_hi": self.hi, "score_lo": self.lo,
                "B0_by_stage": self.b0, "A0_by_stage": self.a0}


def _ghost_runs(score, excluded, hi, lo, k):
    m = len(score)
    above_hi = (score >= hi) & ~excluded
    above_lo = (score >= lo) & ~excluded
    runs, i, last_end = [], 0, -1
    while i < m:
        if not above_hi[i]:
            i += 1
            continue
        j = i
        while j < m and above_hi[j]:
            j += 1
        if j - i >= k:
            s0, e0 = i, j - 1
            while s0 - 1 > last_end and above_lo[s0 - 1]:
                s0 -= 1
            while e0 + 1 < m and above_lo[e0 + 1]:
                e0 += 1
            runs.append((s0, e0))
            last_end = e0
            i = e0 + 1
        else:
            i = j
    return runs


def _cluster_trim_bg_visual_hmm(points: pd.DataFrame, model: GhostModel, contacts=None,
                                read_frame=None, frame_to_img=None, next_track_id: int | None = None):
    if read_frame is None:
        raise ValueError("ClusterGhostConfig(mode='bg_visual_hmm') requires read_frame")
    cfg = model.cfg
    W, half = cfg.window, cfg.window // 2
    out = points.copy()
    if "original_track_id" not in out:
        out["original_track_id"] = out["track_id"]
    if out.empty:
        return out, pd.DataFrame(columns=SEGMENT_COLUMNS).assign(rule="bg_visual_hmm"), pd.DataFrame()
    real_all = out[out.point_type == REAL]
    img_frames = frame_to_img(real_all) if frame_to_img is not None else None
    pr_all, nc_all = model.get_visual_cues(real_all, read_frame, img_frames=img_frames)
    pr_s = pd.Series(pr_all, index=real_all.index)
    nc_s = pd.Series(nc_all, index=real_all.index)
    interp = cfg.contact_mode == "interp" and contacts is not None
    logA = np.log(np.maximum(model.A_tr, 1e-12))
    logPi = np.log(np.maximum(model.pi0, 1e-12))
    v0_use = (model.v0 if (model.v0 is not None and np.isfinite(model.v0) and model.v0 > 0)
              else float(model.L))
    next_id = int(next_track_id) if next_track_id is not None else (int(out.track_id.max()) + 1)
    drop = np.zeros(len(out), bool)
    logs, wrows = [], []
    for tid, g in out.groupby("track_id", sort=True):
        g = g.sort_values("frame")
        real = g[g.point_type == REAL]
        if len(real) < W:
            continue
        pr = pr_s.loc[real.index].to_numpy()
        nc = nc_s.loc[real.index].to_numpy()
        V = _track_visual_windows(real, pr, nc, W, model.L, contacts=contacts, interp=interp)
        if len(V) == 0:
            continue
        lr = model.gmm_real.score_samples(V)
        lg = model.gmm_bg.score_samples(V)
        st = _viterbi_2state(lr, lg, logA, logPi)
        frames = real.frame.to_numpy(int)
        stages = real.match_stage.to_numpy(object)
        T = len(st)
        n = len(frames)
        runs = []
        i = 0
        while i < T:
            if st[i] == 0:
                i += 1
                continue
            j = i
            while j < T and st[j] == 1:
                j += 1
            runs.append((i, j - 1))
            i = j
        cut_runs = []
        in_cut = np.zeros(T, bool)
        for s0, e0 in runs:
            p0 = 0 if s0 == 0 else s0 + half
            p1 = n - 1 if e0 == T - 1 else e0 + half
            if p1 < p0:
                continue
            is_end = (s0 == 0) or (e0 == T - 1)
            do_cut = is_end or (not cfg.tail_only_cut)
            if not do_cut:
                pre_g = real.iloc[:p0]
                post_g = real.iloc[p1 + 1:]
                if cfg.cut_strong_mid_ghost:
                    run_len = e0 - s0 + 1
                    peak_llr = float(np.max(lg[s0:e0 + 1] - lr[s0:e0 + 1]))
                    if run_len >= W and peak_llr >= 2.0:
                        do_cut = True
                if (not do_cut) and len(pre_g) >= 2 and len(post_g) >= 2:
                    gap = abs(int(post_g["frame"].iloc[0] - pre_g["frame"].iloc[-1]))
                    dist = math.hypot(float(post_g["x"].iloc[0] - pre_g["x"].iloc[-1]),
                                      float(post_g["y"].iloc[0] - pre_g["y"].iloc[-1]))
                    v_pre = end_speed(pre_g["frame"], pre_g["x"], pre_g["y"], v0_use, at_end=True)
                    v_post = end_speed(post_g["frame"], post_g["x"], post_g["y"], v0_use, at_end=False)
                    if not plausible(dist, gap, max(v_pre, v_post), model.L):
                        do_cut = True
            if do_cut:
                if cfg.trim_end_burr:
                    # Never decapitate a healthy track whose very end/start recovered into >= 2 consecutive mutual_match frames
                    if e0 == T - 1 and p1 == n - 1:
                        tail_mm = 0
                        k_mm = n - 1
                        while k_mm >= p0 and stages[k_mm] == "mutual_match":
                            tail_mm += 1
                            k_mm -= 1
                        if tail_mm >= 2:
                            if k_mm < p0:
                                continue
                            p1 = k_mm
                    if s0 == 0 and p0 == 0:
                        head_mm = 0
                        k_mm = 0
                        while k_mm <= p1 and stages[k_mm] == "mutual_match":
                            head_mm += 1
                            k_mm += 1
                        if head_mm >= 2:
                            if k_mm > p1:
                                continue
                            p0 = k_mm
                    if (s0 == 0 or cfg.cut_strong_mid_ghost) and p1 < n - 1:
                        while p1 + 1 < n - 1:
                            idx = p1 + 1
                            if stages[idx] == "mutual_match":
                                break
                            in_last_win = idx <= e0 + W - 1
                            dt_prev = int(frames[idx] - frames[idx - 1])
                            dt_next = int(frames[idx + 1] - frames[idx])
                            if in_last_win or dt_prev > 1 or dt_next > 1:
                                p1 = idx
                            else:
                                break
                    if (e0 == T - 1 or cfg.cut_strong_mid_ghost) and p0 > 0:
                        while p0 - 1 > 0:
                            idx = p0 - 1
                            if stages[idx] == "mutual_match":
                                break
                            in_first_win = idx >= s0
                            dt_prev = int(frames[idx] - frames[idx - 1])
                            dt_next = int(frames[idx + 1] - frames[idx])
                            if in_first_win or dt_prev > 1 or dt_next > 1:
                                p0 = idx
                            else:
                                break
                cut_runs.append((s0, e0, p0, p1))
                in_cut[s0:e0 + 1] = True
        if cfg.trim_end_burr and len(cut_runs) > 1:
            merged_runs = [cut_runs[0]]
            for s0, e0, p0, p1 in cut_runs[1:]:
                ps, pe, pp0, pp1 = merged_runs[-1]
                if p0 <= pp1 + 1:
                    merged_runs[-1] = (ps, max(pe, e0), pp0, max(pp1, p1))
                else:
                    merged_runs.append((s0, e0, p0, p1))
            cut_runs = merged_runs
        wrows.append(pd.DataFrame({
            "track_id": int(tid),
            "f0": frames[:T],
            "f1": frames[W - 1:],
            "log_pr": V[:, 0],
            "img_ncc": V[:, 1],
            "log_wander": V[:, 2],
            "score": lg - lr,
            "ghost_flag": st == 1,
            "ghost": in_cut,
        }))
        cur_tid = tid
        for s0, e0, p0, p1 in cut_runs:
            trim_start, ghost_end = int(frames[p0]), int(frames[p1])
            nxt = int(frames[p1 + 1]) if p1 + 1 < n else None
            cut_hi = nxt - 1 if nxt is not None else int(g.frame.max())
            sel = (out.track_id == cur_tid) & (out.frame >= trim_start) & (out.frame <= cut_hi)
            drop |= sel.to_numpy()
            rem_id = None
            if nxt is not None:
                rem_id = next_id
                next_id += 1
                out.loc[(out.track_id == cur_tid) & (out.frame > cut_hi), "track_id"] = rem_id
            logs.append({"track_id": int(tid), "segment_track_id": int(cur_tid), "trim_start": trim_start,
                         "ghost_start": trim_start, "ghost_end": ghost_end, "removed_points": int(sel.sum()),
                         "remainder_track_id": rem_id})
            if rem_id is not None:
                cur_tid = rem_id
    out = out[~drop].sort_values(["track_id", "frame"]).reset_index(drop=True)
    windows = pd.concat(wrows, ignore_index=True) if wrows else pd.DataFrame()
    return out, pd.DataFrame(logs, columns=SEGMENT_COLUMNS).assign(rule="bg_visual_hmm"), windows


def cluster_trim(points: pd.DataFrame, model: GhostModel, contacts=None, deferred=None,
                 read_frame=None, frame_to_img=None, next_track_id: int | None = None):
    """Same contract as ghost_trim.trim_ghosts: (points without ghost segments, segment log); plus a window table."""
    cfg = model.cfg
    if cfg.mode == "bg_visual_hmm":
        return _cluster_trim_bg_visual_hmm(points, model, contacts=contacts,
                                           read_frame=read_frame, frame_to_img=frame_to_img,
                                           next_track_id=next_track_id)
    W, half = cfg.window, cfg.window // 2
    out = points.copy()
    if "original_track_id" not in out:
        out["original_track_id"] = out["track_id"]
    next_id = int(out.track_id.max()) + 1 if len(out) else 1
    drop = np.zeros(len(out), bool)
    logs, wrows = [], []
    for tid, g in out.groupby("track_id", sort=True):
        g = g.sort_values("frame")
        real = g[g.point_type == REAL]
        feat = _interp_contacts(real, contacts) if (cfg.contact_mode == "interp" and contacts is not None) else real
        F, _ = _track_windows(feat, cfg, model.L, model.b0, model.a0, model.v0)
        if len(F) == 0:
            continue
        score = model.score(F)
        frames = real.frame.to_numpy(int)
        excluded = np.zeros(len(F), bool)
        if cfg.contact_guard and contacts is not None:
            events = np.array(sorted(contacts.evidence(real)), dtype=int)
            if len(events):
                lo_i = np.searchsorted(events, frames[:len(F)])
                hi_i = np.searchsorted(events, frames[W - 1:] + 1)
                excluded = hi_i > lo_i
        runs = _ghost_runs(score, excluded, model.hi, model.lo, cfg.enter_k)
        in_run = np.zeros(len(F), bool)
        for s0, e0 in runs:
            in_run[s0:e0 + 1] = True
        names = ("shape", "step", "bright", "area", "orient")[:F.shape[1]]
        wrows.append(pd.DataFrame({"track_id": int(tid), "f0": frames[:len(F)], "f1": frames[W - 1:],
                                   **{c: F[:, k] for k, c in enumerate(names)}, "score": score,
                                   "contact": excluded, "ghost": in_run}))
        if deferred is not None and excluded.any():
            hot = np.flatnonzero(excluded & (score >= model.hi))
            for i in hot:
                deferred.append(dict(track_id=int(tid), original_track_id=int(real.original_track_id.iloc[0]),
                                     seed_frame=int(real.seed_frame.iloc[0]) if "seed_frame" in real else None,
                                     start=int(frames[i]), end=int(frames[i + W - 1]),
                                     clock="seed_tau" if "seed_frame" in real else "tracker", evidence="contact"))
        cur_tid = tid
        n = len(frames)
        for s0, e0 in runs:
            p0 = 0 if s0 == 0 else s0 + half
            p1 = n - 1 if e0 == len(F) - 1 else e0 + half
            if p1 < p0:
                continue
            trim_start, ghost_end = int(frames[p0]), int(frames[p1])
            nxt = int(frames[p1 + 1]) if p1 + 1 < n else None
            cut_hi = nxt - 1 if nxt is not None else int(g.frame.max())
            sel = (out.track_id == cur_tid) & (out.frame >= trim_start) & (out.frame <= cut_hi)
            drop |= sel.to_numpy()
            rem_id = None
            if nxt is not None:
                rem_id = next_id
                next_id += 1
                out.loc[(out.track_id == cur_tid) & (out.frame > cut_hi), "track_id"] = rem_id
            logs.append({"track_id": int(tid), "segment_track_id": int(cur_tid), "trim_start": trim_start,
                         "ghost_start": trim_start, "ghost_end": ghost_end, "removed_points": int(sel.sum()),
                         "remainder_track_id": rem_id})
            if rem_id is not None:
                cur_tid = rem_id
    out = out[~drop].sort_values(["track_id", "frame"]).reset_index(drop=True)
    windows = pd.concat(wrows, ignore_index=True) if wrows else pd.DataFrame()
    return out, pd.DataFrame(logs, columns=SEGMENT_COLUMNS).assign(rule="cluster"), windows
