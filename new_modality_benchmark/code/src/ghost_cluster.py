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

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.mixture import GaussianMixture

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


def _stage_medians(real: pd.DataFrame, column: str) -> dict:
    """Median per detection path; key None holds the overall median, used for paths not seen when fitting."""
    out = real.groupby("match_stage")[column].median().to_dict()
    out[None] = float(real[column].median())
    return out


def _track_windows(real: pd.DataFrame, cfg: ClusterGhostConfig, L: float, b0: dict, a0: dict):
    """Raw features (n_windows x 4) and the anchor flag of every window of one track's real points (sorted)."""
    W = cfg.window
    n = len(real)
    if n < W:
        return np.empty((0, 4)), np.empty(0, bool)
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
    return np.column_stack([shape, step, bright, area]), anchor


class GhostModel:
    def __init__(self, cfg: ClusterGhostConfig, L: float):
        self.cfg, self.L = cfg, L
        self.cols = [FEATURES.index(c) for c in cfg.features]

    def fit(self, points: pd.DataFrame):
        real = points[points.point_type == REAL]
        if self.cfg.norm == "global":
            sure = real[real.match_stage == "mutual_match"]
            self.b0 = {None: float(sure.local_detection_median_intensity.median())}
            self.a0 = {None: float(sure.local_detection_area.median())}
        else:
            self.b0 = _stage_medians(real, "local_detection_median_intensity")
            self.a0 = _stage_medians(real, "local_detection_area")
        feats, anchors = [], []
        for _, g in real.sort_values(["track_id", "frame"]).groupby("track_id", sort=False):
            F, anc = _track_windows(g, self.cfg, self.L, self.b0, self.a0)
            if self.cfg.anchor == "established":
                anc = np.full(len(F), len(g) >= self.cfg.established_min_points
                              and (g.match_stage == "mutual_match").mean() >= 0.5)
            feats.append(F)
            anchors.append(anc)
        F, anc = np.vstack(feats), np.concatenate(anchors)
        A = F[anc]
        self.var_scale = np.array([np.median(A[:, k]) if k < 2 else 1.0 for k in range(4)])
        self.var_scale[self.var_scale <= 0] = 1e-6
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

    def _transform_raw(self, F):
        Z = F.copy()
        Z[:, :2] = np.log1p(F[:, :2] / self.var_scale[:2])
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


def cluster_trim(points: pd.DataFrame, model: GhostModel, contacts=None, deferred=None):
    """Same contract as ghost_trim.trim_ghosts: (points without ghost segments, segment log); plus a window table."""
    cfg = model.cfg
    W, half = cfg.window, cfg.window // 2
    out = points.copy()
    if "original_track_id" not in out:
        out["original_track_id"] = out["track_id"]
    next_id = int(out.track_id.max()) + 1
    drop = np.zeros(len(out), bool)
    logs, wrows = [], []
    for tid, g in out.groupby("track_id", sort=True):
        g = g.sort_values("frame")
        real = g[g.point_type == REAL]
        F, _ = _track_windows(real, cfg, model.L, model.b0, model.a0)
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
        wrows.append(pd.DataFrame({"track_id": int(tid), "f0": frames[:len(F)], "f1": frames[W - 1:],
                                   **{c: F[:, k] for k, c in enumerate(FEATURES)}, "score": score,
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
