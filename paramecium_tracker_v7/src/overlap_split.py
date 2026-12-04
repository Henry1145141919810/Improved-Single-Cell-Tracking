"""11/20 new split flow, step 3 + track layer (11/16 decision record, section 2).  Switch TrackerConfig.overlap_split:
  "off"  : nothing (default; V4.5 behaviour byte-identical)
  "log"  : record the triggers only (overlap_split_log), candidates unchanged
  "on"   : act -- position split of the overlap blob at the tracks' predictions

Detection layer (no track information):
  a raw candidate component that the recursive split could NOT cut (not in rs_replaced) is a suspected overlap when
  its raw (pre-cleanup) area > area_ratio x the typical single-worm raw area (typ_area).
  11/20 data (W1+W2, proxy labels from v4_5_seedrev_fib2 tracks): area AUC 0.91; convex fill 0.62 and ellipse IoU 0.68
  (single-frame shape is unstable, 11/19), so shape terms are logged but do not trigger by default (use_shape=False).
Track layer:
  live tracks whose predicted centre lies on the component (dilated by pad px) are its members.  >= 2 members and
  area >= min_share x (members x typ_area) -> position split; fewer members / heavy overlap -> unchanged.

Split methods (cfg.method), compared on synthetic overlaps (true centres known) and real 1-6 frame touches
(11/20 night, newsplit/bench_*.py):
  "gmm_pix"   11/20 first version: GMM (split_prototype.method_B, init at the predictions), every pixel to the nearest
              GMM centre, child = centroid of its pixels.  Synthetic error 3.4 px (prediction alone 3.8).
  "gmm_mu"    child centre = the GMM mean itself.  Synthetic 1.9 px, real 2.9 px.
  "gmm_joint" GMM means as start, then a joint layered template fit: each member's own raw appearance from its last
              clean frame (component <= tmpl_max_ratio x typ_area) is placed at integer shifts within +-joint_r px,
              model = pixelwise max of the two placed templates, cost = SSE over the dilated blob; coordinate descent
              (3 sweeps) -- reaches the exhaustive joint optimum in 98 % (synthetic) / 91 % (real) of cases.
              Synthetic 1.1 px (robust to sum- vs max-composition), real 2.9 px; ~10 ms per event.
              Members without a clean template fall back to their GMM mean.
Assignment (cfg.assign):
  "match"   children go into the candidate list and through the mutual vote like any blob (11/20 first version)
  "direct"  identity is fixed by the split itself (each child was fitted for one member), so child j is given to
            member j directly and both are taken out of the vote.  Rule (11/20): blobs cut from an overlap do not
            separate well by similarity.  Child area / brightness / mask come from the member's template, not from the
            cut, so later similarity terms see the worm's own shape.
  "continuity"  same geometry as direct; when only a subset is observed, assign its fixed sites to distinct
                members by prediction error. A reassigned site is exclusive for that frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import os as _os
import cv2
import numpy as np

from detection_library import _convex_fill_ratio, _fallback_ellipse_fit_iou
from overlap_mask_match_v70 import MaskBlob, mask_orientation
from recursive_split import frame_components
from split_prototype import Prior, method_B, moments


@dataclass
class OverlapSplitConfig:
    typ_area: float = 92.5        # median raw area of an isolated single worm (W1 93, W2 92)
    area_ratio: float = 1.6       # suspected overlap: raw area > area_ratio x typ_area
    use_shape: bool = False       # also flag fill < fill_th or ellipse IoU < iou_th (11/16 rule)
    fill_th: float = 0.72
    iou_th: float = 0.66
    pad: int = 3                  # member = predicted centre on the component dilated by pad px
    min_share: float = 0.65       # area >= min_share x members x typ_area, else heavy overlap -> leave as is
    max_members: int = 3
    min_child_area: int = 8
    gmm_lo: float = 0.6
    gmm_hi: float = 1.6
    max_shift: float = 12.0       # a child centre farther than this from its member's prediction -> abort the split
    method: str = "gmm_pix"       # "gmm_pix" | "gmm_mu" | "gmm_joint"
    assign: str = "match"         # "match" | "direct"
    joint_r: int = 4
    joint_prior_w: float = 0.0    # 11/21: > 0 -> motion prior in the joint template fit (see _joint_fit)
    joint_perm_check: bool = False   # 11/21: re-score member <-> position assignments (see _joint_fit)
    joint_iters: int = 3
    tmpl_back: int = 15           # look this many frames back for the member's last clean template
    tmpl_max_ratio: float = 1.4   # template frame: the member's raw component <= this x typ_area (alone)
    tmpl_half: int = 30
    member_max_missed: int = 999  # member must have had a real point within this many frames (holding tracks drift)
    trigger: str = "global"       # "global": raw area > area_ratio x typ_area (11/20); "members": no global area gate --
                                  # >= 2 eligible members on the unsplit component and area >= min_share x the sum of
                                  # the members' own raw areas (template area, typ_area when none).  11/20 night: at
                                  # first contact 505 frames of real touching pairs had area <= 1.6 x typ (median 114)
                                  # and were never split -> one of the two lost its real point in 2/3 of them
    rs_override: str = "off"      # component already cut by the recursive split: "off" leave it (11/20); "mismatch"
                                  # position-split it when its pieces != eligible members; "always" position-split it
                                  # whenever >= 2 eligible members sit on it.  11/20 night: 192 frames of real touching
                                  # pairs lost a member although the recursive split had cut the component (2 pieces for
                                  # 3 worms, or a piece given to the wrong track by the vote)
    dup_px: float = 0.0           # > 0: members whose predictions are within dup_px px and share < 0.8 = two tracks on
                                  # one worm -> do not split
    pad_fix: bool = False         # 11/20 night bug fix: the member / inside test dilated the component INSIDE its own
                                  # bounding box, so a prediction 1-3 px beyond the bbox (thin horizontal worms: h 8-14
                                  # px) was never a member -> 46 first contacts of real pairs not split in W1+W2
    child_min_sep: float = 0.0    # > 0: children closer than this (px) explain the SAME worm (two tracks on one worm: the
                                  # max-model lets two templates sit on top of each other) -> keep only the member whose
                                  # prediction is closest to that child; the others get no child.  11/21 audit: 4 % of
                                  # splits produced coincident children (two tracks sharing one real point)
    keep_far_px: float = 0.0      # > 0: a candidate on the component farther than this from every child is NOT replaced
                                  # (may be a third worm that has no track prediction on the component; 11/21 audit:
                                  # ~30 splits per window had more candidates on the component than members)
    single_gain: float = 0.0      # 11/21 > 0: one-worm vs two-worm model selection (gmm_joint, all members with templates):
                                  # g = (SSE_best_single - SSE_joint) / SSE_best_single.  g < single_gain -> the
                                  # component is explained by ONE worm (two tracks on one worm: the max-model lets the
                                  # second template ride on the same body) -> only the winning member gets it, the other
                                  # members get nothing this frame (hold).  0 = off (g is still logged as g1)
    single_share_max: float = 9.0  # 11/21: model selection only when share < this (a blob much larger than one worm is two)
    single_sep_frac: float = 0.0  # 11/21 > 0: also treat as one worm when the fitted centres are closer than
                                  # single_sep_frac x the shorter template's length
    tl_share_max: float = 0.0     # 11/22 multi-timeline: a one-worm decision is UNCERTAIN (handed to the timeline fork)
    tl_g_lo: float = 0.15         # when share < tl_share_max and tl_g_lo < g1 < tl_g_hi (0 = never)
    tl_g_hi: float = 0.6
    # 11/23 深夜 bug 修复（都默认关）
    member_nearest: bool = False  # 一条预测只算离它最近的那个块的成员（原来外扩 3 px 内的块都算，按块的顺序先到先得）；
                                  # 并且"某成员已在别的块分到"时只去掉这个成员，不跳过整个块
    child_bright: str = "mask"    # "mask" = 原来（子块掩码像素中位数，只有检测亮度的约 0.76 倍）；"det" = 用模板那一帧的检测亮度
                                  # （和子块面积的口径一致）
    clean_member_priority: bool = False  # 子块去重（两轨拟到同一只虫上）时，干净连续轨优先于久丢/碎点恢复/连续pos_split寄生轨
    multi_member_model_select: bool = False  # 11/26 y: M>=3 成员同样执行 1虫 / (M-1)虫 / M虫 模板 SSE 增益判别，不再写死 len(mem)==2
    # 11/30 第五轮（默认关 = 原行为）：先数几只，再切。差分图里两虫重叠时总亮度守恒（实测：确定两虫的合并块 /
    # 两虫进入前各自总亮度之和，中位数 1.01；一虫骑两轨约 0.5–0.6）。每个成员的"质量" = 它最近一帧干净观测
    # （模板那一帧）的总亮度；在成员子集里选 |log(块总亮度 / 子集质量和)| 最小的。只有 1 只：不切，整块交给互选；
    # >= 2 只：只给被数到的成员切子块（其余这一帧 hold），联合模板拟合改用亮度相加合成，不再做单虫模型选择、
    # 预测近重合不切（dup_px）、重叠过深不切（min_share）和子块近重合去重（child_min_sep）。有成员缺模板时按原逻辑。
    flux_count: bool = False
    # 11/30 第五轮（0 = 关）：在合并块里拿不到观测的成员（判为一只时没分到块的，或没被数到的）允许多等：
    # 外推存活上限提到 flux_wait 帧（重新拿到真实点即恢复常规上限），两虫分开后由互选或回溯接回，不再离线剪。
    flux_wait: int = 0
    # 12/01 Layer-1 minimal general fixes (all default off):
    # persist_clean_tmpl: skip pos_split/backtrack_free when building template & cache last clean template on track.
    # spatial_flux_subset: replace 1D scalar flux_single pre-veto with unified 2D additive pixel-space subset SSE.
    # partial_child_keep: if 1 member shifts past max_shift, drop only that member instead of rejecting the whole group.
    persist_clean_tmpl: bool = False
    spatial_flux_subset: bool = False
    partial_child_keep: bool = False
    # 12/02 minimal surgical fixes (default off):
    # subset_map_loss: keep GMM + 1.0 additive fit + child_min_sep intact; add dimensionless motion +
    #   unobserved MAP terms to spatial_flux_subset and refit proper multi-worm subsets (2 <= |S| < M).
    # keep_clean_rsplit: when frontend recursive split already produced distinct clean candidates matching
    #   every active (missed==0) member within 1.5*L, leave them untouched for global matching.
    subset_map_loss: bool = False
    keep_clean_rsplit: bool = False
    diag: bool = False            # log every component with >= 2 nearby tracks and why it was / was not split
    diag_pad: int = 8


_FAST = _os.environ.get("NOFAST") != "1"
_OVERRIDE: dict = {}               # 11/22 multi-timeline: member set -> forced one-worm decision (this frame only)
_SWAP: dict = {}                   # 11/24 break backtrack: member set -> frame at which the two children are given
                                   # to the OTHER member (identity exchange at that frame only)
_STICKY: dict = {}                 # member set -> (until frame, decision) chosen by a timeline fork
_UNCERTAIN: list = []              # (|g1 - single_gain|, member set, default decision) flagged this frame
_ENH: dict = {}                    # frame -> enhanced image (last tmpl_back frames), filled by remember()


def remember(f_idx, enh, keep):
    _ENH[f_idx] = enh
    for k in [k for k in _ENH if k < f_idx - keep]:
        del _ENH[k]


def _prior_cov(t, area):
    b = getattr(t, "last_blob", None)
    m = getattr(b, "mask", None) if b is not None else None
    if m is not None and np.asarray(m).sum() >= 5:
        _, _, cov = moments(np.asarray(m).astype(bool))
        return cov
    r2 = max(4.0, area / np.pi)
    return np.eye(2) * r2 / 2.0


def _crop(img, x, y, h):
    xi, yi = int(round(x)), int(round(y))
    out = np.zeros((2 * h + 1, 2 * h + 1), img.dtype)
    Hh, W = img.shape
    x0, y0 = xi - h, yi - h
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + 2 * h + 1), min(Hh, y0 + 2 * h + 1)
    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out, x0, y0


def _template(t, cfg, gate):
    """member's last clean raw appearance: tight patch, mask, patch top-left relative to its raw centroid, and the
    offset (track point - raw centroid) to map fitted raw centroids back into the tracker's coordinates."""
    persist = getattr(cfg, "persist_clean_tmpl", False)
    for p in reversed(t.points):
        f = p["frame"]
        if p.get("point_type") != "local_detection":
            continue
        if persist and str(p.get("match_stage", "")) in ("pos_split", "backtrack_free"):
            continue
        img = _ENH.get(f)
        if img is None:
            break
        c, x0, y0 = _crop(img, p["x"], p["y"], cfg.tmpl_half)
        fg = (c >= gate).astype(np.uint8)
        n, lab = cv2.connectedComponents(fg, connectivity=8)
        if n <= 1:
            continue
        ys, xs = np.nonzero(fg)
        h = cfg.tmpl_half
        i = np.argmin((xs - h) ** 2 + (ys - h) ** 2)
        if (xs[i] - h) ** 2 + (ys[i] - h) ** 2 > 9:
            continue
        m = lab == lab[ys[i], xs[i]]
        a = int(m.sum())
        if a < 20 or a > cfg.tmpl_max_ratio * cfg.typ_area:
            continue
        my, mx = np.nonzero(m)
        cx, cy = mx.mean(), my.mean()
        py0, py1, px0, px1 = my.min(), my.max() + 1, mx.min(), mx.max() + 1
        patch = np.where(m, c, 0).astype(np.float32)[py0:py1, px0:px1]
        T = dict(patch=patch, mask=m[py0:py1, px0:px1], ox=px0 - cx, oy=py0 - cy,
                 off=(p["x"] - (cx + x0), p["y"] - (cy + y0)), area=float(p.get("local_detection_area") or a),
                 cov=moments(m)[2], bright=float(p.get("local_detection_median_intensity") or np.nan))
        if persist and hasattr(t, "track_id"):
            t._clean_tmpl = T
        return T
    if persist:
        cached = getattr(t, "_clean_tmpl", None)
        if cached is not None:
            return cached
    return None


def _render(shape, T, p):
    Hh, W = shape
    x0, y0 = int(round(p[0] + T["ox"])), int(round(p[1] + T["oy"]))
    can = np.zeros(shape, np.float32); cm = np.zeros(shape, bool)
    h, w = T["patch"].shape
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + w), min(Hh, y0 + h)
    if sx1 > sx0 and sy1 > sy0:
        can[sy0:sy1, sx0:sx1] = T["patch"][sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
        cm[sy0:sy1, sx0:sx1] = T["mask"][sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
    return can, cm


def _joint_fit(img, blob, Ts, starts, cfg, preds=None):
    """coordinate descent on integer shifts of each template; model = max of placed templates; SSE on dilated blob.
    11/21 (switches, default off): joint_prior_w > 0 adds prior_w x squared distance to the member's prediction
    (SSE normalised by the blob's 90th-percentile brightness squared); joint_perm_check re-scores every assignment of
    the fitted positions to the members (head-to-tail overtaking: two elongated worms on one line fit equally well
    either way round, the prediction decides)."""
    region = cv2.dilate(blob.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    I = img[region]
    pw = cfg.joint_prior_w if preds is not None else 0.0
    scale = (float(np.percentile(I[blob[region]], 90)) ** 2 + 1e-6) if pw > 0 else 1.0
    pos = [np.array(s, float) for s in starts]
    cur = [_render(img.shape, T, p)[0][region] if T is not None else np.zeros(region.sum(), np.float32)
           for T, p in zip(Ts, pos)]
    for _ in range(cfg.joint_iters):
        for j, T in enumerate(Ts):
            if T is None:
                continue
            others = [cur[k] for k in range(len(Ts)) if k != j]
            add = getattr(cfg, "flux_count", False) or getattr(cfg, "spatial_flux_subset", False)   # 11/30: overlaps add in the difference image
            rest = ((np.sum(others, axis=0) if add else np.maximum.reduce(others)) if others else np.zeros_like(I))
            best = None
            for dy in range(-cfg.joint_r, cfg.joint_r + 1):
                for dx in range(-cfg.joint_r, cfg.joint_r + 1):
                    p = np.array(starts[j], float) + (dx, dy)
                    r = _render(img.shape, T, p)[0][region]
                    v = float(((((rest + r) if add else np.maximum(rest, r)) - I) ** 2).sum())
                    if pw > 0:
                        v = v / scale + pw * float(((p - preds[j]) ** 2).sum())
                    if best is None or v < best[0]:
                        best = (v, p, r)
            _, pos[j], cur[j] = best
    if cfg.joint_perm_check and preds is not None and len(Ts) >= 2 and all(T is not None for T in Ts):
        import itertools
        sc = (float(np.percentile(I[blob[region]], 90)) ** 2 + 1e-6)
        w_ = cfg.joint_prior_w if cfg.joint_prior_w > 0 else 0.02
        def total(order):
            rs = [_render(img.shape, Ts[j], pos[order[j]])[0][region] for j in range(len(Ts))]
            comb = np.sum(rs, axis=0) if (getattr(cfg, "flux_count", False) or getattr(cfg, "spatial_flux_subset", False)) else np.maximum.reduce(rs)
            sse = float(((comb - I) ** 2).sum()) / sc
            return sse + w_ * sum(float(((pos[order[j]] - preds[j]) ** 2).sum()) for j in range(len(Ts)))
        perms = list(itertools.permutations(range(len(Ts))))
        best = min(perms, key=total)
        pos = [pos[best[j]] for j in range(len(Ts))]
    return pos


def _single_vs_joint(img, blob, Ts, pos, cfg):
    """SSE of the joint (max) model at pos, and for each member the best SSE of its template ALONE, searched within
    +-joint_r px around every fitted position (the single worm may be any of the members' bodies)."""
    region = cv2.dilate(blob.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    I = img[region]
    rs = [_render(img.shape, T, p)[0][region] for T, p in zip(Ts, pos)]
    e2 = float(((np.maximum.reduce(rs) - I) ** 2).sum())
    e1 = []
    for T in Ts:
        best = None
        for c in pos:
            for dy in range(-cfg.joint_r, cfg.joint_r + 1):
                for dx in range(-cfg.joint_r, cfg.joint_r + 1):
                    v = float(((_render(img.shape, T, np.array(c, float) + (dx, dy))[0][region] - I) ** 2).sum())
                    if best is None or v < best:
                        best = v
        e1.append(best)
    return e2, e1


def _flux_subset(F, masses):
    """indices of the member subset whose summed mass best explains the blob's total brightness F (log error);
    ties go to the smaller subset"""
    import itertools
    import math
    best = None
    for kk in range(1, len(masses) + 1):
        for S in itertools.combinations(range(len(masses)), kk):
            e = abs(math.log(max(F, 1e-9) / max(sum(masses[j] for j in S), 1e-9)))
            if best is None or e < best[0] - 1e-12:
                best = (e, S)
    return best[1]


def _tmpl_len(T):
    ev = np.linalg.eigvalsh(np.array(T["cov"], float).reshape(2, 2))
    return 4.0 * float(np.sqrt(max(ev[-1], 1e-6)))     # ~ full length of an elongated body (4 sigma)


def _member_own_speed(t, default=3.0):
    """Median recent step speed of track t from its real detections (fallback to |v| or default)."""
    pts = [p for p in getattr(t, "points", ()) if p.get("point_type") == "local_detection"]
    if len(pts) >= 2:
        tail = pts[-5:]
        sps = [float(np.hypot(tail[i]["x"] - tail[i - 1]["x"], tail[i]["y"] - tail[i - 1]["y"]))
               / max(1, int(tail[i]["frame"]) - int(tail[i - 1]["frame"]))
               for i in range(1, len(tail))]
        if sps:
            return float(np.median(sps))
    v = float(np.hypot(getattr(t, "vx", 0.0), getattr(t, "vy", 0.0)))
    return v if v > 0.1 else float(default)


def _assign_subset_sites(selected, pos, offsets, predictions, max_shift):
    """Keep observed centres in tracker coordinates; only resolve ownership of a partial observation."""
    from itertools import permutations

    sites = np.array([pos[j] + offsets[j] for j in selected])
    scale = max(float(max_shift), np.finfo(float).eps)
    distances = np.linalg.norm(sites[:, None, :] - np.asarray(predictions)[None, :, :], axis=2) / scale
    site_index = np.arange(len(sites))

    def cost(owners):
        errors = distances[site_index, list(owners)]
        return float(errors @ errors) if np.all(errors <= 1.0) else np.inf

    best = selected
    best_cost = cost(selected)
    for owners in permutations(range(len(predictions)), len(sites)):
        candidate_cost = cost(owners)
        if candidate_cost < best_cost:
            best, best_cost = owners, candidate_cost
    if best != selected:
        for owner, site in zip(best, sites):
            pos[owner] = site - offsets[owner]
    return best


def _diag(rows, f_idx, x0, y0, raw, area, preds, replaced, cfg):
    """diagnostic only: tracks near this component (prediction or last real point within diag_pad px of it)"""
    h, w = raw.shape
    P = cfg.diag_pad
    near = [(t, px, py) for t, px, py in preds
            if (x0 - P <= px < x0 + w + P and y0 - P <= py < y0 + h + P)
            or (x0 - P <= t.last_real_x < x0 + w + P and y0 - P <= t.last_real_y < y0 + h + P)]
    if len(near) < 2:
        return
    k = 2 * P + 1
    big = np.zeros((h + 2 * P, w + 2 * P), np.uint8); big[P:P + h, P:P + w] = raw
    dl = cv2.dilate(big, np.ones((k, k), np.uint8)).astype(bool)
    d3 = cv2.dilate(big, np.ones((2 * cfg.pad + 1,) * 2, np.uint8)).astype(bool)

    def on(m, x, y):
        xi, yi = int(round(x)) - x0 + P, int(round(y)) - y0 + P
        return 0 <= xi < m.shape[1] and 0 <= yi < m.shape[0] and bool(m[yi, xi])
    loose = [(t, px, py) for t, px, py in near if on(dl, px, py) or on(dl, t.last_real_x, t.last_real_y)]
    if len(loose) < 2:
        return
    rows.append(dict(frame=f_idx, x0=x0, y0=y0, w=w, h=h, area=area, action="diag",
                     tracks=";".join(str(t.track_id) for t, _, _ in loose),
                     missed=";".join(str(t.missed) for t, _, _ in loose),
                     pred_on=";".join(str(int(on(d3, px, py))) for t, px, py in loose),
                     last_on=";".join(str(int(on(d3, t.last_real_x, t.last_real_y))) for t, _, _ in loose),
                     preds=";".join(f"{px:.1f},{py:.1f}" for _, px, py in loose),
                     lasts=";".join(f"{t.last_real_x:.1f},{t.last_real_y:.1f}" for t, _, _ in loose),
                     rs_cut=int((x0, y0, raw.shape) in replaced)))


def _nearest_component(enh, det_cfg, preds, cfg):
    """11/23 member_nearest: for every prediction, the (x0, y0) of the component it is a member of (pad px, as `on`) with
    the smallest L2 distance to the mask; predictions on no component are absent"""
    best = {}
    P_ = cfg.pad; k = 2 * P_ + 1
    for x0, y0, raw, sub in frame_components(enh, det_cfg.candidate_intensity, det_cfg.candidate_min_area):
        h, w = raw.shape
        inbox = [(t, px, py) for t, px, py in preds if x0 - P_ <= int(round(px)) < x0 + w + P_ and y0 - P_ <= int(round(py)) < y0 + h + P_]
        if not inbox:
            continue
        big = np.zeros((h + 2 * P_, w + 2 * P_), np.uint8); big[P_:P_ + h, P_:P_ + w] = raw
        dbig = cv2.dilate(big, np.ones((k, k), np.uint8)).astype(bool)
        dt = cv2.distanceTransform((big == 0).astype(np.uint8), cv2.DIST_L2, 3)
        for t, px, py in inbox:
            xi, yi = int(round(px)) - (x0 - P_), int(round(py)) - (y0 - P_)
            if 0 <= xi < dbig.shape[1] and 0 <= yi < dbig.shape[0] and dbig[yi, xi]:
                d = float(dt[yi, xi])
                if id(t) not in best or d < best[id(t)][1]:
                    best[id(t)] = ((x0, y0), d)
    return {k_: v[0] for k_, v in best.items()}


def apply(enh, live, cands, rs_replaced, wall_dt, contour_pts, det_cfg, cfg: OverlapSplitConfig, f_idx, rows,
          act: bool, tag):
    """returns (cands, forced): forced = [(track, child blob)] when cfg.assign == 'direct' (children are then in cands
    too, so the caller can index them, and must keep them out of the vote)"""
    forced = []
    if len(live) < 2:
        return cands, forced
    replaced = {(x0, y0, r.shape) for x0, y0, r in (rs_replaced or [])}
    preds = []
    for t in live:
        px, py, _ = t.get_predicted_center_and_range(wall_dt, contour_pts)
        preds.append((t, float(px), float(py)))
    out = list(cands)
    k_pad = 2 * cfg.pad + 1
    nearest = _nearest_component(enh, det_cfg, preds, cfg) if cfg.member_nearest else None
    for x0, y0, raw, sub in frame_components(enh, det_cfg.candidate_intensity, det_cfg.candidate_min_area):
        area = int(raw.sum())
        if cfg.diag:
            _diag(rows, f_idx, x0, y0, raw, area, preds, replaced, cfg)
        if cfg.trigger == "global" and area <= cfg.area_ratio * cfg.typ_area and not cfg.use_shape:
            continue
        if cfg.trigger == "members" and area < cfg.min_share * 2 * 20:
            continue
        is_rs = (x0, y0, raw.shape) in replaced
        if is_rs and cfg.rs_override == "off":
            continue
        h, w = raw.shape
        # 11/21 speed (exact): only predictions inside the padded bounding box can be members
        P0 = cfg.pad if cfg.pad_fix else 0
        if _FAST and sum(1 for _, px, py in preds if x0 - P0 <= int(round(px)) < x0 + w + P0
               and y0 - P0 <= int(round(py)) < y0 + h + P0) < 2:
            continue
        flag_area = area > cfg.area_ratio * cfg.typ_area
        fill = iou = np.nan
        if cfg.use_shape and not flag_area and cfg.trigger == "global":
            fill, iou = _convex_fill_ratio(raw), _fallback_ellipse_fit_iou(raw)
            if not ((np.isfinite(fill) and fill < cfg.fill_th) or (np.isfinite(iou) and iou < cfg.iou_th)):
                continue
        if cfg.pad_fix:
            P_ = cfg.pad
            big = np.zeros((h + 2 * P_, w + 2 * P_), np.uint8); big[P_:P_ + h, P_:P_ + w] = raw
            dbig = cv2.dilate(big, np.ones((k_pad, k_pad), np.uint8)).astype(bool)

            def on(x, y, _d=dbig, _x0=x0 - P_, _y0=y0 - P_):
                xi, yi = int(round(x)) - _x0, int(round(y)) - _y0
                return 0 <= xi < _d.shape[1] and 0 <= yi < _d.shape[0] and bool(_d[yi, xi])
        else:
            dil = cv2.dilate(raw.astype(np.uint8), np.ones((k_pad, k_pad), np.uint8)).astype(bool)

            def on(x, y, _d=dil, _x0=x0, _y0=y0):
                xi, yi = int(round(x)) - _x0, int(round(y)) - _y0
                return 0 <= xi < _d.shape[1] and 0 <= yi < _d.shape[0] and bool(_d[yi, xi])
        mem = [(t, px, py) for t, px, py in preds if on(px, py)]
        mem = [m for m in mem if m[0].missed <= cfg.member_max_missed]
        if nearest is not None:
            mem = [m for m in mem if nearest.get(id(m[0]), (x0, y0)) == (x0, y0)]
            mem = [m for m in mem if not any(m[0] is ft for ft, _ in forced)]
        if len(mem) < 2:
            continue
        mem = sorted(mem, key=lambda m: -len(m[0].points))[:cfg.max_members]
        if is_rs:
            n_pieces = sum(1 for b in out if getattr(b, "rsplit", False) and on(b.x, b.y))
            if cfg.rs_override == "mismatch" and n_pieces == len(mem):
                continue
        if any(m[0] is ft for m in mem for ft, _ in forced):
            rows.append(dict(frame=f_idx, x0=x0, y0=y0, w=w, h=h, area=area, members=len(mem),
                             tracks=";".join(str(m[0].track_id) for m in mem), action="member_already_forced"))
            continue                                   # a member already got a child from another component
        k = len(mem)
        Ts = [_template(t, cfg, det_cfg.candidate_intensity) for t, _, _ in mem] if cfg.method == "gmm_joint" else [None] * k
        _key0 = frozenset(m[0].track_id for m in mem)
        if k == 2 and _OVERRIDE.get(_key0) is True and not all(T is not None for T in Ts):
            # 11/23 锁定核验回溯强制"一条虫"，但模板不全、走不到单虫分支：不切，整块留给互选（只有一条能拿到）
            rows.append(dict(frame=f_idx, x0=x0, y0=y0, w=w, h=h, area=area, members=k,
                             tracks=";".join(str(m[0].track_id) for m in mem), action="override_single_keep", tl="override"))
            continue
        if cfg.trigger == "members":
            ref = sum(float(T["mask"].sum()) if T is not None else cfg.typ_area for T in Ts)
            share = area / ref
        else:
            share = area / (k * cfg.typ_area)
        row = dict(frame=f_idx, x0=x0, y0=y0, w=w, h=h, area=area, fill=fill, iou=iou, members=k,
                   tracks=";".join(str(m[0].track_id) for m in mem),
                   missed=";".join(str(m[0].missed) for m in mem), share=round(share, 3), action="")
        inside = [b for b in out if on(b.x, b.y) and getattr(b, "source", "") != "pos_split"]   # keep earlier children
        row["cands_inside"] = len(inside)
        row["rs_override"] = int(is_rs)
        if cfg.keep_clean_rsplit and is_rs:
            active_mem = [m for m in mem if m[0].missed == 0]
            if len(active_mem) >= 2 and len(inside) >= len(active_mem):
                L_est = float(np.sqrt(max(cfg.typ_area, 16.0) / np.pi)) * 1.15   # ~6.2 px for typ_area=92.5
                used_ci = set()
                all_clear = True
                for _t_a, px_a, py_a in active_mem:
                    best_ci, best_d = None, 1e9
                    for ci, b_c in enumerate(inside):
                        if ci in used_ci:
                            continue
                        d_c = float(np.hypot(b_c.x - px_a, b_c.y - py_a))
                        if d_c < best_d:
                            best_d, best_ci = d_c, ci
                    if best_ci is not None and best_d <= 1.5 * L_est:
                        used_ci.add(best_ci)
                    else:
                        all_clear = False
                        break
                if all_clear:
                    row["action"] = "keep_clean_rsplit"
                    rows.append(row)
                    continue
        flux_keep, flux_losers = None, []
        if cfg.spatial_flux_subset and cfg.method == "gmm_joint" and all(T is not None for T in Ts):
            F_blob = float(sub[raw > 0].sum())
            masses = [float(T["patch"].sum()) for T in Ts]
            row["flux_ratio"] = round(F_blob / max(sum(masses), 1e-9), 3)
            flux_keep = set(range(len(mem)))   # defer subset choice to 2D additive pixel-space SSE after _joint_fit
        elif cfg.flux_count and all(T is not None for T in Ts):
            F_blob = float(sub[raw > 0].sum())
            masses = [float(T["patch"].sum()) for T in Ts]
            S_ = _flux_subset(F_blob, masses)
            row["flux_ratio"] = round(F_blob / max(sum(masses), 1e-9), 3)
            row["flux_count"] = len(S_)
            if len(S_) == 1:
                if cfg.flux_wait > 0:          # whoever does not win the vote waits inside the blob
                    for t_w, _, _ in mem:
                        t_w._max_missed = max(getattr(t_w, "_max_missed", None) or 0, cfg.flux_wait); t_w._flux_wait = True
                row["action"] = "flux_single"; rows.append(row); continue      # one worm: no split, the vote decides
            flux_keep = set(S_)
            if len(S_) < len(mem):
                flux_losers = [mem[j][0] for j in range(len(mem)) if j not in flux_keep]
                if cfg.flux_wait > 0:
                    for t_w in flux_losers:
                        t_w._max_missed = max(getattr(t_w, "_max_missed", None) or 0, cfg.flux_wait); t_w._flux_wait = True
                mem = [mem[j] for j in sorted(flux_keep)]; Ts = [Ts[j] for j in sorted(flux_keep)]
                row["subset_worms"] = len(mem)
        if flux_keep is None and cfg.dup_px > 0 and share < 0.8 and any(np.hypot(a[1] - b[1], a[2] - b[2]) < cfg.dup_px
                                                  for i_, a in enumerate(mem) for b in mem[i_ + 1:]):
            row["action"] = "duplicate_keep"; rows.append(row); continue
        if flux_keep is None and share < cfg.min_share:
            row["action"] = "heavy_overlap_keep"; rows.append(row); continue
        img = sub.astype(np.float64)
        offs = [np.array(T["off"]) if T is not None else np.zeros(2) for T in Ts]
        priors = [Prior(x=px - x0 - o[0], y=py - y0 - o[1],
                        cov=(T["cov"] if T is not None else _prior_cov(t, cfg.typ_area)), area=cfg.typ_area)
                  for (t, px, py), T, o in zip(mem, Ts, offs)]
        try:
            mus, _ = method_B(img, raw, priors, lo=cfg.gmm_lo, hi=cfg.gmm_hi)
        except np.linalg.LinAlgError:
            row["action"] = "gmm_fail"; rows.append(row); continue
        row["n_tmpl"] = sum(T is not None for T in Ts)
        kids, ok = [], True
        reassigned = set()
        if cfg.method == "gmm_pix":
            ys, xs = np.nonzero(raw)
            d = np.stack([np.hypot(xs - mx, ys - my) for mx, my in mus], 1)
            own = d.argmin(1)
            for j, (t, px, py) in enumerate(mem):
                sel = own == j
                if sel.sum() < cfg.min_child_area:
                    ok = False; break
                cm = np.zeros_like(raw, dtype=bool); cm[ys[sel], xs[sel]] = True
                cx, cy = float(xs[sel].mean() + x0), float(ys[sel].mean() + y0)
                if np.hypot(cx - px, cy - py) > cfg.max_shift:
                    ok = False; break
                ox, oy, ar = mask_orientation(cm)
                kids.append(tag(MaskBlob(x=cx, y=cy, area=int(sel.sum()), brightness=float(np.median(sub[cm])),
                                         orientation_x=ox, orientation_y=oy, aspect_ratio=ar, needs_split=False,
                                         x0=int(x0), y0=int(y0), mask=cm.astype(np.uint8)), "pos_split"))
        else:
            pos = [np.array(m, float) for m in mus]
            if cfg.method == "gmm_joint" and any(T is not None for T in Ts):
                pr_ = [np.array([px - x0 - o[0], py - y0 - o[1]]) for (t, px, py), o in zip(mem, offs)]
                fit_cfg = cfg
                if cfg.subset_map_loss and cfg.joint_prior_w <= 0.0:
                    from dataclasses import replace as _dc_replace
                    fit_cfg = _dc_replace(cfg, joint_prior_w=0.02)
                pos = _joint_fit(img.astype(np.float32), raw, Ts, pos, fit_cfg,
                                 pr_ if (fit_cfg.joint_prior_w > 0 or fit_cfg.joint_perm_check) else None)
            single = None
            subset_keep = None
            if cfg.spatial_flux_subset and cfg.method == "gmm_joint" and all(T is not None for T in Ts):
                import itertools
                # Unclipped full-support additive SSE: pad around the component so no phantom template can hide
                # outside the tight bounding box at zero cost, while zeroing pixels belonging to other components.
                pad_s = max(max(T_s["patch"].shape) for T_s in Ts) + cfg.joint_r + 2
                Hh_e, Ww_e = enh.shape[:2]
                I_pad = np.zeros((h + 2 * pad_s, w + 2 * pad_s), np.float32)
                py0_e, py1_e = y0 - pad_s, y0 + h + pad_s
                px0_e, px1_e = x0 - pad_s, x0 + w + pad_s
                sy0_e, sy1_e = max(0, py0_e), min(Hh_e, py1_e)
                sx0_e, sx1_e = max(0, px0_e), min(Ww_e, px1_e)
                if sy1_e > sy0_e and sx1_e > sx0_e:
                    I_pad[sy0_e - py0_e:sy1_e - py0_e, sx0_e - px0_e:sx1_e - px0_e] = enh[sy0_e:sy1_e, sx0_e:sx1_e]
                raw_pad = np.zeros(I_pad.shape, bool)
                raw_pad[pad_s:pad_s + h, pad_s:pad_s + w] = raw
                I_pad[(~raw_pad) & (I_pad >= det_cfg.candidate_intensity)] = 0.0
                I_norm2 = float((I_pad * I_pad).sum())
                renders_pad = [_render(I_pad.shape, T_s, np.array(p_s, float) + pad_s)[0] for T_s, p_s in zip(Ts, pos)]
                # Re-fit each single-worm model at its own optimal unclipped position (fast TM_CCORR over +-joint_r
                # around each fitted position and the component centroid) so 1-worm is never penalized by 2-worm shift.
                ys_r, xs_r = np.nonzero(raw)
                ctr_s = np.array([float(xs_r.mean()), float(ys_r.mean())], float)
                centers_1 = [*pos, ctr_s]
                if cfg.subset_map_loss:
                    L_est = float(np.sqrt(max(cfg.typ_area, 16.0) / np.pi)) * 1.15
                    E_ref = float(np.exp(np.mean(np.log([max(float((T_s["patch"] ** 2).sum()), 1e-6) for T_s in Ts]))))
                    lam_mot, c_drop, c_stay = 0.12, 0.30, 0.10
                    sig0s = [max(0.5 * L_est, 0.5 * _member_own_speed(m[0])) for m in mem]
                    sigs = [s0 * float(np.sqrt(1.0 + float(m[0].missed))) for s0, m in zip(sig0s, mem)]
                    miss_costs = [c_stay + (c_drop - c_stay) * float(np.exp(-float(m[0].missed))) for m in mem]
                    preds_loc = [np.array([px - x0 - o[0], py - y0 - o[1]], float) for (_, px, py), o in zip(mem, offs)]

                    def _mot_cost(j_, p_loc_):
                        d2_ = float(((p_loc_ - preds_loc[j_]) ** 2).sum())
                        return lam_mot * (d2_ / (2.0 * sigs[j_] ** 2) + float(np.log(sigs[j_] / sig0s[j_])))

                    best_s = None   # (total_loss, S_sub, override_pos_dict_or_None)
                    for j1, T_s in enumerate(Ts):
                        patch_s = T_s["patch"].astype(np.float32, copy=False)
                        t_norm2 = float((patch_s * patch_s).sum())
                        cc = cv2.matchTemplate(I_pad, patch_s, cv2.TM_CCORR)
                        ch_s, cw_s = cc.shape
                        miss_1 = sum(miss_costs[m_i] for m_i in range(len(mem)) if m_i != j1)
                        best_1 = None
                        for c_s in (*centers_1, preds_loc[j1]):
                            cx0 = int(round(c_s[0] + pad_s + T_s["ox"]))
                            cy0 = int(round(c_s[1] + pad_s + T_s["oy"]))
                            rx0, rx1 = max(0, cx0 - cfg.joint_r), min(cw_s, cx0 + cfg.joint_r + 1)
                            ry0, ry1 = max(0, cy0 - cfg.joint_r), min(ch_s, cy0 + cfg.joint_r + 1)
                            if rx1 > rx0 and ry1 > ry0:
                                sub_cc = cc[ry0:ry1, rx0:rx1]
                                yy_g, xx_g = np.mgrid[ry0:ry1, rx0:rx1]
                                px_loc = xx_g - pad_s - T_s["ox"]
                                py_loc = yy_g - pad_s - T_s["oy"]
                                sse_g = np.maximum(0.0, I_norm2 + t_norm2 - 2.0 * sub_cc) / E_ref
                                d2_g = (px_loc - preds_loc[j1][0]) ** 2 + (py_loc - preds_loc[j1][1]) ** 2
                                mot_g = lam_mot * (d2_g / (2.0 * sigs[j1] ** 2) + float(np.log(sigs[j1] / sig0s[j1])))
                                tot_g = sse_g + mot_g + miss_1
                                v_min = float(tot_g.min())
                                if best_1 is None or v_min < best_1:
                                    best_1 = v_min
                        if best_1 is None:
                            best_1 = float(((renders_pad[j1] - I_pad) ** 2).sum()) / E_ref + _mot_cost(j1, pos[j1]) + miss_1
                        if best_s is None or best_1 < best_s[0] - 1e-6:
                            best_s = (best_1, (j1,), None)

                    img32_s = img.astype(np.float32)
                    for kk in range(2, len(mem) + 1):
                        for S_sub in itertools.combinations(range(len(mem)), kk):
                            ov_pos = None
                            if kk < len(mem):
                                # Fairly refit proper subset S_sub so excluded tracks cannot distort remaining positions
                                sub_priors = [priors[j] for j in S_sub]
                                sub_Ts = [Ts[j] for j in S_sub]
                                sub_pr = [pr_[j] for j in S_sub]
                                try:
                                    sub_mus, _ = method_B(img, raw, sub_priors, lo=cfg.gmm_lo, hi=cfg.gmm_hi)
                                    sub_init = [np.array(m_, float) for m_ in sub_mus]
                                except np.linalg.LinAlgError:
                                    sub_init = [np.array(preds_loc[j], float) for j in S_sub]
                                sub_fit = _joint_fit(img32_s, raw, sub_Ts, sub_init, fit_cfg, sub_pr)
                                ov_pos = {j: p_f for j, p_f in zip(S_sub, sub_fit)}
                                comb = sum(_render(I_pad.shape, Ts[j], np.array(ov_pos[j], float) + pad_s)[0] for j in S_sub)
                                mot_s = sum(_mot_cost(j, ov_pos[j]) for j in S_sub)
                            else:
                                comb = sum(renders_pad[j] for j in S_sub)
                                mot_s = sum(_mot_cost(j, pos[j]) for j in S_sub)
                            sse_s = float(((comb - I_pad) ** 2).sum()) / E_ref
                            miss_s = sum(miss_costs[m_i] for m_i in range(len(mem)) if m_i not in S_sub)
                            tot_s = sse_s + mot_s + miss_s
                            if tot_s < best_s[0] - 1e-6:
                                best_s = (tot_s, S_sub, ov_pos)
                    S_win = best_s[1]
                    if best_s[2] is not None:
                        for j_u, p_u in best_s[2].items():
                            pos[j_u] = p_u
                else:
                    best_s = None
                    for j1, T_s in enumerate(Ts):
                        patch_s = T_s["patch"].astype(np.float32, copy=False)
                        ph_s, pw_s = patch_s.shape
                        t_norm2 = float((patch_s * patch_s).sum())
                        cc = cv2.matchTemplate(I_pad, patch_s, cv2.TM_CCORR)
                        ch_s, cw_s = cc.shape
                        max_dot = -1.0
                        for c_s in centers_1:
                            cx0 = int(round(c_s[0] + pad_s + T_s["ox"]))
                            cy0 = int(round(c_s[1] + pad_s + T_s["oy"]))
                            rx0, rx1 = max(0, cx0 - cfg.joint_r), min(cw_s, cx0 + cfg.joint_r + 1)
                            ry0, ry1 = max(0, cy0 - cfg.joint_r), min(ch_s, cy0 + cfg.joint_r + 1)
                            if rx1 > rx0 and ry1 > ry0:
                                v_dot = float(cc[ry0:ry1, rx0:rx1].max())
                                if v_dot > max_dot:
                                    max_dot = v_dot
                        sse_1 = max(0.0, I_norm2 + t_norm2 - 2.0 * max_dot) if max_dot >= 0.0 else float(((renders_pad[j1] - I_pad) ** 2).sum())
                        if best_s is None or sse_1 < best_s[0] - 1e-6:
                            best_s = (sse_1, (j1,))
                    for kk in range(2, len(mem) + 1):
                        for S_sub in itertools.combinations(range(len(mem)), kk):
                            comb = sum(renders_pad[j] for j in S_sub)
                            sse_s = float(((comb - I_pad) ** 2).sum())
                            if sse_s < best_s[0] - 1e-6:
                                best_s = (sse_s, S_sub)
                    S_win = best_s[1]
                if cfg.assign == "continuity" and 1 < len(S_win) < len(mem):
                    predictions = [(px - x0, py - y0) for _, px, py in mem]
                    owners = _assign_subset_sites(S_win, pos, offs, predictions, cfg.max_shift)
                    reassigned = {new for old, new in zip(S_win, owners) if old != new}
                    S_win = owners
                row["flux_count"] = len(S_win)
                if len(S_win) == 1:
                    if cfg.flux_wait > 0:
                        for t_w, _, _ in mem:
                            t_w._max_missed = max(getattr(t_w, "_max_missed", None) or 0, cfg.flux_wait)
                            t_w._flux_wait = True
                    row["action"] = "flux_single"; rows.append(row); continue
                elif len(S_win) < len(mem):
                    subset_keep = set(S_win)
                    if cfg.flux_wait > 0:
                        for j_l in range(len(mem)):
                            if j_l not in S_win:
                                t_w = mem[j_l][0]
                                t_w._max_missed = max(getattr(t_w, "_max_missed", None) or 0, cfg.flux_wait)
                                t_w._flux_wait = True
            elif flux_keep is None and cfg.method == "gmm_joint" and all(T is not None for T in Ts) and (
                len(mem) == 2 or (cfg.multi_member_model_select and len(mem) >= 2)
            ):
                e_all, e1 = _single_vs_joint(img.astype(np.float32), raw, Ts, pos, cfg)
                jb = int(np.argmin(e1)); g1 = (e1[jb] - e_all) / max(e1[jb], 1e-6)
                min_pair_d = min(
                    float(np.hypot(*(pos[a_] - pos[b_])))
                    for a_ in range(len(pos)) for b_ in range(a_ + 1, len(pos))
                )
                sepf = min_pair_d / max(min(_tmpl_len(T) for T in Ts), 1e-6)
                row["g1"] = round(g1, 3); row["sepf"] = round(sepf, 3)
                # share 是相对于全体成员模板面积和的比例；单虫上限折算到 2 成员同尺度 (share * M / 2)
                eff_share_1 = share * (len(mem) / 2.0)
                dec = bool(eff_share_1 < cfg.single_share_max and ((cfg.single_gain > 0 and g1 < cfg.single_gain)
                                                                   or (cfg.single_sep_frac > 0 and sepf < cfg.single_sep_frac)))
                key = frozenset(m[0].track_id for m in mem)
                st = _STICKY.get(key)
                if key in _OVERRIDE:
                    dec = _OVERRIDE[key]; row["tl"] = "override"
                elif st is not None and f_idx <= st[0] and eff_share_1 < max(cfg.tl_share_max, cfg.single_share_max):
                    dec = st[1]; row["tl"] = "sticky"
                elif len(mem) == 2 and cfg.tl_share_max > 0 and share < cfg.tl_share_max and cfg.tl_g_lo < g1 < cfg.tl_g_hi:
                    _UNCERTAIN.append((abs(g1 - cfg.single_gain), key, dec)); row["tl"] = "uncertain"
                def d_pred(j):
                    (t, px, py), o = mem[j], offs[j]
                    return np.hypot(pos[j][0] + x0 + o[0] - px, pos[j][1] + y0 + o[1] - py)
                if dec:
                    # winner: the member whose prediction is closest to where ITS template fits alone best, ties -> longer track
                    cand_j = [j for j in range(len(mem)) if e1[j] <= 1.05 * e1[jb]]
                    single = min(cand_j, key=lambda j: (d_pred(j), -len(mem[j][0].points)))
                elif cfg.multi_member_model_select and len(mem) >= 3 and share < max(cfg.single_share_max, (len(mem) - 0.5) / len(mem)) and cfg.single_gain > 0:
                    # M>=3 条轨聚在不足 M 只虫的块上：对每个 (M-1) 虫子集重拟合模板位置，检验第 M 条是否冗余陪跑
                    import itertools
                    img32 = img.astype(np.float32)
                    region_m = cv2.dilate(raw.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
                    I_m = img32[region_m]
                    best_sub = None
                    for sub_idx in itertools.combinations(range(len(mem)), len(mem) - 1):
                        sub_Ts = [Ts[j] for j in sub_idx]
                        sub_init = [np.array(pos[j], float) for j in sub_idx]
                        sub_pr = [pr_[j] for j in sub_idx] if (cfg.joint_prior_w > 0 or cfg.joint_perm_check) else None
                        sub_pos = _joint_fit(img32, raw, sub_Ts, sub_init, cfg, sub_pr)
                        sub_renders = [_render(img.shape, T_s, p_s)[0][region_m] for T_s, p_s in zip(sub_Ts, sub_pos)]
                        sse_sub = float(((np.maximum.reduce(sub_renders) - I_m) ** 2).sum())
                        if best_sub is None or sse_sub < best_sub[0]:
                            best_sub = (sse_sub, sub_idx, sub_pos)
                    if best_sub is not None:
                        g_sub = (best_sub[0] - e_all) / max(best_sub[0], 1e-6)
                        row["g_sub"] = round(g_sub, 3)
                        if g_sub < cfg.single_gain:
                            subset_keep = set(best_sub[1])
                            for j_s, p_s in zip(best_sub[1], best_sub[2]):
                                pos[j_s] = p_s
            partial_dropped = []
            kept_idx = []
            for j, ((t, px, py), T, o) in enumerate(zip(mem, Ts, offs)):
                if single is not None and j != single:
                    continue
                if subset_keep is not None and j not in subset_keep:
                    continue
                cx, cy = float(pos[j][0] + x0 + o[0]), float(pos[j][1] + y0 + o[1])
                if np.hypot(cx - px, cy - py) > cfg.max_shift:
                    if cfg.partial_child_keep:
                        partial_dropped.append(t)
                        if cfg.flux_wait > 0:
                            t._max_missed = max(getattr(t, "_max_missed", None) or 0, cfg.flux_wait)
                            t._flux_wait = True
                        continue
                    ok = False; break
                if T is not None:
                    can, cm = _render(raw.shape, T, pos[j])
                    cm = cm & raw if (cm & raw).sum() >= cfg.min_child_area else cm
                    ar_ = T["area"]
                else:
                    cm = np.zeros_like(raw, dtype=bool)
                    yy, xx = np.ogrid[:h, :w]
                    cm = ((xx - pos[j][0]) ** 2 + (yy - pos[j][1]) ** 2 <= 16) & raw
                    lb = getattr(t, "last_blob", None)
                    ar_ = float(getattr(lb, "area", cm.sum()) or cm.sum())
                if cm.sum() < 3:
                    if cfg.partial_child_keep:
                        partial_dropped.append(t)
                        if cfg.flux_wait > 0:
                            t._max_missed = max(getattr(t, "_max_missed", None) or 0, cfg.flux_wait)
                            t._flux_wait = True
                        continue
                    ok = False; break
                ox, oy, ar = mask_orientation(cm)
                lb = getattr(t, "last_blob", None)
                br_ = float(np.median(sub[cm]))
                if cfg.child_bright == "det" and T is not None and np.isfinite(T.get("bright", np.nan)):
                    br_ = float(T["bright"])
                kids.append(tag(MaskBlob(x=cx, y=cy, area=int(round(ar_)), brightness=br_,
                                         orientation_x=ox, orientation_y=oy, aspect_ratio=ar, needs_split=False,
                                         x0=int(x0), y0=int(y0), mask=cm.astype(np.uint8)), "pos_split"))
                if j in reassigned:
                    kids[-1].exclusive_observation = True
                kept_idx.append(j)
            if cfg.partial_child_keep and not kids:
                ok = False
        if not ok:
            row["action"] = "child_rejected"; rows.append(row); continue
        losers = list(flux_losers)
        if cfg.method != "gmm_pix" and cfg.partial_child_keep:
            kept_set = set(kept_idx)
            losers.extend(m[0] for j, m in enumerate(mem) if j not in kept_set)
            mem = [m for j, m in enumerate(mem) if j in kept_set]
            if single is not None and single in kept_set:
                row["single_worm"] = 1
            elif len(mem) < k:
                row["subset_worms"] = len(mem)
        elif cfg.method != "gmm_pix" and single is not None:
            losers = [m[0] for j, m in enumerate(mem) if j != single]
            mem = [mem[single]]
            row["single_worm"] = 1
        elif cfg.method != "gmm_pix" and subset_keep is not None:
            losers = [m[0] for j, m in enumerate(mem) if j not in subset_keep]
            mem = [m for j, m in enumerate(mem) if j in subset_keep]
            row["subset_worms"] = len(mem)
        pairs_m = list(zip(mem, kids))
        if (flux_keep is None or cfg.spatial_flux_subset) and cfg.child_min_sep > 0 and len(pairs_m) >= 2:
            def _member_rank(mk):
                (t_m, px_m, py_m), k_m = mk
                d_m = float(np.hypot(k_m.x - px_m, k_m.y - py_m))
                if not cfg.clean_member_priority:
                    return d_m
                clean = (t_m.missed == 0 and t_m.last_real_frame == f_idx - 1)
                if clean:
                    # 排除刚从 >=3 帧丢失后靠 1 个小碎点恢复的伪连续，以及已连续 >=2 帧 pos_split 寄生的伪连续
                    pts_m = t_m.points
                    if len(pts_m) >= 4 and pts_m[-1].get("point_type") == "local_detection":
                        if pts_m[-2].get("point_type") != "local_detection" and float(pts_m[-1].get("local_detection_area") or 99) <= 24:
                            clean = False
                    s_run = 0
                    for p_m in reversed(pts_m):
                        if p_m.get("point_type") != "local_detection":
                            break
                        if str(p_m.get("match_stage", "")).startswith("pos_split"):
                            s_run += 1
                        else:
                            break
                    if s_run >= 2:
                        clean = False
                return (0 if clean else 1, d_m)

            pairs_m.sort(key=_member_rank)
            kept = []
            dropped_members = []
            for mk in pairs_m:
                if all(np.hypot(mk[1].x - k.x, mk[1].y - k.y) >= cfg.child_min_sep for _, k in kept):
                    kept.append(mk)
                elif cfg.clean_member_priority:
                    dropped_members.append(mk[0][0])
            if len(kept) < len(pairs_m):
                row["dropped_dup_children"] = len(pairs_m) - len(kept)
            if cfg.spatial_flux_subset and len(kept) <= 1:
                if cfg.flux_wait > 0:
                    for (t_w, _, _), _ in pairs_m:
                        t_w._max_missed = max(getattr(t_w, "_max_missed", None) or 0, cfg.flux_wait)
                        t_w._flux_wait = True
                row["action"] = "flux_single"; rows.append(row); continue
            pairs_m = kept
            mem = [m for m, _ in pairs_m]; kids = [k for _, k in pairs_m]
            losers.extend(dropped_members)
        row["action"] = "split" if act else "split_logonly"
        row["children"] = ";".join(f"{b.x:.1f},{b.y:.1f},{b.area}" for b in kids)
        rows.append(row)
        if act:
            if cfg.keep_far_px > 0:
                inside = [b for b in inside if min(np.hypot(b.x - k.x, b.y - k.y) for k in kids) <= cfg.keep_far_px]
            drop = {id(b) for b in inside}
            out = [b for b in out if id(b) not in drop] + kids
            if cfg.assign in ("direct", "continuity"):
                if len(mem) == 2 and len(kids) == 2 and \
                        _SWAP.get(frozenset(m[0].track_id for m in mem)) == f_idx:
                    kids = kids[::-1]; row["swapped"] = 1
                forced += [(m[0], kid) for m, kid in zip(mem, kids)]
                forced += [(t_l, None) for t_l in losers]     # single worm: the other member gets nothing (hold)
    return out, forced
