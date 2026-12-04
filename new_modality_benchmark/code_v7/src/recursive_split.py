"""Detection-layer recursive median split (11/16 decision record, step 1-2), 11/18 version.

Input: one raw candidate component exactly as the V4 detector sees it (x2-enhanced frame >= candidate_intensity,
area >= candidate_min_area).  The V4 detector keeps only the largest piece after one median cleanup; this module
instead keeps every piece and repeats on what is left:

  round 1   keep pixels within +-window of the median of the brightest 10 % (the detector's own cleanup)
  round k   drop the pieces found so far plus a rim of rim_px around them (their own dim edges), recompute the
            median on the remaining pixels, cleanup again; stop when < stop_area pixels are left or after max_depth
  pieces    round 1 pieces >= round1_min_area, later rounds >= later_min_area; a piece counts as a worm when it is
            >= min_piece_area

Merge back ("one worm cut in two", decision record open question 1): a component that the split cut into >= 2
worm-sized pieces is put back together as one worm when it is small and regular:
    raw area <= mb_max_raw_area  and  second-largest piece <= mb_max_small_piece  and  convex fill >= mb_min_fill
Thresholds chosen on 11/17 W1 proxy groups (isolated singles that got cut vs likely two-worm components):
merges back 79 % of the single-worm cuts, keeps 94 % of the two-worm cuts.  Provisional until the labelled set.
"""
from __future__ import annotations

from dataclasses import dataclass

import os as _os
import cv2
import numpy as np

from detection_library import _convex_fill_ratio, _fallback_ellipse_fit_iou, _top10_median


@dataclass
class RecursiveSplitConfig:
    window: float = 0.4
    round1_min_area: int = 8
    later_min_area: int = 15
    stop_area: float = 22.5          # 1.5 x the smallest worm piece
    rim_px: int = 2
    max_depth: int = 5
    min_piece_area: int = 15
    merge_back: bool = True
    mb_max_raw_area: float = 170.0
    mb_max_small_piece: float = 30.0
    mb_min_fill: float = 0.70
    max_raw_area: float | None = None   # optional per-component cap (off: a 600 cap also blocked real worm clumps)
    frame_max_fg: float = 20000.0       # 11/18: frames whose candidate foreground exceeds this are not split at all
                                        # (median 8,427 px, p99 15,969; only f467/473/1612 exceed it = flash artefacts)


def _pieces(sub, raw, cfg, depth=0, out=None):
    out = [] if out is None else out
    if raw.sum() == 0 or (depth > 0 and raw.sum() < cfg.stop_area) or depth > cfg.max_depth:
        return out
    v = sub[raw]
    top = _top10_median(v) if _os.environ.get("NOFAST") != "1" else float(np.median(v[v >= np.percentile(v, 90)]))   # == float(np.median(v[v >= np.percentile(v, 90)])) (integer-valued v)
    keep = raw & (sub >= (1 - cfg.window) * top) & (sub <= (1 + cfg.window) * top)
    n, lab, st, _ = cv2.connectedComponentsWithStats(keep.astype(np.uint8), connectivity=8)
    min_a = cfg.round1_min_area if depth == 0 else cfg.later_min_area
    acc = np.zeros_like(raw)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_a:
            out.append((depth, lab == i))
            acc |= lab == i
    k = 2 * cfg.rim_px + 1
    rim = cv2.dilate(acc.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    rest = raw & ~keep & ~rim
    if 0 < rest.sum() < raw.sum():
        _pieces(sub, rest, cfg, depth + 1, out)
    return out


def split_component(sub: np.ndarray, raw: np.ndarray, cfg: RecursiveSplitConfig | None = None) -> dict:
    """sub: x2-enhanced crop (float), raw: bool mask of the raw component in that crop."""
    cfg = cfg or RecursiveSplitConfig()
    if cfg.max_raw_area is not None and raw.sum() > cfg.max_raw_area:
        return {"n_split": 1, "merged_back": False, "pieces": [raw.astype(bool)], "depths": [0],
                "raw_area": int(raw.sum()), "fill": np.nan, "iou": np.nan, "n_out": 1, "too_big": True}
    found = _pieces(sub.astype(np.float32), raw.astype(bool), cfg)
    kept = sorted([(d, m) for d, m in found if m.sum() >= cfg.min_piece_area], key=lambda dm: -int(dm[1].sum()))
    worms = [m for _, m in kept]
    res = {"n_split": len(worms), "merged_back": False, "pieces": worms, "depths": [d for d, _ in kept],
           "raw_area": int(raw.sum()), "fill": np.nan, "iou": np.nan}
    if len(worms) >= 2:
        res["fill"] = _convex_fill_ratio(raw)
        res["iou"] = _fallback_ellipse_fit_iou(raw)
        if (cfg.merge_back and raw.sum() <= cfg.mb_max_raw_area and worms[1].sum() <= cfg.mb_max_small_piece
                and res["fill"] >= cfg.mb_min_fill):
            res["merged_back"] = True
            res["pieces"] = [np.logical_or.reduce(worms)]
    res["n_out"] = len(res["pieces"])
    return res


_FC_LAST: list = [None, None, None]     # 11/21 speed (exact): (enh object, params, components) of the last call


def frame_components(enh: np.ndarray, candidate_intensity: int, candidate_min_area: int):
    """Raw candidate components of a frame, as the V4 detector forms them. Returns [(x0, y0, raw_mask, crop)].
    11/21: the recursive split and the overlap split ask for the same frame -> the last result is reused."""
    if _os.environ.get("NOFAST") == "1":
        return list(_frame_components(enh, candidate_intensity, candidate_min_area))
    if _FC_LAST[0] is enh and _FC_LAST[1] == (candidate_intensity, candidate_min_area):
        return _FC_LAST[2]
    out = list(_frame_components(enh, candidate_intensity, candidate_min_area))
    _FC_LAST[0], _FC_LAST[1], _FC_LAST[2] = enh, (candidate_intensity, candidate_min_area), out
    return out


def _frame_components(enh, candidate_intensity, candidate_min_area):
    n, lab, st, _ = cv2.connectedComponentsWithStats((enh >= candidate_intensity).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < candidate_min_area:
            continue
        x0, y0, w, h = st[i, :4]
        yield int(x0), int(y0), lab[y0:y0 + h, x0:x0 + w] == i, enh[y0:y0 + h, x0:x0 + w]
