"""Task 5: offline prototype for cutting a merged blob when the trackers know how many worms are inside.

Methods (all get the enhanced patch, the merged-blob mask, and per worm: predicted centre + prior shape):
  A  median_split_dyn (current tracker; no identities -> outputs matched to predictions by Hungarian)
  B  k-component Gaussian mixture, pixels weighted by brightness**p, initialised at the predictions with
     each worm's pre-merge covariance; eigenvalues kept within [lo, hi] x initial (identity kept by construction)
  C  marker watershed, markers = 3 px discs at the predictions (identity kept by construction)
  D  1-D profile along the merged blob's main axis, cut at a dip <= 0.75 x the smaller peak (head-to-tail only)
Failure (fewer than k parts) -> every worm gets the merged blob's centroid (what a tracker would do).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from median_split_dyn import MedianSplitConfig, split as median_split
from overlap_mask_match_v70 import MaskBlob


@dataclass
class Prior:
    x: float
    y: float          # predicted centre (patch coords)
    cov: np.ndarray   # 2x2 covariance of the worm's own pre-merge pixels
    area: float


def moments(mask, img=None):
    ys, xs = np.nonzero(mask)
    w = np.ones(len(xs)) if img is None else img[ys, xs].astype(float)
    w = w / w.sum()
    cx, cy = (w * xs).sum(), (w * ys).sum()
    dx, dy = xs - cx, ys - cy
    cov = np.array([[(w * dx * dx).sum(), (w * dx * dy).sum()], [(w * dx * dy).sum(), (w * dy * dy).sum()]])
    return cx, cy, cov + np.eye(2) * 0.25


def _fallback(mask, img, k):
    cx, cy, _ = moments(mask, img)
    return [(cx, cy)] * k, False


def method_A(img, mask, priors):
    ys, xs = np.nonzero(mask)
    blob = MaskBlob(x=float(xs.mean()), y=float(ys.mean()), area=int(mask.sum()), brightness=float(np.median(img[mask])),
                    orientation_x=0.0, orientation_y=0.0, aspect_ratio=2.0, needs_split=True,
                    x0=0, y0=0, mask=mask.astype(np.uint8))
    out = median_split(img, blob, MedianSplitConfig())
    if not out["merged"] or len(out["children"]) < len(priors):
        return _fallback(mask, img, len(priors))
    ch = [(c.x, c.y) for c in out["children"]]
    return _match(ch, priors), True


def _match(points, priors):
    C = np.array([[math.hypot(px - p.x, py - p.y) for (px, py) in points] for p in priors])
    r, c = linear_sum_assignment(C)
    res = [None] * len(priors)
    for i, j in zip(r, c):
        res[i] = points[j]
    return res


def method_B(img, mask, priors, power=1.0, lo=0.6, hi=1.6, iters=20):
    ys, xs = np.nonzero(mask)
    X = np.stack([xs, ys], 1).astype(float)
    w = img[ys, xs].astype(float) ** power if power > 0 else np.ones(len(xs))
    k = len(priors)
    mu = np.array([[p.x, p.y] for p in priors], float)
    cov0 = [p.cov.copy() for p in priors]
    cov = [c.copy() for c in cov0]
    pi = np.full(k, 1.0 / k)
    for _ in range(iters):
        L = np.zeros((len(X), k))
        for j in range(k):
            d = X - mu[j]
            inv = np.linalg.inv(cov[j])
            L[:, j] = pi[j] * np.exp(-0.5 * np.einsum("ni,ij,nj->n", d, inv, d)) / math.sqrt(np.linalg.det(cov[j]))
        R = L / np.clip(L.sum(1, keepdims=True), 1e-12, None)
        Rw = R * w[:, None]
        nk = Rw.sum(0) + 1e-9
        mu = (Rw.T @ X) / nk[:, None]
        for j in range(k):
            d = X - mu[j]
            c = (Rw[:, j, None] * d).T @ d / nk[j] + np.eye(2) * 0.25
            if lo is not None:
                e0, v0 = np.linalg.eigh(cov0[j])
                e, v = np.linalg.eigh(c)
                e = np.clip(e, lo * e0.min(), hi * e0.max())
                c = v @ np.diag(e) @ v.T
            cov[j] = c
        pi = nk / nk.sum()
    return [tuple(m) for m in mu], True


def method_C(img, mask, priors):
    h, w = mask.shape
    markers = np.zeros((h, w), np.int32)
    markers[~cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)] = len(priors) + 1
    for i, p in enumerate(priors, 1):
        cv2.circle(markers, (int(round(p.x)), int(round(p.y))), 3, i, -1)
    markers[~mask & (markers <= len(priors))] = np.where(markers[~mask & (markers <= len(priors))] > 0,
                                                          len(priors) + 1, 0)
    inv = (255 - np.clip(img.astype(float) * (255.0 / max(1, img[mask].max())), 0, 255)).astype(np.uint8)
    cv2.watershed(cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR), markers)
    out = []
    for i in range(1, len(priors) + 1):
        reg = (markers == i) & mask
        if reg.sum() < 3:
            return _fallback(mask, img, len(priors))
        cx, cy, _ = moments(reg, img)
        out.append((cx, cy))
    return out, True


def method_D(img, mask, priors, dip=0.75):
    if len(priors) != 2:
        return _fallback(mask, img, len(priors))
    cx, cy, cov = moments(mask, img)
    e, v = np.linalg.eigh(cov)
    ax = v[:, -1]
    ys, xs = np.nonzero(mask)
    s = (xs - cx) * ax[0] + (ys - cy) * ax[1]
    wts = img[ys, xs].astype(float)
    lo_, hi_ = int(math.floor(s.min())), int(math.ceil(s.max()))
    if hi_ - lo_ < 6:
        return _fallback(mask, img, 2)
    hist = np.bincount((s - lo_).round().astype(int), weights=wts, minlength=hi_ - lo_ + 1)
    hist = np.convolve(hist, np.ones(3) / 3, mode="same")
    best = None
    for c in range(2, len(hist) - 2):
        left, right = hist[:c].max(), hist[c + 1:].max()
        if hist[c] <= dip * min(left, right) and (best is None or hist[c] < hist[best]):
            best = c
    if best is None:
        return _fallback(mask, img, 2)
    cut = best + lo_
    parts = []
    for side in (s < cut, s >= cut):
        if side.sum() < 3:
            return _fallback(mask, img, 2)
        ww = wts[side]
        parts.append(((xs[side] * ww).sum() / ww.sum(), (ys[side] * ww).sum() / ww.sum()))
    return _match(parts, priors), True


METHODS = {"A_median": method_A, "B_gmm": method_B, "C_watershed": method_C, "D_profile": method_D}


def can_cut(merged_area, ref_areas, lo=0.65, hi=0.8):
    r = merged_area / max(1.0, sum(ref_areas))
    return ("cut" if r > hi else "share" if r < lo else "try"), r
