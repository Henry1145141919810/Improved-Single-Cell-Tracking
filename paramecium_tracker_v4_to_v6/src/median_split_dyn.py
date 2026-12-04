"""Median/Otsu split of a merged blob, with no fixed intensity gate and children
restricted to the blob itself.

Original (run_accurate_tracking_160_withsc.try_local_median_cleanup_split):
  80x80 window around the blob; foreground = pixels >= 18 (fixed); Otsu on the
  foreground, split threshold = max(20, Otsu) (fixed floor); median filter 3x3;
  every component >= 14 px in the WHOLE window is a child -> neighbouring worms in
  the window became "children", and dim clumps (< 18) could never be split.

Here:
1. Region = the blob's own body: in a crop around the blob mask, the connected
   pixels >= fg_frac x the blob's median brightness that touch the blob mask
   (same region rule as canny_split; nothing else in the window can become a child).
2. Split threshold = Otsu computed on the region's pixels only (no fixed floor):
   the brighter cores of the bodies stay, the dimmer seam between them drops out.
3. Median filter 3x3 on the thresholded region (removes 1-px bridges), components.
4. Children = components with area >= max(min_child_area, min_child_frac x region area);
   every region pixel goes to the nearest child.  >= 2 children -> split.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from canny_split import _blob_mask_in_crop
from overlap_mask_match_v70 import MaskBlob, mask_orientation


@dataclass
class MedianSplitConfig:
    pad: int = 6
    sigma: float = 0.0          # optional Gaussian before thresholding (0 = off, as the original)
    fg_frac: float = 0.4
    fg_floor: float = 6.0
    min_child_area: int = 8
    min_child_frac: float = 0.2


def split(enh: np.ndarray, blob: MaskBlob, cfg: MedianSplitConfig | None = None) -> dict:
    cfg = cfg or MedianSplitConfig()
    core, x0, y0, x1, y1 = _blob_mask_in_crop(blob, enh.shape, cfg.pad)
    crop = enh[y0:y1, x0:x1]
    img = cv2.GaussianBlur(crop, (0, 0), cfg.sigma) if cfg.sigma > 0 else crop
    out = {"merged": False, "children": [], "origin": (x0, y0), "mask": core, "threshold": None}
    if crop.size == 0 or not core.any():
        return out
    med = float(np.median(crop[core]))
    fg = img >= max(cfg.fg_floor, cfg.fg_frac * med)
    _, lab0 = cv2.connectedComponents(fg.astype(np.uint8), connectivity=8)
    ids = np.unique(lab0[core & fg]); ids = ids[ids > 0]
    region = np.isin(lab0, ids) if len(ids) else core
    out["mask"] = region
    area = int(region.sum())
    if area < 2 * cfg.min_child_area:
        return out
    vals = img[region].astype(np.uint8).reshape(-1, 1)
    th, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out["threshold"] = float(th)
    bright = ((img > th) & region).astype(np.uint8) * 255
    bright = cv2.medianBlur(bright, 3) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(bright.astype(np.uint8), connectivity=8)
    min_a = max(cfg.min_child_area, cfg.min_child_frac * area)
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_a]
    if len(keep) < 2:
        return out
    dists = [cv2.distanceTransform((lab != i).astype(np.uint8), cv2.DIST_L2, 3) for i in keep]
    owner = np.argmin(np.stack(dists), axis=0)
    children = []
    for j in range(len(keep)):
        cm = region & (owner == j)
        ys, xs = np.nonzero(cm)
        if len(xs) == 0:
            continue
        ox, oy, ar = mask_orientation(cm)
        children.append(MaskBlob(x=float(xs.mean() + x0), y=float(ys.mean() + y0), area=int(cm.sum()),
                                 brightness=float(np.median(crop[cm])), orientation_x=ox, orientation_y=oy,
                                 aspect_ratio=ar, needs_split=False, x0=int(x0), y0=int(y0), mask=cm))
    out["merged"] = len(children) >= 2
    out["children"] = children if out["merged"] else []
    return out
