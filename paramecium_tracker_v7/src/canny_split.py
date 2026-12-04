"""Is this blob two paramecia stuck together?  Decide with Canny edges inside the blob.

One worm: Canny finds only its outline; the interior is smooth.  Two touching
worms: there is a darker seam between the bodies, so Canny also finds an edge
running THROUGH the blob.  We cut the blob along those interior edges and see
whether it falls apart into two (or more) worm-sized pieces.

Steps (all on the x2-enhanced frame, in a crop around the blob):
1. mask = the blob's detector mask (after median cleanup).
2. Smooth with a Gaussian (sigma) so pixel noise does not create edges.
3. Canny with thresholds tied to the blob's own brightness:
   low = k_low * median(blob), high = k_high * median(blob)
   (a dim worm gets low thresholds, a bright worm high ones).
4. Interior edges = Canny edges inside the mask eroded by `erode_px`
   (drops the outline, which every blob has).
5. Cut: pieces = mask minus the interior edges (thickened by 1 px).
   Keep pieces with area >= max(min_child_area, min_child_frac * blob area).
6. Valley test: along the line joining the two pieces' centres the (smoothed)
   brightness must dip to <= valley_ratio x the lower of the two peaks -- a dark
   seam between two bodies.  A bright spot inside ONE body gives edges but no dip.
   Child centres must also be >= min_child_dist apart.
7. Passes -> merged.  Every mask pixel is given to the nearest piece; each
   child gets centroid, area, median brightness, orientation / aspect ratio.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from overlap_mask_match_v70 import MaskBlob, mask_orientation


@dataclass
class CannyConfig:
    sigma: float = 1.0
    k_low: float = 0.45
    k_high: float = 0.9
    erode_px: int = 1
    min_child_area: int = 8
    min_child_frac: float = 0.25
    seam_dilate: int = 1        # thicken interior edges by 1 px before cutting (Canny marks both sides of a seam)
    valley_ratio: float = 0.75  # brightness profile between the two child centres must dip:
                                # min(profile middle) <= ratio * min(peak of each half)
    min_child_dist: float = 6.0 # child centres at least this far apart (px)
    pad: int = 6
    fg_frac: float = 0.4        # region = connected pixels >= fg_frac * blob median (before median cleanup)
    fg_floor: float = 6.0


def _blob_mask_in_crop(blob: MaskBlob, shape, pad):
    m = np.asarray(blob.mask, dtype=bool)
    h, w = m.shape
    H, W = shape
    x0, y0 = int(blob.x0) - pad, int(blob.y0) - pad
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x0 + w + 2 * pad), min(H, y0 + h + 2 * pad)
    full = np.zeros((cy1 - cy0, cx1 - cx0), bool)
    ox, oy = int(blob.x0) - cx0, int(blob.y0) - cy0
    sx0, sy0 = max(0, -ox), max(0, -oy)
    ex, ey = min(w, full.shape[1] - ox), min(h, full.shape[0] - oy)
    if ex > sx0 and ey > sy0:
        full[oy + sy0:oy + ey, ox + sx0:ox + ex] = m[sy0:ey, sx0:ex]
    return full, cx0, cy0, cx1, cy1


def analyse(enh: np.ndarray, blob: MaskBlob, cfg: CannyConfig | None = None) -> dict:
    """Return {'merged', 'children', 'edges', 'inner', 'mask', 'origin'} for inspection."""
    cfg = cfg or CannyConfig()
    core, x0, y0, x1, y1 = _blob_mask_in_crop(blob, enh.shape, cfg.pad)
    crop = enh[y0:y1, x0:x1]
    blur = cv2.GaussianBlur(crop, (0, 0), cfg.sigma)
    med = float(np.median(crop[core])) if core.any() else float(blob.brightness)
    # Region: the whole body (or bodies) around the blob, before median cleanup, which
    # often keeps only the brighter worm of a touching pair.
    fg = blur >= max(cfg.fg_floor, cfg.fg_frac * med)
    n0, lab0 = cv2.connectedComponents(fg.astype(np.uint8), connectivity=8)
    ids = np.unique(lab0[core & fg]); ids = ids[ids > 0]
    mask = np.isin(lab0, ids) if len(ids) else core
    out = {"merged": False, "children": [], "mask": mask, "origin": (x0, y0)}
    area = int(mask.sum())
    if area < 2 * cfg.min_child_area or crop.size == 0:
        out["edges"] = np.zeros_like(mask); out["inner"] = np.zeros_like(mask)
        return out
    edges = cv2.Canny(blur, cfg.k_low * med, cfg.k_high * med, L2gradient=True) > 0
    k = np.ones((3, 3), np.uint8)
    interior = cv2.erode(mask.astype(np.uint8), k, iterations=cfg.erode_px) > 0
    inner = edges & interior
    out["edges"], out["inner"] = edges, inner
    if not inner.any():
        return out
    seam = cv2.dilate(inner.astype(np.uint8), k, iterations=cfg.seam_dilate) > 0 if cfg.seam_dilate else inner
    cut = mask & ~seam
    n, lab, st, _ = cv2.connectedComponentsWithStats(cut.astype(np.uint8), connectivity=4)
    min_a = max(cfg.min_child_area, cfg.min_child_frac * area)
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_a]
    if len(keep) < 2:
        return out
    # give every mask pixel to the nearest kept piece
    seeds = np.zeros(mask.shape, np.int32)
    for j, i in enumerate(keep, 1):
        seeds[lab == i] = j
    dists = []
    for j in range(1, len(keep) + 1):
        dists.append(cv2.distanceTransform((seeds != j).astype(np.uint8), cv2.DIST_L2, 3))
    owner = np.argmin(np.stack(dists), axis=0) + 1
    children = []
    for j in range(1, len(keep) + 1):
        cm = mask & (owner == j)
        ys, xs = np.nonzero(cm)
        if len(xs) == 0:
            continue
        ox, oy, ar = mask_orientation(cm)
        children.append(MaskBlob(x=float(xs.mean() + x0), y=float(ys.mean() + y0), area=int(cm.sum()),
                                 brightness=float(np.median(crop[cm])), orientation_x=ox, orientation_y=oy,
                                 aspect_ratio=ar, needs_split=False, x0=int(x0), y0=int(y0), mask=cm))
    ok = len(children) >= 2
    if ok:   # valley test along the line between the two largest children's centres
        c1, c2 = sorted(children, key=lambda c: -c.area)[:2]
        n_s = 41
        xs = np.linspace(c1.x - x0, c2.x - x0, n_s)
        ys = np.linspace(c1.y - y0, c2.y - y0, n_s)
        prof = blur[np.clip(np.round(ys).astype(int), 0, blur.shape[0] - 1),
                    np.clip(np.round(xs).astype(int), 0, blur.shape[1] - 1)].astype(float)
        mid = prof[int(0.2 * n_s):int(0.8 * n_s) + 1]
        ref = min(prof[:n_s // 2 + 1].max(), prof[n_s // 2:].max())
        out["seam_ratio"] = float(mid.min()) / max(ref, 1e-6)
        ok = out["seam_ratio"] <= cfg.valley_ratio
    if ok:
        dmin = min(np.hypot(a.x - b.x, a.y - b.y) for i, a in enumerate(children) for b in children[i + 1:])
        ok = dmin >= cfg.min_child_dist
    out["merged"] = ok
    out["children"] = children if ok else []
    return out
