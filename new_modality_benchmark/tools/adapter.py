"""A1 frame adapter: bright-target residual frames for the tracker (does not use chunk_plus_diff_latest.py).

residual = frame - background (targets are brighter than the background)
background: "temporal" = median of all frames of the sequence; "spatial" = per-frame median blur (odd kernel)
sigma: 3-sigma-clipped std of the residual, pooled over the sequence, floor 0.5 grey (median-based sigma is 0 here)
output: uint8 = clip(round(residual * g), 0, 255), g = c / sigma; c is one constant per dataset, chosen on training GT
so that target residuals stay below 128 (the tracker doubles intensities and saturates at 255).
Writes <out>/<code>_<i>.png (i = 0..n-1, lossless PNG), _roi_cropped/{roi_mask.png (255), wall_mask.png (0),
roi_crop.json (full frame)} and adapter_meta.json.
"""
import json
import re
from pathlib import Path

import cv2
import numpy as np

SIGMA_FLOOR = 0.5


def clipped_std(r, k=3.0, iters=10):
    v = r.ravel().astype(np.float64)
    m, s = float(np.median(v)), float(v.std())
    for _ in range(iters):
        if s <= 0:
            break
        keep = np.abs(v - m) < k * s
        if keep.sum() < 10:
            break
        m2, s2 = float(v[keep].mean()), float(v[keep].std())
        if abs(s2 - s) < 1e-9 and abs(m2 - m) < 1e-9:
            m, s = m2, s2
            break
        m, s = m2, s2
    return s


def background(frames, mode, kernel=15):
    if mode == "temporal":
        return np.median(frames, axis=0)[None].repeat(len(frames), 0)
    if mode == "spatial":
        return np.stack([cv2.medianBlur(f.astype(np.uint8), kernel).astype(np.float32) for f in frames])
    raise ValueError(mode)


def residuals(frames, mode, kernel=15):
    f = frames.astype(np.float32)
    return f - background(f, mode, kernel)


def adapt(frames, out_dir, code, mode, c, kernel=15, extra_meta=None):
    frames = np.asarray(frames)
    assert frames.ndim == 3 and frames.dtype == np.uint8, (frames.shape, frames.dtype)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in out_dir.glob("*.png"):
        p.unlink()
    r = residuals(frames, mode, kernel)
    sigma_raw = clipped_std(r)
    sigma = max(sigma_raw, SIGMA_FLOOR)
    g = c / sigma
    out = np.clip(np.rint(r * g), 0, 255).astype(np.uint8)
    for i, im in enumerate(out):
        ok, enc = cv2.imencode(".png", im)
        assert ok
        (out_dir / f"{code}_{i}.png").write_bytes(enc.tobytes())
    H, W = frames.shape[1:]
    roi_dir = out_dir / "_roi_cropped"
    roi_dir.mkdir(exist_ok=True)
    for name, val in (("roi_mask.png", 255), ("wall_mask.png", 0)):
        ok, enc = cv2.imencode(".png", np.full((H, W), val, np.uint8))
        (roi_dir / name).write_bytes(enc.tobytes())
    (roi_dir / "roi_crop.json").write_text(json.dumps({"source_bounds_yx": [0, H, 0, W], "output_shape": [H, W]}),
                                           encoding="utf-8")
    meta = {"code": code, "n_frames": int(len(frames)), "shape": [int(H), int(W)], "background": mode,
            "kernel": kernel if mode == "spatial" else None, "sigma_clipped": sigma_raw, "sigma_used": sigma,
            "sigma_floor": SIGMA_FLOOR, "c": c, "g": g, "saturated_px_frac_doubled": float((out >= 128).mean()),
            **(extra_meta or {})}
    (out_dir / "adapter_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def load_nudt(root, seq):
    d = Path(root) / f"Sequence{seq}" / "images"
    return np.stack([cv2.imread(str(d / f"{i:05d}.png"), cv2.IMREAD_GRAYSCALE) for i in range(1, 101)])


def load_isbi_rebuilt(root, name):
    d = Path(root) / name
    return np.stack([cv2.imread(str(d / f"t{t:03d}.png"), cv2.IMREAD_GRAYSCALE) for t in range(100)])


def load_zenodo(root, name):
    import tifffile
    d = Path(root) / name
    files = sorted(d.glob("*.tif"), key=lambda p: int(re.search(r" t(\d+) ", p.name).group(1)))
    assert len(files) == 100
    arr = np.stack([tifffile.imread(str(p)) for p in files])
    if arr.dtype != np.uint8:
        raise ValueError(f"unexpected dtype {arr.dtype}")
    return arr
