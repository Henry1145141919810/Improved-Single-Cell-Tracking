"""A5 exporters. Only observed points (point_type == local_detection) are exported.

NUDT: for each output point, the 8-connected component of the frame at the detection threshold (doubled adapted frame
>= detector candidate_intensity) that contains it, else the nearest such component within 2 px, else the single pixel.
No dilation and no peak reduction. Binary PNG per frame: <pred>/Sequence<N>/<00001..00100>.png.
ISBI: one <particle> per track, detection t = frame, x = column, y = row (0-based pixel centres).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import isbi_score


def observed_points(run_dir):
    f = Path(run_dir) / "all_track_points.csv"
    p = pd.read_csv(f)
    if len(p) and "point_type" in p:
        p = p[p.point_type == "local_detection"]
    return p


def nudt_masks(points, adapted_dir, code, candidate_intensity, contrast_factor=2.0, n_frames=100):
    """Return {frame_index (0-based): bool mask}. adapted_dir holds <code>_<i>.png."""
    adapted_dir = Path(adapted_dir)
    out = {}
    by_frame = {int(f): g for f, g in points.groupby("frame")} if len(points) else {}
    for i in range(n_frames):
        im = cv2.imread(str(adapted_dir / f"{code}_{i}.png"), cv2.IMREAD_GRAYSCALE)
        m = np.zeros(im.shape, bool)
        g = by_frame.get(i)
        if g is not None and len(g):
            enh = cv2.multiply(im, contrast_factor)
            n, lab = cv2.connectedComponents((enh >= candidate_intensity).astype(np.uint8), connectivity=8)
            H, W = im.shape
            for x, y in g[["x", "y"]].to_numpy(float):
                xi, yi = int(round(x)), int(round(y))
                xi, yi = min(max(xi, 0), W - 1), min(max(yi, 0), H - 1)
                c = lab[yi, xi]
                if c == 0:
                    y0, y1, x0, x1 = max(0, yi - 2), min(H, yi + 3), max(0, xi - 2), min(W, xi + 3)
                    win = lab[y0:y1, x0:x1]
                    ys, xs = np.nonzero(win)
                    if len(ys):
                        d = (ys + y0 - y) ** 2 + (xs + x0 - x) ** 2
                        j = int(np.argmin(d))
                        if d[j] <= 4.0:
                            c = win[ys[j], xs[j]]
                if c:
                    m |= lab == c
                else:
                    m[yi, xi] = True
        out[i] = m
    return out


def write_nudt(points, adapted_dir, code, seq, candidate_intensity, pred_root):
    d = Path(pred_root) / f"Sequence{seq}"
    d.mkdir(parents=True, exist_ok=True)
    masks = nudt_masks(points, adapted_dir, code, candidate_intensity)
    for i, m in masks.items():
        ok, enc = cv2.imencode(".png", m.astype(np.uint8) * 255)
        (d / f"{i + 1:05d}.png").write_bytes(enc.tobytes())
    return int(sum(m.sum() for m in masks.values()))


def isbi_tracks(points):
    tracks, dup = [], 0
    for tid, g in points.groupby("track_id"):
        g = g.sort_values("frame")
        if g.frame.duplicated().any():
            dup += int(g.frame.duplicated().sum())
            raise ValueError(f"track {tid} has {dup} duplicated frames")
        xy = g[["frame", "x", "y"]].to_numpy(float)
        if not np.isfinite(xy).all():
            raise ValueError(f"track {tid} has non-finite coordinates")
        tracks.append([(int(t), float(x), float(y)) for t, x, y in xy])
    return tracks


def write_isbi(points, xml_path, scenario, snr):
    tracks = isbi_tracks(points)
    isbi_score.write_xml(tracks, xml_path, scenario=scenario, snr=str(snr), density="low")
    return len(tracks)
