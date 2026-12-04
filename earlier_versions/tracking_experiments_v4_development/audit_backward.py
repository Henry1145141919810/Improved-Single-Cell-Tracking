"""Montage of backward-seed extensions for visual audit.

Each row = one extended seed: [seed frame | 1/3 back | 2/3 back | earliest found],
crop 160x160 around the path, green = seed, cyan = backward point (real), display contrast stretched.
Usage: python audit_backward.py <variant> [n]  -> runs/<variant>/backward_audit.png
"""

from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
name = sys.argv[1] if len(sys.argv) > 1 else "exp3_no_rescue_backseed"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
d = ROOT / "runs" / name
seeds = pd.read_csv(d / "backward_seeds.csv")
pts = pd.read_csv(d / "all_track_points.csv")
tid_col = "original_track_id" if "original_track_id" in pts else "track_id"
frames = ROOT / "data" / "frames" / "chunk_only"
H = 160
ext = seeds[seeds.found >= 3]
rng = np.random.default_rng(0)
sel = ext.iloc[np.sort(rng.choice(len(ext), min(n, len(ext)), replace=False))]


def crop(f, cx, cy):
    im = cv2.imread(str(frames / f"160_degrees_WithSC{f}.jpg"))
    im = cv2.copyMakeBorder(im, H, H, H, H, cv2.BORDER_CONSTANT)
    x0, y0 = int(cx) - H // 2 + H, int(cy) - H // 2 + H
    c = im[y0:y0 + H, x0:x0 + H].astype(np.float32)
    c = np.clip(c * (255.0 / max(np.percentile(c, 99.5), 8.0)), 0, 255).astype(np.uint8)
    return c, (int(cx) - H // 2, int(cy) - H // 2)


rows = []
for s in sel.itertuples(index=False):
    tr = pts[(pts[tid_col] == s.track_id) & (pts.frame <= s.seed_frame) & (pts.frame >= s.new_start)]
    back = tr[(tr.match_stage == "backward_seed_search") & (tr.point_type == "local_detection")].sort_values("frame")
    seed = tr[tr.frame == s.seed_frame].iloc[0]
    cx, cy = (seed.x + back.x.iloc[0]) / 2, (seed.y + back.y.iloc[0]) / 2
    picks = [back.iloc[int(round(q * (len(back) - 1)))] for q in (0.66, 0.33, 0.0)]
    tiles = []
    for f, p, col in [(s.seed_frame, seed, (0, 255, 0))] + [(int(p.frame), p, (255, 255, 0)) for p in picks]:
        im, (ox, oy) = crop(int(f), cx, cy)
        cv2.circle(im, (int(p.x - ox), int(p.y - oy)), 9, col, 1)
        cv2.putText(im, f"f{int(f)}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(im)
    label = np.zeros((H, 150, 3), np.uint8)
    for i, t in enumerate([f"track {s.track_id}", f"seed f{s.seed_frame}", f"back {s.found} pts", f"to f{s.new_start}", s.stop]):
        cv2.putText(label, str(t), (6, 22 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    rows.append(np.hstack([label] + tiles))
out = d / "backward_audit.png"
cv2.imwrite(str(out), np.vstack(rows))
print(out)
