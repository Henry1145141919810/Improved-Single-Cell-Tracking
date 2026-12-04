"""Montage of stitch links for visual audit.

Each row = one link: [source last real frame | middle of gap | target first frame],
crop 160x160 around the gap, red = source end, green = target start, yellow = interpolated.
Usage: python audit_stitch_links.py <variant> [n_links] [mode: perimeter|wall_tangent|open]   -> runs/<variant>/stitch_audit.png
"""

from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
name = sys.argv[1] if len(sys.argv) > 1 else "exp1_no_rescue_stitch"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
d = ROOT / "runs" / name
links = pd.read_csv(d / "stitch_links.csv")
if len(sys.argv) > 3 and "mode" in links:
    links = links[links["mode"] == sys.argv[3]].reset_index(drop=True)
pts = pd.read_csv(d / "all_track_points.csv")
frames = ROOT / "data" / "frames" / "chunk_only"
H = 160
rng = np.random.default_rng(0)
sel = links.iloc[np.sort(rng.choice(len(links), min(n, len(links)), replace=False))]


def crop(f, cx, cy):
    im = cv2.imread(str(frames / f"160_degrees_WithSC{f}.jpg"))
    im = cv2.copyMakeBorder(im, H, H, H, H, cv2.BORDER_CONSTANT)
    x0, y0 = int(cx) - H // 2 + H, int(cy) - H // 2 + H
    c = im[y0:y0 + H, x0:x0 + H].astype(np.float32)
    c = np.clip(c * (255.0 / max(np.percentile(c, 99.5), 8.0)), 0, 255).astype(np.uint8)  # display stretch only
    return c, (int(cx) - H // 2, int(cy) - H // 2)


rows = []
for L in sel.itertuples(index=False):
    a = pts[(pts.original_track_id == L.source_track_id) & (pts.frame == L.source_end_frame)].iloc[0]
    b = pts[(pts.original_track_id == L.target_track_id) & (pts.frame == L.target_start_frame)].iloc[0]
    cx, cy = (a.x + b.x) / 2, (a.y + b.y) / 2
    mid = (L.source_end_frame + L.target_start_frame) // 2
    m = pts[(pts.original_track_id == L.source_track_id) & (pts.frame == mid)]
    tiles = []
    for f, mk in ((L.source_end_frame, (a, (0, 0, 255))), (mid, None), (L.target_start_frame, (b, (0, 255, 0)))):
        im, (ox, oy) = crop(f, cx, cy)
        if mk is not None:
            cv2.circle(im, (int(mk[0].x - ox), int(mk[0].y - oy)), 9, mk[1], 1)
        elif len(m):
            cv2.circle(im, (int(m.x.iloc[0] - ox), int(m.y.iloc[0] - oy)), 9, (0, 255, 255), 1)
        cv2.putText(im, f"f{f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(im)
    label = np.zeros((H, 150, 3), np.uint8)
    for i, t in enumerate([f"{L.source_track_id}->{L.target_track_id}", f"gap {L.gap_frames}",
                           f"d {L.distance:.0f}/{L.radius:.0f}", f"cost {L.cost:.2f}",
                           "stationary" if L.used_stationary else "predicted"]):
        cv2.putText(label, t, (6, 22 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    rows.append(np.hstack([label] + tiles))
out = d / "stitch_audit.png"
cv2.imwrite(str(out), np.vstack(rows))
print(out)
