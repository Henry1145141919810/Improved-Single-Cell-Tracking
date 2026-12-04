"""Visual audit of the Canny merge check.

Takes runs/<variant>/canny_merge_log.csv, re-detects each checked blob (relaxed gates
so dynamic-threshold blobs are found too), re-runs canny_split.analyse and draws:
left = image (x5 display gain), right = region (green outline), interior Canny edges
(red) and child centres (cyan).  n_split split events + n_kept kept events.
Usage: python audit_canny.py <variant> [n_split] [n_kept] -> runs/<variant>/canny_audit.png
"""

from dataclasses import replace
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from canny_split import CannyConfig, analyse  # noqa: E402
from detection_library import DetectorConfig, detect_frame  # noqa: E402
from seed_local_detection_v70 import detection_to_blob  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "s20_canny_online_only"
n_split = int(sys.argv[2]) if len(sys.argv) > 2 else 12
n_kept = int(sys.argv[3]) if len(sys.argv) > 3 else 6
d = ROOT / "runs" / name
log = pd.read_csv(d / "canny_merge_log.csv")
det = DetectorConfig(**json.loads((ROOT / "data" / "detection_ui_config.json").read_text())["detector"])
relaxed = replace(det, candidate_intensity=6, post_median_min_median_intensity=6, tiny_min_median_intensity=6,
                  large_min_median_intensity=6, candidate_min_area=6, post_median_min_area=6,
                  enable_tiny_boundary_ellipse_filter=False, enable_candidate_solid_ratio_filter=False,
                  enable_candidate_compactness_filter=False, enable_ellipse_fill_filter=False,
                  enable_candidate_aspect_filter=False, enable_large_simple_filter=False)
sel = pd.concat([log[log.merged].sample(min(n_split, int(log.merged.sum())), random_state=0),
                 log[~log.merged].sample(min(n_kept, int((~log.merged).sum())), random_state=0)])
tiles = []
for r in sel.itertuples(index=False):
    enh = cv2.multiply(cv2.imread(str(ROOT / "data/frames/chunk_only" / f"160_degrees_WithSC{r.frame}.jpg"), 0), 2.0)
    H = 30
    x0, y0 = max(0, int(r.x) - H), max(0, int(r.y) - H)
    crop = enh[y0:y0 + 2 * H, x0:x0 + 2 * H]
    cfg_d = det if r.source == "detector" else relaxed
    blobs = [detection_to_blob(q, x0, y0) for q in detect_frame(crop, cfg_d).detections]
    if not blobs:
        continue
    b = min(blobs, key=lambda b: np.hypot(b.x - r.x, b.y - r.y) + 0.2 * abs(b.area - r.area))
    a = analyse(enh, b, CannyConfig())
    ox, oy = a["origin"]
    S = 6
    h, w = a["mask"].shape
    disp = np.clip(enh[oy:oy + h, ox:ox + w].astype(float) * 5, 0, 255).astype(np.uint8)
    img = cv2.resize(cv2.cvtColor(disp, cv2.COLOR_GRAY2BGR), None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
    v = img.copy()
    for yy, xx in np.argwhere(a["inner"]):
        cv2.rectangle(v, (xx * S, yy * S), (xx * S + S - 1, yy * S + S - 1), (0, 0, 255), -1)
    cnt, _ = cv2.findContours(a["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in cnt:
        cv2.drawContours(v, [c * S + S // 2], -1, (0, 255, 0), 1)
    for ch in a["children"]:
        cv2.drawMarker(v, (int((ch.x - ox) * S), int((ch.y - oy) * S)), (255, 255, 0), cv2.MARKER_CROSS, 16, 2)
    t = np.hstack([img, v])
    if t.shape[1] > 400:
        t = cv2.resize(t, (400, int(400 * t.shape[0] / t.shape[1])))
    canvas = np.zeros((190, 400, 3), np.uint8)
    hh = min(165, t.shape[0])
    canvas[:hh, :t.shape[1]] = t[:hh]
    label = f"f{r.frame} a{r.area} {r.why} {r.source} -> {'SPLIT ' + str(r.children) if r.merged else 'kept'}"
    cv2.putText(canvas, label, (4, 184), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255) if r.merged else (200, 200, 200), 1)
    tiles.append(canvas)
while len(tiles) % 3:
    tiles.append(np.zeros_like(tiles[0]))
out = d / "canny_audit.png"
cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
print(out)
