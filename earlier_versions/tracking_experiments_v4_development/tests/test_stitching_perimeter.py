"""Synthetic check for StitchConfig(wall_mode="perimeter").

Channel = annulus between an outer circle (r=300) and inner circle (r=200), centre (400, 400).
1. A worm crawls along the outer wall at 5 px/frame (arc), disappears for 12 frames
   and reappears 60 px further along the arc.  Around the bend the straight tangent
   prediction misses (end moving "up" at the right-most point, start far around the
   curve) -> tangent mode needs a big radius; perimeter mode links by arc length.
2. A fragment on the INNER wall close in straight-line distance must not link in
   perimeter mode (different ring).
"""

from pathlib import Path
import math
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stitching import StitchConfig, WallModel, stitch  # noqa: E402

C, RO, RI = 400.0, 290.0, 210.0      # worm paths 10 px inside each wall
roi = np.zeros((800, 800), np.uint8)
cv2.circle(roi, (400, 400), 300, 255, -1)
cv2.circle(roi, (400, 400), 200, 0, -1)
wall = np.zeros_like(roi)
cv2.circle(wall, (400, 400), 300, 255, 30)
cv2.circle(wall, (400, 400), 200, 255, 30)
wall_dt = cv2.distanceTransform(1 - (wall == 255).astype(np.uint8), cv2.DIST_L2, 5)
contours, _ = cv2.findContours((roi > 0).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
wm = WallModel(wall_dt, [c[:, 0, :].astype(np.float64) for c in contours if len(c) > 50])


def arc_frag(tid, frames, r, theta0, step_px):
    rows = []
    for k, f in enumerate(frames):
        th = theta0 + k * step_px / r
        rows.append(dict(frame=f, track_id=tid, x=C + r * math.cos(th), y=C + r * math.sin(th),
                         local_detection_area=40, local_detection_median_intensity=40,
                         match_stage="hungarian_match", match_cost=0.1, point_type="local_detection"))
    return rows


# A: frames 0-19, ends at theta_end; B starts 12 frames later, 60 px of arc further.
th_end = -0.6 + 19 * 5 / RO
rows = arc_frag(1, range(0, 20), RO, -0.6, 5)
rows += arc_frag(2, range(31, 60), RO, th_end + 60 / RO, 5)
# inner-wall decoy, starts at frame 25 near A's end in straight line (~80 px)
ang = th_end + 0.05
rows += arc_frag(3, range(25, 50), RI, ang, 3)
pts = pd.DataFrame(rows)

_, per = stitch(pts, StitchConfig(wall_mode="perimeter"), wm)
pairs = set(zip(per["links"].source_track_id, per["links"].target_track_id))
print(per["candidates"][["source_track_id", "target_track_id", "gap_frames", "distance", "cost", "mode"]])
assert (1, 2) in pairs, "perimeter mode must link along the wall arc"
assert (1, 3) not in pairs, "inner-wall fragment is on a different ring"
assert per["candidates"].query("target_track_id == 3").empty
print("PASS: perimeter-mode wall stitching (arc link, different ring rejected)")
