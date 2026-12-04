"""Synthetic checks for backward_seed.py.

A worm (ellipse) moves right 4 px/frame.  Frames 0-9 it is dim (median ~12 after
contrast x2, below the golden 18 threshold, so the normal detector misses it);
from frame 10 it is bright and the tracker seeds it.  A second, round bright blob
sits 25 px below the path (distractor, wrong shape).
1. Backward search recovers frames 9..0 on the dim worm, not on the distractor.
2. The golden detector itself does not see the dim worm (so this is not trivial).
3. If another track already owns the dim worm at frame 5, the search stops there
   (met_track) and does not take its point.
"""

from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from backward_seed import BackwardConfig, backward_search  # noqa: E402
from detection_library import DetectorConfig, detect_frame  # noqa: E402
import json  # noqa: E402

golden = DetectorConfig(**json.loads((ROOT / "data" / "detection_ui_config.json").read_text())["detector"])
H, W, N = 200, 400, 20
rng = np.random.default_rng(0)


def worm_x(f):
    return 60 + 4 * f


with tempfile.TemporaryDirectory() as tmp:
    paths = []
    for f in range(N):
        im = rng.normal(1.5, 1.0, (H, W)).clip(0, 255).astype(np.uint8)
        val = 6 if f < 10 else 20          # raw; x2 contrast -> 12 vs 40
        cv2.ellipse(im, (int(worm_x(f)), 100), (9, 3), 0, 0, 360, val, -1)
        cv2.circle(im, (int(worm_x(f)) + 2, 125), 4, 20, -1)   # distractor (round)
        p = Path(tmp) / f"f{f}.jpg"
        cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 100])
        paths.append(p)
    roi = np.full((H, W), 255, np.uint8)
    wall = np.zeros((H, W), np.uint8)

    enh5 = cv2.multiply(cv2.imread(str(paths[5]), cv2.IMREAD_GRAYSCALE), 2.0)
    full = detect_frame(enh5, golden).detections
    assert not any(abs(d.x - worm_x(5)) < 6 and abs(d.y - 100) < 6 for d in full), "golden should miss dim worm"

    rows = [{"frame": f, "track_id": 7, "x": worm_x(f), "y": 100.0, "local_detection_area": 80,
             "local_detection_median_intensity": 40.0, "match_stage": "hungarian_match", "match_cost": 0.1,
             "point_type": "local_detection"} for f in range(10, N)]
    pts = pd.DataFrame(rows)
    out, info = backward_search(pts, paths, roi, wall, golden, BackwardConfig(), log=None)
    back = out[(out.track_id == 7) & (out.frame < 10)]
    real = back[back.point_type == "local_detection"]
    print(info["seeds"].to_string())
    assert len(real) >= 8, f"recovered only {len(real)} of 10 dim frames"
    err = np.hypot(real.x - real.frame.map(worm_x), real.y - 100)
    assert err.max() < 4, err.max()

    # 3. another track owns the worm at frame 5
    owner = pd.DataFrame([{**rows[0], "frame": f, "track_id": 3, "x": worm_x(f)} for f in range(0, 6)])
    out2, info2 = backward_search(pd.concat([pts, owner]), paths, roi, wall, golden, BackwardConfig(), log=None)
    b2 = out2[(out2.track_id == 7) & (out2.frame < 10)]
    assert b2.frame.min() >= 6, b2.frame.min()
    assert (info2["met"].met_track_id == 3).any()
print("PASS: backward seed search recovers dim frames, ignores distractor, stops at an owned worm")
