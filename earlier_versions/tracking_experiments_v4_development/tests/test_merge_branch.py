"""Strategy 1 check on a synthetic movie (runs the tracker end to end).

Worm A (big, bright) moves right, worm B (small, dim) moves left, 4 px/frame.  They meet
at frame 10 and stay stuck together until frame 21 (the detector sees only A's blob; B is
swallowed), then separate: A goes UP, B goes DOWN.  Coasting B at its old velocity (left)
loses it; the follow branch rides A's blob and picks B up when it comes out.

Expected with merge_branching=True: worm B keeps its track id through the merge (branch log
says follow_confirmed_*).  Without branching worm B needs a new track.
"""

from pathlib import Path
import json
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from detection_library import DetectorConfig  # noqa: E402
from tracker_core import TrackerConfig, run_tracking  # noqa: E402

det = DetectorConfig(**json.loads((ROOT / "data" / "detection_ui_config.json").read_text())["detector"])

H, W, N = 200, 300, 40


def worm(im, c, axes, ang, val):
    tmp = np.zeros_like(im)
    cv2.ellipse(tmp, (int(c[0]), int(c[1])), axes, ang, 0, 360, 1.0, -1)
    tmp = cv2.GaussianBlur(tmp, (0, 0), 1.5)
    tmp *= val / max(tmp.max(), 1e-6)
    np.maximum(im, tmp, out=im)


def pos(f):
    if f < 10:
        return (140 + 4 * (f - 10), 100), (160 - 4 * (f - 10), 100)
    if f <= 21:
        return (140, 100), (160, 100)     # stuck end to end -> one blob
    k = f - 21
    return (140, 100 - 5 * k), (160, 100 + 5 * k)


def run(branch):
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for f in range(N):
            im = np.zeros((H, W), np.float32)
            (ax, ay), (bx, by) = pos(f)
            worm(im, (ax, ay), (13, 5), 0, 28)     # A: bigger, brighter
            worm(im, (bx, by), (9, 3), 0, 16)      # B: smaller, dimmer
            im = np.clip(im + rng.normal(1.0, 0.7, im.shape), 0, 255).astype(np.uint8)
            p = Path(tmp) / f"f{f}.jpg"
            cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 100])
            paths.append(p)
        roi = np.full((H, W), 255, np.uint8)
        wall = np.zeros((H, W), np.uint8)
        cfg = TrackerConfig(rescue_enabled=False, min_seed_area=20, dynamic_continuation=True, cont_area_ratio=0.6,
                            matcher="legacy_shape", cont_shape_filter=False, merge_branching=branch, merge_split="median_dyn", branch_trigger="merged_blob",
                            progress_every=0)
        return run_tracking(paths, roi, wall, det, cfg, log=lambda s: None)


def owners(res):
    """track ids on worm B (the smaller, dimmer one that gets swallowed) before and after."""
    pts = res["points"]
    real = pts[pts.point_type == "local_detection"]
    late = real[(real.frame >= 30) & (real.y > 120)]
    early = real[(real.frame <= 8) & (real.x > 150)]
    return set(late.track_id), set(early.track_id)


for branch in (False, True):
    res = run(branch)
    late, early = owners(res)
    print(f"branching={branch}: track on worm B before the merge = {early}, after the separation = {late}")
    if branch:
        print(res["branch_log"].to_string(index=False))
        assert late == early, "worm B keeps its track through the merge"
        assert res["branch_log"].result.str.startswith("follow_confirmed").any()
    else:
        assert late != early, "without branching worm B needs a new track"
print("PASS: swallowed worm keeps its identity via the follow branch (new track without branching)")
