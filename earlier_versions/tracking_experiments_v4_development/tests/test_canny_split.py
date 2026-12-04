"""Synthetic checks for canny_split.analyse.

1. Two worms side by side, touching (dark seam between them)      -> merged, 2 children
2. Two worms end to end, touching                                   -> merged, 2 children
3. One worm (with pixel noise and a brighter spot inside)           -> not merged
4. One dim worm                                                     -> not merged
"""

from pathlib import Path
import json
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from canny_split import CannyConfig, analyse  # noqa: E402
from detection_library import DetectorConfig, detect_frame  # noqa: E402
from seed_local_detection_v70 import detection_to_blob  # noqa: E402

det = DetectorConfig(**json.loads((ROOT / "data" / "detection_ui_config.json").read_text())["detector"])
rng = np.random.default_rng(0)


def scene(draw):
    im = np.zeros((80, 120), np.float32)
    draw(im)
    im = im + rng.normal(1.5, 1.0, im.shape)
    return np.clip(im, 0, 255).astype(np.uint8)


def worm(im, c, axes, ang, val):
    # a body is brightest along its midline and fades to the edge (blurred ellipse)
    tmp = np.zeros_like(im)
    cv2.ellipse(tmp, c, axes, ang, 0, 360, 1.0, -1)
    tmp = cv2.GaussianBlur(tmp, (0, 0), 1.5)
    tmp *= val / max(tmp.max(), 1e-6)
    np.maximum(im, tmp, out=im)


def largest_blob(im):
    blobs = [detection_to_blob(d) for d in detect_frame(im, det).detections]
    return max(blobs, key=lambda b: b.area)


cases = {
    "side_by_side": (lambda im: (worm(im, (60, 36), (14, 4), 0, 40), worm(im, (62, 46), (14, 4), 0, 40)), True),
    "end_to_end": (lambda im: (worm(im, (44, 40), (14, 4), 0, 40), worm(im, (73, 40), (14, 4), 0, 40)), True),
    "single_spot": (lambda im: (worm(im, (60, 40), (16, 5), 20, 40), cv2.circle(im, (64, 41), 2, 60, -1)), False),
    "single_dim": (lambda im: worm(im, (60, 40), (16, 5), -30, 22), False),
}
for name, (draw, want) in cases.items():
    im = scene(draw)
    a = analyse(im, largest_blob(im), CannyConfig())
    print(f"{name:13s} merged={a['merged']} children={len(a['children'])}")
    assert a["merged"] == want, name
    if want:
        assert len(a["children"]) == 2
print("PASS: Canny merge check (2 merged layouts split, 2 single worms kept)")
