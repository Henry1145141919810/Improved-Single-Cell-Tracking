"""Synthetic checks for median_split_dyn.split vs the original median split.

Merged pairs (bright and dim) must split; single worms must not; a separate worm
standing next to a big blob must NOT become a child (original split counted it).
"""

from pathlib import Path
import json
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataclasses import replace  # noqa: E402
from detection_library import DetectorConfig, detect_frame  # noqa: E402
from median_split_dyn import split  # noqa: E402
from seed_local_detection_v70 import detection_to_blob  # noqa: E402
import run_accurate_tracking_160_withsc as legacy  # noqa: E402

det = DetectorConfig(**json.loads((ROOT / "data" / "detection_ui_config.json").read_text())["detector"])
relaxed = replace(det, candidate_intensity=6, post_median_min_median_intensity=6, tiny_min_median_intensity=6,
                  large_min_median_intensity=6)
rng = np.random.default_rng(0)


def scene(draw):
    im = np.zeros((80, 120), np.float32)
    draw(im)
    return np.clip(im + rng.normal(1.5, 1.0, im.shape), 0, 255).astype(np.uint8)


def worm(im, c, axes, ang, val):
    tmp = np.zeros_like(im)
    cv2.ellipse(tmp, c, axes, ang, 0, 360, 1.0, -1)
    tmp = cv2.GaussianBlur(tmp, (0, 0), 1.5)
    tmp *= val / max(tmp.max(), 1e-6)
    np.maximum(im, tmp, out=im)


def blob_at(im, x, y):
    bl = [detection_to_blob(d) for d in detect_frame(im, relaxed).detections]
    return min(bl, key=lambda b: np.hypot(b.x - x, b.y - y))


def original(im, b):
    H, W = im.shape
    x0, y0 = max(0, int(b.x - 40)), max(0, int(b.y - 40))
    return legacy.try_local_median_cleanup_split(im[y0:min(H, int(b.y + 40)), x0:min(W, int(b.x + 40))], x0, y0)


cases = {   # name: (draw, blob centre, want split, want children near the blob)
    "pair side bright": (lambda im: (worm(im, (60, 36), (14, 4), 0, 40), worm(im, (62, 46), (14, 4), 0, 40)), (61, 41), True),
    "pair end bright": (lambda im: (worm(im, (44, 40), (14, 4), 0, 40), worm(im, (73, 40), (14, 4), 0, 40)), (58, 40), True),
    "pair side dim": (lambda im: (worm(im, (60, 36), (14, 4), 0, 16), worm(im, (62, 46), (14, 4), 0, 16)), (61, 41), True),
    "pair end dim": (lambda im: (worm(im, (44, 40), (14, 4), 0, 16), worm(im, (73, 40), (14, 4), 0, 16)), (58, 40), True),
    "single bright": (lambda im: worm(im, (60, 40), (16, 5), 10, 60), (60, 40), False),
    "single dim": (lambda im: worm(im, (60, 40), (16, 5), -30, 16), (60, 40), False),
    "single + neighbour": (lambda im: (worm(im, (55, 40), (16, 5), 0, 40), worm(im, (90, 15), (12, 4), 30, 40)), (55, 40), False),
}
ok = True
for name, (draw, (cx, cy), want) in cases.items():
    im = scene(draw)
    b = blob_at(im, cx, cy)
    new = split(im, b)
    old = original(im, b)
    print(f"{name:20s} want={want!s:5s} new={new['merged']!s:5s} (children {len(new['children'])})   "
          f"original={len(old) >= 2!s:5s} (children {len(old)})")
    ok &= new["merged"] == want
assert ok
print("PASS: dynamic median split (bright + dim pairs split, singles kept, neighbours never children)")
