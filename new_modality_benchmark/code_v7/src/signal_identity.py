"""Normalized zero-lag cross-correlation of native-coordinate raw grayscale windows."""

from dataclasses import dataclass, field
import numpy as np
import cv2

HIGH_CORRELATION = 0.98


@dataclass(frozen=True)
class Signal:
    parent: int
    pixels: frozenset | None = None
    child: bool = False
    candidate: tuple | None = None
    origin: tuple = (0, 0)
    patch: object = field(default=None, repr=False, compare=False)
    energy: float = 0.0


def component_labels(gray, contrast, threshold):
    enhanced = cv2.multiply(gray, float(contrast))
    return cv2.connectedComponents(
        (enhanced >= threshold).astype("uint8"), connectivity=8
    )[1]


def point_signal(labels, x, y):
    x, y = int(round(x)), int(round(y))
    h, w = labels.shape
    return Signal(int(labels[y, x]) if 0 <= x < w and 0 <= y < h else 0)


def window_signal(raw, x, y, w, h, parent=0, pixels=None, child=False, candidate=None):
    x, y, w, h = map(int, (x, y, w, h))
    x1, y1 = min(raw.shape[1], x + w), min(raw.shape[0], y + h)
    x, y = max(0, x), max(0, y)
    patch = raw[y:y1, x:x1].astype(np.float64) if x1 > x and y1 > y else None
    energy = (
        float(np.vdot(patch, patch))
        if patch is not None and patch.size > 1 and np.ptp(patch) > 0
        else 0.0
    )
    return Signal(parent, pixels, child, candidate, (x, y), patch, energy)


def blob_signal(labels, blob, raw, candidate=None):
    mask = getattr(blob, "mask", None)
    if mask is None:
        return point_signal(labels, blob.x, blob.y)
    yy, xx = np.nonzero(mask)
    yy += int(blob.y0)
    xx += int(blob.x0)
    h, w = raw.shape
    valid = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
    yy, xx = yy[valid], xx[valid]
    if not len(xx):
        return Signal(0)
    parents = np.unique(labels[yy, xx])
    parents = parents[parents != 0]
    parent = int(parents[0]) if len(parents) == 1 else 0
    pixels = frozenset((yy.astype("int64") * w + xx).tolist())
    child = "split" in getattr(blob, "source", "") or bool(
        getattr(blob, "rsplit", False)
    )
    return window_signal(
        raw,
        xx.min(),
        yy.min(),
        np.ptp(xx) + 1,
        np.ptp(yy) + 1,
        parent,
        pixels,
        child,
        candidate,
    )


@dataclass(frozen=True)
class Verdict:
    state: str
    reason: str
    parent_a: int
    parent_b: int
    raw_corr: float | None
    threshold: float = HIGH_CORRELATION


def compare(a, b):
    score = None
    if a.energy and b.energy:
        ax, ay = a.origin
        bx, by = b.origin
        x, y = max(ax, bx), max(ay, by)
        x1 = min(ax + a.patch.shape[1], bx + b.patch.shape[1])
        y1 = min(ay + a.patch.shape[0], by + b.patch.shape[0])
        dot = 0.0
        if x1 > x and y1 > y:
            p = a.patch[y - ay : y1 - ay, x - ax : x1 - ax]
            q = b.patch[y - by : y1 - by, x - bx : x1 - bx]
            dot = float(np.vdot(p, q))
        score = min(1.0, dot / np.sqrt(a.energy * b.energy))
    if score is None:
        state, reason = "uncertain", "missing_or_flat_raw_window"
    elif score == 0:
        state, reason = "different", "no_common_raw_intensity"
    elif score < HIGH_CORRELATION:
        state, reason = "uncertain", "below_high_correlation"
    elif (
        (a.child or b.child) and a.pixels and b.pixels and a.pixels.isdisjoint(b.pixels)
    ):
        state, reason = "uncertain", "unresolved_children_in_shared_raw_window"
    else:
        state, reason = "same", "high_native_raw_correlation"
    return Verdict(state, reason, a.parent, b.parent, score)
