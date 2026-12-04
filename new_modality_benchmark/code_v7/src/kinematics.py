"""Own-speed kinematics shared by the stitch gates and the jump metrics.

A displacement D over g frames is plausible for a worm whose recent speed is v when
D <= k_v * v * g + k_L * L   (L = body scale from scene_scale; the k_L * L term keeps a fixed
tolerance for centroid jitter and stopped worms that does not grow with the gap).
"""
import numpy as np
import pandas as pd

K_V = 2.5
K_L = 1.0
WINDOW = 5
MIN_STEPS = 3
PRIOR_STEPS = 2


def shrink(v: float, n: int, v0: float) -> float:
    if n >= MIN_STEPS:
        return v
    if n == 0 or not np.isfinite(v):
        return v0
    return (n * v + PRIOR_STEPS * v0) / (n + PRIOR_STEPS)


def end_speed(frames, xs, ys, v0: float, at_end: bool = True, window: int = WINDOW) -> float:
    """Median frame-normalised step over the `window` steps nearest one end, leaving out the outermost step."""
    f = np.asarray(frames, float)
    if len(f) < 3:
        return v0
    step = np.hypot(np.diff(np.asarray(xs, float)), np.diff(np.asarray(ys, float))) / np.maximum(np.diff(f), 1.0)
    s = step[:-1][-window:] if at_end else step[1:][:window]
    return shrink(float(np.median(s)), len(s), v0)


def plausible(distance: float, gap: float, v: float, L: float, k_v: float = K_V, k_L: float = K_L) -> bool:
    return distance <= k_v * v * gap + k_L * L


def own_speed_anomalies(points: pd.DataFrame, v0: float, L: float, k_v: float = K_V, k_L: float = K_L,
                        group: str = "track_id") -> pd.Series:
    """Boolean per real point: the step into it is implausible given the speed over the previous steps of its track."""
    r = points.sort_values([group, "frame"])
    g = r.groupby(group)
    gap = g["frame"].diff()
    dist = np.hypot(g["x"].diff(), g["y"].diff())
    step = dist / gap
    prev = step.groupby(r[group]).shift(1)
    roll = prev.groupby(r[group]).rolling(WINDOW, min_periods=1)
    med = roll.median().reset_index(level=0, drop=True).reindex(r.index)
    cnt = roll.count().reset_index(level=0, drop=True).reindex(r.index).fillna(0)
    v = med.where(cnt >= MIN_STEPS, (cnt * med.fillna(0) + PRIOR_STEPS * v0) / (cnt + PRIOR_STEPS))
    bad = dist > k_v * v * gap + k_L * L
    return bad.fillna(False).reindex(points.index)
