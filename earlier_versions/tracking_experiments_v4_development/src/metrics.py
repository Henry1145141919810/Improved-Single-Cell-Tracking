"""Track-quality indicators that need no ground truth.

Long, continuous tracks with few interior breakpoints are better; implausible
jumps between consecutive real points indicate wrong links (likely ID switches).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REAL = "local_detection"


def summarize(points: pd.DataFrame, total_frames: int, jump_px_per_frame: float = 25.0) -> dict:
    p = points.sort_values(["track_id", "frame"])
    g = p.groupby("track_id")["frame"]
    dur = (g.max() - g.min() + 1)
    real = p[p.point_type == REAL]
    rg = real.groupby("track_id")["frame"]
    real_dur = (rg.max() - rg.min() + 1)
    last = total_frames - 1
    starts, ends = rg.min(), rg.max()
    interior_starts = int((starts > 0).sum())
    interior_ends = int((ends < last).sum())

    # Implausible jumps between consecutive real points of the same track.
    r = real.sort_values(["track_id", "frame"])
    dx = r.groupby("track_id")["x"].diff()
    dy = r.groupby("track_id")["y"].diff()
    df = r.groupby("track_id")["frame"].diff()
    speed = np.hypot(dx, dy) / df
    jumps = int((speed > jump_px_per_frame).sum())

    counts = p.point_type.value_counts()
    stage = p.match_stage.value_counts()
    return {
        "frames": total_frames,
        "tracks": int(p.track_id.nunique()),
        "tracks_ge_90pct": int((real_dur >= 0.9 * total_frames).sum()),
        "tracks_ge_80pct": int((real_dur >= 0.8 * total_frames).sum()),
        "tracks_ge_60pct": int((real_dur >= 0.6 * total_frames).sum()),
        "mean_real_span": round(float(real_dur.mean()), 1),
        "median_real_span": float(real_dur.median()),
        "real_points": int(counts.get(REAL, 0)),
        "extrapolated_points": int(counts.get("extrapolated", 0)),
        "interp_points": int(counts.get("stitched_interp", 0)),
        "rescue_points": int(stage.get("dynamic_snr_rescue", 0)),
        "backward_points": int(((p.match_stage == "backward_seed_search") & (p.point_type == REAL)).sum()),
        "backward_interp_points": int(counts.get("backward_interp", 0)),
        "new_seeds": int(stage.get("new_free_seed", 0)),
        "dynamic_continuation_points": int(stage.get("dynamic_continuation", 0)),
        "interior_starts": interior_starts,
        "interior_ends": interior_ends,
        "jumps_gt_25px_per_frame": jumps,
        "speed_p95_px_per_frame": round(float(np.nanpercentile(speed, 95)), 1),
    }
