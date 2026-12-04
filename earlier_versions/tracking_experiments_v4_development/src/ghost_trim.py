"""Strategy 2a: find "ghost" segments (a track that sits at the dynamic-threshold floor
with no variation) and cut the track back to where it first went dark.

A ghost run: >= min_run consecutive real points (of a track) whose brightness is
<= dark_level and whose brightness range (max - min) inside every window of
min_run points is <= flat_range.  These are points found only because the
continuation gate sank to its floor; the image there is noise or halo.

Trim start: walk back from the start of the ghost run while the brightness stays
<= near_level ("first time it got dark to around the threshold").  Everything
from the trim start to the end of the ghost run is removed (real and extrapolated
points).  If the track has more points after the ghost run, they become a new
track id (original_track_id keeps the old one) so stitching can reconnect them.

Returns (points, ghosts) where ghosts lists trimmed segments:
track_id, trim_start, ghost_start, ghost_end, removed_points, remainder_track_id.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

REAL = "local_detection"


@dataclass
class GhostConfig:
    min_run: int = 8
    dark_level: float = 8.0     # x2-enhanced scale; continuation gate floor is 6
    flat_range: float = 2.0
    near_level: float = 9.0


def find_ghost_runs(real: pd.DataFrame, cfg: GhostConfig):
    """real: one track's real points sorted by frame -> list of (i0, i1) index ranges (inclusive)."""
    b = real.local_detection_median_intensity.to_numpy(float)
    n = len(b)
    good = np.zeros(n, bool)
    for i in range(0, n - cfg.min_run + 1):
        w = b[i:i + cfg.min_run]
        if w.max() <= cfg.dark_level and w.max() - w.min() <= cfg.flat_range:
            good[i:i + cfg.min_run] = True
    runs, i = [], 0
    while i < n:
        if good[i]:
            j = i
            while j + 1 < n and good[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def trim_ghosts(points: pd.DataFrame, cfg: GhostConfig | None = None):
    cfg = cfg or GhostConfig()
    out = points.copy()
    if "original_track_id" not in out:
        out["original_track_id"] = out["track_id"]
    next_id = int(out.track_id.max()) + 1
    drop = np.zeros(len(out), bool)
    logs = []
    for tid, g in out.groupby("track_id", sort=True):
        g = g.sort_values("frame")
        real = g[g.point_type == REAL]
        runs = find_ghost_runs(real, cfg)
        if not runs:
            continue
        frames = real.frame.to_numpy(int)
        b = real.local_detection_median_intensity.to_numpy(float)
        cur_tid = tid
        seg_start_frame = int(g.frame.min())
        for i0, i1 in runs:
            k = i0
            while k - 1 >= 0 and b[k - 1] <= cfg.near_level:
                k -= 1
            trim_start, ghost_end = int(frames[k]), int(frames[i1])
            nxt = frames[i1 + 1] if i1 + 1 < len(frames) else None
            cut_hi = int(nxt) - 1 if nxt is not None else int(g.frame.max())
            sel = (out.track_id == cur_tid) & (out.frame >= trim_start) & (out.frame <= cut_hi)
            drop |= sel.to_numpy()
            rem_id = None
            if nxt is not None:
                rem_id = next_id
                next_id += 1
                later = (out.track_id == cur_tid) & (out.frame > cut_hi)
                out.loc[later, "track_id"] = rem_id
            logs.append({"track_id": int(tid), "segment_track_id": int(cur_tid), "trim_start": trim_start,
                         "ghost_start": int(frames[i0]), "ghost_end": ghost_end, "removed_points": int(sel.sum()),
                         "remainder_track_id": rem_id})
            if rem_id is not None:
                cur_tid = rem_id
    out = out[~drop].sort_values(["track_id", "frame"]).reset_index(drop=True)
    return out, pd.DataFrame(logs, columns=["track_id", "segment_track_id", "trim_start", "ghost_start", "ghost_end",
                                            "removed_points", "remainder_track_id"])
