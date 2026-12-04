"""Synthetic checks for stitching.py (no images needed).

Scenarios
1. One worm moving right at 4 px/frame is split into A (frames 0-49) and
   B (frames 60-119): must be linked, gap filled by interpolation.
2. A decoy fragment C starts at frame 60 in a parallel lane 25 px away
   (across the divider): must NOT win over B, and must stay separate.
3. Fragment D starts too late (gap 40 > max_gap 30): not linked.
4. A stopped worm (speed 0) that reappears 6 px away after 10 frames: linked
   through the 'stationary' distance.
5. Trailing extrapolated points of a linked source are removed; chains A->B->E merge.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stitching import StitchConfig, stitch  # noqa: E402


def frag(tid, frames, x0, y0, vx, vy, area=40, inten=60, extrap_tail=0):
    rows = []
    for k, f in enumerate(frames):
        rows.append(dict(frame=f, track_id=tid, x=x0 + vx * k, y=y0 + vy * k, local_detection_area=area,
                         local_detection_median_intensity=inten, match_stage="hungarian_match",
                         match_cost=0.1, point_type="local_detection"))
    last = rows[-1]
    for k in range(1, extrap_tail + 1):
        rows.append(dict(last, frame=last["frame"] + k, x=last["x"] + vx * k, y=last["y"] + vy * k,
                         match_stage="optical_fading_hold", point_type="extrapolated"))
    return rows


rows = []
rows += frag(1, range(0, 50), 100, 200, 4, 0, extrap_tail=8)          # A, ends x=296 at f49
rows += frag(2, range(60, 120), 296 + 4 * 11, 200, 4, 0)               # B, true continuation
rows += frag(3, range(60, 120), 296 + 4 * 11, 225, 4, 0)               # C, parallel lane decoy
rows += frag(4, range(160, 200), 900, 200, 4, 0)                       # D, gap 40 from B's end? (B ends 119)
rows += frag(5, range(0, 30), 2000, 500, 0, 0)                         # stopped worm
rows += frag(6, range(40, 80), 2006, 500, 0, 0)                        # reappears 6 px away, gap 10
rows += frag(7, range(130, 150), 296 + 4 * 81, 200, 4, 0)              # E: continuation of B (B ends f119)
pts = pd.DataFrame(rows)

merged, info = stitch(pts, StitchConfig())
links = info["links"]
pairs = set(zip(links.source_track_id, links.target_track_id))
print(links[["source_track_id", "target_track_id", "gap_frames", "distance", "cost"]].to_string(index=False))

assert (1, 2) in pairs, "A->B must be linked"
assert (1, 3) not in pairs and (2, 3) not in pairs, "parallel-lane decoy must not be linked"
assert (2, 4) not in pairs and (7, 4) not in pairs, "D is beyond max_gap (or too far)"
assert (5, 6) in pairs, "stopped worm must be reconnected"
assert (2, 7) in pairs, "B->E must be linked (chain)"

chain = merged[merged.original_track_id.isin([1, 2, 7])]
assert chain.track_id.nunique() == 1 and chain.track_id.iloc[0] == 1, "chain must carry the first id"
a_tail = merged[(merged.original_track_id == 1) & (merged.point_type == "extrapolated")]
assert a_tail.empty, "extrapolated tail of a linked source must be removed"
fill = merged[(merged.track_id == 1) & (merged.frame.between(50, 59))]
assert len(fill) == 10 and (fill.point_type == "stitched_interp").all()
assert np.allclose(fill.x.diff().dropna(), 4.0), "interpolation should continue the 4 px/frame motion"
assert not merged.duplicated(["track_id", "frame"]).any()
assert merged[merged.original_track_id == 3].track_id.eq(3).all()
print("PASS: stitching synthetic scenarios (link, decoy lane, max gap, stationary, chain, tail trim, fill)")
