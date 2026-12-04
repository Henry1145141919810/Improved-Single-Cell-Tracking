"""Strategy 2 checks: ghost trimming + flexible stitching.

Track 1: a real worm (brightness ~20) frames 0-39, dimmer (12) frames 40-47, then sits at
the floor (6, flat) frames 48-79 while drifting on noise (ghost).
Track 2: the real worm was re-seeded at frame 42 (it started BEFORE track 1 ended)
and continues 42-99 from where track 1 went dark.
Expected:
- trim from frame 48 ("first got dark to around the threshold") to 79, nothing after -> no remainder
- strict stitching cannot link 1 -> 2 (2 starts before 1 ends); flexible stitching links them,
  keeps track 1 up to frame 47 and track 2 from the join frame on, no duplicate frames.
- a bright track that is merely dim for a few frames is not a ghost.
"""

from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ghost_trim import GhostConfig, trim_ghosts  # noqa: E402
from stitching import StitchConfig, stitch  # noqa: E402


def row(f, tid, x, y, b, stage="hungarian_match"):
    return dict(frame=f, track_id=tid, x=x, y=y, local_detection_area=40, local_detection_median_intensity=b,
                match_stage=stage, match_cost=0.1, point_type="local_detection")


rows = []
for f in range(0, 40):
    rows.append(row(f, 1, 100 + 4 * f, 200, 20))
for f in range(40, 48):                       # dimmer but still above the "near threshold" level
    rows.append(row(f, 1, 100 + 4 * f, 200, 12, "dynamic_continuation"))
for f in range(48, 80):                       # ghost: flat at the floor, wandering near the end point
    rows.append(row(f, 1, 290 + (f % 3), 206 + (f % 2), 6, "dynamic_continuation"))
for f in range(42, 100):                      # the real worm, re-seeded at 42 near x = 100 + 4*40 = 260
    rows.append(row(f, 2, 262 + 4 * (f - 42), 200, 18))
for f in range(0, 100):                       # a normal track with a short dim dip
    rows.append(row(f, 3, 1000 + 3 * f, 400, 6 if 50 <= f < 54 else 24))
pts = pd.DataFrame(rows)

trimmed, ghosts = trim_ghosts(pts, GhostConfig())
print(ghosts.to_string(index=False))
assert list(ghosts.track_id) == [1], "only track 1 is a ghost"
g = ghosts.iloc[0]
assert g.trim_start == 48 and g.ghost_end == 79 and pd.isna(g.remainder_track_id)
assert trimmed[trimmed.track_id == 1].frame.max() == 47

_, strict = stitch(trimmed, StitchConfig())
assert not ((strict["links"].source_track_id == 1) & (strict["links"].target_track_id == 2)).any()
merged, flex = stitch(trimmed, StitchConfig(), flex={1: 60})
L = flex["links"]
print(L[["source_track_id", "target_track_id", "source_end_frame", "target_start_frame", "distance", "cost", "mode"]])
assert ((L.source_track_id == 1) & (L.target_track_id == 2)).any(), "flexible stitching links 1 -> 2"
m = merged[merged.track_id == 1]
assert m.frame.is_unique and m.frame.min() == 0 and m.frame.max() == 99
print("PASS: ghost trimmed back to first dark frame; flexible stitching joins an earlier-started track")
