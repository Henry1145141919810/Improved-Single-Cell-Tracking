"""Why do interior track ends stay unlinked after stitching?

For every fragment end (last real point before the final frame) that has no
chosen link, look at all real points of OTHER tracks within the next
max_gap frames and classify by the closest one (within 80 px):
  linked          end got a stitch link
  overlap         closest point belongs to a track that already existed at the end frame
                  (can't be an end->start link; a duplicate/parallel track took over)
  gate_fail       closest belongs to a track that starts inside the window, but the
                  candidate failed the radius / transverse / cost gate
  late_start      closest track starts inside window but candidate was taken by another end
  nothing_near    no real point within 80 px in the window (worm undetected > max_gap)
Usage: python diagnose_stitch.py <variant dir under runs/> (needs stitch_candidates/links)
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from stitching import StitchConfig, _fragments  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "exp1_no_rescue_stitch"
d = ROOT / "runs" / name
pts = pd.read_csv(d / "all_track_points.csv")
tid = "original_track_id" if "original_track_id" in pts else "track_id"
pts = pts[pts.point_type == "local_detection"].copy()
pts["tid"] = pts[tid]
cands = pd.read_csv(d / "stitch_candidates.csv")
links = pd.read_csv(d / "stitch_links.csv")
cfg = StitchConfig()
last = int(pts.frame.max())
frags = _fragments(pts.assign(track_id=pts.tid), cfg).set_index("track_id")
linked = set(links.source_track_id)
has_cand = set(cands.source_track_id)
by_frame = {f: g for f, g in pts.groupby("frame")}
rows = []
for t, e in frags.iterrows():
    ef = int(e.end_frame)
    if ef >= last - 1:
        continue
    if t in linked:
        rows.append((t, "linked")); continue
    best = None
    for f in range(ef + 1, min(last, ef + cfg.max_gap) + 1):
        g = by_frame.get(f)
        if g is None:
            continue
        g = g[g.tid != t]
        dist = np.hypot(g.x - e.end_x, g.y - e.end_y)
        if len(dist) and dist.min() <= 80 and (best is None or dist.min() < best[0]):
            best = (dist.min(), int(g.tid.iloc[int(np.argmin(dist.to_numpy()))]), f)
    if best is None:
        rows.append((t, "nothing_near")); continue
    other = frags.loc[best[1]]
    if other.start_frame <= ef:
        rows.append((t, "overlap"))
    elif t in has_cand:
        rows.append((t, "late_start_taken"))
    else:
        rows.append((t, "gate_fail"))
r = pd.DataFrame(rows, columns=["track", "cls"])
print(name, "interior ends:", len(r))
print(r.cls.value_counts().to_string())
r.to_csv(d / "unlinked_end_diagnosis.csv", index=False)
