"""Where does a new configuration break compared with the golden tracker (runs/baseline)?

Point matching: in each frame, a golden real point and a new real point within MATCH_PX are the
same worm (Hungarian per frame).  Then, along every golden track, the sequence of new track ids
is read frame by frame.  An event is reported where the golden track continues but the new
configuration
  gap        : has no point on this worm for >= 1 frame (lists what the golden version used there:
               detector match or dynamic SNR rescue)
  id_change  : continues on this worm, but with a different track id (fragment not joined)
  switch     : the new track that was on this worm moves to a different golden worm (ID switch)
Usage: python golden_compare.py <variant>  -> runs/<variant>/golden_compare_events.csv (+ summary)
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
MATCH_PX = 6.0
var = sys.argv[1] if len(sys.argv) > 1 else "st_time_lenient_space_strict"
G = pd.read_csv(ROOT / "runs" / "baseline" / "all_track_points.csv")
N = pd.read_csv(ROOT / "runs" / var / "all_track_points.csv")
G = G[G.point_type == "local_detection"]
Nr = N[N.point_type == "local_detection"]

pairs = []
for f, g in G.groupby("frame"):
    n = Nr[Nr.frame == f]
    if n.empty:
        continue
    d = np.hypot(g.x.to_numpy()[:, None] - n.x.to_numpy()[None], g.y.to_numpy()[:, None] - n.y.to_numpy()[None])
    d[d > MATCH_PX] = 1e6
    r, c = linear_sum_assignment(d)
    for i, j in zip(r, c):
        if d[i, j] <= MATCH_PX:
            pairs.append((f, int(g.track_id.iloc[i]), int(n.track_id.iloc[j])))
P = pd.DataFrame(pairs, columns=["frame", "golden", "new"])
new_on = {(f, gt): nt for f, gt, nt in pairs}
new_to_golden = {(f, nt): gt for f, gt, nt in pairs}

ev = []
for gt, g in G.groupby("track_id"):
    g = g.sort_values("frame")
    if len(g) < 30:
        continue
    cur, gap_start, gap_stage = None, None, []
    for row in g.itertuples(index=False):
        nt = new_on.get((row.frame, gt))
        if nt is None:
            if cur is not None and gap_start is None:
                gap_start, gap_stage = row.frame, []
            if gap_start is not None:
                gap_stage.append(row.match_stage)
            continue
        if gap_start is not None:
            ev.append(dict(golden=gt, frame=gap_start, kind="gap", new_before=cur, new_after=nt,
                           length=row.frame - gap_start,
                           golden_rescue=sum(s == "dynamic_snr_rescue" for s in gap_stage),
                           golden_detector=sum(s == "hungarian_match" for s in gap_stage)))
            gap_start = None
        if cur is not None and nt != cur:
            # where did the previous new id go?
            went = None
            for k in range(row.frame, row.frame + 5):
                w = new_to_golden.get((k, cur))
                if w is not None:
                    went = w
                    break
            kind = "switch" if (went is not None and went != gt) else "id_change"
            ev.append(dict(golden=gt, frame=row.frame, kind=kind, new_before=cur, new_after=nt,
                           length=0, other_golden=went))
        cur = nt
E = pd.DataFrame(ev)
out = ROOT / "runs" / var / "golden_compare_events.csv"
E.to_csv(out, index=False)
long_g = G.groupby("track_id").size()
long_g = long_g[long_g >= 30]
cover = P[P.golden.isin(long_g.index)].groupby("golden").size() / long_g
print(f"{var}: golden tracks >= 30 real points: {len(long_g)}; golden points matched by the new config: "
      f"{len(P[P.golden.isin(long_g.index)])} / {int(long_g.sum())} ({len(P[P.golden.isin(long_g.index)]) / long_g.sum():.0%})")
print("new track ids per golden track (median / mean):",
      P[P.golden.isin(long_g.index)].groupby("golden").new.nunique().median(),
      round(P[P.golden.isin(long_g.index)].groupby("golden").new.nunique().mean(), 2))
print(E.kind.value_counts().to_string())
gaps = E[E.kind == "gap"]
if len(gaps):
    print("gap length (frames) median / p75 / max:", gaps.length.median(), gaps.length.quantile(.75), gaps.length.max())
    tot = gaps.golden_rescue.sum() + gaps.golden_detector.sum()
    print(f"inside our gaps the golden version used: rescue {gaps.golden_rescue.sum()} points, detector {gaps.golden_detector.sum()} points "
          f"({gaps.golden_rescue.sum() / max(tot, 1):.0%} rescue)")
    print("gaps that also change the id:", int((gaps.new_before != gaps.new_after).sum()), "of", len(gaps))
