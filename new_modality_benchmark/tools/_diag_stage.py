import sys, json
from pathlib import Path
import numpy as np, pandas as pd, cv2
run = Path(sys.argv[1]); seqs = [int(x) for x in sys.argv[2].split(",")]
def cov(p, s):
    p = p[p.point_type == "local_detection"] if len(p) else p
    by = {int(f): g[["x","y"]].to_numpy(float) for f, g in p.groupby("frame")} if len(p) else {}
    h = n = 0
    for i in range(100):
        cm = cv2.imread(f"data/nudt/Sequence{s}/masks_centroid/{i+1:05d}.png", 0) > 0
        if not cm.any(): continue
        ys, xs = np.nonzero(cm); n += 1
        q = by.get(i)
        if q is not None and np.hypot(q[:,0]-xs.mean(), q[:,1]-ys.mean()).min() <= 2: h += 1
    return h, n
for s in seqs:
    d = run / f"n{s}" / "port"
    on = pd.read_csv(d / "online_points.csv.gz")
    fin = pd.read_csv(d / "all_track_points.csv")
    g = pd.read_csv(d / "ghost_segments.csv") if (d / "ghost_segments.csv").exists() else pd.DataFrame()
    dr = pd.read_csv(d / "duplicate_ride_log.csv") if (d / "duplicate_ride_log.csv").exists() else pd.DataFrame()
    cmp_ = pd.read_csv(d.parent / "comparison.csv") if (d.parent / "comparison.csv").exists() else None
    print(s, "online", cov(on, s), "online tracks", on.track_id.nunique(), "| final", cov(fin, s), "final tracks", fin.track_id.nunique(),
          "| ghost segs", len(g), "removed", int(g.removed_points.sum()) if len(g) else 0, list(g["rule"].unique()) if len(g) and "rule" in g else "",
          "| dup ride removed", int(dr.points_removed.sum()) if len(dr) else 0)
    if cmp_ is not None:
        c = cmp_.iloc[0].to_dict()
        print("   ", {k: c[k] for k in c if k in ("tracks_dropped_output_filter", "ghost_points_removed", "reverse_found_points", "stitch_links", "reverse_ghost_points_removed", "duplicate_ride_points_removed", "episode_swaps")})
