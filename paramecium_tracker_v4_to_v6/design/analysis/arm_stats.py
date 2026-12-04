import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "design" / "analysis"))
import gold_score as gs

T = 2067
RUNS = {
    "t2_final (mainline)": ROOT / "design/local_runs/round3/t2_final_record",
    "t4_reversal (candidate)": ROOT / "design/local_runs/round4/t4_reversal",
}


def stats(pts, min_pts):
    real = pts[pts.point_type == "local_detection"].sort_values(["track_id", "frame"])
    n = real.groupby("track_id").size()
    keep = n[n >= min_pts].index
    r = real[real.track_id.isin(keep)]
    g = r.groupby("track_id")["frame"]
    span = g.max() - g.min() + 1
    dx = r.groupby("track_id")["x"].diff()
    dy = r.groupby("track_id")["y"].diff()
    df = r.groupby("track_id")["frame"].diff()
    sp = np.hypot(dx, dy) / df
    return {
        "tracks": int(len(keep)),
        "mean_span": round(float(span.mean()), 1),
        "median_span": float(span.median()),
        "longest": int(span.max()),
        "ge400": int((span >= 400).sum()),
        "ge60_span": int((span >= 0.6 * T).sum()),
        "ge80_span": int((span >= 0.8 * T).sum()),
        "ge90_span": int((span >= 0.9 * T).sum()),
        "cells_per_frame": round(len(r) / T, 1),
        "real_points": int(len(r)),
        "jumps_gt25": int((sp > 25).sum()),
    }


links = pd.read_csv(ROOT / "design/gold/gold_links.csv", encoding="utf-8-sig")
ghosts = pd.read_csv(ROOT / "design/gold/gold_ghosts.csv", encoding="utf-8-sig")
rows = {}
for name, d in RUNS.items():
    pts = pd.read_csv(d / "all_track_points.csv.gz")
    row = {}
    for mp, tag in ((1, "all"), (6, "ge6pts")):
        for k, v in stats(pts, mp).items():
            row[f"{tag}:{k}"] = v
    idx = gs.index(pts[pts.point_type == "local_detection"])
    for tol in (1.5, 4.0):
        gs.TOL = tol
        L, G = gs.score_links(links, idx), gs.score_ghosts(ghosts, idx)
        s = L.result.value_counts()
        row[f"gold@{tol}:links_right"] = int(s.get("right", 0))
        row[f"gold@{tol}:links_scored"] = int(s.get("right", 0) + s.get("missed", 0) + s.get("wrong", 0))
        row[f"gold@{tol}:diff_wrong"] = int(s.get("wrong", 0))
        row[f"gold@{tol}:same_missed"] = int(s.get("missed", 0))
        row[f"gold@{tol}:na"] = int(s.get("n/a", 0))
        gsr = G.result.value_counts()
        row[f"gold@{tol}:ghost_right"] = int(gsr.get("right", 0))
        row[f"gold@{tol}:ghost_scored"] = int(gsr.get("right", 0) + gsr.get("wrong", 0))
    rows[name] = row
print(pd.DataFrame(rows).to_string())
