"""Wide-view copies of the round-4 review clips: same items, numbering and blindness, larger field of view and output.
Writes A_clips_wide/ and B_clips_wide/ next to the existing clips; label sheets and the answer key are not touched.
Usage: render_review_wide.py <old_run> <new_run> <t1_final_run> <review_dir> [<half_min_A> <clip_px>]"""
import json
import sys
from pathlib import Path

import numpy as np

old, new, t1f, out = sys.argv[1:5]
HALF_A = int(sys.argv[5]) if len(sys.argv) > 5 else 120
CLIP_PX = int(sys.argv[6]) if len(sys.argv) > 6 else 400
sys.argv = [sys.argv[0], old, new, t1f, out]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_review_r4 as mr  # noqa: E402  (reads the four paths from sys.argv)

mr.CLIP = CLIP_PX
_geometry = mr.link_geometry


def wide_geometry(pre, r):
    a, b, end_f, start_f, ends, centre, half = _geometry(pre, r)
    ex, ey, sx, sy = ends
    return a, b, end_f, start_f, ends, centre, int(max(HALF_A, 0.5 * np.hypot(sx - ex, sy - ey) + 80))


mr.link_geometry = wide_geometry


def main():
    key = json.loads((mr.OUT / "_key" / "answer_key.json").read_text(encoding="utf-8"))
    pre = {"old": mr.read(mr.OLD, "prestitch_points.csv"), "t1": mr.read(mr.T1F, "prestitch_points.csv")}
    pre = {k: v[v.point_type == mr.REAL] for k, v in pre.items()}
    links = {"old": mr.read(mr.OLD, "stitch_links.csv"), "new": mr.read(mr.NEW, "stitch_links.csv"),
             "t1": mr.read(mr.T1F, "stitch_links.csv")}
    (mr.OUT / "A_clips_wide").mkdir(exist_ok=True)
    for iid, k in key["links"].items():
        src = links["t1"] if k["category"] == "T" else links["new"] if k["category"] == "N" else links["old"]
        row = src[(src.source_track_id == k["source_track_id"]) & (src.target_track_id == k["target_track_id"])].iloc[0]
        mr.link_clip(pre["t1" if k["category"] == "T" else "old"], row, mr.OUT / "A_clips_wide" / f"{iid}.gif")
    X, Y = mr.real_points(mr.OLD), mr.real_points(mr.NEW)
    (mr.OUT / "B_clips_wide").mkdir(exist_ok=True)
    for iid, b in key["compare"].items():
        A = X if b["long_track_in"] == "old" else Y
        pos = A[(A.track_id == b["x_track"]) & A.frame.between(b["f_from"] - 2, b["f_to"] + 2)]
        cx, cy = float(pos.x.mean()), float(pos.y.mean())
        f0, f1 = b["frames"]
        skip = (b["f_from"] + 10, b["f_to"] - 10) if b["f_to"] - b["f_from"] > 60 else None
        both = pd_concat([P[P.frame.between(f0, f1) & (np.hypot(P.x - cx, P.y - cy) < 200)] for P in (X, Y)])
        ext = max(np.ptp(both.x), np.ptp(both.y)) if len(both) else 0
        half = int(min(300, max(150, 0.5 * ext + 60)))

        def focus(P):
            near = P[P.frame.between(b["f_from"] - 3, b["f_to"] + 3) & (np.hypot(P.x - cx, P.y - cy) < 45)]
            return list(near.track_id.value_counts().index[:4].astype(int))
        L, R = (X, Y) if b["left"] == "old" else (Y, X)
        mr.pair_clip(L, R, f0, f1, cx, cy, half, focus(L), focus(R), ("LEFT", "RIGHT"), mr.OUT / "B_clips_wide" / f"{iid}.gif", skip)
    print(len(key["links"]), "A clips and", len(key["compare"]), "B clips written (wide view)")


def pd_concat(frames):
    import pandas as pd
    return pd.concat(frames)


if __name__ == "__main__":
    main()
