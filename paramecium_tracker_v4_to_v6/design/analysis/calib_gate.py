import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from kinematics import end_speed, own_speed_anomalies  # noqa: E402

run = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "baseline" / "rs69_fix_stitch"
scale = json.loads(Path(sys.argv[2]).read_text()) if len(sys.argv) > 2 else {"L": 6.164, "v0": 6.485}
L, v0 = scale["L"], scale["v0"]
P = pd.read_csv(run / "all_track_points.csv")
links = pd.read_csv(run / "stitch_links.csv")

r = P.sort_values(["original_track_id", "frame"]).copy()
g = r.groupby("original_track_id")
r["gap"] = g.frame.diff()
r["prev_stage"] = g.match_stage.shift(1)
sure = (r.gap == 1) & (r.match_stage == "mutual_match") & (r.prev_stage == "mutual_match")
print(f"L={L:.2f} v0={v0:.2f}; confident steps: {int(sure.sum())}")
print("k_v  k_L  false-reject%  all-steps-flagged%")
for k_v in (2.0, 2.5, 3.0):
    for k_L in (0.5, 1.0, 1.5, 2.0, 3.0):
        bad = own_speed_anomalies(r, v0, L, k_v, k_L, group="original_track_id")
        print(f"{k_v:3.1f}  {k_L:3.1f}  {100 * bad[sure].mean():8.3f}      {100 * bad[r.gap.notna()].mean():8.3f}")

frag = {int(t): d.sort_values("frame") for t, d in P.groupby("original_track_id")}
rj = links[links["mode"] == "reverse_join"].copy()
vg, vf = [], []
for row in rj.itertuples():
    a, b = frag[int(row.source_track_id)], frag[int(row.target_track_id)]
    vg.append(end_speed(a.frame, a.x, a.y, v0, at_end=True))
    vf.append(end_speed(b.frame, b.x, b.y, v0, at_end=False))
rj["v_src"], rj["v_tgt"] = vg, vf
rj["step"] = rj.distance / rj.gap_frames
print(f"\nreverse_join links: {len(rj)}; step > 25 px/f: {int((rj.step > 25).sum())}")
for k_v, k_L in ((2.0, 1.0), (2.5, 1.0), (3.0, 1.0), (2.5, 2.0)):
    for comb, v in (("min", np.minimum(rj.v_src, rj.v_tgt)), ("max", np.maximum(rj.v_src, rj.v_tgt))):
        fail = rj.distance > k_v * v * rj.gap_frames + k_L * L
        big = fail & (rj.step > 25)
        print(f"k_v={k_v} k_L={k_L} {comb}: reject {int(fail.sum()):3d}  (of the >25 px/f ones: {int(big.sum())}/{int((rj.step > 25).sum())})")
cols = ["source_track_id", "target_track_id", "gap_frames", "distance", "step", "v_src", "v_tgt"]
print("\nreverse_join links with step > 16 px/f:")
print(rj[rj.step > 16].sort_values("step", ascending=False)[cols].round(2).to_string(index=False))
