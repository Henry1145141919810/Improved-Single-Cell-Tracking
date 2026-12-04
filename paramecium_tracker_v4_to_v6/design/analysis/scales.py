import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
run = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "baseline" / "rs69_fix_stitch"

on = pd.read_csv(run / "online_points.csv.gz")
print("online points", len(on), "tracks", on.track_id.nunique())
print(on.point_type.value_counts().to_string())
print(on.match_stage.value_counts().head(25).to_string())

real = on[on.point_type == "local_detection"].copy()
mm = real[real.match_stage == "mutual_match"]
print("\nmutual_match points", len(mm))


def q(s):
    return " ".join(f"p{p}={np.percentile(s, p):.1f}" for p in (5, 10, 25, 50, 75, 90, 95))


print("area all real   ", q(real.local_detection_area))
print("area mutual     ", q(mm.local_detection_area))
print("bright all real ", q(real.local_detection_median_intensity))
print("bright mutual   ", q(mm.local_detection_median_intensity))
A0 = float(np.median(mm.local_detection_area))
B0 = float(np.median(mm.local_detection_median_intensity))
L = float(np.sqrt(A0))
print(f"A0={A0:.1f}  B0={B0:.1f}  L=sqrt(A0)={L:.2f}")

real = real.sort_values(["track_id", "frame"])
g = real.groupby("track_id")
real["df"] = g.frame.diff()
real["dx"] = g.x.diff()
real["dy"] = g.y.diff()
c = real[real.df == 1].copy()
c["step"] = np.hypot(c.dx, c.dy)
cm = c[c.match_stage == "mutual_match"]
print("\nstep px/frame (consecutive real)    ", q(c.step))
print("step px/frame (mutual_match)        ", q(cm.step))
print("step / L (mutual_match)             ", q(cm.step / L))
for thr in (16, 20, 25):
    print(f"  {thr}px = {thr / L:.2f} L ; frac of mutual steps above: {(cm.step > thr).mean() * 100:.3f}%")

trk = c.groupby("track_id").step.agg(["median", "count"])
trk = trk[trk["count"] >= 20]
print("\nper-track median speed (>=20 steps) ", q(trk["median"]))
print("frac tracks median speed < 0.5 px/f ", round(float((trk["median"] < 0.5).mean()), 3))
