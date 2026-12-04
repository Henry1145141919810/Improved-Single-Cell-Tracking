"""Which stitch links a variant removes / adds relative to a reference, and how plausible they are.
Usage: link_diff.py <base_run_with_prestitch> <replay_dir> <reference_variant> <variant> [<variant> ...]"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from kinematics import end_speed, plausible  # noqa: E402
from scene_scale import estimate  # noqa: E402

base, replay, ref, names = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
pre = pd.read_csv(base / "prestitch_points.csv.gz")
scale = estimate(pd.read_csv(base / "online_points.csv.gz"))
L, v0 = scale["L"], scale["v0"]
roi = cv2.imread(str(ROOT / "data/frames/chunk_only/_roi_cropped/roi_mask.png"), cv2.IMREAD_GRAYSCALE)
phi = cv2.distanceTransform((roi > 0).astype(np.uint8), cv2.DIST_L2, 5)
frag = {int(t): g.sort_values("frame") for t, g in pre.groupby("track_id")}
speed_end = {t: end_speed(g.frame, g.x, g.y, v0, True) for t, g in frag.items()}
speed_start = {t: end_speed(g.frame, g.x, g.y, v0, False) for t, g in frag.items()}


def describe(links):
    rows = []
    for r in links.itertuples(index=False):
        a, b = frag[int(r.source_track_id)], frag[int(r.target_track_id)]
        end = a[a.frame <= r.source_end_frame].iloc[-1]
        head = b[b.frame >= r.target_start_frame].iloc[0]
        g = max(1, int(head.frame - end.frame))
        d = float(np.hypot(head.x - end.x, head.y - end.y))
        vs, vt = speed_end[int(r.source_track_id)], speed_start[int(r.target_track_id)]
        rows.append(dict(source=int(r.source_track_id), target=int(r.target_track_id), mode=r.mode, gap=g, dist=d,
                         end_frame=int(end.frame), end_x=end.x, end_y=end.y,
                         ok_min=plausible(d, g, min(vs, vt), L), ok_max=plausible(d, g, max(vs, vt), L),
                         phi_end=float(phi[int(round(end.y)), int(round(end.x))]),
                         stay=bool(getattr(r, "used_stationary", False) is True)))
    return pd.DataFrame(rows)


ref_links = describe(pd.read_csv(replay / ref / "stitch_links.csv"))
key = lambda d: set(zip(d.source, d.target))
print(f"{ref}: {len(ref_links)} links, implausible(min) {int((~ref_links.ok_min).sum())}, implausible(max) {int((~ref_links.ok_max).sum())}")

flags = pd.read_csv(ROOT / "baseline/拆开长链明细.csv", encoding="utf-8-sig")
flags = flags[flags.cause.str.contains("stay_guard")]
flagged = []
for f in flags.itertuples(index=False):
    d = np.hypot(ref_links.end_x - f.end_x, ref_links.end_y - f.end_y)
    hit = ref_links[(ref_links.end_frame - f.end_a).abs().le(2) & (d < 3)]
    flagged += [(int(h.source), int(h.target)) for h in hit.itertuples()]
print("lead-flagged false links (stay_guard rows) found in reference:", flagged)

for name in names:
    lk = describe(pd.read_csv(replay / name / "stitch_links.csv"))
    gone = ref_links[[p not in key(lk) for p in zip(ref_links.source, ref_links.target)]]
    new = lk[[p not in key(ref_links) for p in zip(lk.source, lk.target)]]
    kept_flag = [p for p in flagged if p in key(lk)]
    print(f"\n== {name}: removed {len(gone)}, added {len(new)}; lead-flagged false links still present: {kept_flag}")
    for label, part in (("removed", gone), ("added", new)):
        if len(part):
            print(f"  {label}: implausible(min) {int((~part.ok_min).sum())}/{len(part)}, implausible(max) "
                  f"{int((~part.ok_max).sum())}/{len(part)}, stay {int(part.stay.sum())}, "
                  f"modes {part['mode'].value_counts().to_dict()}, phi_end median {part.phi_end.median():.0f}")
