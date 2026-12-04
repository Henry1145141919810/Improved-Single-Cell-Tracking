"""Run ghost_cluster on a run's online points for several configs and compare with that run's old ghost_trim cuts.
Usage: ghost_eval.py <run_dir> [key=value,key=value ...]   (each argument is one config; none = defaults)"""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ghost_cluster import ClusterGhostConfig, GhostModel, cluster_trim  # noqa: E402
from ghost_trim import ContactEvidence  # noqa: E402
from scene_scale import estimate  # noqa: E402

run = Path(sys.argv[1])
configs = sys.argv[2:] or [""]
on = pd.read_csv(run / "online_points.csv.gz")
on["online_track_id"] = on["track_id"]
contacts = ContactEvidence(pd.read_csv(run / "overlap_split_log.csv"))
scale = estimate(on)
real = on[on.point_type == "local_detection"]
old = pd.read_csv(run / "ghost_segments.csv")
print(f"online real points {len(real)}; old ghost_trim: {len(old)} segments, {int(old.removed_points.sum())} points removed (all types)")
for spec in configs:
    over = {}
    for item in filter(None, spec.split(",")):
        k, v = item.split("=")
        cur = getattr(ClusterGhostConfig(), k)
        over[k] = tuple(v.split("+")) if isinstance(cur, tuple) else type(cur)(v)
    cfg = replace(ClusterGhostConfig(), **over)
    t0 = time.time()
    model = GhostModel(cfg, scale["L"]).fit(on)
    pts, seg, win = cluster_trim(on, model, contacts, [])
    kept = set(zip(pts.track_id.where(pts.point_type == "local_detection").dropna().index, [0] * 0))
    after = pts[pts.point_type == "local_detection"]
    key_after = set(zip(after.online_track_id.astype(int), after.frame.astype(int)))
    cut = real[[(int(t), int(f)) not in key_after for t, f in zip(real.track_id, real.frame)]]
    by_stage = (cut.match_stage.value_counts() / real.match_stage.value_counts()).dropna().sort_values(ascending=False)
    print(f"\n== {spec or 'defaults'}  ({time.time() - t0:.0f} s)  hi={model.hi:.2f} lo={model.lo:.2f} "
          f"anchors={model.n_anchor}/{model.n_windows}")
    print(f"   segments {len(seg)}, real points cut {len(cut)} ({100 * len(cut) / len(real):.2f}%), "
          f"tracks after {pts.track_id.nunique()} (before {on.track_id.nunique()}), windows flagged "
          f"{100 * win.ghost.mean():.2f}%, contact-excluded {100 * win.contact.mean():.2f}%")
    print("   share of each stage cut:", {k: round(100 * v, 2) for k, v in by_stage.head(8).items()})
    print("   cut points by stage:", cut.match_stage.value_counts().head(6).to_dict())
    print("   segment length (real points) quantiles:",
          seg.removed_points.quantile([.1, .5, .9]).round(0).to_dict() if len(seg) else {})
