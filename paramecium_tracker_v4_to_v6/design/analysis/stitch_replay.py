"""Replay only the final stitching step of a finished run, from its saved outputs, for a list of variants.

Pre-stitch fragments are rebuilt from all_track_points (track_id := original_track_id); reverse seeds / meets and
ghost segments come from the run folder. Usage: stitch_replay.py <run_dir> <out_dir> <variant> [<variant> ...]"""
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def load_variants():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    src = (ROOT / "run_experiments.py").read_text(encoding="utf-8")
    ns = {"__file__": str(ROOT / "run_experiments.py"), "__name__": "re_head"}
    argv, sys.argv = sys.argv, ["run_experiments.py"]
    exec(compile(src.split("\nfor name in wanted:", 1)[0], "run_experiments_head", "exec"), ns)
    sys.argv = argv
    return ns


def main():
    run, out_root, names = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3:]
    ns = load_variants()
    from mainline_stitch import stitch_confirmed
    from metrics import jump_attribution, own_speed_jumps, summarize
    from scene_scale import estimate
    from stitching import WallModel
    from tracker_core import export_tables

    roi, wall_img = ns["roi"], ns["wall"]
    wall_dt = cv2.distanceTransform(1 - (wall_img == 255).astype(np.uint8), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours((roi > 0).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    cpts = [c[:, 0, :].astype(np.float64) for c in contours if len(c) > 50]
    phi = (cv2.distanceTransform((roi > 0).astype(np.uint8), cv2.DIST_L2, 5)
           - cv2.distanceTransform((roi == 0).astype(np.uint8), cv2.DIST_L2, 5))
    online = run / "online_points.csv.gz"
    scale = estimate(pd.read_csv(online)) if online.exists() else json.loads((run / "scene_scale.json").read_text())
    if (run / "prestitch_points.csv.gz").exists():
        pts = pd.read_csv(run / "prestitch_points.csv.gz")
    else:
        print("warning: no prestitch_points.csv.gz; rebuilding from all_track_points (flex_overlap links will differ)")
        final = pd.read_csv(run / "all_track_points.csv")
        pts = final.assign(track_id=final.original_track_id).drop(columns="original_track_id")
    seeds, met = pd.read_csv(run / "reverse_seeds.csv"), pd.read_csv(run / "reverse_met_tracks.csv")
    ghosts = pd.read_csv(run / "ghost_segments.csv")
    resolved = run / "config_resolved.json"
    n = json.loads(resolved.read_text(encoding="utf-8"))["frames"] if resolved.exists() else int(pts.frame.max()) + 1
    rows = []
    for name in names:
        base_name, _, sets = name.partition("@")
        over = {}
        for item in filter(None, sets.split(",")):
            k, v = item.split("=")
            kind = type(getattr(ns["VARIANTS"][base_name]["stitch_cfg"], k))
            if kind is bool and v.lower() not in ("true", "false", "1", "0"):
                raise SystemExit(f"{k}: expected true/false, got {v}")
            over[k] = v.lower() in ("true", "1") if kind is bool else kind(v)
        cfg = replace(ns["VARIANTS"][base_name]["stitch_cfg"], fill_gaps=False, body_L=scale["L"], speed_v0=scale["v0"], **over)
        out = out_root / name
        out.mkdir(parents=True, exist_ok=True)
        merged, info = stitch_confirmed(pts, seeds, met, ghosts, cfg, WallModel(wall_dt, cpts, phi=phi), out)
        merged, st = export_tables(merged, n, min_points=1)
        merged.to_csv(out / "all_track_points.csv", index=False)
        s = summarize(merged, n)
        row = {"variant": name, "tracks": s["tracks"], "real_points": s["real_points"]}
        for pct in (60, 80, 90):
            row[f"ge{pct}"] = int((100 * st.points >= pct * n).sum())
            row[f"ge{pct}_span"] = s[f"tracks_ge_{pct}pct"]
        row.update(links=len(info["links"]), rev_rejected=info.get("reverse_join_rejected", 0), reversal_dropped=info.get("reversal_dropped", 0), jumps=s["jumps_gt_25px_per_frame"])
        row.update(jump_attribution(merged, info["links"]))
        row.update(own_speed_jumps(merged, scale["v0"], scale["L"]))
        row.update({f"mode_{k}": int(v) for k, v in info["links"]["mode"].value_counts().items()})
        if "used_stationary" in info["links"]:
            row["stay_links"] = int(info["links"].used_stationary.fillna(False).astype(bool).sum())
        rows.append(row)
        print(json.dumps(row), flush=True)
    table = pd.DataFrame(rows).fillna(0)
    table.to_csv(out_root / "replay_summary.csv", index=False)
    print(table.set_index("variant").T.to_string())


if __name__ == "__main__":
    main()
