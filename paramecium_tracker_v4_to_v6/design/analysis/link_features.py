"""Per-link features of a stitch result, with the human gold label attached where one exists.

Usage: link_features.py <run_dir_with_prestitch> <stitch_out_dir> <out.csv>
  run_dir: prestitch_points.csv.gz + scene_scale.json; stitch_out_dir: stitch_links.csv (+ all_track_points.csv).
Features: exit / entry velocity (median of the last / first 6 real steps), speeds, the angle between them,
their components along the wall tangent at the source end, the displacement across the gap relative to the
exit direction, other tracks passing near the target start or the source end during the gap, fragment sizes."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stitch_replay import load_variants  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REAL = "local_detection"


def vel(f, x, y):
    if len(f) < 2:
        return 0.0, 0.0
    df = np.diff(f).astype(float)
    ok = df > 0
    if not ok.any():
        return 0.0, 0.0
    return float(np.median(np.diff(x)[ok] / df[ok])), float(np.median(np.diff(y)[ok] / df[ok]))


def main():
    run, sout, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
    ns = load_variants()
    import cv2
    from stitching import WallModel
    roi, wall_img = ns["roi"], ns["wall"]
    wall_dt = cv2.distanceTransform(1 - (wall_img == 255).astype(np.uint8), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours((roi > 0).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    cpts = [c[:, 0, :].astype(np.float64) for c in contours if len(c) > 50]
    phi = (cv2.distanceTransform((roi > 0).astype(np.uint8), cv2.DIST_L2, 5)
           - cv2.distanceTransform((roi == 0).astype(np.uint8), cv2.DIST_L2, 5))
    wall = WallModel(wall_dt, cpts, phi=phi)
    scale = json.loads((run / "scene_scale.json").read_text())
    pre = pd.read_csv(run / "prestitch_points.csv.gz")
    pre = pre[pre.point_type == REAL].sort_values(["track_id", "frame"])
    frag = {int(t): g for t, g in pre.groupby("track_id")}
    by_frame = {int(f): g for f, g in pre.groupby("frame")}
    links = pd.read_csv(sout / "stitch_links.csv")

    # gold: map each claim side to a prestitch fragment
    gold = pd.read_csv(ROOT / "design/gold/gold_links.csv", encoding="utf-8-sig")
    gold_map = {}
    for g in gold.itertuples():
        sides = []
        for spec in (g.a_points, g.b_points):
            ids = []
            for item in spec.split(";"):
                f, x, y = item.split(":")
                q = by_frame.get(int(f))
                if q is None:
                    continue
                d = np.hypot(q.x.to_numpy() - float(x), q.y.to_numpy() - float(y))
                k = int(np.argmin(d))
                if d[k] <= 1.5:
                    ids.append(int(q.track_id.iloc[k]))
            sides.append(max(set(ids), key=ids.count) if ids else None)
        if None not in sides and sides[0] != sides[1]:
            gold_map[tuple(sides)] = (g.gold_id, g.label)

    rows = []
    for r in links.itertuples(index=False):
        s, t = int(r.source_track_id), int(r.target_track_id)
        a, b = frag[s], frag[t]
        a_end = a[a.frame <= r.source_end_frame].tail(7)
        b_head = b[b.frame >= r.target_start_frame].head(7)
        if a_end.empty or b_head.empty:
            continue
        ex, ey = float(a_end.x.iloc[-1]), float(a_end.y.iloc[-1])
        sx, sy = float(b_head.x.iloc[0]), float(b_head.y.iloc[0])
        evx, evy = vel(a_end.frame.to_numpy(), a_end.x.to_numpy(), a_end.y.to_numpy())
        svx, svy = vel(b_head.frame.to_numpy(), b_head.x.to_numpy(), b_head.y.to_numpy())
        es, ss = math.hypot(evx, evy), math.hypot(svx, svy)
        cos_v = (evx * svx + evy * svy) / (es * ss) if es > 1e-6 and ss > 1e-6 else np.nan
        tan = wall.near_wall_tangent(ex, ey, 38.0)
        e_t = s_t = np.nan
        if tan is not None:
            e_t, s_t = evx * tan[0] + evy * tan[1], svx * tan[0] + svy * tan[1]
        dx, dy = sx - ex, sy - ey
        fwd = (dx * evx + dy * evy) / es if es > 1e-6 else np.nan
        back = (dx * svx + dy * svy) / ss if ss > 1e-6 else np.nan
        g0, g1 = int(r.source_end_frame), int(r.target_start_frame)
        near_t = near_s = 0
        for f in range(g0 + 1, g1):
            q = by_frame.get(f)
            if q is None:
                continue
            q = q[(q.track_id != s) & (q.track_id != t)]
            near_t = max(near_t, int((np.hypot(q.x - sx, q.y - sy) <= 15).sum()))
            near_s = max(near_s, int((np.hypot(q.x - ex, q.y - ey) <= 15).sum()))
        # other fragments that start within reach of the source end, in the gap (alternative continuations)
        alt = 0
        for f in range(g0 + 1, g1 + 1):
            q = by_frame.get(f)
            if q is None:
                continue
            starts = q[(q.track_id != t) & q.track_id.map(lambda k: int(frag[int(k)].frame.iloc[0]) == f)]
            alt += int((np.hypot(starts.x - ex, starts.y - ey) <= max(30.0, float(r.distance))).sum())
        gid, lab = gold_map.get((s, t), ("", ""))
        rows.append(dict(source=s, target=t, end_f=g0, start_f=g1, gap=int(r.gap_frames), mode=r.mode,
                         dist=float(r.distance), cost=float(r.cost), stay=bool(r.used_stationary) if pd.notna(r.used_stationary) else False,
                         forced=bool(getattr(r, "forced", False)) if pd.notna(getattr(r, "forced", False)) else False,
                         e_speed=es, s_speed=ss, cos_v=cos_v, e_tan=e_t, s_tan=s_t, fwd=fwd, back=back,
                         near_target=near_t, near_source=near_s, alt_starts=alt,
                         n_src=len(a), n_tgt=len(b), tgt_area=float(b.local_detection_area.head(10).median()),
                         src_area=float(a.local_detection_area.tail(10).median()),
                         tgt_int=float(b.local_detection_median_intensity.head(10).median()),
                         src_int=float(a.local_detection_median_intensity.tail(10).median()),
                         gold_id=gid, gold=lab, v0=scale["v0"], L=scale["L"]))
    pd.DataFrame(rows).to_csv(out, index=False)
    d = pd.DataFrame(rows)
    print(len(d), "links;", (d.gold != "").sum(), "with a gold label:", d.gold.value_counts().to_dict())


if __name__ == "__main__":
    main()
