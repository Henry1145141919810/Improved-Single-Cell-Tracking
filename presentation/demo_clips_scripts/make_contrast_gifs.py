import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_lib as R

PANEL_W = 795
GAP = 1600 - 2 * PANEL_W
TRAIL = 18
RING = 17
ID_SIZE = 24
CHIP_SIZE = 26
NEIGHBOR_PX = 150
ENH = dict(floor=2.0, span=9.0, gamma=0.6, blur=1.0)

ASSETS = {
    "baseline_vs_ours": dict(
        left=("dt1", "Frame-to-frame linking", R.C["muted"]),
        right=("t4", "Ours (V6)", R.C["amber"]),
        f0=1185, n=90, step=1, box=(5405, 361, 440, 286),
    ),
    "ml_vs_ours": dict(
        left=("yolo_bt", "YOLO26s + ByteTrack", R.C["muted"]),
        right=("t4", "Ours (V6)", R.C["amber"]),
        f0=900, n=96, step=1, box=(5380, 361, 440, 286),
    ),
}

RGB = np.array([R.hex_rgb(c) for c in R.TRACK_COLORS], float)


def strict_in(df, box):
    x0, y0, w, h = box
    return df[(df.x >= x0) & (df.x < x0 + w) & (df.y >= y0) & (df.y < y0 + h)]


def window_points(run, frames, box):
    d = R.load_points(run)
    lo, hi = frames[0], frames[-1]
    w = d[(d.frame >= lo - TRAIL) & (d.frame <= hi)]
    inside = strict_in(w[(w.frame >= lo) & (w.frame <= hi)], box)
    first = inside.sort_values(["frame", "x"]).drop_duplicates("track_id")
    order = {t: i + 1 for i, t in enumerate(first.track_id)}
    seen_at = dict(zip(first.track_id, first.frame))
    w = w[w.track_id.isin(order)].copy()
    w["run_track_id"] = w.track_id
    w["track_id"] = w.run_track_id.map(order)
    w["seen_at"] = w.run_track_id.map(seen_at)
    return w, first


def assign_colors(w, first):
    color, last_used = {}, np.full(len(RGB), -1.0)
    for k, r in enumerate(first.itertuples()):
        lab = k + 1
        near = w[(w.frame <= r.frame) & (w.frame > r.frame - TRAIL) & (w.track_id.isin(color))]
        near = near[np.hypot(near.x - r.x, near.y - r.y) < NEIGHBOR_PX]
        used = [color[t] for t in near.track_id.unique()]
        if used:
            dist = np.min(np.linalg.norm(RGB[:, None, :] - RGB[used][None, :, :], axis=2), axis=1)
        else:
            dist = np.full(len(RGB), 1e4)
        ci = int(np.argmax(np.round(dist, -1) * 1e3 - last_used))
        color[lab] = ci
        last_used[ci] = k
    return {lab: R.TRACK_COLORS[ci] for lab, ci in color.items()}


def draw(img, w, f, box, s, colors):
    M = R.Mapper(box, s)
    vis = w[(w.seen_at <= f) & (w.frame <= f) & (w.frame > f - TRAIL)]
    cur = R.in_box(vis[vis.frame == f], box, margin=20)
    H, W = img.shape[:2]
    labels = []
    for row in cur.itertuples():
        col = colors[row.track_id]
        h = vis[vis.track_id == row.track_id].sort_values("frame")
        if len(h) > 1:
            R.trail(img, [M(x, y) for x, y in zip(h.x.values, h.y.values)], col, 2)
    for row in cur.itertuples():
        col = colors[row.track_id]
        p = M(row.x, row.y)
        R.ring(img, p, RING, col, 2)
        labels.append((p, str(row.track_id), col))
    fnt = R.font(ID_SIZE, "bold")
    placed = []
    for p, s_, col in labels:
        l, t, r, b = fnt.getbbox(s_, anchor="ls")
        tw, th = r - l, b - t
        spots = [(p[0] + RING - 2, p[1] - RING + 2), (p[0] - RING + 2 - tw, p[1] - RING + 2),
                 (p[0] + RING - 2, p[1] + RING - 2 + th), (p[0] - RING + 2 - tw, p[1] + RING - 2 + th)]
        best, best_hit = None, None
        for x, y in spots:
            x = min(max(4, x), W - 4 - tw)
            y = min(max(th + 4, y), H - 4)
            bb = (x + l, y + t, x + r, y + b)
            hit = sum(max(0, min(bb[2], q[2]) - max(bb[0], q[0])) * max(0, min(bb[3], q[3]) - max(bb[1], q[1]))
                      for q in placed)
            if best is None or hit < best_hit:
                best, best_hit = (x, y, bb), hit
            if hit == 0:
                break
        x, y, bb = best
        placed.append(bb)
        R.text(img, (x, y), s_, color=col, size=ID_SIZE, weight="bold", anchor="ls")
    return img


def panel(f, box, side, n_seen):
    img, s = R.crop_scaled(R.enhance(R.load_chunk(f), **ENH), box, PANEL_W)
    draw(img, side["w"], f, box, s, side["colors"])
    R.chip(img, (16, 14), side["name"], side["col"], size=CHIP_SIZE)
    lab = f"IDs so far  {n_seen}"
    tw = R.font(CHIP_SIZE, "bold").getbbox(lab)[2]
    R.chip(img, (PANEL_W - 16 - tw, 14), lab, side["col"], size=CHIP_SIZE)
    return img


def build(key, cfg):
    box = cfg["box"]
    frames = list(range(cfg["f0"], cfg["f0"] + cfg["n"] * cfg["step"], cfg["step"]))
    sides = []
    for run, name, col in (cfg["left"], cfg["right"]):
        w, first = window_points(run, frames, box)
        sides.append(dict(run=run, name=name, col=col, w=w, first=first, colors=assign_colors(w, first)))
    out, counts = [], []
    for f in frames:
        tiles = []
        row = {"frame": f}
        for side in sides:
            n_seen = int((side["first"].frame <= f).sum())
            d = R.load_points(side["run"])
            row[f"{side['run']}_ids_so_far"] = n_seen
            row[f"{side['run']}_points_in_crop"] = len(strict_in(d[d.frame == f], box))
            tiles.append(panel(f, box, side, n_seen))
        R.hud_time(tiles[1], f, size=24)
        out.append(R.side_by_side(tiles[0], tiles[1], gap=GAP))
        counts.append(row)
    gif = R.write_gif(out, R.GIF_DIR / f"{key}.gif", fps=12, hold_last=800)
    R.write_png(out[-1], R.STILL_DIR / f"{key}.png")
    R.write_mp4(out, R.VIDEO_DIR / f"{key}.mp4", fps=12)
    R.contact_sheet(out, R.QA_DIR / f"{key}_sheet.png", n=6)
    cdf = pd.DataFrame(counts)
    cdf.to_csv(R.DEMO / "data" / f"{key}_id_counts.csv", index=False)
    labels = []
    for side in sides:
        for k, r in enumerate(side["first"].itertuples()):
            lab = k + 1
            labels.append({"run": side["run"], "display_id": lab, "run_track_id": r.track_id,
                           "first_frame_in_crop": int(r.frame), "color": side["colors"][lab]})
    pd.DataFrame(labels).to_csv(R.DEMO / "data" / f"{key}_id_labels.csv", index=False)
    summary = {
        "gif": key,
        "frames": [frames[0], frames[-1]],
        "seconds_of_video": round((frames[-1] - frames[0] + 1) / R.FPS_VIDEO, 2),
        "crop_xywh": list(box),
        "sides": [{"run": s["run"], "points_file": R.RUNS[s["run"]].relative_to(R.FP).as_posix(),
                   "label": s["name"], "distinct_ids_in_crop": int(len(s["first"])),
                   "mean_points_in_crop_per_frame": round(float(cdf[f"{s['run']}_points_in_crop"].mean()), 2)}
                  for s in sides],
    }
    return gif, summary


def span_stats():
    rows = []
    for run, label in [("dt1", "Frame-to-frame linking (V6 cut at every gap)"), ("yolo_bt", "YOLO26s + ByteTrack (T2)"),
                       ("t2", "Ours V5 (t2_final)"), ("t4", "Ours V6 (t4_reversal)")]:
        d = R.load_points(run)
        g = d.groupby("track_id").frame.agg(["size", "min", "max"])
        g = g[g["size"] >= 6]
        sp = g["max"] - g["min"] + 1
        rows.append({"run": run, "label": label, "tracks_ge6_points": len(g), "mean_span_frames": round(sp.mean(), 1),
                     "median_span_frames": float(sp.median()), "tracks_span_ge400": int((sp >= 400).sum()),
                     "tracks_span_ge60pct_video": int((sp >= 0.6 * R.N_FRAMES).sum())})
    pd.DataFrame(rows).to_csv(R.DEMO / "data" / "track_span_stats.csv", index=False)


def main():
    span_stats()
    keys = sys.argv[1:] or list(ASSETS)
    summ_path = R.DEMO / "data" / "contrast_gifs_summary.json"
    allsum = json.loads(summ_path.read_text()) if summ_path.exists() else {}
    for k in keys:
        gif, summary = build(k, ASSETS[k])
        allsum[k] = summary
        print(R.gif_report(gif))
        print(json.dumps(summary))
    summ_path.write_text(json.dumps(allsum, indent=1))


if __name__ == "__main__":
    main()
