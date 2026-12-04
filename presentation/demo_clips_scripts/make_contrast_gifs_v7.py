"""Side-by-side ID-count clips with V7 (r5_final_strong) on the right, same windows as the V6 clips.

Usage: python -B scripts/make_contrast_gifs_v7.py [render] [scan] [spans]   (default: all three)

render: assets/gifs|video|stills/<key>_v7.*, qa/<key>_v7_sheet.png, data/<key>_v7_id_counts.csv,
        data/<key>_v7_id_labels.csv, data/contrast_gifs_summary_v7.json
scan:   same-size windows over the whole video, V7 density 6-11 points/frame -> data/contrast_window_scan_v7.json
spans:  whole-video tracks with >= 6 points -> data/track_span_stats_v7.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_lib as R
import make_contrast_gifs as MC

R.TRACK_COLORS = [c for c in R.TRACK_COLORS if c != R.C["amber"]]
MC.RGB = np.array([R.hex_rgb(c) for c in R.TRACK_COLORS], float)
CONFLICT_PX = 170
CONFLICT_DT = 6


def assign_colors_window(w, first):
    labs = list(range(1, len(first) + 1))
    pts = {lab: g[["frame", "x", "y"]].to_numpy(float) for lab, g in w.groupby("track_id")}
    sim = np.clip(1 - np.linalg.norm(MC.RGB[:, None, :] - MC.RGB[None, :, :], axis=2) / 150, 0, 1)
    color, last_used = {}, np.full(len(MC.RGB), -1.0)
    for k, lab in enumerate(labs):
        a = pts[lab]
        cost = np.zeros(len(MC.RGB))
        for o, ci in color.items():
            b = pts[o]
            near_t = np.abs(a[:, None, 0] - b[None, :, 0]) <= CONFLICT_DT
            if not near_t.any():
                continue
            dmin = np.hypot(a[:, None, 1] - b[None, :, 1], a[:, None, 2] - b[None, :, 2])[near_t].min()
            if dmin < CONFLICT_PX:
                cost = np.maximum(cost, (1 - dmin / CONFLICT_PX) * sim[:, ci])
        ci = int(np.argmin(np.round(cost, 2) * 1e3 + last_used))
        color[lab] = ci
        last_used[ci] = k
    return {lab: R.TRACK_COLORS[ci] for lab, ci in color.items()}


MC.assign_colors = assign_colors_window

ASSETS = {
    "baseline_vs_ours_v7": dict(
        left=("dt1", "Frame-to-frame linking", R.C["muted"]),
        right=("v7", "Ours (V7)", R.C["amber"]),
        f0=1185, n=90, step=1, box=(5405, 361, 440, 286),
    ),
    "ml_vs_ours_v7": dict(
        left=("yolo_bt", "YOLO26s + ByteTrack", R.C["muted"]),
        right=("v7", "Ours (V7)", R.C["amber"]),
        f0=900, n=96, step=1, box=(5380, 361, 440, 286),
    ),
}
SCAN_W, SCAN_H = 440, 286
SCAN_F_STEP, SCAN_X_STEP, SCAN_Y_STEP = 30, 110, 75
DENSITY_BANDS = [(6.0, 11.0), (7.5, 9.5)]


def render(keys):
    path = R.DEMO / "data" / "contrast_gifs_summary_v7.json"
    allsum = json.loads(path.read_text()) if path.exists() else {}
    for k in keys:
        gif, summary = MC.build(k, ASSETS[k])
        allsum[k] = summary
        print(R.gif_report(gif))
        print(json.dumps(summary))
    path.write_text(json.dumps(allsum, indent=1))


def cut_at_gaps(run):
    d = R.load_points(run)[["frame", "track_id", "x", "y"]].sort_values(["track_id", "frame"]).reset_index(drop=True)
    new = (d.track_id.diff() != 0) | (d.frame.diff() != 1)
    d["track_id"] = new.cumsum()
    return d


def points(run):
    return cut_at_gaps("v7") if run == "v7_cut" else R.load_points(run)


class Counter:
    def __init__(self, run):
        d = points(run).sort_values("frame", kind="stable").reset_index(drop=True)
        self.f, self.x, self.y, self.t = d.frame.values, d.x.values, d.y.values, d.track_id.values

    def __call__(self, f0, n, box):
        lo = np.searchsorted(self.f, f0)
        hi = np.searchsorted(self.f, f0 + n - 1, side="right")
        x0, y0, w, h = box
        xs, ys, ts = self.x[lo:hi], self.y[lo:hi], self.t[lo:hi]
        m = (xs >= x0) & (xs < x0 + w) & (ys >= y0) & (ys < y0 + h)
        return len(np.unique(ts[m])), m.sum() / n


def scan_one(left, right, cfg, counters):
    n, box = cfg["n"], cfg["box"]
    cl, _ = counters[left](cfg["f0"], n, box)
    cr, dr = counters[right](cfg["f0"], n, box)
    chosen = cl / cr
    xs = np.unique(np.r_[np.arange(0, R.CHUNK_W - SCAN_W + 1, SCAN_X_STEP), R.CHUNK_W - SCAN_W])
    ys = np.unique(np.r_[np.arange(0, R.CHUNK_H - SCAN_H + 1, SCAN_Y_STEP), R.CHUNK_H - SCAN_H])
    rows = []
    for f0 in range(0, R.N_FRAMES - n + 1, SCAN_F_STEP):
        for x0 in xs:
            for y0 in ys:
                b = (int(x0), int(y0), SCAN_W, SCAN_H)
                a, _ = counters[left](f0, n, b)
                c, dc = counters[right](f0, n, b)
                rows.append((f0, int(x0), int(y0), a, c, dc))
    r = pd.DataFrame(rows, columns=["f0", "x0", "y0", "left_ids", "right_ids", "right_density"])
    out = {"left": left, "right": right, "window_frames": n, "chosen_f0": cfg["f0"], "chosen_box": list(box),
           "chosen_left_ids": int(cl), "chosen_right_ids": int(cr), "chosen_ratio": round(chosen, 3),
           "chosen_right_density": round(float(dr), 2),
           "grid": f"f0 every {SCAN_F_STEP} frames, x0 every {SCAN_X_STEP} px, y0 every {SCAN_Y_STEP} px, plus right/bottom edge",
           "bands": []}
    for lo_, hi_ in DENSITY_BANDS:
        s = r[(r.right_density >= lo_) & (r.right_density <= hi_) & (r.right_ids > 0)].copy()
        s["ratio"] = s.left_ids / s.right_ids
        rank = int((s.ratio >= chosen).sum())
        out["bands"].append({
            "density_points_per_frame": [lo_, hi_], "n_windows": int(len(s)),
            "ratio_median": round(float(s.ratio.median()), 3), "ratio_p25": round(float(s.ratio.quantile(.25)), 3),
            "ratio_p75": round(float(s.ratio.quantile(.75)), 3), "ratio_p90": round(float(s.ratio.quantile(.9)), 3),
            "ratio_max": round(float(s.ratio.max()), 3),
            "median_left_ids": float(s.left_ids.median()), "median_right_ids": float(s.right_ids.median()),
            "pct_windows_below_chosen": round(float((s.ratio < chosen).mean() * 100), 1),
            "n_windows_at_or_above_chosen": rank,
        })
    return out


def scan():
    runs = {"dt1", "yolo_bt", "v7", "t4", "v7_cut"}
    counters = {k: Counter(k) for k in runs}
    res = {}
    for key, cfg in ASSETS.items():
        left = cfg["left"][0]
        res[key] = scan_one(left, "v7", cfg, counters)
        res[key.replace("_v7", "_v6_reference")] = scan_one(left, "t4", cfg, counters)
    cfg = ASSETS["baseline_vs_ours_v7"]
    res["v7_cut_at_gaps_in_baseline_window"] = {
        "ids": int(counters["v7_cut"](cfg["f0"], cfg["n"], cfg["box"])[0]),
        "note": "V7's own points cut at every frame gap > 1, same rule as dt1 (which is t2_final cut at gaps)"}
    (R.DEMO / "data" / "contrast_window_scan_v7.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, json.dumps(v))


def spans():
    rows = []
    for run, label in [("dt1", "Frame-to-frame linking (V5/V6 detections cut at every gap)"),
                       ("yolo_bt", "YOLO26s + ByteTrack (armD_T2)"),
                       ("t4", "Ours V6 (t4_reversal)"), ("v7", "Ours V7 (r5_final_strong)"),
                       ("v7_cut", "V7 points cut at every gap (dt1 rule applied to V7)")]:
        d = points(run)
        g = d.groupby("track_id").frame.agg(["size", "min", "max"])
        g = g[g["size"] >= 6]
        sp = g["max"] - g["min"] + 1
        rows.append({"run": run, "label": label, "tracks_all": int(d.track_id.nunique()),
                     "tracks_ge6_points": len(g), "mean_span_frames": round(sp.mean(), 1),
                     "median_span_frames": float(sp.median()), "tracks_span_ge400": int((sp >= 400).sum()),
                     "tracks_span_ge60pct_video": int((sp >= 0.6 * R.N_FRAMES).sum())})
    df = pd.DataFrame(rows)
    df.to_csv(R.DEMO / "data" / "track_span_stats_v7.csv", index=False)
    print(df.to_string(index=False))


def main():
    args = sys.argv[1:] or ["render", "scan", "spans"]
    if "spans" in args:
        spans()
    if "scan" in args:
        scan()
    if "render" in args:
        render([k for k in ASSETS])


if __name__ == "__main__":
    main()
