"""Follow-cam video of one track.

Top: the whole channel (scaled), the track's trail and current position.
Bottom left: 200x200 px window that follows the track (x3), brightness x5 on the x2-enhanced frame.
Bottom right: frame, point type, match stage, brightness, area, segment id (original track id
before stitching), and a running brightness / area plot.
Colours: green = real detection (normal detector), cyan = real point from the dynamic threshold,
red = extrapolated (hold), yellow = interpolated (stitch / backward), magenta = other tracks.
Usage: python make_track_video.py <variant> <track_id> [out.mp4]
"""

from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
var, tid = sys.argv[1], int(sys.argv[2])
out = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "runs" / var / f"track_{tid}.mp4"
pts = pd.read_csv(ROOT / "runs" / var / "all_track_points.csv")
frames = ROOT / "data" / "frames" / "chunk_only"
tr = pts[pts.track_id == tid].sort_values("frame").set_index("frame")
others = pts[(pts.track_id != tid) & (pts.point_type == "local_detection")]
oth = {f: g[["x", "y"]].to_numpy() for f, g in others.groupby("frame")}

W_OUT = 1200
H0, W0 = 647, 5845
sc = W_OUT / W0
OV_H = int(round(H0 * sc))
WIN, Z = 200, 3


def colour(row):
    if row.point_type == "local_detection":
        return (255, 255, 0) if str(row.match_stage).startswith("dynamic") else (0, 255, 0)
    if row.point_type == "extrapolated":
        return (0, 0, 255)
    return (0, 220, 255)


TYPE_CN = {"local_detection": "real", "extrapolated": "extrapolated (hold)", "stitched_interp": "stitch interp",
           "backward_interp": "backward interp", "merge_shared": "merge shared"}

with tempfile.TemporaryDirectory() as tmp:
    fr_list = list(tr.index)
    hist_b, hist_a = [], []
    for k, f in enumerate(fr_list):
        raw = cv2.imread(str(frames / f"160_degrees_WithSC{f}.jpg"), 0)
        enh = cv2.multiply(raw, 2.0)
        disp = np.clip(enh.astype(np.float32) * 5, 0, 255).astype(np.uint8)
        row = tr.loc[f]
        # overview
        ov = cv2.cvtColor(cv2.resize(disp, (W_OUT, OV_H), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        trail = tr.loc[max(fr_list[0], f - 60):f]
        for (fa, a), (fb, b) in zip(trail.iterrows(), list(trail.iterrows())[1:]):
            cv2.line(ov, (int(a.x * sc), int(a.y * sc)), (int(b.x * sc), int(b.y * sc)), (0, 200, 255), 1)
        cv2.circle(ov, (int(row.x * sc), int(row.y * sc)), 6, colour(row), 2)
        x0 = int(row.x * sc) - int(WIN * sc / 2); y0 = int(row.y * sc) - int(WIN * sc / 2)
        cv2.rectangle(ov, (x0, y0), (x0 + int(WIN * sc), y0 + int(WIN * sc)), (255, 255, 255), 1)
        # follow window
        pad = cv2.copyMakeBorder(disp, WIN, WIN, WIN, WIN, cv2.BORDER_CONSTANT)
        cx, cy = int(row.x), int(row.y)
        win = pad[cy - WIN // 2 + WIN:cy + WIN // 2 + WIN, cx - WIN // 2 + WIN:cx + WIN // 2 + WIN]
        win = cv2.cvtColor(cv2.resize(win, (WIN * Z, WIN * Z), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        P = lambda x, y: (int((x - cx + WIN / 2) * Z), int((y - cy + WIN / 2) * Z))
        for x, y in oth.get(f, []):
            if abs(x - cx) < WIN / 2 and abs(y - cy) < WIN / 2:
                cv2.circle(win, P(x, y), 5, (255, 0, 255), -1)
        tl = tr.loc[max(fr_list[0], f - 20):f]
        pts_tl = [P(r.x, r.y) for _, r in tl.iterrows()]
        for a, b in zip(pts_tl, pts_tl[1:]):
            cv2.line(win, a, b, (0, 200, 255), 1)
        cv2.circle(win, P(row.x, row.y), 16, colour(row), 2)
        # info panel
        info = np.full((WIN * Z, W_OUT - WIN * Z, 3), 24, np.uint8)
        hist_b.append(row.local_detection_median_intensity if row.point_type == "local_detection" else np.nan)
        hist_a.append(row.local_detection_area if row.point_type == "local_detection" else np.nan)
        seg = int(row.original_track_id) if "original_track_id" in row and not pd.isna(row.original_track_id) else tid
        lines = [f"track {tid}   frame {f}   ({k + 1}/{len(fr_list)})",
                 f"point: {TYPE_CN.get(row.point_type, row.point_type)}",
                 f"stage: {row.match_stage}",
                 f"brightness {row.local_detection_median_intensity:.0f}   area {row.local_detection_area:.0f}",
                 f"segment (before stitching): {seg}",
                 "",
                 "green = detector   cyan = dynamic threshold",
                 "red = extrapolated   yellow = interpolated",
                 "magenta = other tracks"]
        for i, t in enumerate(lines):
            cv2.putText(info, t, (16, 34 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
        # running plot
        px0, py0, pw, ph = 16, 330, info.shape[1] - 32, 240
        cv2.rectangle(info, (px0, py0), (px0 + pw, py0 + ph), (80, 80, 80), 1)
        n_all = len(fr_list)
        def plot(vals, vmax, col):
            prev = None
            for i, v in enumerate(vals):
                if np.isnan(v):
                    prev = None; continue
                p = (px0 + int(i / max(n_all - 1, 1) * pw), py0 + ph - int(min(v, vmax) / vmax * ph))
                if prev is not None:
                    cv2.line(info, prev, p, col, 1)
                prev = p
        plot(hist_b, 60.0, (255, 200, 80))
        plot(hist_a, 150.0, (80, 160, 255))
        y18 = py0 + ph - int(18 / 60 * ph); y6 = py0 + ph - int(6 / 60 * ph)
        cv2.line(info, (px0, y18), (px0 + pw, y18), (120, 100, 60), 1)
        cv2.line(info, (px0, y6), (px0 + pw, y6), (120, 100, 60), 1)
        cv2.putText(info, "brightness (0-60, lines at 18 and 6)", (px0, py0 - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 80), 1)
        cv2.putText(info, "area (0-150)", (px0 + 300, py0 - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 160, 255), 1)
        canvas = np.vstack([ov, np.hstack([win, info])])
        if canvas.shape[0] % 2:
            canvas = np.vstack([canvas, np.zeros((1, canvas.shape[1], 3), np.uint8)])
        cv2.imwrite(f"{tmp}/{k:05d}.png", canvas)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "15", "-i", f"{tmp}/%05d.png",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(out)], check=True)
print(out)
