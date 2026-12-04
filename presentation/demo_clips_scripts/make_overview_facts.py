import csv
import json
import sys

sys.path.insert(0, "scripts")

import cv2
import numpy as np

import render_lib as R

V6 = R.HO / "design/local_runs/round4/t4_reversal"
ROI_JSON = R.CHUNK_DIR / "_roi_cropped" / "roi_crop.json"
OUT = R.DEMO / "data" / "overview_facts.csv"


def rel(p):
    return str(p.relative_to(R.FP)).replace("\\", "/")


def main():
    rows = []
    d = R.load_points("t4")
    pts = rel(R.RUNS["t4"])
    per = d.groupby("frame").size()
    rows.append(("V6 tracks in final output", f"{d.track_id.nunique()}", pts))
    rows.append(("V6 track points", f"{len(d):,}", pts))
    rows.append(("Frames in the video", f"{d.frame.nunique():,} (0-{d.frame.max()}) at {R.FPS_VIDEO} fps = "
                 f"{d.frame.nunique() / R.FPS_VIDEO:.1f} s", pts))
    rows.append(("Active V6 tracks per frame (mean, min-max)", f"{per.mean():.1f} ({per.min()}-{per.max()})", pts))
    stats = V6 / "track_statistics.csv"
    with open(stats, encoding="utf-8") as fh:
        n_stat = sum(1 for _ in fh) - 1
    rows.append(("Rows in V6 track_statistics.csv", f"{n_stat}", rel(stats)))
    rows.append(("Median detected cell area", f"{d.local_detection_area.median():.0f} px", pts))
    rows.append(("Median of per-detection median gray level", f"{d.local_detection_median_intensity.median():.0f} / 255",
                 pts))
    s = d.sort_values(["track_id", "frame"])
    g = s.groupby("track_id")
    sp = np.hypot(g.x.diff(), g.y.diff()) / g.frame.diff()
    rows.append(("Median cell speed", f"{sp.median():.1f} px/frame ({sp.median() * R.FPS_VIDEO:.0f} px/s)", pts))
    roi = json.loads(ROI_JSON.read_text(encoding="utf-8"))
    ox, oy = roi["source_coordinate_offset_xy"]
    rows.append(("Channel crop inside the full frame (x, y offset; size)",
                 f"({ox}, {oy}); {R.CHUNK_W} x {R.CHUNK_H} of 6048 x 4032", rel(ROI_JSON)))
    eq, mx_raw, mx_chunk, zero = [], [], [], []
    for f in range(0, R.N_FRAMES, 103):
        c = R.load_chunk(f)
        mx_chunk.append(c.max())
        zero.append((c == 0).mean())
    for f in (0, 600, 1500):
        raw = R.load_raw(f)
        c = R.load_chunk(f)
        sub = raw[oy:oy + R.CHUNK_H, ox:ox + R.CHUNK_W]
        res = cv2.matchTemplate(raw[1400:2450].astype(np.float32), c[200:500, 2000:3000], cv2.TM_CCORR_NORMED)
        _, _, _, ml = cv2.minMaxLoc(res)
        assert (ml[0] - 2000, ml[1] + 1400 - 200) == (ox, oy)
        eq.append((sub == c).mean())
        mx_raw.append(raw.max())
    rows.append(("Template match of chunk inside raw frame (frames 0, 600, 1500)",
                 f"offset ({ox}, {oy}) on all 3; {min(eq) * 100:.0f}-{max(eq) * 100:.0f}% of pixels identical",
                 rel(R.RAW_DIR) + " vs " + rel(R.CHUNK_DIR)))
    rows.append(("Brightest pixel in a full stored frame (frames 0, 600, 1500)",
                 f"{', '.join(str(int(v)) for v in mx_raw)} / 255", rel(R.RAW_DIR)))
    rows.append(("Brightest pixel per channel frame (21 frames sampled)",
                 f"median {np.median(mx_chunk):.0f}, range {min(mx_chunk):.0f}-{max(mx_chunk):.0f} / 255", rel(R.CHUNK_DIR)))
    rows.append(("Share of channel-frame pixels exactly 0", f"{np.mean(zero) * 100:.0f}%", rel(R.CHUNK_DIR)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["claim", "value", "source"])
        w.writerows(rows)
    for r in rows:
        print(" | ".join(r))


if __name__ == "__main__":
    main()
