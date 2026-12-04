"""Six auto-picked crops: YOLO boxes (red, conf >= 0.25) against our points (green) for the human check (plan section 8).

Picks, all on the validation block (frames 1860-2066): dimmest matched-or-missed point of ours, a point on the wall
mask, the most crowded spot, the frame window with the most missed points of ours, the one with the most extra YOLO
boxes, and one random spot (fixed seed).
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_d_yolo import CFG, hungarian, load_dets  # noqa: E402
from common import FRAMES, H, LUT, REC, W, our_points, read_gray  # noqa: E402

HALF_W, HALF_H, ZOOM = 80, 45, 4


def crop(f, cx, cy, ours, dets, title):
    g = LUT[read_gray(f)]
    x0 = int(np.clip(cx - HALF_W, 0, W - 2 * HALF_W))
    y0 = int(np.clip(cy - HALF_H, 0, H - 2 * HALF_H))
    c = cv2.cvtColor(g[y0:y0 + 2 * HALF_H, x0:x0 + 2 * HALF_W], cv2.COLOR_GRAY2BGR)
    c = cv2.resize(c, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
    for x1, y1, x2, y2, cf in dets:
        cv2.rectangle(c, (int((x1 - x0) * ZOOM), int((y1 - y0) * ZOOM)), (int((x2 - x0) * ZOOM), int((y2 - y0) * ZOOM)), (0, 0, 255), 1)
        cv2.putText(c, f"{cf:.2f}", (int((x1 - x0) * ZOOM), int((y1 - y0) * ZOOM) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    for x, y in ours:
        cv2.circle(c, (int((x - x0) * ZOOM), int((y - y0) * ZOOM)), 5, (0, 255, 0), 1)
    cv2.rectangle(c, (0, 0), (c.shape[1], 22), (40, 40, 40), -1)
    cv2.putText(c, f"{title}  frame {f}  x {x0}-{x0 + 2 * HALF_W}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return c


def main():
    d, _ = load_dets()
    d = d[d.in_roi & (d.conf >= CFG["count_conf"])]
    pts = our_points()
    lo, hi = CFG["gate_G1"]["frames"]
    pts = pts[(pts.frame >= lo) & (pts.frame < hi)]
    wall = cv2.imread(str(FRAMES / "_roi_cropped/wall_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
    miss, extra = [], []
    for f, g in pts.groupby("frame"):
        o = g[["x", "y"]].to_numpy()
        dd = d[d.frame == f]
        i, j, _ = hungarian(o, dd[["cx", "cy"]].to_numpy(), CFG["gate_G1"]["tol_px"])
        mo = np.setdiff1d(np.arange(len(o)), i)
        md = np.setdiff1d(np.arange(len(dd)), j)
        miss += [(f, *o[k]) for k in mo]
        extra += [(f, *dd[["cx", "cy"]].to_numpy()[k]) for k in md]

    def worst(lst):
        a = np.array(lst)
        if not len(a):
            return None
        best = max(range(len(a)), key=lambda k: int(((a[:, 0] == a[k, 0]) & (np.hypot(a[:, 1] - a[k, 1], a[:, 2] - a[k, 2]) < 60)).sum()))
        return a[best]

    rng = np.random.default_rng(0)
    picks = []
    dim = pts.sort_values("local_detection_median_intensity").iloc[0]
    picks.append(("dimmest cell of ours", int(dim.frame), dim.x, dim.y))
    on_wall = pts[wall[np.clip(pts.y.round().astype(int), 0, H - 1), np.clip(pts.x.round().astype(int), 0, W - 1)]]
    w = on_wall.iloc[int(rng.integers(len(on_wall)))]
    picks.append(("cell on the wall mask", int(w.frame), w.x, w.y))
    best, bk = None, -1
    for f, g in pts.groupby("frame"):
        xy = g[["x", "y"]].to_numpy()
        cnt = cKDTree(xy).query_ball_point(xy, 60, return_length=True)
        k = int(np.argmax(cnt))
        if cnt[k] > bk:
            bk, best = cnt[k], (f, *xy[k])
    picks.append((f"most crowded ({bk} of ours within 60 px)", int(best[0]), best[1], best[2]))
    m = worst(miss)
    if m is not None:
        picks.append(("most missed points of ours nearby", int(m[0]), m[1], m[2]))
    e = worst(extra)
    if e is not None:
        picks.append(("most extra YOLO boxes nearby", int(e[0]), e[1], e[2]))
    r = pts.iloc[int(rng.integers(len(pts)))]
    picks.append(("random spot", int(r.frame), r.x, r.y))
    tiles = []
    for title, f, x, y in picks:
        o = pts.loc[pts.frame == f, ["x", "y"]].to_numpy()
        dd = d.loc[d.frame == f, ["x1", "y1", "x2", "y2", "conf"]].to_numpy()
        tiles.append(crop(f, x, y, o, dd, title))
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)])
    out = REC / "armD_train" / "detector_crop_sheet.png"
    ok, buf = cv2.imencode(".png", sheet)
    assert ok
    out.write_bytes(buf.tobytes())
    print(out, sheet.shape, f"missed {len(miss)} extra {len(extra)}")


if __name__ == "__main__":
    main()
