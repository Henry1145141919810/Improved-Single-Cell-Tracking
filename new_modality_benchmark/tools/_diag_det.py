"""Detector-only coverage on NUDT tuning: does the rescaled detector find the GT target in each frame?"""
import json, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, "code/src")
from detection_library import DetectorConfig, detect_frame
cfgd = sys.argv[1]
det = DetectorConfig(**json.loads(Path(cfgd, "detector.json").read_text())["detector"])
seqs = json.loads(Path("results/nudt_train_stats.json").read_text())["tuning_sequences"]
run = Path(sys.argv[2]) if len(sys.argv) > 2 else None
tot = hit = trk = 0
rows = []
for s in seqs:
    h = n = tk = 0; peaks_miss = []; peaks_hit = []
    pts = None
    if run:
        import pandas as pd
        p = pd.read_csv(run / f"n{s}" / "port" / "all_track_points.csv")
        pts = {int(f): g[["x", "y"]].to_numpy(float) for f, g in p[p.point_type == "local_detection"].groupby("frame")} if len(p) else {}
    for i in range(100):
        cm = cv2.imread(f"data/nudt/Sequence{s}/masks_centroid/{i+1:05d}.png", 0) > 0
        if not cm.any(): continue
        ys, xs = np.nonzero(cm); x, y = xs.mean(), ys.mean()
        im = cv2.imread(f"data/adapted/nudt/n{s}/n{s}_{i}.png", 0)
        enh = cv2.multiply(im, 2.0)
        d = detect_frame(enh, det).detections
        ok = any(np.hypot(b.x - x, b.y - y) <= 2 for b in d)
        pk = int(enh[max(0,int(y)-1):int(y)+2, max(0,int(x)-1):int(x)+2].max())
        (peaks_hit if ok else peaks_miss).append(pk)
        n += 1; h += ok
        if pts is not None and i in pts and np.hypot(pts[i][:,0]-x, pts[i][:,1]-y).min() <= 2: tk += 1
    tot += n; hit += h; trk += tk
    print(f"seq {s:3d} GT {n:3d} detector {h:3d} tracker {tk:3d}  peak(doubled) hit med {np.median(peaks_hit) if peaks_hit else -1:5.1f} miss med {np.median(peaks_miss) if peaks_miss else -1:5.1f}")
print("detector-only coverage", hit / tot, "tracker coverage", trk / tot)
