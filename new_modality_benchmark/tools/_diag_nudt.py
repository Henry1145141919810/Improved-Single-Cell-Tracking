import json, sys
from pathlib import Path
import numpy as np, cv2, pandas as pd
sys.path.insert(0, "tools"); sys.path.insert(0, "code/src")
import exporters as E
run = Path(sys.argv[1]); det = json.loads(Path(sys.argv[2]).read_text())["detector"]
ev = json.loads((run / "eval.json").read_text())["eval"]
stats = json.loads(Path("results/nudt_train_stats.json").read_text())["per_sequence"]; stats.update({str(k): {"median_mask_area": None, "sigma_used": float("nan"), "median_peak_sigma": None} for k in [47,56,59,76,92,101,105,119,85,86,87,88,89,90,91,93,94,95,96,97]})
print("seq  Pd   Fa  cov  ntr npts  fp_near_tgt fp_far  med_area  sig  peak_sig")
for s, r in ev["per_sequence"].items():
    s = int(s); code = f"n{s}"
    pts = E.observed_points(run / code / "port")
    near = far = 0
    for i in range(1, 101):
        pr = cv2.imread(str(run / "_pred" / f"Sequence{s}" / f"{i:05d}.png"), 0) > 0
        cm = cv2.imread(f"data/nudt/Sequence{s}/masks_centroid/{i:05d}.png", 0) > 0
        if not pr.any(): continue
        win = np.zeros_like(pr)
        for y, x in zip(*np.nonzero(cm)):
            win[max(0, y-4):y+5, max(0, x-4):x+5] = True
        fp = pr & ~win
        if cm.any():
            n, lab = cv2.connectedComponents(pr.astype(np.uint8), connectivity=8)
            tl = set(np.unique(lab[win & pr])) - {0}
            nearmask = np.isin(lab, list(tl))
            near += int((fp & nearmask).sum()); far += int((fp & ~nearmask).sum())
        else:
            far += int(fp.sum())
    st = stats[str(s)]
    pd_ = 100 * r["true"] / max(r["targets"], 1)
    print(f"{s:3d} {pd_:5.1f} {1e5*r['false_px']/r['pixels']:6.1f}  {pts.track_id.nunique():3d} {len(pts):4d}  {near:6d} {far:6d}  {st['median_mask_area']}  {st['sigma_used']:.2f}  {st['median_peak_sigma']}")
