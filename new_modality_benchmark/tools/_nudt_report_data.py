import json, sys
from pathlib import Path
import numpy as np, pandas as pd, cv2
sys.path.insert(0, "tools")
import nudt_score as NS
ev = json.load(open("runs/nudt/TEST_FROZEN/eval.json"))["eval"]
bt = json.load(open("runs/nudt/TEST_FROZEN/batch_timing.json"))
sec = {r["seq"]: r["seconds"] for r in bt["runs"]}
print("seq|group|targets|hits|Pd|false_px|pixels|Fa|tracks|points|fp_near|fp_far|proc_s|online_s")
for s in NS.TEST_ALL:
    r = ev["per_sequence"][str(s)]
    p = pd.read_csv(f"runs/nudt/TEST_FROZEN/n{s}/port/all_track_points.csv")
    p = p[p.point_type == "local_detection"] if len(p) else p
    c = pd.read_csv(f"runs/nudt/TEST_FROZEN/n{s}/comparison.csv").iloc[0]
    near = far = 0
    for i in range(1, 101):
        pr = cv2.imread(f"runs/nudt/TEST_FROZEN/_pred/Sequence{s}/{i:05d}.png", 0) > 0
        if not pr.any(): continue
        cm = cv2.imread(f"data/nudt/Sequence{s}/masks_centroid/{i:05d}.png", 0) > 0
        win = np.zeros_like(pr)
        for y, x in zip(*np.nonzero(cm)):
            win[max(0, y-4):y+5, max(0, x-4):x+5] = True
        fp = pr & ~win
        n, lab = cv2.connectedComponents(pr.astype(np.uint8), connectivity=8)
        tl = set(np.unique(lab[win & pr])) - {0}
        nm = np.isin(lab, list(tl))
        near += int((fp & nm).sum()); far += int((fp & ~nm).sum())
    g = "SNR<=3" if s in NS.LOW_SNR3 else "SNR>3"
    print(f"{s}|{g}|{r['targets']}|{r['true']}|{100*r['true']/r['targets']:.2f}|{r['false_px']}|{r['pixels']}|{1e5*r['false_px']/r['pixels']:.2f}|{p.track_id.nunique() if len(p) else 0}|{len(p)}|{near}|{far}|{sec['n'+str(s)]}|{c.get('tracking_seconds')}")
print("batch", {k: bt[k] for k in ("wall_seconds", "cpu_seconds_sum", "n", "failed")})
for k in ("pooled", "snr_le3"):
    print(k, ev[k])
