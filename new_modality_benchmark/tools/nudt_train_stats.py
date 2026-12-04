"""NUDT training-only statistics: per-sequence GT stats, tuning-subset choice (fixed rule), adapter gain constant c,
centroid alignment. Uses the 80 training sequences only."""
import json, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent))
import adapter as A
D = Path(__file__).resolve().parents[1] / "data" / "nudt"
train = sorted({int(l.split("/")[0][8:]) for l in open(D.parent / "dtum_ref" / "train.txt")})
assert len(train) == 80
stats = {}
peaks_sig, offs = [], []
for s in train:
    fr = A.load_nudt(D, s)
    r = A.residuals(fr, "temporal")
    sig = max(A.clipped_std(r), A.SIGMA_FLOOR)
    gt = np.stack([cv2.imread(str(D / f"Sequence{s}/masks_centroid/{i:05d}.png"), 0) for i in range(1, 101)]) > 0
    mk = np.stack([cv2.imread(str(D / f"Sequence{s}/masks/{i:05d}.png"), 0) for i in range(1, 101)]) > 0
    areas = [int(m.sum()) for m in mk if m.any()]
    pk = []
    for i in range(100):
        if gt[i].any():
            ys, xs = np.nonzero(gt[i]); y, x = ys.mean(), xs.mean(); yi, xi = int(round(y)), int(round(x))
            w = r[i, max(0, yi - 1):yi + 2, max(0, xi - 1):xi + 2]
            pk.append(float(w.max()) / sig)
            w5 = np.clip(r[i, max(0, yi - 2):yi + 3, max(0, xi - 2):xi + 3], 0, None)
            if w5.sum() > 0 and w5.shape == (5, 5):
                yy, xx = np.mgrid[-2:3, -2:3]
                offs.append(((w5 * xx).sum() / w5.sum() + xi - x, (w5 * yy).sum() / w5.sum() + yi - y))
    peaks_sig += pk
    stats[s] = dict(n_gt_frames=int(gt.any((1, 2)).sum()), median_mask_area=float(np.median(areas)) if areas else None,
                    sigma_used=sig, median_peak_sigma=float(np.median(pk)) if pk else None)
hard = [s for s in train if stats[s]["n_gt_frames"] < 100 or (stats[s]["median_mask_area"] or 0) <= 23]
rest = [s for s in train if s not in hard]
pick_h = [hard[int(round(i))] for i in np.linspace(0, len(hard) - 1, 7)]
pick_r = [rest[int(round(i))] for i in np.linspace(0, len(rest) - 1, 13)]
tuning = sorted(pick_h + pick_r)
pk = np.array(peaks_sig)
c = min(20.0 / float(np.median(pk)), 120.0 / float(np.percentile(pk, 99)))
offs = np.array(offs)
res = dict(tuning_sequences=tuning, hard_like=hard, hard_like_picked=sorted(pick_h),
           rule="hard-like = GT in fewer than 100 frames or median mask area <= 23 px; 7 hard-like + 13 others, evenly spaced by sequence number",
           peak_sigma_median=float(np.median(pk)), peak_sigma_p99=float(np.percentile(pk, 99)), c=c,
           c_rule="c = min(20 / median target peak (sigma units), 120 / p99 target peak), temporal background",
           centroid_offset_median_dx=float(np.median(offs[:, 0])), centroid_offset_median_dy=float(np.median(offs[:, 1])),
           per_sequence=stats)
(D.parent.parent / "results" / "nudt_train_stats.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k != "per_sequence"}, indent=1))
