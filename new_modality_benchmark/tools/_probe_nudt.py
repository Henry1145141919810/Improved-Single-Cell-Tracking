import sys
from pathlib import Path
import numpy as np, cv2
from scipy import ndimage
D = Path("data/nudt")
tests = {47,56,59,76,92,101,105,119,85,86,87,88,89,90,91,93,94,95,96,97}
train = sorted({int(l.split("/")[0][8:]) for l in open("data/dtum_ref/train.txt")})
def clipped_std(r):
    r = r.ravel(); m = np.median(r); s = r.std()
    for _ in range(5):
        k = np.abs(r - m) < 3 * s; m = r[k].mean(); s = r[k].std()
    return s
rows = []
for s in train:
    fr = np.stack([cv2.imread(str(D/f"Sequence{s}/images/{i:05d}.png"), 0) for i in range(1, 101)]).astype(np.float32)
    gt = np.stack([cv2.imread(str(D/f"Sequence{s}/masks_centroid/{i:05d}.png"), 0) for i in range(1, 101)]) > 0
    mk = np.stack([cv2.imread(str(D/f"Sequence{s}/masks/{i:05d}.png"), 0) for i in range(1, 101)]) > 0
    bg_t = np.median(fr, 0)
    r_t = fr - bg_t
    r_s = fr - np.stack([cv2.medianBlur(f.astype(np.uint8), 15).astype(np.float32) for f in fr])
    st, ss = clipped_std(r_t), clipped_std(r_s)
    pk_t, pk_s = [], []
    for i in range(100):
        if gt[i].any():
            ys, xs = np.nonzero(gt[i]); y, x = int(ys.mean()), int(xs.mean())
            pk_t.append(r_t[i, max(0,y-1):y+2, max(0,x-1):x+2].max()); pk_s.append(r_s[i, max(0,y-1):y+2, max(0,x-1):x+2].max())
    area = np.median([m.sum() for m in mk if m.any()]) if mk.any() else np.nan
    ngt = int(sum(g.any() for g in gt))
    # frame-to-frame global motion proxy: mean abs diff of consecutive frames
    mad = float(np.mean(np.abs(np.diff(fr, axis=0))))
    rows.append((s, fr.shape[1:], ngt, area, st, ss, np.median(pk_t)/st if pk_t else np.nan, np.median(pk_s)/ss if pk_s else np.nan, mad))
print("seq shape ngt area sig_t sig_s pk_t/sig pk_s/sig frame_absdiff")
for r in rows:
    print(r[0], r[1], r[2], round(float(r[3]),1), round(float(r[4]),2), round(float(r[5]),2), round(float(r[6]),1), round(float(r[7]),1), round(r[8],2))
