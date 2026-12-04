"""Post-hoc diagnostics (not results): NUDT export footprint sensitivity; MICROTUBULE along-motion offset."""
import json, re, sys
from pathlib import Path
import numpy as np, cv2, pandas as pd
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).parent))
import nudt_score as NS
from isbi_rebuild import load_gt
ROOT = Path(__file__).resolve().parents[1]
out = {}
# 1. NUDT: 3x3 square per exported tracker point instead of the threshold component
pred = ROOT / "runs/nudt_diag_3x3/_pred"
for s in NS.TEST_ALL:
    p = pd.read_csv(ROOT / f"runs/nudt/TEST_FROZEN/n{s}/port/all_track_points.csv")
    p = p[p.point_type == "local_detection"] if len(p) else p
    d = pred / f"Sequence{s}"; d.mkdir(parents=True, exist_ok=True)
    shape = cv2.imread(str(ROOT / f"data/nudt/Sequence{s}/masks_centroid/00001.png"), 0).shape
    by = {int(f): g[["x", "y"]].to_numpy(float) for f, g in p.groupby("frame")} if len(p) else {}
    for i in range(100):
        m = np.zeros(shape, np.uint8)
        for x, y in by.get(i, []):
            xi, yi = int(round(x)), int(round(y))
            m[max(0, yi - 1):yi + 2, max(0, xi - 1):xi + 2] = 255
        cv2.imwrite(str(d / f"{i + 1:05d}.png"), m)
per = NS.score_sequences(ROOT / "data/nudt", pred, NS.TEST_ALL)
out["nudt_3x3_footprint"] = {"all": NS.pool(per, NS.TEST_ALL), "snr_le3": NS.pool(per, NS.LOW_SNR3)}
# 2. MICROTUBULE along-motion offset (detection minus GT, projected on GT direction of motion)
for code, name in (("mic7", "MICROTUBULE snr 7 density low"), ("ves7", "VESICLE snr 7 density low"), ("rec7", "RECEPTOR snr 7 density low")):
    txt = (ROOT / f"data/isbi_gt/{name}.xml").read_text(encoding="utf-8")
    gt_rows = []
    for k, b in enumerate(re.findall(r"<particle>(.*?)</particle>", txt, flags=re.S)):
        tr = sorted((int(t), float(x), float(y)) for t, x, y in re.findall(r'<detection t="(\d+)" x="([^"]+)" y="([^"]+)"', b))
        for j, (t, x, y) in enumerate(tr):
            if 0 < j < len(tr) - 1 and tr[j + 1][0] - tr[j - 1][0] == 2:
                vx, vy = (tr[j + 1][1] - tr[j - 1][1]) / 2, (tr[j + 1][2] - tr[j - 1][2]) / 2
                gt_rows.append((t, x, y, vx, vy))
    g = pd.DataFrame(gt_rows, columns=["t", "x", "y", "vx", "vy"])
    p = pd.read_csv(ROOT / f"runs/isbi/TEST_FROZEN/{code}/port/all_track_points.csv")
    along = []
    for t, gg in g.groupby("t"):
        q = p[p.frame == t][["x", "y"]].to_numpy(float)
        if not len(q): continue
        d, j = cKDTree(q).query(gg[["x", "y"]].to_numpy(float))
        m = d <= 3.0
        sp = np.hypot(gg.vx, gg.vy).to_numpy()
        ok = m & (sp > 0.5)
        dx = q[j[ok], 0] - gg.x.to_numpy()[ok]; dy = q[j[ok], 1] - gg.y.to_numpy()[ok]
        along += list((dx * gg.vx.to_numpy()[ok] + dy * gg.vy.to_numpy()[ok]) / sp[ok])
    a = np.array(along)
    out[f"{code}_along_motion_offset_px"] = {"median": float(np.median(a)), "mean": float(a.mean()), "n": int(len(a))}
(ROOT / "results/posthoc_diagnostics.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
print(json.dumps({k: (v if "nudt" not in k else {kk: {x: v[kk][x] for x in ("Pd_x1e2", "Fa_x1e5")} for kk in v}) for k, v in out.items()}, indent=1, default=float))
