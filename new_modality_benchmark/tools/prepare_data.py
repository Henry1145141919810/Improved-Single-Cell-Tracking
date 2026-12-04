"""N2 / I2: adapt the sequences and derive the training-only first scale guesses.

NUDT: 20 tuning (training) + 20 test sequences -> data/adapted/nudt/n<seq>.
ISBI: 12 low-density challenge sequences -> data/adapted/isbi/<ves|rec|mic><snr>; the 3 Zenodo SNR-7 training
realisations -> data/adapted/isbi_train/<ves|rec|mic>7tr. ISBI c is set on the training realisations.
Also: Zenodo-vs-challenge independence check (GT point sets at the same t).
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import adapter as A
from isbi_rebuild import load_gt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"
NUDT_TEST = [47, 56, 59, 76, 92, 101, 105, 119, 85, 86, 87, 88, 89, 90, 91, 93, 94, 95, 96, 97]
SC = {"VESICLE": "ves", "RECEPTOR": "rec", "MICROTUBULE": "mic"}


def gt_steps(tracks):
    st = []
    for tr in tracks:
        tr = sorted(tr)
        for (t0, x0, y0), (t1, x1, y1) in zip(tr, tr[1:]):
            if t1 == t0 + 1:
                st.append(math.hypot(x1 - x0, y1 - y0))
    return np.array(st)


def nudt():
    ts = json.loads((RES / "nudt_train_stats.json").read_text())
    c, tuning = ts["c"], ts["tuning_sequences"]
    metas = {}
    for s in tuning + NUDT_TEST:
        fr = A.load_nudt(DATA / "nudt", s)
        metas[s] = A.adapt(fr, DATA / "adapted" / "nudt" / f"n{s}", f"n{s}", "temporal", c,
                           extra_meta={"dataset": "NUDT-MIRSDT", "sequence": s, "split": "tuning" if s in tuning else "test"})
    areas, tracks = [], []
    for s in tuning:
        tr = []
        for i in range(1, 101):
            mk = cv2.imread(str(DATA / "nudt" / f"Sequence{s}/masks/{i:05d}.png"), 0) > 0
            cm = cv2.imread(str(DATA / "nudt" / f"Sequence{s}/masks_centroid/{i:05d}.png"), 0) > 0
            if mk.any():
                areas.append(int(mk.sum()))
            if cm.any():
                ys, xs = np.nonzero(cm)
                tr.append((i - 1, float(xs.mean()), float(ys.mean())))
        tracks.append(tr)
    st = gt_steps(tracks)
    a0 = 0.43 * float(np.median(areas))
    peak_raw = ts["peak_sigma_median"] * c
    guess = {"A0": a0, "L": math.sqrt(a0), "B0": 26.0 * peak_raw / 20.0, "v0": float(np.median(st)),
             "v0_p95": float(np.percentile(st, 95)), "source": "tuning-subset GT: A0 = 0.43 x median mask area; "
             "B0 = 26 x median target peak (adapted grey) / 20; v0 from GT centroid steps"}
    sat = max(m["saturated_px_frac_doubled"] for m in metas.values())
    return {"c": c, "first_guess": guess, "max_saturated_frac": sat, "n_adapted": len(metas)}


def isbi():
    tr_names = {sc: f"{sc} snr 7 density low" for sc in SC}
    pk, areas, steps = [], [], []
    for sc, name in tr_names.items():
        fr = A.load_zenodo(DATA / "zenodo_train", name)
        r = A.residuals(fr, "temporal")
        sig = max(A.clipped_std(r), A.SIGMA_FLOOR)
        gt = load_gt(DATA / "zenodo_train" / "gt" / f"{name}.xml")
        for t, pts in gt.items():
            for x, y in pts:
                xi, yi = int(round(x)), int(round(y))
                if 3 <= xi < 509 and 3 <= yi < 509:
                    w = r[t, yi - 3:yi + 4, xi - 3:xi + 4]
                    p = float(r[t, yi - 1:yi + 2, xi - 1:xi + 2].max())
                    pk.append(p / sig)
                    n, lab = cv2.connectedComponents((w >= 0.5 * p).astype(np.uint8), connectivity=8)
                    areas.append(int((lab == lab[3, 3]).sum()) if lab[3, 3] else int((w >= 0.5 * p).sum()))
        txt = (DATA / "zenodo_train" / "gt" / f"{name}.xml").read_text(encoding="utf-8")
        import re
        tracks = [[(int(t), float(x), float(y)) for t, x, y in re.findall(r'<detection t="(\d+)" x="([^"]+)" y="([^"]+)"', b)]
                  for b in re.findall(r"<particle>(.*?)</particle>", txt, flags=re.S)]
        steps.append(gt_steps(tracks))
    pk = np.array(pk)
    c = min(20.0 / float(np.median(pk)), 120.0 / float(np.percentile(pk, 99)))
    metas = {}
    for sc, name in tr_names.items():
        fr = A.load_zenodo(DATA / "zenodo_train", name)
        code = f"{SC[sc]}7tr"
        metas[code] = A.adapt(fr, DATA / "adapted" / "isbi_train" / code, code, "temporal", c,
                              extra_meta={"dataset": "ISBI2012", "sequence": name, "split": "tuning"})
    for sc in SC:
        for snr in (1, 2, 4, 7):
            name = f"{sc} snr {snr} density low"
            fr = A.load_isbi_rebuilt(DATA / "isbi_raw", name)
            code = f"{SC[sc]}{snr}"
            metas[code] = A.adapt(fr, DATA / "adapted" / "isbi" / code, code, "temporal", c,
                                  extra_meta={"dataset": "ISBI2012", "sequence": name, "split": "test"})
    st = np.concatenate(steps)
    a0 = float(np.median(areas))
    guess = {"A0": a0, "L": math.sqrt(a0), "B0": 26.0 * float(np.median(pk)) * c / 20.0, "v0": float(np.median(st)),
             "v0_p95": float(np.percentile(st, 95)), "source": "Zenodo SNR-7 training GT: A0 = median half-max area; "
             "B0 = 26 x median peak (adapted grey) / 20; v0 from GT steps"}
    # independence: fraction of Zenodo GT points (same t) that coincide with challenge GT points
    indep = {}
    for sc, name in tr_names.items():
        z = load_gt(DATA / "zenodo_train" / "gt" / f"{name}.xml")
        for snr in (1, 2, 4, 7):
            g = load_gt(DATA / "isbi_gt" / f"{sc} snr {snr} density low.xml")
            hit = tot = 0
            for t, pts in z.items():
                if t in g:
                    d, _ = cKDTree(g[t]).query(pts)
                    hit += int((d < 0.01).sum()); tot += len(pts)
            indep[f"{sc} snr{snr}"] = hit / max(tot, 1)
        imz = A.load_zenodo(DATA / "zenodo_train", name).astype(np.float32)
        imc = A.load_isbi_rebuilt(DATA / "isbi_raw", f"{sc} snr 7 density low").astype(np.float32)
        indep[f"{sc} image corr (snr7, same t)"] = float(np.corrcoef(imz.ravel(), imc.ravel())[0, 1])
    sat = max(m["saturated_px_frac_doubled"] for m in metas.values())
    return {"c": c, "peak_sigma_median": float(np.median(pk)), "peak_sigma_p99": float(np.percentile(pk, 99)),
            "first_guess": guess, "independence_coincident_point_fraction": indep, "max_saturated_frac": sat,
            "sigma_per_sequence": {k: round(v["sigma_used"], 3) for k, v in metas.items()}}


if __name__ == "__main__":
    out = {"nudt": nudt(), "isbi": isbi()}
    (RES / "prepare_data.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
