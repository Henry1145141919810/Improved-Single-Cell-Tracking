"""Evaluate a batch run: export, score, coverage gate (GT targets with an output point within 2 px), pooled scales."""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "src"))
import exporters as E
import isbi_score as S
import nudt_score as NS
from isbi_rebuild import load_gt
from scene_scale import estimate

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SCEN = {"ves": "VESICLE", "rec": "RECEPTOR", "mic": "MICROTUBULE"}


def pooled_scale(batch_root, codes):
    parts, off = [], 0
    for c in codes:
        f = Path(batch_root) / c / "port" / "online_points.csv.gz"
        if not f.exists():
            continue
        p = pd.read_csv(f)
        if p.empty:
            continue
        p = p.copy()
        p["track_id"] = p["track_id"] + off
        off = int(p["track_id"].max()) + 1
        parts.append(p)
    if not parts:
        return {"A0": float("nan")}
    return estimate(pd.concat(parts, ignore_index=True))


def nudt_eval(batch_root, seqs, detector_json, pred_root=None, coverage=True):
    det = json.loads(Path(detector_json).read_text())["detector"]
    batch_root = Path(batch_root)
    pred_root = Path(pred_root or batch_root / "_pred")
    cov_hit = cov_tot = 0
    n_px = 0
    for s in seqs:
        code = f"n{s}"
        pts = E.observed_points(batch_root / code / "port")
        n_px += E.write_nudt(pts, DATA / "adapted" / "nudt" / code, code, s, det["candidate_intensity"], pred_root)
        if coverage:
            by_f = {int(f): g[["x", "y"]].to_numpy(float) for f, g in pts.groupby("frame")} if len(pts) else {}
            for i in range(1, 101):
                cm = cv2.imread(str(DATA / "nudt" / f"Sequence{s}/masks_centroid/{i:05d}.png"), 0) > 0
                if cm.any():
                    n, lab = cv2.connectedComponents(cm.astype(np.uint8), connectivity=8)
                    for c in range(1, n):
                        ys, xs = np.nonzero(lab == c)
                        cov_tot += 1
                        q = by_f.get(i - 1)
                        if q is not None and len(q) and np.hypot(q[:, 0] - xs.mean(), q[:, 1] - ys.mean()).min() <= 2.0:
                            cov_hit += 1
    per = NS.score_sequences(DATA / "nudt", pred_root, seqs)
    out = {"pooled": NS.pool(per, seqs), "per_sequence": per, "exported_px": n_px}
    if set(seqs) == set(NS.TEST_ALL):
        out["snr_le3"] = NS.pool(per, NS.LOW_SNR3)
    if coverage:
        out["coverage_2px"] = cov_hit / max(cov_tot, 1)
        out["coverage_counts"] = [cov_hit, cov_tot]
    return out


def isbi_gt_path(code):
    sc, snr = SCEN[code[:3]], code[3:]
    if snr.endswith("tr"):
        return DATA / "zenodo_train" / "gt" / f"{sc} snr 7 density low.xml", sc, 7
    return DATA / "isbi_gt" / f"{sc} snr {snr} density low.xml", sc, int(snr)


def isbi_eval(batch_root, codes, coverage=True):
    batch_root = Path(batch_root)
    res = {}
    offs = []
    for code in codes:
        gt_xml, sc, snr = isbi_gt_path(code)
        pts = E.observed_points(batch_root / code / "port")
        xml = batch_root / code / f"{code}_result.xml"
        n_tr = E.write_isbi(pts, xml, sc, snr)
        r = S.run_jar(gt_xml, xml)
        r["n_written_tracks"] = n_tr
        if coverage:
            gt = load_gt(gt_xml)
            by_f = {int(f): g[["x", "y"]].to_numpy(float) for f, g in pts.groupby("frame")} if len(pts) else {}
            hit = tot = 0
            for t, g in gt.items():
                tot += len(g)
                q = by_f.get(t)
                if q is not None and len(q):
                    d, j = cKDTree(q).query(g)
                    hit += int((d <= 2.0).sum())
                    m = d <= 2.0
                    offs.append(q[j[m]] - g[m])
            r["coverage_2px"] = hit / max(tot, 1)
        res[code] = r
    keys = ["alpha", "beta", "JSC", "JSC_theta"]
    mean = {k: float(np.mean([res[c][k] for c in codes])) for k in keys}
    out = {"per_sequence": res, "mean": mean}
    if offs:
        o = np.concatenate(offs)
        out["median_offset_dx_dy"] = [float(np.median(o[:, 0])), float(np.median(o[:, 1]))]
    if coverage:
        out["coverage_2px_mean"] = float(np.mean([res[c]["coverage_2px"] for c in codes]))
    return out
