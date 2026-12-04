"""Score tracking runs for the ML-baseline tables (design/06_ML_baseline_plan.md, sections 3-4).

Usage: score_arms.py [name=path[@tol] ...] [--match] [--links] [--out results.json] [--claims claims.csv]
  path   run folder (all_track_points.csv[.gz]) or a points CSV with frame, track_id, x, y [, point_type]
  tol    gold / ghost lookup tolerance in px (default 1.5)
  --match  one-to-one matching of each arm's points to t2_final's points (Hungarian, 8 px gate)
  --links  dt=1 link agreement with t2_final for arms built on t2_final's own points
With no runs given, scores t2_final and t4_reversal (acceptance test against the plan's tables).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gold_score as gs  # noqa: E402

T = 2067
MIN_PTS = 6
DROP_CLAIMS = {"R3B_B10"}
STRATA = [(-10**9, 1, "gap<=1"), (2, 4, "gap 2-4"), (5, 30, "gap 5-30"), (31, 10**9, "gap>30")]
GAP_RULES = (1, 4, 31, 46)
DEFAULT = {"t2_final": ROOT / "design/local_runs/round3/t2_final_record",
           "t4_reversal": ROOT / "design/local_runs/round4/t4_reversal"}
REF = ROOT / "design/local_runs/round3/t2_final_record"


def load(path):
    p = Path(path)
    if p.is_dir():
        p = next(q for q in (p / "all_track_points.csv", p / "all_track_points.csv.gz") if q.exists())
    d = pd.read_csv(p)
    if "point_type" in d.columns:
        d = d[d.point_type == gs.REAL]
    d = d[["frame", "track_id", "x", "y"]].copy()
    blank = d.track_id.isna()
    if blank.any():
        start = int(np.nanmax(d.track_id.to_numpy(float))) + 1 if (~blank).any() else 0
        d.loc[blank, "track_id"] = np.arange(start, start + int(blank.sum()))
    d["frame"] = d.frame.astype(int)
    d["track_id"] = d.track_id.astype(np.int64)
    d["point_type"] = gs.REAL
    return d.sort_values(["track_id", "frame"]).reset_index(drop=True)


def structure(d):
    n = d.groupby("track_id").size()
    keep = n[n >= MIN_PTS].index
    r = d[d.track_id.isin(keep)]
    g = r.groupby("track_id")["frame"]
    span = g.max() - g.min() + 1
    step = np.hypot(d.groupby("track_id").x.diff(), d.groupby("track_id").y.diff()) / d.groupby("track_id").frame.diff()
    return {
        "tracks_all": int(len(n)),
        "tracks": int(len(keep)),
        "mean_span": round(float(span.mean()), 1) if len(span) else 0.0,
        "median_span": float(span.median()) if len(span) else 0.0,
        "longest": int(span.max()) if len(span) else 0,
        "ge400": int((span >= 400).sum()),
        "ge60": int((span >= 0.6 * T).sum()),
        "ge80": int((span >= 0.8 * T).sum()),
        "ge90": int((span >= 0.9 * T).sum()),
        "cells_per_frame": round(len(r) / T, 1),
        "points": int(len(d)),
        "jumps_gt25": int((step > 25).sum()),
    }


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - h) / den, 2), round((c + h) / den, 2)]


def gold(d, tol, links, ghosts):
    gs.TOL = tol
    idx = gs.index(d)
    L = gs.score_links(links, idx).merge(links[["gold_id", "gap"]], on="gold_id")
    G = gs.score_ghosts(ghosts, idx)
    out = {"tol": tol}
    for lab in ("same", "diff"):
        s = L[L.label == lab].result
        right, bad, na = int((s == "right").sum()), int(s.isin(["missed", "wrong"]).sum()), int((s == "n/a").sum())
        out[f"{lab}_right"], out[f"{lab}_scored"], out[f"{lab}_na"] = right, right + bad, na
        out[f"{lab}_wilson"] = wilson(right, right + bad)
    rs = out["same_right"] / out["same_scored"] if out["same_scored"] else float("nan")
    rd = out["diff_right"] / out["diff_scored"] if out["diff_scored"] else float("nan")
    out["ba"] = round(0.5 * (rs + rd), 3) if out["diff_scored"] >= 10 else None
    n_same = out["same_scored"] + out["same_na"]
    n_diff = out["diff_scored"] + out["diff_na"]
    out["ba_na_unlinked"] = round(0.5 * (out["same_right"] / n_same + (out["diff_right"] + out["diff_na"]) / n_diff), 3)
    sc = L[L.result != "n/a"]
    ok_s = (sc[sc.label == "same"].result == "right").to_numpy()
    ok_d = (sc[sc.label == "diff"].result == "right").to_numpy()
    if out["ba"] is not None and len(ok_s):
        rng = np.random.default_rng(0)
        bs = 0.5 * (rng.choice(ok_s, (20000, len(ok_s))).mean(1) + rng.choice(ok_d, (20000, len(ok_d))).mean(1))
        out["ba_boot95"] = [round(float(v), 2) for v in np.percentile(bs, [2.5, 97.5])]
    strata = {}
    for lo, hi, name in STRATA:
        m = L[(L.gap >= lo) & (L.gap <= hi)]
        cell = {}
        for lab in ("diff", "same"):
            s = m[m.label == lab].result
            cell[lab] = f"{int((s == 'right').sum())}/{int(s.isin(['right', 'missed', 'wrong']).sum())}"
        strata[name] = cell
    out["strata"] = strata
    for lab, key in (("noise", "ghost_noise_removed"), ("real", "ghost_real_kept")):
        s = G[G.label == lab].result
        out[key] = f"{int((s == 'right').sum())}/{int((s != 'n/a').sum())}"
        out[key + "_na"] = int((s == "n/a").sum())
    return out, L


def gap_rules(links):
    lab = links.label.to_numpy()
    res = {}
    for w in list(GAP_RULES) + list(range(0, 91)):
        link = (links.gap <= w).to_numpy()
        res[w] = round(0.5 * ((link & (lab == "same")).sum() / (lab == "same").sum()
                              + (~link & (lab == "diff")).sum() / (lab == "diff").sum()), 3)
    best = max(range(0, 91), key=lambda w: res[w])
    return {"rules": {f"gap<={w}": res[w] for w in GAP_RULES},
            "range": [min(res[w] for w in range(0, 91)), res[best]], "best_w": best}


def sign_test(La, Lb):
    a = La.set_index("gold_id")
    b = Lb.set_index("gold_id").loc[a.index]
    both = (a.result != "n/a") & (b.result != "n/a")
    ra, rb = a.result[both] == "right", b.result[both] == "right"
    n_a, n_b = int((ra & ~rb).sum()), int((~ra & rb).sum())
    p = binomtest(n_b, n_a + n_b, 0.5).pvalue if n_a + n_b else 1.0
    out = {"claims_both_scored": int(both.sum()), "ref_only_right": n_a, "arm_only_right": n_b, "p": round(float(p), 4)}
    for lab in ("same", "diff"):
        m = a.label[both] == lab
        x, y = int((ra & ~rb & m).sum()), int((~ra & rb & m).sum())
        out[lab] = {"scored_by_both": int(m.sum()), "ref_only_right": x, "arm_only_right": y,
                    "p": round(float(binomtest(y, x + y, 0.5).pvalue), 4) if x + y else 1.0}
    return out


def match_to_ref(d, ref, gate=8.0, shifts=(-1, 0, 1)):
    fa = {f: g[["x", "y"]].to_numpy(float) for f, g in d.groupby("frame")}
    fr = {f: g[["x", "y"]].to_numpy(float) for f, g in ref.groupby("frame")}
    out = {}
    for s in shifts:
        hit4 = hit6 = 0
        dxs, dys = [], []
        for f, R in fr.items():
            A = fa.get(f + s)
            if A is None or not len(A):
                continue
            D = np.hypot(R[:, None, 0] - A[None, :, 0], R[:, None, 1] - A[None, :, 1])
            C = np.where(D <= gate, D, 1e6)
            i, j = linear_sum_assignment(C)
            ok = C[i, j] <= gate
            dist = D[i[ok], j[ok]]
            hit4 += int((dist <= 4).sum())
            hit6 += int((dist <= 6).sum())
            if s == 0:
                dxs.append(A[j[ok], 0] - R[i[ok], 0])
                dys.append(A[j[ok], 1] - R[i[ok], 1])
        n_ref, n_arm = len(ref), len(d)
        out[f"shift{s:+d}"] = {"recall4": round(hit4 / n_ref, 3), "precision4": round(hit4 / n_arm, 3),
                               "recall6": round(hit6 / n_ref, 3), "precision6": round(hit6 / n_arm, 3)}
        if s == 0:
            dx, dy = np.concatenate(dxs), np.concatenate(dys)
            out["median_dx"], out["median_dy"] = round(float(np.median(dx)), 2), round(float(np.median(dy)), 2)
            out["median_offset"] = round(float(np.median(np.hypot(dx, dy))), 2)
    return out


def dt1_links(d):
    key = list(zip(d.frame, np.round(d.x, 3), np.round(d.y, 3)))
    k = pd.Series(key, index=d.index)
    s = d.sort_values(["track_id", "frame"])
    nf = s.groupby("track_id").frame.shift(-1)
    ni = pd.Series(s.index, index=s.index).groupby(s.track_id.to_numpy()).shift(-1)
    return {(k[i], k[int(ni[i])]) for i in s.index[(nf - s.frame) == 1]}


def link_agreement(d, ref):
    P, R = dt1_links(d), dt1_links(ref)
    succ = {a: b for a, b in R}
    pred = {b: a for a, b in R}
    shared = P & R
    contra = sum(1 for a, b in P - R if (a in succ and succ[a] != b) or (b in pred and pred[b] != a))
    return {"ref_dt1_links": len(R), "arm_dt1_links": len(P), "shared": len(shared),
            "shared_frac_of_ref": round(len(shared) / len(R), 4), "contradicting": contra}


def main():
    argv = sys.argv[1:]
    flag = lambda f: f in argv  # noqa: E731
    opt = lambda f: argv[argv.index(f) + 1] if f in argv else None  # noqa: E731
    skip = {opt("--out"), opt("--claims")}
    specs = [a for a in argv if not a.startswith("--") and a not in skip]
    runs = {}
    for sp in specs:
        name, rest = sp.split("=", 1)
        path, tol = (rest.rsplit("@", 1) + [None])[:2] if "@" in rest else (rest, None)
        runs[name] = (path, float(tol) if tol else 1.5)
    if not runs:
        runs = {k: (str(v), 1.5) for k, v in DEFAULT.items()}
    links = pd.read_csv(ROOT / "design/gold/gold_links.csv", encoding="utf-8-sig")
    links = links[~links.gold_id.isin(DROP_CLAIMS)].reset_index(drop=True)
    links["gap"] = links.b_frame - links.a_frame
    ghosts = pd.read_csv(ROOT / "design/gold/gold_ghosts.csv", encoding="utf-8-sig")
    ref = load(REF)
    _, L_ref = gold(ref, 1.5, links, ghosts)
    result = {"gap_rules": gap_rules(links), "arms": {}}
    claims = []
    for name, (path, tol) in runs.items():
        d = load(path)
        r = {"path": str(path), **structure(d)}
        r["gold"], L = gold(d, tol, links, ghosts)
        if tol > 1.5:
            r["gold_na_at"] = {t: {k: v for k, v in gold(d, t, links, ghosts)[0].items() if k.endswith("_na")} for t in (4.0, 6.0)}
        r["sign_test_vs_t2_final"] = sign_test(L_ref, L)
        if flag("--match"):
            r["match_to_t2_final"] = match_to_ref(d, ref)
        if flag("--links"):
            r["dt1_links_vs_t2_final"] = link_agreement(d, ref)
        result["arms"][name] = r
        claims.append(L.assign(arm=name))
    print(json.dumps(result, indent=1, default=str))
    if opt("--out"):
        Path(opt("--out")).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    if opt("--claims"):
        pd.concat(claims).to_csv(opt("--claims"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
