"""Verified numbers for the V7 results, ML and module slides: data/metrics_v7.json and data/metrics_v7.md.

Run from final_demo: .venv/Scripts/python.exe -B scripts/make_metrics_v7.py [--rescore]
--rescore reruns the project scorer (design/analysis/score_arms.py) in the ML env on V7 strong / strict (1.5 and 4 px),
V4 rs69, V5 t2_final and V6 t4_reversal (1.5 and 4 px) into data/score_arms_v7_all.json + data/score_arms_v7_claims.csv.
The arms shared with data/score_arms_v7.json must come out identical (checked).
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEMO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEMO / "scripts"))
import render_lib as R  # noqa: E402

FP = DEMO.parent
H = FP / "ParameciumTracking_Handoff_20261127"
PKG = FP / "草履虫追踪_最终主线交付包_20261202/草履虫追踪_最终主线交付包_20261202"
RES = PKG / "03_核心数据结果"
ML_ENV = FP / "ml_env"
OUT = DEMO / "data"
T = 2067

SCORE_GIVEN = OUT / "score_arms_v7.json"
SCORE_ALL = OUT / "score_arms_v7_all.json"
SCORE_CLAIMS = OUT / "score_arms_v7_claims.csv"
MV = OUT / "metrics_versions.json"
STITCH_V6 = OUT / "stitch_summary_v6.json"

V7_FILES = {"v7_strong": (RES / "strong_25ge90_final.csv.gz", RES / "strong_25ge90_bridges.csv"),
            "v7_strict": (RES / "strict_21ge90_final.csv.gz", RES / "strict_21ge90_bridges.csv")}
ARMS = {
    "v7_strong": (V7_FILES["v7_strong"][0], 1.5), "v7_strict": (V7_FILES["v7_strict"][0], 1.5),
    "v7_strong_4px": (V7_FILES["v7_strong"][0], 4.0), "v7_strict_4px": (V7_FILES["v7_strict"][0], 4.0),
    "t2_final": (H / "design/local_runs/round3/t2_final_record", 1.5),
    "t4_reversal": (H / "design/local_runs/round4/t4_reversal", 1.5),
    "rs69": (H / "baseline/rs69_fix_stitch", 1.5),
    "t2_final_4px": (H / "design/local_runs/round3/t2_final_record", 4.0),
    "t4_reversal_4px": (H / "design/local_runs/round4/t4_reversal", 4.0),
}
LEAD_CSV = RES / "comparison_tier2a.csv"
LEAD_DOC_ROWS = {
    "doc01_line106_r5_v4_baseline": {"tracks": 380, "ge90": 14, "ge80": 16, "ge60": 25, "jumps": 116, "bridges": 0},
    "doc01_line107_layer1_strict": {"tracks": 364, "ge90": 19, "ge80": 24, "ge60": 40, "jumps": 116, "bridges": 0},
    "doc01_line108_layer1_strong": {"tracks": 319, "ge90": 22, "ge80": 26, "ge60": 43, "jumps": 116, "bridges": 0},
    "doc01_line109_final_strict": {"tracks": 336, "ge90": 21, "ge80": 28, "ge60": 45, "jumps": 116, "bridges": 36, "bridge_pts": 912},
    "doc01_line110_final_strong": {"tracks": 299, "ge90": 25, "ge80": 29, "ge60": 46, "jumps": 115, "bridges": 21, "bridge_pts": 747},
}
STAGE_GROUP = dict(R.STAGE_GROUP, offline_dim_bridge="bridge")
GROUP_LABEL = dict(R.GROUP_LABEL, bridge="dim-cell bridging (layer 2)")


def rel(p):
    return str(Path(p).resolve().relative_to(FP.resolve())).replace("\\", "/")


def rescore():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1", TQDM_DISABLE="1")
    py = ML_ENV / ".venv/Scripts/python.exe"
    args = [str(py), "-B", str(H / "design/analysis/score_arms.py")]
    args += [f"{k}={p}@{tol}" for k, (p, tol) in ARMS.items()]
    args += ["--out", str(SCORE_ALL), "--claims", str(SCORE_CLAIMS)]
    subprocess.run(args, check=True, env=env, cwd=str(H), stdout=subprocess.DEVNULL)


def check_given(sall):
    given = json.loads(SCORE_GIVEN.read_text(encoding="utf-8"))
    diffs = {}
    if given["gap_rules"] != sall["gap_rules"]:
        diffs["gap_rules"] = "differs"
    for k, a in given["arms"].items():
        b = sall["arms"][k]
        for kk, v in a.items():
            if kk != "path" and v != b.get(kk):
                diffs[f"{k}.{kk}"] = [v, b.get(kk)]
    return {"file": "data/score_arms_v7.json", "arms": list(given["arms"]), "differences": diffs}


def extras(d):
    g = d.groupby("track_id").frame
    n, lo, hi = g.size(), g.min(), g.max()
    keep = n >= 6
    nk = n[keep]
    return {
        "ge60_points": int((nk >= 0.6 * T).sum()), "ge80_points": int((nk >= 0.8 * T).sum()),
        "ge90_points": int((nk >= 0.9 * T).sum()),
        "tracks_span_all_frames": int(((lo == 0) & (hi == T - 1))[keep].sum()),
        "tracks_point_in_every_frame": int((nk == T).sum()),
    }


def lead_summary(d):
    """The lead's definitions (05_完整源码/src/metrics.py summarize + comparison_tier2a.csv): all tracks, no
    short-track filter; ge_*pct_real = real-point count >= x % of 2,067 (metrics.py itself counts span)."""
    d = d.sort_values(["track_id", "frame"])
    g = d.groupby("track_id")
    span = g.frame.max() - g.frame.min() + 1
    n = g.size()
    step = np.hypot(g.x.diff(), g.y.diff()) / g.frame.diff()
    return {"tracks": int(len(n)), "ge_90pct_real": int((n >= 0.9 * T).sum()), "ge_80pct_real": int((n >= 0.8 * T).sum()),
            "ge_60pct_real": int((n >= 0.6 * T).sum()), "mean_real_span": round(float(span.mean()), 1),
            "median_real_span": float(span.median()), "interior_ends": int((g.frame.max() < T - 1).sum()),
            "jumps_gt_25px_per_frame": int((step > 25).sum()),
            "ge_90pct_span": int((span >= 0.9 * T).sum()), "ge_80pct_span": int((span >= 0.8 * T).sum()),
            "ge_60pct_span": int((span >= 0.6 * T).sum())}


def unbridge(d, br):
    """Layer-1 output rebuilt from the final output: drop the bridge points and cut each final track where a bridge was."""
    d = d.sort_values(["track_id", "frame"]).reset_index(drop=True)
    isb = (d.match_stage == "offline_dim_bridge").to_numpy()
    keep = d[~isb].copy()
    bfr = d[isb].groupby("track_id").frame.apply(lambda s: np.sort(s.to_numpy()))
    prev_f = keep.groupby("track_id").frame.shift(1)
    cut = np.zeros(len(keep), bool)
    for i, (tid, f, pf) in enumerate(zip(keep.track_id.to_numpy(), keep.frame.to_numpy(), prev_f.to_numpy())):
        if tid in bfr.index and not np.isnan(pf):
            b = bfr[tid]
            cut[i] = bool(((b > pf) & (b < f)).any())
    keep["seg"] = pd.Series(cut, index=keep.index).groupby(keep.track_id).cumsum()
    keep["track_id"] = keep.groupby(["track_id", "seg"]).ngroup()
    seg_pts = []
    for tid, t in d.groupby("track_id"):
        b = t.match_stage.to_numpy() == "offline_dim_bridge"
        if b.any():
            runs = np.split(np.arange(len(t)), np.where(np.diff(b.astype(int)) != 0)[0] + 1)
            seg_pts.append((tid, [(bool(b[r[0]]), len(r)) for r in runs]))
    n_check = []
    for tid, runs in seg_pts:
        for j, (isbr, ln) in enumerate(runs):
            if isbr and 0 < j < len(runs) - 1:
                n_check.append((runs[j - 1][1], runs[j + 1][1], ln))
    m = br.copy()
    ok = 0
    for r in m.itertuples():
        if any(a == r.n_src and h == r.n_hits for a, _, h in n_check):
            ok += 1
    return keep, {"cuts": int(cut.sum()), "bridges_whose_src_points_match_n_src": ok, "bridges": int(len(br))}


def binom_p(k, n):
    if n == 0:
        return 1.0
    lo = min(k, n - k)
    return round(min(1.0, 2 * sum(math.comb(n, i) for i in range(lo + 1)) / 2 ** n), 4)


def paired(cl, ref, arm, ref_name, arm_name):
    a = cl[cl.arm == ref].set_index("gold_id")
    b = cl[cl.arm == arm].set_index("gold_id").loc[a.index]
    both = (a.result != "n/a") & (b.result != "n/a")
    ra, rb = a.result[both] == "right", b.result[both] == "right"
    out = {"ref": ref_name, "arm": arm_name, "claims_scored_by_both": int(both.sum())}
    for lab in ("all", "same", "diff"):
        m = both if lab == "all" else both & (a.label == lab)
        x, y = int((ra & ~rb & m[both]).sum()), int((~ra & rb & m[both]).sum())
        out[lab] = {"scored_by_both": int(m.sum()), f"{ref_name}_right_{arm_name}_wrong": x,
                    f"{arm_name}_right_{ref_name}_wrong": y, "both_right": int((ra & rb & m[both]).sum()),
                    "both_wrong": int((~ra & ~rb & m[both]).sum()), "p_two_sided": binom_p(y, x + y),
                    f"{ref_name}_right": int((ra & m[both]).sum()), f"{arm_name}_right": int((rb & m[both]).sum())}
    return out


def gold_cells(g):
    same, diff = f'{g["same_right"]}/{g["same_scored"]}', f'{g["diff_right"]}/{g["diff_scored"]}'
    right = g["same_right"] + g["diff_right"]
    scored = g["same_scored"] + g["diff_scored"]
    wrong_joins = g["diff_scored"] - g["diff_right"]
    raw_ba = round(0.5 * (g["same_right"] / g["same_scored"] + g["diff_right"] / g["diff_scored"]), 3)
    nr, rk = (int(s.split("/")[0]) for s in (g["ghost_noise_removed"], g["ghost_real_kept"]))
    return {"gold_same": same, "gold_diff": diff, "identity": f"{right}/{scored}", "wrong_joins": f"{wrong_joins}/{g['diff_scored']}",
            "gold_ba": g["ba"], "gold_ba_raw_if_computed": raw_ba, "gold_ba_na_as_unlinked": g["ba_na_unlinked"],
            "gold_ba_boot95": g.get("ba_boot95"), "gold_na": g["same_na"] + g["diff_na"],
            "gold_same_na": g["same_na"], "gold_diff_na": g["diff_na"],
            "ghosts": f'{g["ghost_noise_removed"]} / {g["ghost_real_kept"]}', "ghost_noise_removed": g["ghost_noise_removed"],
            "ghost_real_kept": g["ghost_real_kept"], "ghost_right": f"{nr + rk}/33", "gold_tol_px": g["tol"],
            "gold_strata": g["strata"]}


def version_rows(mv, sall, v7pts):
    md = mv["midterm"]
    fj, v1, u = md["fiji_v1_table_ge6"]["Fiji/TrackMate"], md["fiji_v1_table_ge6"]["V1"], md["unified_6_4_ge5"]
    dash = None
    rows = {}
    for key, src, filt in (("Fiji", fj, ">= 6 pts"), ("V1", v1, ">= 6 pts"), ("V2", u["V2"], ">= 5 pts"), ("V3", u["V3"], "none stated")):
        rows[key] = {"label": {"Fiji": "Fiji / TrackMate", "V1": "V1", "V2": "V2", "V3": "V3 (build V70)"}[key],
                     "source": "midterm_report_en_v2.tex via data/metrics_versions.json", "short_track_filter": filt,
                     "tracks_ge6": src["tracks"], "mean_span": src["mean_span"], "median_span": src["median_span"],
                     "longest": src["longest"], "ge400": src["ge400"], "ge60_span": src["ge60"], "ge80_span": dash, "ge90_span": dash,
                     "ge60_points": dash, "ge80_points": dash, "ge90_points": dash,
                     "jumps_gt25": None if key == "Fiji" else (u["V1"]["jumps_gt25"] if key == "V1" else src["jumps_gt25"]),
                     "cells_per_frame": src["cells_per_frame"],
                     "tracks_span_all_frames": None if key == "Fiji" else (u["V1"]["unbroken_all_frames"] if key == "V1" else src["unbroken_all_frames"]),
                     "gold": None}
    V = mv["versions_v4_v6"]
    for key, arm, lab in (("V4", "rs69", "V4 rs69"), ("V5", "t2_final", "V5 t2_final"), ("V6", "t4_reversal", "V6 t4_reversal")):
        a, v = sall["arms"][arm], V[key]
        for k_mv, k_sa in (("tracks_ge6", "tracks"), ("mean_span", "mean_span"), ("median_span", "median_span"), ("ge400", "ge400"),
                           ("ge60_span", "ge60"), ("ge80_span", "ge80"), ("ge90_span", "ge90"), ("jumps_gt25", "jumps_gt25"),
                           ("cells_per_frame", "cells_per_frame")):
            assert v[k_mv] == a[k_sa], (key, k_mv, v[k_mv], a[k_sa])
        rows[key] = {"label": lab, "source": f"score_arms ({arm}) = data/metrics_versions.json", "short_track_filter": ">= 6 pts",
                     "tracks_ge6": a["tracks"], "tracks_all": a["tracks_all"], "real_points": a["points"],
                     "mean_span": a["mean_span"], "median_span": a["median_span"], "longest": a["longest"], "ge400": a["ge400"],
                     "ge60_span": a["ge60"], "ge80_span": a["ge80"], "ge90_span": a["ge90"],
                     "ge60_points": v["ge60_points"], "ge80_points": v["ge80_points"], "ge90_points": v["ge90_points"],
                     "jumps_gt25": a["jumps_gt25"], "cells_per_frame": a["cells_per_frame"],
                     "tracks_span_all_frames": v["tracks_span_all_frames"], "gold": gold_cells(a["gold"])}
    for key, arm, lab in (("V7", "v7_strong", "V7 strong (r5_final_strong)"), ("V7s", "v7_strict", "V7 strict (r5_final)")):
        a = sall["arms"][arm]
        ex = extras(v7pts[arm])
        rows[key] = {"label": lab, "source": f"score_arms ({arm}) on {rel(V7_FILES[arm][0])}", "short_track_filter": ">= 6 pts",
                     "tracks_ge6": a["tracks"], "tracks_all": a["tracks_all"], "real_points": a["points"],
                     "mean_span": a["mean_span"], "median_span": a["median_span"], "longest": a["longest"], "ge400": a["ge400"],
                     "ge60_span": a["ge60"], "ge80_span": a["ge80"], "ge90_span": a["ge90"],
                     "ge60_points": ex["ge60_points"], "ge80_points": ex["ge80_points"], "ge90_points": ex["ge90_points"],
                     "jumps_gt25": a["jumps_gt25"], "cells_per_frame": a["cells_per_frame"],
                     "tracks_span_all_frames": ex["tracks_span_all_frames"],
                     "tracks_point_in_every_frame": ex["tracks_point_in_every_frame"],
                     "gold": gold_cells(a["gold"]), "gold_4px": gold_cells(sall["arms"][arm + "_4px"]["gold"])}
    return rows


def frac(s):
    a, b = s.split("/")
    return int(a) / int(b) if int(b) else float("nan")


BEST_RULES = [
    ("tracks_ge6", "min", None, "fewest tracks = least fragmented (about 80 cells in view); not by itself proof of correct joins"),
    ("mean_span", "max", None, ""), ("median_span", "max", None, ""), ("longest", "max", None, ""),
    ("ge400", "max", None, "V3's 181 includes appearance-blind rescue points (56.5 % of its real points); best among V4-V7: V6 167"),
    ("ge60_span", "max", None, ""), ("ge80_span", "max", None, ""), ("ge90_span", "max", None, ""),
    ("ge60_points", "max", None, ""), ("ge80_points", "max", None, ""), ("ge90_points", "max", None, ""),
    ("jumps_gt25", "min", ["V4", "V5", "V6", "V7", "V7s"], "best among V4-V7 only: the midterm does not say which steps it counted"),
    ("cells_per_frame", "max", None,
     "V3's 85.7 includes appearance-blind rescue points; among V4-V7, V7 is highest (83.5), counting its 747 / 912 bridge points"),
    ("tracks_span_all_frames", "max", None, ""),
    ("gold_same", "max_frac", None, "rate; V7 denominators are smaller (claims V7 cannot be found in are n/a)"),
    ("gold_diff", "max_frac", None, "rate"), ("identity", "max_frac", None, "rate"), ("wrong_joins", "min_frac", None, "rate"),
    ("gold_ba", "max", None, "defined only with >= 10 'diff' claims scored (project rule)"),
    ("ghost_noise_removed", "max_frac", None, ""), ("ghost_real_kept", "max_frac", None, ""), ("ghost_right", "max_frac", None, ""),
]


def mark_best(rows):
    best = {}
    for col, how, among, note in BEST_RULES:
        cand = {}
        for k, r in rows.items():
            if among and k not in among:
                continue
            v = r.get(col) if col in r else (r["gold"] or {}).get(col)
            if v is None:
                continue
            cand[k] = frac(v) if how.endswith("frac") else v
        if not cand:
            continue
        tgt = (max if how.startswith("max") else min)(cand.values())
        best[col] = {"best": [k for k, v in cand.items() if v == tgt], "direction": how.split("_")[0], "note": note}
    return best


def stage_table(d):
    vc = d.match_stage.fillna("<blank>").value_counts()
    tot = int(vc.sum())
    rows = [{"match_stage": k, "points": int(v), "share_pct": round(100 * v / tot, 2), "group": STAGE_GROUP.get(k, "other")}
            for k, v in vc.items()]
    groups = {}
    for r in rows:
        groups[r["group"]] = groups.get(r["group"], 0) + r["points"]
    grows = [{"group": k, "label": GROUP_LABEL.get(k, k), "points": v, "share_pct": round(100 * v / tot, 2)}
             for k, v in sorted(groups.items(), key=lambda kv: -kv[1])]
    return {"total_points": tot, "by_stage": rows, "by_group": grows}


def joins(d):
    """original_track_id changes inside each final track, bridge points removed; a change across a removed bridge is a
    layer-2 dim bridge, every other change a layer-1 stitch join."""
    d = d.sort_values(["track_id", "frame"]).reset_index(drop=True)
    isb = d.match_stage == "offline_dim_bridge"
    bfr = d[isb].groupby("track_id").frame.apply(lambda s: np.sort(s.to_numpy()))
    k = d[~isb].reset_index(drop=True)
    prev = k.groupby("track_id").shift(1)
    m = prev.original_track_id.notna() & (prev.original_track_id != k.original_track_id)
    J = pd.DataFrame({"track_id": k.track_id[m], "src_fragment": prev.original_track_id[m].astype(int),
                      "dst_fragment": k.original_track_id[m].astype(int), "prev_frame": prev.frame[m].astype(int),
                      "frame": k.frame[m].astype(int)})
    J["gap"] = J.frame - J.prev_frame
    J["bridge"] = [bool(t in bfr.index and ((bfr[t] > a) & (bfr[t] < b)).any()) for t, a, b in zip(J.track_id, J.prev_frame, J.frame)]
    p2 = k.groupby("track_id").frame.shift(1)
    cuts_no_change = int(sum(1 for t, a, b, o, po in zip(k.track_id, p2, k.frame, k.original_track_id, prev.original_track_id)
                             if not np.isnan(a) and t in bfr.index and o == po and ((bfr[t] > a) & (bfr[t] < b)).any()))
    return J, cuts_no_change


def gap_stats(g):
    g = pd.Series(g, dtype=float)
    if not len(g):
        return {}
    return {"n": int(len(g)), "median": float(g.median()), "mean": round(float(g.mean()), 2),
            "p75": round(float(g.quantile(0.75)), 1), "p90": round(float(g.quantile(0.9)), 1), "max": int(g.max()), "min": int(g.min()),
            "n_gap_le1": int((g <= 1).sum()), "n_gap_le15": int((g <= 15).sum()), "n_gap_gt30": int((g > 30).sum())}


def module_stats(d, br, mv, gold_claims):
    st = stage_table(d)
    v6 = {r["match_stage"]: r["points"] for r in mv["v6_stage_shares"]["by_stage"]}
    for r in st["by_stage"]:
        r["v6_points"] = v6.get(r["match_stage"], 0)
        r["delta_vs_v6"] = r["points"] - r["v6_points"]
    J, cuts_no_change = joins(d)
    L1, L2 = J[~J.bridge], J[J.bridge]
    s6 = json.loads(STITCH_V6.read_text(encoding="utf-8"))["summary"]
    bsrc = d[d.match_stage == "offline_dim_bridge"].groupby("original_track_id").size()
    btrack = d[d.match_stage == "offline_dim_bridge"].groupby("original_track_id").track_id.first()
    brows = []
    for r in br.itertuples():
        tid = int(btrack.get(r.src, -1))
        t = d[d.track_id == tid]
        brows.append({"src": int(r.src), "tgt": int(r.tgt), "via": r.via, "gap": int(r.gap), "n_hits": int(r.n_hits),
                      "hit_ratio": float(r.hit_ratio), "lock_frames": int(r.lock_frames), "sum_n": int(r.sum_n),
                      "bridge_points_in_final": int(bsrc.get(r.src, 0)), "final_track_id": tid,
                      "final_track_points": int(len(t)), "final_track_span": int(t.frame.max() - t.frame.min() + 1) if len(t) else 0,
                      "final_track_first_last": [int(t.frame.min()), int(t.frame.max())] if len(t) else None})
    B = pd.DataFrame(brows)
    gc = gold_claims[gold_claims.arm == "v7_strong"]
    at_bridge = []
    links = pd.read_csv(H / "design/gold/gold_links.csv", encoding="utf-8-sig").set_index("gold_id")
    for g in gc.itertuples():
        if g.result == "n/a":
            continue
        a_f, b_f = int(links.loc[g.gold_id, "a_frame"]), int(links.loc[g.gold_id, "b_frame"])
        for r in br.itertuples():
            if r.src_cut < b_f and r.tgt_cut > a_f:
                tid = int(btrack.get(r.src, -1))
                if str(tid) in (str(g.a_track).split(".")[0], str(g.b_track).split(".")[0]):
                    at_bridge.append({"gold_id": g.gold_id, "label": g.label, "result": g.result, "bridge": f"{r.src}->{r.tgt}"})
    blob = d.blob_source.fillna("<blank>").value_counts()
    return {
        "match_stage": st,
        "blob_source": {k: int(v) for k, v in blob.items()},
        "fragments": {"distinct_original_track_id": int(d.original_track_id.nunique()),
                      "distinct_online_track_id": int(d.online_track_id.nunique()), "final_tracks": int(d.track_id.nunique()),
                      "note": "ids present in the final output only (fragments removed as ghosts are not visible)"},
        "layer1_stitch_joins": {"joins": int(len(L1)), "final_tracks_with_a_join": int(L1.track_id.nunique()),
                                "gap_frames": gap_stats(L1.gap),
                                "v6_joins": s6["v6_stitch_joins"], "v5_joins": s6["v5_stitch_joins"],
                                "v6_gap_median": s6["v6_gap_median_frames"], "v6_gap_mean": s6["v6_gap_mean_frames"],
                                "v6_gap_max": s6["v6_gap_max_frames"]},
        "layer2_dim_bridges": {"bridges_in_csv": int(len(br)), "bridge_joins_found_in_points": int(len(L2)),
                               "bridges_without_fragment_change": cuts_no_change,
                               "bridge_points": int((d.match_stage == "offline_dim_bridge").sum()),
                               "sum_n_hits": int(br.n_hits.sum()), "via": {k: int(v) for k, v in br.via.value_counts().items()},
                               "two_way_multi_frame_lock": int((br.lock_frames > 0).sum()),
                               "gap_frames": gap_stats(br.gap), "lock_frames": gap_stats(br.lock_frames[br.lock_frames > 0]),
                               "hit_ratio_min_median": [float(br.hit_ratio.min()), float(br.hit_ratio.median())],
                               "ambiguous_flag": int(br.is_amb.astype(str).str.lower().eq("true").sum()),
                               "rows": brows, "gold_claims_at_a_bridge": at_bridge,
                               "points_check": bool((B.n_hits == B.bridge_points_in_final).all())},
    }


def na_breakdown(cl, v7pts):
    links = pd.read_csv(H / "design/gold/gold_links.csv", encoding="utf-8-sig").set_index("gold_id")
    idx = {f: g[["x", "y"]].to_numpy(float) for f, g in v7pts.groupby("frame")}
    wide = cl.pivot(index="gold_id", columns="arm", values="result")
    rows = []
    for gid in wide.index[wide["v7_strong"] == "n/a"]:
        L = links.loc[gid]
        side = {}
        for s in ("a", "b"):
            dmin = []
            for item in L[f"{s}_points"].split(";"):
                f, x, y = item.split(":")
                P = idx.get(int(f))
                dmin.append(float(np.hypot(P[:, 0] - float(x), P[:, 1] - float(y)).min()) if P is not None else float("inf"))
            side[s] = round(min(dmin), 2)
        rows.append({"gold_id": gid, "label": L.label, "gap": int(L.b_frame - L.a_frame),
                     "nearest_v7_point_px_a": side["a"], "nearest_v7_point_px_b": side["b"],
                     "v7_strong_4px": wide.loc[gid, "v7_strong_4px"], "V5": wide.loc[gid, "t2_final"], "V6": wide.loc[gid, "t4_reversal"]})
    df = pd.DataFrame(rows)
    summ = {}
    for lab in ("same", "diff"):
        x = df[df.label == lab]
        far = np.maximum(x.nearest_v7_point_px_a, x.nearest_v7_point_px_b)
        summ[lab] = {"n_na": int(len(x)), "V5_right": int((x.V5 == "right").sum()), "V6_right": int((x.V6 == "right").sum()),
                     "scorable_at_4px": int((x.v7_strong_4px != "n/a").sum()), "no_v7_point_within_6px": int((far > 6).sum()),
                     "nearest_point_px_median": float(np.median(np.maximum(x.nearest_v7_point_px_a, x.nearest_v7_point_px_b))) if len(x) else None}
    return {"rows": rows, "summary": summ}


def common_subset(cl):
    wide = cl.pivot(index="gold_id", columns="arm", values="result")
    lab = cl.drop_duplicates("gold_id").set_index("gold_id").label
    m = wide["v7_strong"] != "n/a"
    out = {"claims": int(m.sum())}
    for k, arm in (("V4", "rs69"), ("V5", "t2_final"), ("V6", "t4_reversal"), ("V7", "v7_strong"), ("V7s", "v7_strict")):
        r = {}
        for l in ("same", "diff"):
            mm = m & (lab == l) & (wide[arm] != "n/a")
            r[l] = f'{int((wide[arm][mm] == "right").sum())}/{int(mm.sum())}'
        a, b = (frac(r[l]) for l in ("same", "diff"))
        r["ba"] = round(0.5 * (a + b), 3)
        r["all"] = f'{int(r["same"].split("/")[0]) + int(r["diff"].split("/")[0])}/{int(r["same"].split("/")[1]) + int(r["diff"].split("/")[1])}'
        out[k] = r
    return out


def lead_section(v7pts):
    csv = pd.read_csv(LEAD_CSV)
    out = {"comparison_tier2a_csv": csv.to_dict("records"), "reproduced": {}, "layer1_rebuilt": {}}
    names = {"v7_strong": ("F2_v6d_strong+selfcalib_bridge", "F2_v6d_strong"), "v7_strict": ("F1_v6d_strict+selfcalib_bridge", "F1_v6d_strict")}
    for arm, (row_final, row_l1) in names.items():
        d = v7pts[arm]
        br = pd.read_csv(V7_FILES[arm][1])
        ours = lead_summary(d)
        ours["bridges"] = int(len(br))
        ours["bridge_pts"] = int((d.match_stage == "offline_dim_bridge").sum())
        ref = {k: (int(v) if isinstance(v, float) and float(v).is_integer() and "span" not in k else v)
               for k, v in csv.set_index("variant").loc[row_final].to_dict().items()}
        cmp = {k: {"lead": ref[k], "ours": ours[k], "match": bool(np.isclose(float(ref[k]), float(ours[k])))} for k in ref}
        out["reproduced"][arm] = {"row": row_final, "columns": cmp, "all_match": all(c["match"] for c in cmp.values()),
                                  "by_span_same_tracks": {k: ours[k] for k in ("ge_90pct_span", "ge_80pct_span", "ge_60pct_span")}}
        l1, chk = unbridge(d, br)
        o1 = lead_summary(l1)
        ref1 = {k: (int(v) if isinstance(v, float) and float(v).is_integer() and "span" not in k else v)
                for k, v in csv.set_index("variant").loc[row_l1].to_dict().items()}
        cmp1 = {k: {"lead": ref1[k], "rebuilt": o1.get(k), "match": bool(k in o1 and np.isclose(float(ref1[k]), float(o1[k])))}
                for k in ref1 if k not in ("bridges", "bridge_pts")}
        out["layer1_rebuilt"][arm] = {"row": row_l1, "columns": cmp1, "all_match": all(c["match"] for c in cmp1.values()),
                                      "check": chk}
    out["doc_rows"] = LEAD_DOC_ROWS
    return out


def ml_section(mv, rows, sall):
    y = next(r for r in mv["ml_slide"]["rows"] if r["key"] == "armD_T2")
    v7 = rows["V7"]
    g15, g4 = v7["gold"], v7["gold_4px"]
    cols = {
        "YOLO26s + ByteTrack (T2, tuned)": {"tracks_ge6": y["tracks_ge6"], "mean_span": y["mean_span"], "median_span": y["median_span"],
                                            "ge400": y["ge400"], "ge60_span": y["ge60"], "gold_same": y["gold_same"], "gold_diff": y["gold_diff"],
                                            "gold_tol_px": y["gold_tol_px"], "gold_na": y["gold_na"], "jumps_gt25": y["jumps_gt25"]},
        "Ours V7 strong, gold at 4 px (YOLO's tolerance)": {"tracks_ge6": v7["tracks_ge6"], "mean_span": v7["mean_span"], "median_span": v7["median_span"],
                                                         "ge400": v7["ge400"], "ge60_span": v7["ge60_span"], "gold_same": g4["gold_same"],
                                                         "gold_diff": g4["gold_diff"], "gold_tol_px": 4.0, "gold_na": g4["gold_na"],
                                                         "jumps_gt25": v7["jumps_gt25"]},
        "Ours V7 strong, gold at 1.5 px": {"gold_same": g15["gold_same"], "gold_diff": g15["gold_diff"], "gold_tol_px": 1.5, "gold_na": g15["gold_na"]},
    }
    for k in ("V5", "V6"):
        r = rows[k]
        cols[f"Ours {r['label']}"] = {"tracks_ge6": r["tracks_ge6"], "mean_span": r["mean_span"], "median_span": r["median_span"],
                                      "ge400": r["ge400"], "ge60_span": r["ge60_span"], "gold_same": r["gold"]["gold_same"],
                                      "gold_diff": r["gold"]["gold_diff"], "gold_tol_px": 1.5, "gold_na": r["gold"]["gold_na"],
                                      "jumps_gt25": r["jumps_gt25"]}
    return {"columns": cols,
            "mean_span_ratio_v7_over_yolo": round(v7["mean_span"] / y["mean_span"], 2),
            "mean_span_ratio_v5_over_yolo": round(rows["V5"]["mean_span"] / y["mean_span"], 2),
            "mean_span_ratio_v6_over_yolo": round(rows["V6"]["mean_span"] / y["mean_span"], 2),
            "track_count_ratio_yolo_over_v7": round(y["tracks_ge6"] / v7["tracks_ge6"], 2),
            "source_yolo": "ParameciumTracking_Handoff_20261127/design/07_ML_baseline_results.md lines 64-66, 171-182 "
                           "(= design/ml_baseline/results.json armD_T2, via data/metrics_versions.json)"}


def fmt(v):
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "—"
        return f"{v:,.1f}" if abs(v) >= 100 else (f"{v:.3f}" if abs(v) < 1 else f"{v:,.1f}")
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    return "—" if v is None else str(v)


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(fmt(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write_md(D):
    rows, best = D["version_table"]["rows"], D["version_table"]["best"]
    order = ["Fiji", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V7s"]

    def cell(k, col, sub=None):
        r = rows[k]
        v = (r.get("gold") or {}).get(col) if sub == "gold" else r.get(col)
        if sub == "gold" and r.get("gold") is None:
            return "not scored"
        s = fmt(v) if v is not None else ("n/a" if sub == "gold" else "—")
        if col == "gold_ba" and sub == "gold" and v is None:
            s = f'n/a ({fmt(r["gold"]["gold_ba_raw_if_computed"])} raw, 9 diff)'
        return f"**{s}**" if col in best and k in best[col]["best"] else s

    spec = [("Short-track filter", "short_track_filter", None), ("Tracks (>= 6 pts)", "tracks_ge6", None),
            ("Mean span (frames)", "mean_span", None), ("Median span (frames)", "median_span", None),
            ("Longest track (frames)", "longest", None), ("Tracks >= 400 frames", "ge400", None),
            (">= 60 % of video, by span", "ge60_span", None), (">= 80 %, by span", "ge80_span", None),
            (">= 90 %, by span", "ge90_span", None), (">= 60 %, by real points", "ge60_points", None),
            (">= 80 %, by real points", "ge80_points", None), (">= 90 %, by real points", "ge90_points", None),
            ("Jumps > 25 px/frame", "jumps_gt25", None), ("Cells tracked per frame", "cells_per_frame", None),
            ("Tracks spanning all 2,067 frames", "tracks_span_all_frames", None),
            ("Gold: same cell kept together", "gold_same", "gold"), ("Gold: different cells kept apart", "gold_diff", "gold"),
            ("Gold: identity right / scored", "identity", "gold"), ("Gold: wrong joins / diff scored", "wrong_joins", "gold"),
            ("Gold: claims n/a (not findable)", "gold_na", "gold"), ("Gold: balanced accuracy", "gold_ba", "gold"),
            ("Ghosts: noise removed / real kept", "ghosts", "gold"), ("Ghost stretches right", "ghost_right", "gold")]
    trs = []
    for lab, col, sub in spec:
        r = [lab] + [cell(k, col, sub) for k in order]
        if col == "ghosts":
            r = [lab]
            for k in order:
                g = rows[k].get("gold")
                if g is None:
                    r.append("not scored")
                    continue
                a = f'**{g["ghost_noise_removed"]}**' if k in best["ghost_noise_removed"]["best"] else g["ghost_noise_removed"]
                b = f'**{g["ghost_real_kept"]}**' if k in best["ghost_real_kept"]["best"] else g["ghost_real_kept"]
                r.append(f"{a} / {b}")
        trs.append(r)
    head = ["Metric"] + [rows[k]["label"] for k in order]
    S, LD, ML, MS = D["sign_tests"], D["lead_table"], D["ml_slide"], D["modules_v7_strong"]
    st = []
    for key, t in S["tests"].items():
        ref, arm = t["ref"], t["arm"]
        for lab in ("all", "same", "diff"):
            c = t[lab]
            st.append([key if lab == "all" else "", lab, c["scored_by_both"], f'{c[f"{ref}_right"]} vs {c[f"{arm}_right"]}',
                       c[f"{ref}_right_{arm}_wrong"], c[f"{arm}_right_{ref}_wrong"], c["p_two_sided"]])
    cs = D["common_subset"]
    na = D["v7_na_claims"]["summary"]
    rep = LD["reproduced"]["v7_strong"]["columns"]
    reps = LD["reproduced"]["v7_strict"]["columns"]
    l1 = LD["layer1_rebuilt"]["v7_strong"]["columns"]
    l1s = LD["layer1_rebuilt"]["v7_strict"]["columns"]
    lead_rows = [[k, rep[k]["lead"], rep[k]["ours"], "yes" if rep[k]["match"] else "NO",
                  reps[k]["lead"], reps[k]["ours"], "yes" if reps[k]["match"] else "NO"] for k in rep if k != "variant"]
    l1_rows = [[k, l1[k]["lead"], l1[k]["rebuilt"], "yes" if l1[k]["match"] else "NO",
                l1s[k]["lead"], l1s[k]["rebuilt"], "yes" if l1s[k]["match"] else "NO"] for k in l1 if k != "variant"]
    stg = MS["match_stage"]
    j1, b2 = MS["layer1_stitch_joins"], MS["layer2_dim_bridges"]
    v7, v5, v6 = rows["V7"], rows["V5"], rows["V6"]
    L = ["# V7 numbers for the demo deck", "",
         "V7 = the lead's final mainline of 2026-12-02, strong variant `r5_final_strong` (file `03_核心数据结果/strong_25ge90_final.csv.gz`): "
         "the r5_v4 online tracker plus the new offline stages (HMM ghost cleaning with healthy-tail guard, seed reverse tracking, "
         "layer-1 global soft stitching, layer-2 self-calibrated dim-cell bridging). It is built on V5, not on V6: it has no wall-direction check. "
         "'V7 strict' is the lead's `r5_final` (`strict_21ge90_final.csv.gz`). All V7 points have point_type local_detection, so the 747 / 912 "
         "bridge points count as real points. Scorer: `design/analysis/score_arms.py` (real points, tracks >= 6 points, gold tolerance 1.5 px "
         "unless stated). Video: 2,067 frames at 15 fps. `metrics_v7.json` holds everything below.", "",
         "## 1. All versions", "", table(head, trs), "",
         "Bold = best in the row. Rules: " + "; ".join(f"{c}: {b['note']}" for c, b in best.items() if b["note"]) + ".", "",
         "Sources: Fiji, V1 (midterm Fiji table, >= 6 pts), V2, V3 (midterm section 6.4, >= 5 pts / none stated) and V4-V6 as in "
         "`metrics_versions.md` (V1's jumps and 'spanning all frames' are section-6.4 values with the >= 5 filter; V2 / V3 'spanning all frames' "
         "is the midterm's 'unbroken for all 2,067 frames'); V4-V7 rescored here (`score_arms_v7_all.json`), V4-V6 identical to `metrics_versions.json`. "
         "V7 'n/a' balanced accuracy: the project rule needs >= 10 'diff' claims scored and V7 has 9; the raw value 0.5 x (32/43 + 5/9) is shown "
         "for reference only. Lead-style numbers (all 299 tracks, no >= 6 filter) are in section 3: mean span 631.6, median 415.0.", "",
         f'**Where V7 is best.** Structure: fewest tracks ({v7["tracks_ge6"]}), longest mean / median span ({v7["mean_span"]} / {v7["median_span"]}), '
         f'most tracks covering >= 60 / 80 / 90 % of the video by span ({v7["ge60_span"]} / {v7["ge80_span"]} / {v7["ge90_span"]}) and by real points '
         f'({v7["ge60_points"]} / {v7["ge80_points"]} / {v7["ge90_points"]}), most tracks spanning all frames ({v7["tracks_span_all_frames"]}), '
         f'more cells per frame than V4-V6 ({v7["cells_per_frame"]} vs {v5["cells_per_frame"]}). **Where it is not.** Tracks >= 400 frames ({v7["ge400"]} vs V6 {v6["ge400"]}); '
         f'jumps ({v7["jumps_gt25"]} vs {v5["jumps_gt25"]}); identity on the gold set: same cell kept together {v7["gold"]["gold_same"]} vs V5 {v5["gold"]["gold_same"]}, '
         f'different cells kept apart {v7["gold"]["gold_diff"]} vs V6 {v6["gold"]["gold_diff"]}, and {v7["gold"]["gold_na"]} of 72 claims cannot be scored '
         "because V7 has no point within 1.5 px of one side (its online tracker is r5_v4, not V5's; for 16 of the 20 there is no V7 point within 6 px). "
         "Ghosts (labels on V5-era online points): removes fewer labelled noise stretches (6/18 vs 11/18) "
         "and keeps more labelled real ones (13/15 vs 10/15). Honest highlight: V7 = longest, most complete tracks; it does not improve identity over V5 "
         "and does not have V6's identity gain.", "",
         "## 2. Identity on the human gold set: paired tests", "",
         "Each test uses only the claims both versions can score. 'X right, Y wrong' = X gives the human answer and Y does not "
         "(for 'same' claims: Y broke the cell's track; for 'diff' claims: Y joined two different cells). Two-sided exact binomial (sign) test on the discordant claims.", "",
         table(["Test", "Claims", "Scored by both", "Right: ref vs arm", "Ref right, arm wrong", "Arm right, ref wrong", "p"], st), "",
         "Reading: " + " ".join(S["reading"]), "",
         f'**Same 52 claims for everyone** (the claims V7 strong can score at 1.5 px): '
         + "; ".join(f'{rows[k]["label"]} same {cs[k]["same"]}, diff {cs[k]["diff"]}, all {cs[k]["all"]}, BA {cs[k]["ba"]}' for k in ("V4", "V5", "V6", "V7", "V7s")) + ".", "",
         f'**The 20 claims V7 cannot score** (no V7 point within 1.5 px of a side): {na["same"]["n_na"]} same, {na["diff"]["n_na"]} diff. '
         f'V5 is right on {na["same"]["V5_right"]}/{na["same"]["n_na"]} of those same and {na["diff"]["V5_right"]}/{na["diff"]["n_na"]} of those diff claims; '
         f'V6 on {na["same"]["V6_right"]}/{na["same"]["n_na"]} and {na["diff"]["V6_right"]}/{na["diff"]["n_na"]}. At 4 px, {na["same"]["scorable_at_4px"]} of the same '
         f'and {na["diff"]["scorable_at_4px"]} of the diff claims become scorable. For {na["same"]["no_v7_point_within_6px"] + na["diff"]["no_v7_point_within_6px"]} '
         f'of the 20 ({na["same"]["no_v7_point_within_6px"]} same, {na["diff"]["no_v7_point_within_6px"]} diff) one side has no V7 point within 6 px at all: '
         "V7 has no detection of that cell at that moment (lost or removed), not a small shift of position. "
         f'The 9 diff claims V7 can score are the harder ones for V5 and V6 (V5 {cs["V5"]["diff"]}, V6 {cs["V6"]["diff"]} there); '
         f'V6\'s 11/17 includes {na["diff"]["V6_right"]}/{na["diff"]["n_na"]} on the claims V7 cannot be scored on. '
         f'On the shared 9, V7 {cs["V7"]["diff"]} vs V6 {cs["V6"]["diff"]} (not significant).', "",
         f'At 4 px (V7 4 px vs V5 / V6 4 px): V7 strong same {v7["gold_4px"]["gold_same"]}, diff {v7["gold_4px"]["gold_diff"]}; the paired results are in the table above (rows marked 4px). '
         "Gold claims sit at V5-era points, so V5 and V6 score the same at 1.5 and 4 px.", "",
         "In-sample caveat: the gold set was built from V5 / V6-era errors, and V6's rule was designed on it; V7 was not tuned on it.", "",
         "## 3. The lead's results table (01 section 三, comparison_tier2a.csv)", "",
         "Final rows, recomputed from the shipped point files with the lead's definitions (all tracks, no short-track filter; "
         "'>= x % real' = real-point count >= x % of 2,067; span = last - first + 1; interior ends = tracks ending before frame 2,066; "
         "jumps = steps > 25 px/frame between consecutive points of a track; bridges = rows of `*_bridges.csv`, bridge points = match_stage offline_dim_bridge):", "",
         table(["Column", "Strong: lead", "Strong: ours", "Match", "Strict: lead", "Strict: ours", "Match"], lead_rows), "",
         f'By span instead of real points, the same tracks give >= 90 / 80 / 60 %: strong {LD["reproduced"]["v7_strong"]["by_span_same_tracks"]["ge_90pct_span"]} / '
         f'{LD["reproduced"]["v7_strong"]["by_span_same_tracks"]["ge_80pct_span"]} / {LD["reproduced"]["v7_strong"]["by_span_same_tracks"]["ge_60pct_span"]}, '
         f'strict {LD["reproduced"]["v7_strict"]["by_span_same_tracks"]["ge_90pct_span"]} / {LD["reproduced"]["v7_strict"]["by_span_same_tracks"]["ge_80pct_span"]} / '
         f'{LD["reproduced"]["v7_strict"]["by_span_same_tracks"]["ge_60pct_span"]}. (The lead\'s `src/metrics.py` counts by span; the comparison table counts by real points.)', "",
         "Layer-1 rows (before dim bridging) are not shipped as files. Rebuilt here by removing the bridge points and cutting each final track where a bridge was:", "",
         table(["Column", "Strong L1: lead", "Rebuilt", "Match", "Strict L1: lead", "Rebuilt", "Match"], l1_rows), "",
         f'Strong layer-1 row (F2) reproduced exactly: all {LD["layer1_rebuilt"]["v7_strong"]["check"]["bridges"]} bridges sit between two kept segments and '
         f'each bridge\'s src point count equals n_src. Strict (F1) only approximately: {LD["layer1_rebuilt"]["v7_strict"]["check"]["cuts"]} cuts for '
         f'{LD["layer1_rebuilt"]["v7_strict"]["check"]["bridges"]} bridges and {LD["layer1_rebuilt"]["v7_strict"]["check"]["bridges_whose_src_points_match_n_src"]} '
         "n_src matches (7 strict bridges are one-sided fwd / bwd walks), so removing bridge points cannot recover layer 1 exactly there.", "",
         "What cannot be checked from the package: the r5_v4 baseline row (380 tracks, 14 / 16 / 25, 116 jumps; the run is not shipped; it is the lead's "
         "'v4' = run r5_v4, not the deck's V4 rs69 or V5 t2_final); the residual dim tracks of layer 2B ('430+ tracks, 8,500+ points, longest 143 frames'; "
         "not in the shipped CSVs, whose match_stage values contain no residual-track stage); the dim model's AUC 0.995 (no run log shipped; "
         "in `src/offline_dim_rescue.py` it is `roc_auc_score` on the same samples the two Gaussian mixtures were fitted on, i.e. a training AUC, "
         "with negatives drawn from background blobs at least 4 body lengths from any track). "
         "Text-vs-CSV mismatches in the lead's docs: 01 line 107-108 give layer-1 strict / strong 364 / 319 tracks and 116 jumps; the CSV has 372 / 320 tracks and "
         "116 / 115 jumps. The percentages +79 % / +84 % are against r5_v4 (14 -> 25, 25 -> 46).", "",
         f'Against the deck\'s versions, by real points (>= 90 / 80 / 60 %): V5 {v5["ge90_points"]} / {v5["ge80_points"]} / {v5["ge60_points"]}, '
         f'V6 {v6["ge90_points"]} / {v6["ge80_points"]} / {v6["ge60_points"]}, V7 {v7["ge90_points"]} / {v7["ge80_points"]} / {v7["ge60_points"]}; '
         f'jumps V5 / V6 {v5["jumps_gt25"]}, V7 {v7["jumps_gt25"]} (the lead\'s "116 -> 115, fewer jumps" is against r5_v4).', "",
         "'零误并' (zero wrong joins) is not supported: on the gold set V7 strong and V7 strict each join 4 of the 9 scorable 'different cells' claims.", "",
         "## 4. ML slide: V7 next to YOLO26s + ByteTrack", "",
         table(["", "Tracks >= 6", "Mean span", "Median span", "Tracks >= 400", ">= 60 % (span)", "Gold same", "Gold diff", "Gold tol / n/a", "Jumps > 25"],
               [[k, c.get("tracks_ge6"), c.get("mean_span"), c.get("median_span"), c.get("ge400"), c.get("ge60_span"), c["gold_same"], c["gold_diff"],
                 f'{c["gold_tol_px"]} px / {c["gold_na"]}', c.get("jumps_gt25")] for k, c in ML["columns"].items()]), "",
         f'Mean span ratio V7 / YOLO + ByteTrack = {ML["mean_span_ratio_v7_over_yolo"]}x (V5 {ML["mean_span_ratio_v5_over_yolo"]}x, V6 {ML["mean_span_ratio_v6_over_yolo"]}x); '
         f'YOLO + ByteTrack makes {ML["track_count_ratio_yolo_over_v7"]}x as many tracks. YOLO is scored at 4 px (its points are its own detections), '
         "so the 4 px V7 column is the like-for-like one; both leave claims unscorable (YOLO 22 n/a, 8 of them 'diff'; V7 17 n/a at 4 px, 8 of them 'diff'). "
         "Source for YOLO: " + ML["source_yolo"] + ".", "",
         "## 5. V7 modules (strong variant)", "",
         table(["match_stage", "points", "share %", "group", "V6 points", "V7 - V6"],
               [[r["match_stage"], r["points"], f'{r["share_pct"]:.2f}', r["group"], r["v6_points"], r["delta_vs_v6"]] for r in stg["by_stage"]]), "",
         table(["Module group", "points", "share %"], [[r["label"], r["points"], f'{r["share_pct"]:.2f}'] for r in stg["by_group"]]), "",
         f'Total {stg["total_points"]:,} real points (V6 {D["v6_total_points"]:,}). V7\'s online tracker (r5_v4) differs from V5 / V6\'s, so stage counts differ throughout, '
         "not only by the 747 bridge points.", "",
         f'**Layer-1 stitch joins** (changes of original_track_id inside a final track, bridge points removed): {j1["joins"]} joins in '
         f'{j1["final_tracks_with_a_join"]} of {MS["fragments"]["final_tracks"]} final tracks; gap median {j1["gap_frames"]["median"]} frames, '
         f'mean {j1["gap_frames"]["mean"]}, 75th / 90th percentile {j1["gap_frames"]["p75"]} / {j1["gap_frames"]["p90"]}, max {j1["gap_frames"]["max"]}; '
         f'{j1["gap_frames"]["n_gap_le1"]} joins with gap 1 (adjacent frames), {j1["gap_frames"]["n_gap_gt30"]} with gap > 30. '
         f'V6: {j1["v6_joins"]} joins (median {j1["v6_gap_median"]}, mean {j1["v6_gap_mean"]}, max {j1["v6_gap_max"]}); V5: {j1["v5_joins"]}. '
         f'{MS["fragments"]["distinct_original_track_id"]} fragments -> {MS["fragments"]["final_tracks"]} final tracks. '
         "No stitch-link list is shipped, so join modes (wall / open / reverse) cannot be attributed.", "",
         f'**Layer-2 dim bridges**: {b2["bridges_in_csv"]} bridges, {b2["bridge_points"]} bridge points (= sum of n_hits {b2["sum_n_hits"]}; '
         f'per-bridge counts match the point file: {b2["points_check"]}). Via: {b2["via"]}; {b2["two_way_multi_frame_lock"]}/{b2["bridges_in_csv"]} with a two-way multi-frame lock '
         f'(the lead\'s "20/21"). Gap median {b2["gap_frames"]["median"]} frames, mean {b2["gap_frames"]["mean"]}, max {b2["gap_frames"]["max"]}; '
         f'lock frames median {b2["lock_frames"]["median"]}, max {b2["lock_frames"]["max"]}; hit ratio min / median {b2["hit_ratio_min_median"]}; '
         f'is_amb flagged {b2["ambiguous_flag"]}. Gold claims at a bridged junction: {len(b2["gold_claims_at_a_bridge"])}'
         + (f' ({", ".join(c["gold_id"] + " " + c["label"] + " " + c["result"] for c in b2["gold_claims_at_a_bridge"])})' if b2["gold_claims_at_a_bridge"] else "")
         + ". That claim sits in a three-cell contact at frames 731-733: V7 puts side b (frame 781, a bridge point) in the bridged track 231, "
         "while side a's points are 1.3-1.6 px from V7 tracks 112 / 102 and 6-8 px from track 231. So it neither confirms nor refutes the bridge; "
         "no other bridge is covered by the gold set.", "",
         table(["src -> tgt", "via", "gap", "hits", "hit ratio", "lock frames", "final track points / span"],
               [[f'{r["src"]} -> {r["tgt"]}', r["via"], r["gap"], r["n_hits"], r["hit_ratio"], r["lock_frames"],
                 f'{r["final_track_points"]} / {r["final_track_span"]}'] for r in b2["rows"]]), "",
         "The lead's '合成 1,891 帧' (53 -> 981) and '1,866 帧' (112 -> 646) are point counts (sum_n = src + tgt + bridge points) of the "
         "layer-1 tracks joined, not frames; the final tracks are listed above (a final track can contain more than one bridge).", "",
         "## 6. Things the deck author must know", ""]
    L += [f"{i}. {s}" for i, s in enumerate(D["notes"], 1)]
    L += ["", "## 7. Files", "",
          "- `data/metrics_v7.json`: everything above.",
          "- `data/score_arms_v7.json`: scorer output given for V7 (verified identical on rerun).",
          "- `data/score_arms_v7_all.json`, `data/score_arms_v7_claims.csv`: rerun with V4 and 4 px reference arms, and per-claim results.",
          "- `scripts/make_metrics_v7.py`: rebuilds these files (`--rescore` reruns the scorer in `ml_env`)."]
    (OUT / "metrics_v7.md").write_text("\n".join(L) + "\n", encoding="utf-8")


NOTES = [
    "Naming clash: in the lead's 02 doc section 四, 'v7 全链路' (r5_v7 / r5_v7_strong: new online + new offline, 307 tracks, 20 >= 90 % by points, "
    "123 jumps) is a different run that was NOT delivered. The deck's V7 is the delivered 'v4 在线 + 新离线强拼接版' (r5_final_strong, 299 tracks). "
    "If the lead or a TA says 'v7', check which one is meant.",
    "The lead's 'v4' / '旧版基准' (380 tracks, 14 >= 90 %) is run r5_v4, not the deck's V4 (rs69_fix_stitch) and not V5 (t2_final).",
    "V7 descends from V5 (t2_final), not V6: it has no wall-direction check. Do not present V7 as V6 plus offline stages.",
    "On the gold set V7 does not improve identity over V5 or V6. Paired against V5, V5 is right and V7 wrong on 10 'same' claims, V7 right and V5 wrong on 1 (p = 0.0117): "
    "V7 breaks more same-cell junctions. On 'diff' claims V7 is right where V5 is wrong 5 times, V5 right where V7 wrong once (p = 0.22, not significant).",
    "V7's identity numbers are on fewer claims (52 of 72 at 1.5 px). For 16 of the 20 unscorable claims one side has no V7 point within 6 px "
    "(V7 has no detection of that cell there, lost or removed), so 'its points moved' understates it. On the 52 shared claims: "
    "V5 42/52, V6 44/52, V7 strong 37/52, V7 strict 35/52.",
    "The R05 bridge (231 -> 445, 116-frame gap, 88-frame lock) is the only bridge touched by a gold claim (T1_L25, 'same'), and V7 scores 'missed' there. "
    "The claim sits in a three-cell contact and does not settle whether the bridge followed the right cell; look at the clip before calling R05 "
    "'high confidence'.",
    "'零误并' (zero wrong joins) is not supported: 4 of 9 scorable 'diff' claims are joined by V7 strong, and also by V7 strict.",
    "AUC 0.995 is a training AUC of the dim-cell model against easy background negatives, and no run log is shipped; '430+ residual dim tracks' "
    "are not in the shipped point files. Neither can be checked; do not put them on a slide as verified.",
    "V7 has more points (172,547 vs 167,172) and more cells per frame (83.5 vs 80.9): the online tracker differs (r5_v4) and 747 bridge points "
    "are added. 'Cells per frame' is not a correctness measure.",
    "Coverage numbers come in two definitions: by span (score_arms, ML table: V7 28 / 32 / 54 for >= 90 / 80 / 60 %) and by real points "
    "(the lead's table: 25 / 29 / 46). Say which one a slide uses.",
    "Mean span: 651.0 over the 290 tracks with >= 6 points (score_arms, comparable to V4-V6 and ML) vs 631.6 over all 299 tracks (the lead's table).",
]


def main():
    if "--rescore" in sys.argv or not SCORE_ALL.exists() or not SCORE_CLAIMS.exists():
        rescore()
    sall = json.loads(SCORE_ALL.read_text(encoding="utf-8"))
    chk = check_given(sall)
    assert not chk["differences"], chk
    mv = json.loads(MV.read_text(encoding="utf-8"))
    cl = pd.read_csv(SCORE_CLAIMS, encoding="utf-8-sig", keep_default_na=False)
    v7pts = {k: pd.read_csv(p) for k, (p, _) in V7_FILES.items()}
    for k, d in v7pts.items():
        assert (d.point_type == "local_detection").all()
    rows = version_rows(mv, sall, v7pts)
    best = mark_best(rows)
    tests = {}
    for arm_key, arm_name in (("v7_strong", "V7"), ("v7_strict", "V7strict")):
        for ref_key, ref_name in (("t2_final", "V5"), ("t4_reversal", "V6")):
            tests[f"{arm_name} vs {ref_name}"] = paired(cl, ref_key, arm_key, ref_name, arm_name)
    for arm_key, arm_name in (("v7_strong_4px", "V7"),):
        for ref_key, ref_name in (("t2_final_4px", "V5"), ("t4_reversal_4px", "V6")):
            tests[f"{arm_name} vs {ref_name} (4px)"] = paired(cl, ref_key, arm_key, ref_name, arm_name)
    tests["V6 vs V5"] = paired(cl, "t2_final", "t4_reversal", "V5", "V6")
    for name, t in tests.items():
        if name in ("V7 vs V5", "V7strict vs V5"):
            ref = sall["arms"]["v7_strong" if name.startswith("V7 ") else "v7_strict"]["sign_test_vs_t2_final"]
            arm = t["arm"]
            assert ref["ref_only_right"] == t["all"][f"V5_right_{arm}_wrong"] and ref["arm_only_right"] == t["all"][f"{arm}_right_V5_wrong"]
            assert abs(ref["p"] - t["all"]["p_two_sided"]) < 1e-3 and abs(ref["same"]["p"] - t["same"]["p_two_sided"]) < 1e-3
    def sent(n):
        t = tests[n]
        ref, arm = t["ref"], t["arm"]
        parts = []
        for lab in ("same", "diff", "all"):
            c = t[lab]
            parts.append(f'{lab}: {ref} right / {arm} wrong {c[f"{ref}_right_{arm}_wrong"]}, {arm} right / {ref} wrong {c[f"{arm}_right_{ref}_wrong"]} (p = {c["p_two_sided"]})')
        return f"{n} — " + "; ".join(parts) + "."
    reading = [sent("V7 vs V5"), sent("V7 vs V6"),
               "Neither V7 variant is significantly better than V5 or V6 on any subset; V5 and V6 are significantly better than V7 at keeping "
               "the same cell together (p 0.003-0.04 across V7 strong / strict and 1.5 / 4 px; no correction for multiple tests)."]
    D = {
        "video": {"frames": T, "fps": 15},
        "v7_definition": {
            "deck_name": "V7", "lead_run": "r5_final_strong (strict variant r5_final)",
            "built_on": "r5_v4 online (V5 / t2_final line), not V6 / t4_reversal: no wall-direction check",
            "files": {k: rel(p) for k, (p, _) in V7_FILES.items()}, "bridges": {k: rel(b) for k, (_, b) in V7_FILES.items()},
        },
        "definitions": dict(mv["definitions"], gold_ba="0.5 x (same right rate + diff right rate); not reported when < 10 'diff' claims are scored",
                            identity="(same right + diff right) / (same scored + diff scored)",
                            wrong_joins="'diff' claims whose two sides end up in one track / 'diff' claims scored",
                            gold_na="a side of the claim has no point of the run within the tolerance (V7's points moved: different online tracker)"),
        "score_check": chk,
        "version_table": {"order": ["Fiji", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V7s"], "rows": rows, "best": best},
        "sign_tests": {"tests": tests, "reading": reading, "test": "two-sided exact binomial on claims scored by both where exactly one is right"},
        "common_subset": common_subset(cl),
        "v7_na_claims": na_breakdown(cl, v7pts["v7_strong"]),
        "lead_table": lead_section(v7pts),
        "ml_slide": None,
        "modules_v7_strong": module_stats(v7pts["v7_strong"], pd.read_csv(V7_FILES["v7_strong"][1]), mv, cl),
        "modules_v7_strict_bridges": None,
        "v6_total_points": mv["v6_stage_shares"]["total_points"],
        "notes": NOTES,
    }
    D["ml_slide"] = ml_section(mv, rows, sall)
    bs = pd.read_csv(V7_FILES["v7_strict"][1])
    D["modules_v7_strict_bridges"] = {"bridges": int(len(bs)), "bridge_points": int((v7pts["v7_strict"].match_stage == "offline_dim_bridge").sum()),
                                      "via": {k: int(v) for k, v in bs.via.value_counts().items()},
                                      "two_way_multi_frame_lock": int((bs.lock_frames > 0).sum()), "gap_frames": gap_stats(bs.gap)}
    (OUT / "metrics_v7.json").write_text(json.dumps(D, indent=1, ensure_ascii=False, default=str, allow_nan=False), encoding="utf-8")
    write_md(D)
    print(json.dumps({"check": chk["differences"], "best": {k: v["best"] for k, v in best.items()},
                      "lead": {k: v["all_match"] for k, v in D["lead_table"]["reproduced"].items()},
                      "l1": {k: [v["all_match"], v["check"]] for k, v in D["lead_table"]["layer1_rebuilt"].items()},
                      "reading": reading}, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
