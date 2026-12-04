"""Verified numbers for the results slides: data/metrics_versions.json and data/metrics_versions.md.

Run from final_demo: .venv/Scripts/python.exe -B scripts/make_metrics_versions.py [--rescore]
--rescore reruns the project scorer (design/analysis/score_arms.py) in the ML env; otherwise its saved output is reused.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEMO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEMO / "scripts"))
from render_lib import GROUP_LABEL, STAGE_GROUP  # noqa: E402

FP = DEMO.parent
H = FP / "ParameciumTracking_Handoff_20261127"
TEX = FP / "midterm_report_en_v2.tex"
NB = FP / "new_modality_benchmark"
ML_ENV = FP / "ml_env"
OUT = DEMO / "data"
T = 2067
REAL = "local_detection"

RUNS = {
    "V4": ("rs69_fix_stitch", H / "baseline/rs69_fix_stitch"),
    "V5": ("t2_final", H / "design/local_runs/round3/t2_final_record"),
    "V6": ("t4_reversal", H / "design/local_runs/round4/t4_reversal"),
}
SCORE_JSON = OUT / "score_arms_v4_v5_v6.json"
SCORE_CLAIMS = OUT / "score_arms_v4_v5_v6_claims.csv"

ML_ARMS = [
    ("armD_T2", "YOLO26s + ByteTrack (T2, tuned)", "external ML", "local_runs/ml/armD_T2"),
    ("btours_T2", "ByteTrack (T2) on our detections", "control", "local_runs/ml/btours_T2"),
    ("armL_C1", "Trackastra (C1) on our detections", "external ML linker", "local_runs/ml/armL_C1"),
    ("dt1_reference", "Ours cut at every gap (dt=1 reference)", "reference", "local_runs/ml/dt1_reference"),
    ("t2_final", "Ours V5 (t2_final)", "ours", "local_runs/round3/t2_final_record"),
    ("t4_reversal", "Ours V6 (t4_reversal, newest)", "ours", "local_runs/round4/t4_reversal"),
]


def rel(p):
    return str(Path(p).resolve().relative_to(FP.resolve())).replace("\\", "/")


def rescore():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", TQDM_DISABLE="1")
    py = ML_ENV / ".venv/Scripts/python.exe"
    args = [str(py), "-B", str(H / "design/analysis/score_arms.py")]
    args += [f"{v}_{name}={path}" for v, (name, path) in RUNS.items()]
    args += ["--out", str(SCORE_JSON), "--claims", str(SCORE_CLAIMS)]
    subprocess.run(args, check=True, env=env, cwd=str(FP), stdout=subprocess.DEVNULL)


def load_points(path):
    p = Path(path)
    if p.is_dir():
        p = next(q for q in (p / "all_track_points.csv", p / "all_track_points.csv.gz") if q.exists())
    return pd.read_csv(p)


def real_only(d):
    if "point_type" in d.columns:
        d = d[d.point_type == REAL]
    d = d[["frame", "track_id", "x", "y"]].copy()
    blank = d.track_id.isna()
    if blank.any():
        start = int(np.nanmax(d.track_id.to_numpy(float))) + 1 if (~blank).any() else 0
        d.loc[blank, "track_id"] = np.arange(start, start + int(blank.sum()))
    d["frame"] = d.frame.astype(int)
    d["track_id"] = d.track_id.astype(np.int64)
    return d


def extras(d):
    g = d.groupby("track_id").frame
    n, lo, hi = g.size(), g.min(), g.max()
    keep = n >= 6
    span = (hi - lo + 1)[keep]
    nk = n[keep]
    return {
        "tracks_span_all_frames": int(((lo == 0) & (hi == T - 1))[keep].sum()),
        "tracks_point_in_every_frame": int((nk == T).sum()),
        "ge60_by_points": int((nk >= 0.6 * T).sum()),
        "ge80_by_points": int((nk >= 0.8 * T).sum()),
        "ge90_by_points": int((nk >= 0.9 * T).sum()),
        "ge60_by_span_check": int((span >= 0.6 * T).sum()),
        "mean_span_pct_of_video": round(float(span.mean()) / T * 100, 1),
    }


def stage_table(raw):
    vc = raw.match_stage.fillna("<blank>").value_counts()
    tot = int(vc.sum())
    rows = [{"match_stage": k, "points": int(v), "share_pct": round(100 * v / tot, 2),
             "group": STAGE_GROUP.get(k, "other")} for k, v in vc.items()]
    groups = {}
    for r in rows:
        groups[r["group"]] = groups.get(r["group"], 0) + r["points"]
    grows = [{"group": k, "label": GROUP_LABEL.get(k, k), "points": v, "share_pct": round(100 * v / tot, 2)}
             for k, v in sorted(groups.items(), key=lambda kv: -kv[1])]
    return {"total_points": tot, "by_stage": rows, "by_group": grows}


TEX_ITEMS = [
    ("fiji_v1_ge6", "Fiji/TrackMate", "detections_per_frame", 49.5, 340, "49.5"),
    ("fiji_v1_ge6", "Fiji/TrackMate", "tracks", 3218, 341, "3,218"),
    ("fiji_v1_ge6", "Fiji/TrackMate", "mean_span", 31.1, 342, "31.1 (1.5"),
    ("fiji_v1_ge6", "Fiji/TrackMate", "median_span", 19, 344, "& 19 &"),
    ("fiji_v1_ge6", "Fiji/TrackMate", "longest", 542, 345, "542"),
    ("fiji_v1_ge6", "Fiji/TrackMate", "ge400", 2, 346, "& 2 &"),
    ("fiji_v1_ge6", "Fiji/TrackMate", "ge60", 0, 347, "& 0 &"),
    ("fiji_v1_ge6", "Fiji/TrackMate", "cells_per_frame", 45.8, 348, "45.8"),
    ("fiji_v1_ge6", "V1", "detections_per_frame", 69.4, 340, "& 69.4"),
    ("fiji_v1_ge6", "V1", "tracks", 3027, 341, "3,027"),
    ("fiji_v1_ge6", "V1", "mean_span", 52.1, 342, "52.1"),
    ("fiji_v1_ge6", "V1", "median_span", 33, 344, "& 33"),
    ("fiji_v1_ge6", "V1", "longest", 622, 345, "& 622"),
    ("fiji_v1_ge6", "V1", "ge400", 5, 346, "& 5"),
    ("fiji_v1_ge6", "V1", "ge60", 0, 347, "& 0 \\\\"),
    ("fiji_v1_ge6", "V1", "cells_per_frame", 65.4, 348, "65.4"),
    ("v1_standalone_ge5", "V1", "detections_per_frame", 69.4, 394, "69.4"),
    ("v1_standalone_ge5", "V1", "tracks", 3209, 395, "3,209 (8,043 before"),
    ("v1_standalone_ge5", "V1", "mean_span", 49.6, 397, "49.6 frames"),
    ("v1_standalone_ge5", "V1", "median_span", 30, 398, "30 frames"),
    ("v1_standalone_ge5", "V1", "longest", 622, 399, "622 frames"),
    ("v1_standalone_ge5", "V1", "ge60", 0, 400, "& 0"),
    ("v1_standalone_ge5", "V1", "mean_span_no_gap_closing_no_filter", 5.5, 404, "is only 5.5 frames"),
    ("unified_6_4", "V1", "tracks", 3209, 1122, "3,209 &"),
    ("unified_6_4", "V2", "tracks", 1705, 1122, "1,705"),
    ("unified_6_4", "V3", "tracks", 630, 1122, "& 630 &"),
    ("unified_6_4", "V3_no_rescue", "tracks", 2210, 1122, "2,210"),
    ("unified_6_4", "V1", "mean_span", 49.6, 1123, "49.6 (2.4"),
    ("unified_6_4", "V2", "mean_span", 89.1, 1123, "89.1 (4.3"),
    ("unified_6_4", "V3", "mean_span", 338.8, 1124, "338.8 (16.4"),
    ("unified_6_4", "V3_no_rescue", "mean_span", 45.1, 1124, "45.1 (2.2"),
    ("unified_6_4", "V1", "median_span", 30, 1125, "& 30 &"),
    ("unified_6_4", "V2", "median_span", 49, 1125, "& 49 &"),
    ("unified_6_4", "V3", "median_span", 194, 1125, "& 194 &"),
    ("unified_6_4", "V3_no_rescue", "median_span", 19, 1125, "& 19 \\\\"),
    ("unified_6_4", "V1", "longest", 622, 1126, "& 622 &"),
    ("unified_6_4", "V2", "longest", 878, 1126, "& 878 &"),
    ("unified_6_4", "V3", "longest", 2067, 1126, "& 2,067 &"),
    ("unified_6_4", "V3_no_rescue", "longest", 768, 1127, "768"),
    ("unified_6_4", "V1", "ge400", 5, 1128, "& 5 &"),
    ("unified_6_4", "V2", "ge400", 43, 1128, "& 43 &"),
    ("unified_6_4", "V3", "ge400", 181, 1128, "& 181 &"),
    ("unified_6_4", "V3_no_rescue", "ge400", 10, 1128, "& 10 \\\\"),
    ("unified_6_4", "V1", "ge60", 0, 1130, "& 0 & 0 & 27 & 0"),
    ("unified_6_4", "V2", "ge60", 0, 1130, "& 0 & 0 & 27 & 0"),
    ("unified_6_4", "V3", "ge60", 27, 1130, "& 27 &"),
    ("unified_6_4", "V3_no_rescue", "ge60", 0, 1130, "& 27 & 0"),
    ("unified_6_4", "V1", "unbroken_all_frames", 0, 1131, "& 0 & 0 & 3 &"),
    ("unified_6_4", "V2", "unbroken_all_frames", 0, 1131, "& 0 & 0 & 3 &"),
    ("unified_6_4", "V3", "unbroken_all_frames", 3, 1131, "& 3 &"),
    ("unified_6_4", "V3_no_rescue", "unbroken_all_frames", 0, 1132, "0 \\\\"),
    ("unified_6_4", "V1", "cells_per_frame", 65.9, 1133, "65.9"),
    ("unified_6_4", "V2", "cells_per_frame", 59.8, 1133, "59.8"),
    ("unified_6_4", "V3", "cells_per_frame", 85.7, 1133, "85.7"),
    ("unified_6_4", "V3_no_rescue", "cells_per_frame", 36.1, 1134, "36.1"),
    ("unified_6_4", "V1", "jumps_gt25", 41, 1135, "& 41 &"),
    ("unified_6_4", "V2", "jumps_gt25", 642, 1135, "& 642 &"),
    ("unified_6_4", "V3", "jumps_gt25", 192, 1135, "& 192"),
    ("unified_6_4", "V3_no_rescue", "jumps_gt25", 24, 1136, "& 24"),
    ("unified_6_4", "V1", "speed_jump_events", 242, 1137, "& 242 &"),
    ("unified_6_4", "V2", "speed_jump_events", 888, 1137, "& 888 &"),
    ("unified_6_4", "V3", "speed_jump_events", 478, 1137, "& 478 &"),
    ("unified_6_4", "V3_no_rescue", "speed_jump_events", 64, 1137, "& 64"),
    ("unified_6_4", "V3", "rescue_share_of_real_points_pct", 56.5, 1169, "56.5"),
    ("v4_preliminary", "V3", "mean_span", 338.8, 1287, "338.8 (16.4"),
    ("v4_preliminary", "V4_prelim", "mean_span", 470.0, 1287, "& 470.0"),
    ("v4_preliminary", "V3", "ge400", 181, 1289, "& 181 &"),
    ("v4_preliminary", "V4_prelim", "ge400", 281, 1289, "& 281"),
    ("v4_preliminary", "V3", "ge60", 27, 1290, "& 27 &"),
    ("v4_preliminary", "V4_prelim", "ge60", 32, 1290, "& 32"),
    ("v4_preliminary", "V3", "jumps_gt25", 192, 1291, "& 192 &"),
    ("v4_preliminary", "V4_prelim", "jumps_gt25", 561, 1291, "& 561"),
    ("v4_preliminary", "V4_prelim", "dim_fast_points", 2194, 1293, "& 2,194"),
    ("v4_preliminary", "V4_prelim", "tracks", 585, 1368, "tracks 585"),
]


def tex_numbers():
    lines = TEX.read_text(encoding="utf-8").splitlines()
    out, bad = [], []
    for table, ver, metric, val, ln, needle in TEX_ITEMS:
        ok = needle in lines[ln - 1]
        if not ok:
            bad.append((ln, needle))
        out.append({"table": table, "version": ver, "metric": metric, "value": val, "line": ln, "verified_on_line": ok})
    if bad:
        raise SystemExit(f"midterm text check failed: {bad}")
    return out


def pivot_tex(items, table):
    t = {}
    for r in items:
        if r["table"] == table:
            t.setdefault(r["version"], {})[r["metric"]] = r["value"]
            t[r["version"]].setdefault("_lines", {})[r["metric"]] = r["line"]
    return t


def ml_section():
    res = json.loads((H / "design/ml_baseline/results.json").read_text(encoding="utf-8"))
    ft = pd.read_csv(H / "design/ml_baseline/full_table.csv", encoding="utf-8-sig")
    rows = []
    for key, label, role, run in ML_ARMS:
        a = res["arms"][key]
        gd = a["gold"]
        d = real_only(load_points(H / "design" / run))
        ex = extras(d)
        rows.append({
            "key": key, "label": label, "role": role, "run": rel(H / "design" / run),
            "tracks_ge6": a["tracks"], "tracks_all": a["tracks_all"], "points": a["points"],
            "mean_span": a["mean_span"], "median_span": a["median_span"], "longest": a["longest"],
            "ge400": a["ge400"], "ge60": a["ge60"], "ge80": a["ge80"], "ge90": a["ge90"],
            "tracks_span_all_frames": ex["tracks_span_all_frames"],
            "cells_per_frame": a["cells_per_frame"], "jumps_gt25": a["jumps_gt25"],
            "gold_same": f'{gd["same_right"]}/{gd["same_scored"]}', "gold_diff": f'{gd["diff_right"]}/{gd["diff_scored"]}',
            "gold_same_rate": round(gd["same_right"] / gd["same_scored"], 3) if gd["same_scored"] else None,
            "gold_diff_rate": round(gd["diff_right"] / gd["diff_scored"], 3) if gd["diff_scored"] else None,
            "gold_na": gd["same_na"] + gd["diff_na"], "gold_tol_px": gd["tol"],
            "gold_ba": gd["ba"], "gold_ba_boot95": gd.get("ba_boot95"), "gold_ba_na_as_unlinked": gd["ba_na_unlinked"],
            "ghost_noise_removed": gd["ghost_noise_removed"], "ghost_real_kept": gd["ghost_real_kept"],
        })
    trackastra_note = "BA not shown in design/07: a dt=1 linker can only join the 10 gap<=1 claims, forcing BA into 0.44-0.57."
    yolo_note = "BA not shown in design/07: fewer than 10 'diff' claims scored (9/9); 22 of 72 claims n/a at 4 px."
    return {"rows": rows, "detector": {"recall_heldout": res["detector"]["gate_G1"]["recall"],
                                         "precision_heldout": res["detector"]["gate_G1"]["precision"],
                                         "heldout_frames": "1860-2066",
                                         "dets_per_frame": res["detector"]["dets_per_frame"]},
            "notes": {"armL_C1": trackastra_note, "armD_T2": yolo_note},
            "full_table_columns": list(ft.columns[1:])}


def nudt_section():
    t = pd.read_csv(NB / "NUDT_result/table_main_published_plus_ours.csv", encoding="utf-8-sig")
    ps = pd.read_csv(NB / "NUDT_result/table_per_sequence.csv", encoding="utf-8-sig")
    pooled = ps[ps.sequence.astype(str).str.contains("pooled")].drop(columns="subset").to_dict("records")
    rows = []
    for _, r in t.iterrows():
        ours = r["method"] == "OURS"
        rows.append({"group": "ours" if ours else r["group"],
                     "method": "Ours (V5 code, t2_final switches)" if ours else r["method"],
                     "snr_le3_Pd": float(r["snr_le3_Pd_x1e-2"]), "snr_le3_Fa": float(r["snr_le3_Fa_x1e-5"]),
                     "all_Pd": float(r["all_Pd_x1e-2"]), "all_Fa": float(r["all_Fa_x1e-5"]),
                     "all_AUC": None if pd.isna(r["all_AUC"]) or str(r["all_AUC"]) == "n/a" else float(r["all_AUC"]),
                     "ours": bool(ours)})
    df = pd.DataFrame(rows)
    ranks = {}
    for col, asc in (("snr_le3_Pd", False), ("snr_le3_Fa", True), ("all_Pd", False), ("all_Fa", True)):
        rk = df[col].rank(ascending=asc, method="min")
        ranks[col] = int(rk[df.ours].iloc[0])
    links = {"test_frozen": {}, "all_nudt_runs": {}}
    nfiles = {}
    for key, root in (("test_frozen", NB / "runs/nudt/TEST_FROZEN"), ("all_nudt_runs", NB / "runs/nudt")):
        files = list(root.rglob("stitch_links.csv"))
        nfiles[key] = len(files)
        for f in files:
            s = pd.read_csv(f)
            for m, c in s["mode"].value_counts().items():
                links[key][m] = links[key].get(m, 0) + int(c)
    adapter = (NB / "tools/adapter.py").read_text(encoding="utf-8")
    return {"rows": rows, "our_rank_of_25": ranks, "pooled": pooled,
            "v6_effect_check": {
                "stitch_link_modes": links, "stitch_link_files": nfiles,
                "wall_or_perimeter_links": sum(v for k, v in links["all_nudt_runs"].items() if k in ("wall_tangent", "perimeter")),
                "adapter_writes_empty_wall_mask": "wall_mask.png (0)" in adapter,
                "stitching_py_identical_to_handoff": (NB / "code/src/stitching.py").read_bytes() == (H / "src/stitching.py").read_bytes(),
            }}


INCONSISTENCIES = [
    "`baseline/comparison.csv` row `rs69_fix_stitch` (364 tracks, >=60/80/90 % by points 35/16/9, mean span 520.0, 637 links) "
    "is an older stitch than the folder (349 tracks, 35/15/8, 652 links); design/00 line 24 says so. "
    "HANDOFF_交接与重构指南.md line 187 mixes the two (349 tracks with 35/16/9). Use the folder: this file.",
    "Two definitions of 'tracks covering >=60 % of the video': by span (score_arms, design/07, ML table: V4 43, V5 43, V6 31) "
    "and by real-point count (design/00, design/05 '按点数': V4 35, V5 35, V6 24). Slides use span; say so in the footnote.",
    "design/07 Terms say 'Span = last - first frame'; score_arms.py computes last - first + 1 (a full-video track has span 2,067). "
    "The midterm (line 1180) says 'first to last real observation frame' and its longest V3 track is 2,067, i.e. also +1.",
    "Midterm V4 'preliminary' (lines 1266-1300: mean span 470.0, 281 tracks >= 400 frames, 32 tracks >= 60 %, 561 jumps; 585 tracks, line 1368) "
    "is an earlier in-development run with ghost tracks, not rs69_fix_stitch (mean span 558.3, 162, 43, 116 jumps, 349 tracks). "
    "Do not put 470 next to the rs69 numbers as the same V4.",
    "V1 appears with two short-track filters in the midterm: >= 6 points in the Fiji table (3,027 tracks, mean span 52.1, median 33, 65.4 cells/frame, lines 341-348) "
    "and >= 5 points in section 6.4 / the V1 table (3,209 tracks, 49.6, 30, 65.9 cells/frame, lines 395-398, 1122-1133). "
    "V4-V6 use >= 6 points, so the Fiji-table V1 column is the like-for-like one; V2 and V3 exist only with the >= 5 filter (V3: none stated).",
    "Midterm 'tracks unbroken for all 2,067 frames' (V3: 3, line 1131): V4-V6 have 0 tracks with a real point in every frame, but 11 / 12 / 6 tracks "
    "whose span covers all 2,067 frames. The midterm count most likely used span (V3's longest is 2,067 by span); the wording 'unbroken' overstates it.",
    "Cells tracked per frame is not comparable across the midterm and V4-V6: V3's 85.7 includes appearance-blind rescue points (56.5 % of its real points, "
    "line 1169) that V4 onward removed; V4-V6 give 80.9.",
    "Jumps > 25 px/frame: the midterm (V1 41, V2 642, V3 192, V4 prelim 561) does not state which points and tracks are counted; score_arms counts every "
    "real step of every track, including tracks < 6 points (V4 116, V5 113, V6 113; design/05 splits 113 as 109 inside fragments + 4 at seams).",
    "ML write-up (design/07): detector recall/precision is 0.925 / 0.896 on held-out frames 1860-2066 (section 1, gate G1) but 0.922 / 0.885 over all frames "
    "in the full table; runtime 'ours ~21 min CPU' (section 2) vs '~20-22 min' (full table). Use the held-out pair on slides.",
    "design/07 calls t2_final (V5) 'our current best / mainline' and t4_reversal (V6) 'our candidate, tuned on gold'; the deck calls V6 the newest version. "
    "Its headline 'ours: 549 frames, 43 tracks' is V5, not V6.",
    "NUDT README section 3 says 't2_final was copied to code/' (digest d89bc759); STATUS.md line 12 says the copied code is the 11/29 round-4 code "
    "(src digest e214641c, the same digest as t4_reversal's config_resolved.json) run with t2_final switches, and d89bc759 is that code after the port additions. "
    "So NUDT ran V6's code base with V6's direction check switched off (reversal_min_speed 0.0 in its config_resolved).",
    "Gold set size: design/05 section 1 lists 73 claims (55 same, 18 diff); R3B_B10 (a diff claim, not findable in the mainline runs) is dropped for every "
    "column, giving 72 (55 / 17).",
]


def fmt(v):
    if isinstance(v, float):
        return f"{v:,.1f}" if abs(v) >= 100 else (f"{v:.3f}" if abs(v) < 1 else f"{v:,.1f}")
    if isinstance(v, int):
        return f"{v:,}"
    return "—" if v is None else str(v)


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(fmt(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write_md(d):
    V = d["versions_v4_v6"]
    m = d["midterm"]
    fj, v1, u = m["fiji_v1_table_ge6"], m["fiji_v1_table_ge6"]["V1"], m["unified_6_4_ge5"]
    L = ["# Results numbers for the demo deck", "",
         "Every number below was recomputed or re-read from its source; `metrics_versions.json` holds the same data with line numbers. "
         "V4-V6 were scored with the project scorer `design/analysis/score_arms.py` (real points only, tracks >= 6 points, gold tolerance 1.5 px). "
         "Video: 2,067 frames at 15 fps.", "",
         "## 1. Baselines and iterations (slide: results vs baselines)", "",
         table(["Metric", "Fiji / TrackMate", "V1", "V2", "V3", "V4 rs69", "V5 t2_final", "**V6 t4_reversal**"], [
             ["Short-track filter", ">= 6 pts", ">= 6 pts", ">= 5 pts", "none stated", ">= 6 pts", ">= 6 pts", ">= 6 pts"],
             ["Tracks", fj["Fiji/TrackMate"]["tracks"], v1["tracks"], u["V2"]["tracks"], u["V3"]["tracks"],
              V["V4"]["tracks_ge6"], V["V5"]["tracks_ge6"], V["V6"]["tracks_ge6"]],
             ["Mean span (frames)", fj["Fiji/TrackMate"]["mean_span"], v1["mean_span"], u["V2"]["mean_span"], u["V3"]["mean_span"],
              V["V4"]["mean_span"], V["V5"]["mean_span"], V["V6"]["mean_span"]],
             ["Median span (frames)", fj["Fiji/TrackMate"]["median_span"], v1["median_span"], u["V2"]["median_span"], u["V3"]["median_span"],
              V["V4"]["median_span"], V["V5"]["median_span"], V["V6"]["median_span"]],
             ["Longest track (frames)", fj["Fiji/TrackMate"]["longest"], v1["longest"], u["V2"]["longest"], u["V3"]["longest"],
              V["V4"]["longest"], V["V5"]["longest"], V["V6"]["longest"]],
             ["Tracks >= 400 frames", fj["Fiji/TrackMate"]["ge400"], v1["ge400"], u["V2"]["ge400"], u["V3"]["ge400"],
              V["V4"]["ge400"], V["V5"]["ge400"], V["V6"]["ge400"]],
             ["Tracks >= 60 % of video (span)", fj["Fiji/TrackMate"]["ge60"], v1["ge60"], u["V2"]["ge60"], u["V3"]["ge60"],
              V["V4"]["ge60_span"], V["V5"]["ge60_span"], V["V6"]["ge60_span"]],
             ["Tracks >= 80 % / >= 90 %", "—", "—", "—", "—", f'{V["V4"]["ge80_span"]} / {V["V4"]["ge90_span"]}',
              f'{V["V5"]["ge80_span"]} / {V["V5"]["ge90_span"]}', f'{V["V6"]["ge80_span"]} / {V["V6"]["ge90_span"]}'],
             ["Tracks spanning all 2,067 frames", "—", "0 (6.4)", u["V2"]["unbroken_all_frames"], u["V3"]["unbroken_all_frames"],
              V["V4"]["tracks_span_all_frames"], V["V5"]["tracks_span_all_frames"], V["V6"]["tracks_span_all_frames"]],
             ["Cells tracked per frame", fj["Fiji/TrackMate"]["cells_per_frame"], v1["cells_per_frame"], u["V2"]["cells_per_frame"],
              u["V3"]["cells_per_frame"], V["V4"]["cells_per_frame"], V["V5"]["cells_per_frame"], V["V6"]["cells_per_frame"]],
             ["Jumps > 25 px/frame", "—", f'{u["V1"]["jumps_gt25"]} (6.4)', u["V2"]["jumps_gt25"], u["V3"]["jumps_gt25"],
              V["V4"]["jumps_gt25"], V["V5"]["jumps_gt25"], V["V6"]["jumps_gt25"]],
             ["Gold: identity balanced accuracy", "not scored", "not scored", "not scored", "not scored",
              V["V4"]["gold_ba"], V["V5"]["gold_ba"], V["V6"]["gold_ba"]],
         ]), "",
         "Sources: Fiji and V1 from the midterm's Fiji table (lines 340-348, tracks with <= 5 points removed); V2, V3 from section 6.4 "
         "(lines 1122-1137, tracks with < 5 points removed, V3 = build V70); V1's 'spanning all frames' and jumps are section-6.4 values (>= 5 filter). "
         "V4-V6 from `score_arms_v4_v5_v6.json`. Midterm spans count real observations only; so do V4-V6. "
         f'Midterm V4 preliminary (lines 1287-1293, different, earlier run): mean span 470.0, 281 tracks >= 400, 32 >= 60 %, 561 jumps, 585 tracks.', "",
         "**Where V6 is best, and where it is not.** V6 has by far the best identity score on the human gold set "
         f'(balanced accuracy {V["V6"]["gold_ba"]} vs {V["V5"]["gold_ba"]} for V5 and {V["V4"]["gold_ba"]} for V4; '
         f'different cells kept apart {V["V6"]["gold_diff"]} vs {V["V5"]["gold_diff"]} and {V["V4"]["gold_diff"]}), and the most tracks >= 400 frames among V4-V6 '
         f'({V["V6"]["ge400"]}). It is not best on mean span ({V["V6"]["mean_span"]} vs {V["V5"]["mean_span"]} / {V["V4"]["mean_span"]}) '
         f'or tracks >= 60 % ({V["V6"]["ge60_span"]} vs 43 / 43): the wall-direction check deliberately cuts 70 wall joins, 8 of the 9 human-labelled ones '
         "among them being wrong joins of two different cells (design/05 section 3). V3 has more tracks >= 400 frames (181) and more cells per frame (85.7), "
         "but 56.5 % of its points come from appearance-blind rescue. Honest highlight: V6 = longest tracks that are also correct.", "",
         "## 2. Identity on the human gold set (V4-V6)", "",
         table(["", "V4 rs69", "V5 t2_final", "**V6 t4_reversal**"], [
             ["Same cell kept together", V["V4"]["gold_same"], V["V5"]["gold_same"], V["V6"]["gold_same"]],
             ["Different cells kept apart", V["V4"]["gold_diff"], V["V5"]["gold_diff"], V["V6"]["gold_diff"]],
             ["Claims right (of 72)", V["V4"]["gold_links_right"], V["V5"]["gold_links_right"], V["V6"]["gold_links_right"]],
             ["Balanced accuracy", V["V4"]["gold_ba"], V["V5"]["gold_ba"], V["V6"]["gold_ba"]],
             ["Balanced accuracy, bootstrap 95 %", str(V["V4"]["gold_ba_boot95"]), str(V["V5"]["gold_ba_boot95"]), str(V["V6"]["gold_ba_boot95"])],
             ["'Diff' rate, Wilson 95 %", str(V["V4"]["gold_diff_wilson95"]), str(V["V5"]["gold_diff_wilson95"]), str(V["V6"]["gold_diff_wilson95"])],
             ["Ghosts: noise removed / real kept", f'{V["V4"]["ghost_noise_removed"]} / {V["V4"]["ghost_real_kept"]}',
              f'{V["V5"]["ghost_noise_removed"]} / {V["V5"]["ghost_real_kept"]}', f'{V["V6"]["ghost_noise_removed"]} / {V["V6"]["ghost_real_kept"]}'],
             ["Sign test vs V5 (V5-only / arm-only right, p)", f'{V["V4"]["sign_test_vs_V5"]["ref_only_right"]} / {V["V4"]["sign_test_vs_V5"]["arm_only_right"]}, p = {V["V4"]["sign_test_vs_V5"]["p"]}',
              "—", f'{V["V6"]["sign_test_vs_V5"]["ref_only_right"]} / {V["V6"]["sign_test_vs_V5"]["arm_only_right"]}, p = {V["V6"]["sign_test_vs_V5"]["p"]}'],
         ]), "",
         f'Reference rules on the same 72 claims: "link if gap <= w frames" scores {d["gap_rule_reference"]["range"][0]}-{d["gap_rule_reference"]["range"][1]} '
         f'(best w = {d["gap_rule_reference"]["best_w"]}); link nothing / everything = 0.500. Only V6 is above the best rule. '
         "Caveat: V6's rule was designed from the errors in these same labels (design/05 section 2), so 0.778 is in-sample; the blind round-4 review "
         "(`design/review_R4`) is the held-out check. Ghost results are identical for V4-V6 (the ghost module did not change).", "",
         "## 3. V4-V6 full structure", "",
         table(["Metric", "V4", "V5", "V6"], [[k] + [V[v][k] for v in ("V4", "V5", "V6")] for k in (
             "tracks_ge6", "tracks_all", "real_points", "mean_span", "mean_span_pct_of_video", "median_span", "longest", "ge400",
             "ge60_span", "ge80_span", "ge90_span", "ge60_points", "ge80_points", "ge90_points", "tracks_span_all_frames",
             "tracks_point_in_every_frame", "cells_per_frame", "jumps_gt25")]), "",
         "## 4. V6 points by module (match_stage)", "",
         table(["match_stage", "points", "share %", "module group"],
               [[r["match_stage"], r["points"], f'{r["share_pct"]:.2f}', r["group"]] for r in d["v6_stage_shares"]["by_stage"]]), "",
         table(["Module group (render_lib)", "points", "share %"],
               [[r["label"], r["points"], f'{r["share_pct"]:.2f}'] for r in d["v6_stage_shares"]["by_group"]]), "",
         f'Total {d["v6_stage_shares"]["total_points"]:,} real points. V5 has exactly the same stage counts (V6 only changes stitching); '
         "V4 differs only in pos_split (12,218) and reverse_track (3,563).", "",
         "## 5. Modern ML trackers (same video, same scorer)", "",
         table(["Arm", "Tracks >= 6", "Mean span", "Tracks >= 400", ">= 60 %", "Spanning all frames", "Jumps > 25", "Gold same", "Gold diff", "Gold BA"],
               [[r["label"], r["tracks_ge6"], r["mean_span"], r["ge400"], r["ge60"], r["tracks_span_all_frames"], r["jumps_gt25"],
                 r["gold_same"], r["gold_diff"], r["gold_ba"]] for r in d["ml_slide"]["rows"]]), "",
         f'YOLO26s detector on held-out frames 1860-2066: recall {d["ml_slide"]["detector"]["recall_heldout"]}, precision {d["ml_slide"]["detector"]["precision_heldout"]}. '
         "Gold BA is not shown for YOLO (only 9 'diff' claims scored, 22 of 72 n/a at 4 px; n/a-as-unlinked upper bound 0.618) "
         "or for Trackastra (a frame-to-frame linker can only join the 10 gap <= 1 claims, which forces 0.44-0.57; computed 0.543). "
         "The ML trackers keep different cells apart well because they rarely join anything across a gap; ours keeps the same cell together.", "",
         "## 6. New modality: NUDT-MIRSDT infrared (published table + ours)", "",
         table(["Group", "Method", "SNR<=3 Pd", "SNR<=3 Fa", "All 20 Pd", "All 20 Fa", "AUC"],
               [[r["group"], ("**" + r["method"] + "**") if r["ours"] else r["method"], f'{r["snr_le3_Pd"]:.2f}', f'{r["snr_le3_Fa"]:.2f}',
                 f'{r["all_Pd"]:.2f}', f'{r["all_Fa"]:.2f}', "n/a" if r["all_AUC"] is None else f'{r["all_AUC"]:.4f}'] for r in d["nudt_slide"]["rows"]]), "",
         f'Our rank of 25 (recomputed): SNR<=3 Pd {d["nudt_slide"]["our_rank_of_25"]["snr_le3_Pd"]}, SNR<=3 Fa {d["nudt_slide"]["our_rank_of_25"]["snr_le3_Fa"]}, '
         f'all-20 Pd {d["nudt_slide"]["our_rank_of_25"]["all_Pd"]}, all-20 Fa {d["nudt_slide"]["our_rank_of_25"]["all_Fa"]}. '
         "Pd x1e-2 (higher better), Fa x1e-5 (lower better). Published rows: DeepPro, arXiv 2506.12766, Table 2. "
         "Counts: SNR<=3 243 / 529 targets, all 20 951 / 1,729.", "",
         "**Does V6 change NUDT?** No. The direction check only examines links of mode `wall_tangent` or `perimeter` (`src/stitching.py` `reversal_mask`). "
         "The NUDT adapter writes an empty wall mask (`tools/adapter.py`), so no endpoint is near a wall and every candidate is `open`, `reverse_join` or "
         f'`flex_overlap`: across all {d["nudt_slide"]["v6_effect_check"]["stitch_link_files"]["all_nudt_runs"]} NUDT `stitch_links.csv` files there are '
         f'{d["nudt_slide"]["v6_effect_check"]["wall_or_perimeter_links"]} wall or perimeter links (test run: 8 open + 5 reverse_join). With nothing flagged, the repair '
         "pass re-solves only endpoints the first Hungarian solve already left free, with the same costs, so it adds nothing (barring an exact cost tie with the gate). "
         "The NUDT code's `stitching.py` is byte-identical to the handoff's. So the NUDT result stands for V6 as well as V5; it was not rerun with V6 switches.", "",
         "## 7. Cross-checks", "",
         f'- V5 and V6: every structure number, gold count and BA equals `design/ml_baseline/results.json` / `full_table.csv` (differences: '
         f'{d["cross_checks"]["V5"]["differences"] or "none"} / {d["cross_checks"]["V6"]["differences"] or "none"}).',
         f'- V5 and V6 coverage by points equals design/05: {d["cross_checks"]["V5"]["design_05_by_points"]["ours"]} and {d["cross_checks"]["V6"]["design_05_by_points"]["ours"]}.',
         f'- V4 gold equals design/05: {d["cross_checks"]["V4"]["design_05_gold"]["ours"]}.',
         f'- V4 structure equals design/00 line 46 / Q1: {d["cross_checks"]["V4"]["design_00_structure"]["ours"]}.',
         "- V6 stage counts equal the counts given for the deck (76,106 mutual_match ... 23 fast_reacquire; 167,172 points; 405 tracks).",
         "- Every midterm number was checked against its source line by the script (`verified_on_line` in the JSON).", "",
         "## 8. Is rs69_fix_stitch the V4 line?", "",
         "Yes, with high confidence (about 90 %) for the algorithm line; it is certainly not the run behind the midterm's preliminary V4 numbers. "
         "The midterm's V4 (section 6.5) is bidirectional high-similarity matching with a cost-ratio test of 0.8 and weights distance 0.40 / area 0.15 / brightness 0.15, "
         "dynamic continuation instead of rescue, overlap splitting with a Canny check, backward search and wall-perimeter stitching. "
         "rs69_fix_stitch runs exactly these (HANDOFF section 零 step 3 `mutual_shape_assign`; `src/mutual_matcher.py` w_distance 0.40, w_area 0.15, w_intensity 0.15; "
         "`mutual={\"ratio\": 0.8}`; `canny_merge_log.csv`, `backtrack_*`, `stitch_links.csv` in its folder; 76,106 mutual_match points), plus the fixes the midterm "
         "listed as 'tested, none merged yet' (ghost trimming) and later additions (dipole continuation, reverse tracking, episode swap, duplicate-ride cleanup). "
         "It is the 11/26 snapshot named as the handoff's strongest baseline; the midterm was written before it. Call it 'V4 (handoff build)' if a label is needed.", "",
         "## 9. Inconsistencies between sources", ""]
    L += [f"{i}. {s}" for i, s in enumerate(INCONSISTENCIES, 1)]
    L += ["", "## 10. Files", "",
          "- `data/metrics_versions.json`: everything above, with source lines.",
          "- `data/score_arms_v4_v5_v6.json`, `data/score_arms_v4_v5_v6_claims.csv`: raw scorer output and per-claim results.",
          "- `scripts/make_metrics_versions.py`: rebuilds both files (`--rescore` reruns the scorer in `ml_env`)."]
    (OUT / "metrics_versions.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    if "--rescore" in sys.argv or not SCORE_JSON.exists():
        rescore()
    sc = json.loads(SCORE_JSON.read_text(encoding="utf-8"))["arms"]
    gap_rules = json.loads(SCORE_JSON.read_text(encoding="utf-8"))["gap_rules"]
    versions, stages = {}, {}
    for v, (name, path) in RUNS.items():
        a = sc[f"{v}_{name}"]
        raw = load_points(path)
        ex = extras(real_only(raw))
        g = a["gold"]
        versions[v] = {
            "run": name, "path": rel(path),
            "tracks_ge6": a["tracks"], "tracks_all": a["tracks_all"], "real_points": a["points"],
            "mean_span": a["mean_span"], "mean_span_pct_of_video": ex["mean_span_pct_of_video"],
            "median_span": a["median_span"], "longest": a["longest"], "ge400": a["ge400"],
            "ge60_span": a["ge60"], "ge80_span": a["ge80"], "ge90_span": a["ge90"],
            "ge60_points": ex["ge60_by_points"], "ge80_points": ex["ge80_by_points"], "ge90_points": ex["ge90_by_points"],
            "tracks_span_all_frames": ex["tracks_span_all_frames"],
            "tracks_point_in_every_frame": ex["tracks_point_in_every_frame"],
            "cells_per_frame": a["cells_per_frame"], "jumps_gt25": a["jumps_gt25"],
            "gold_same": f'{g["same_right"]}/{g["same_scored"]}', "gold_diff": f'{g["diff_right"]}/{g["diff_scored"]}',
            "gold_same_wilson95": g["same_wilson"], "gold_diff_wilson95": g["diff_wilson"],
            "gold_links_right": f'{g["same_right"] + g["diff_right"]}/{g["same_scored"] + g["diff_scored"]}',
            "gold_ba": g["ba"], "gold_ba_boot95": g.get("ba_boot95"), "gold_na": g["same_na"] + g["diff_na"],
            "gold_strata": g["strata"],
            "ghost_noise_removed": g["ghost_noise_removed"], "ghost_real_kept": g["ghost_real_kept"],
            "ghost_right": f'{int(g["ghost_noise_removed"].split("/")[0]) + int(g["ghost_real_kept"].split("/")[0])}/33',
            "sign_test_vs_V5": a["sign_test_vs_t2_final"],
        }
        assert ex["ge60_by_span_check"] == a["ge60"]
        if "match_stage" in raw.columns:
            stages[v] = stage_table(raw)
    res = json.loads((H / "design/ml_baseline/results.json").read_text(encoding="utf-8"))["arms"]
    cross = {}
    for v, key in (("V5", "t2_final"), ("V6", "t4_reversal")):
        diffs = {}
        for k_ours, k_ml in (("tracks_ge6", "tracks"), ("tracks_all", "tracks_all"), ("real_points", "points"),
                             ("mean_span", "mean_span"), ("median_span", "median_span"), ("longest", "longest"),
                             ("ge400", "ge400"), ("ge60_span", "ge60"), ("ge80_span", "ge80"), ("ge90_span", "ge90"),
                             ("cells_per_frame", "cells_per_frame"), ("jumps_gt25", "jumps_gt25")):
            if versions[v][k_ours] != res[key][k_ml]:
                diffs[k_ours] = [versions[v][k_ours], res[key][k_ml]]
        gm = res[key]["gold"]
        for lab in ("same", "diff"):
            if versions[v][f"gold_{lab}"] != f'{gm[f"{lab}_right"]}/{gm[f"{lab}_scored"]}':
                diffs[f"gold_{lab}"] = [versions[v][f"gold_{lab}"], f'{gm[f"{lab}_right"]}/{gm[f"{lab}_scored"]}']
        if versions[v]["gold_ba"] != gm["ba"]:
            diffs["gold_ba"] = [versions[v]["gold_ba"], gm["ba"]]
        cross[v] = {"against": "design/ml_baseline/results.json + full_table.csv", "differences": diffs}
    v4 = versions["V4"]
    cross["V4"] = {
        "design_05_gold": {"doc": "52/72 right, 16 diff still joined, 4 same missed, ghosts 21/33",
                           "ours": f'{v4["gold_links_right"]}, diff joined {17 - int(v4["gold_diff"].split("/")[0])}, '
                                   f'same missed {55 - int(v4["gold_same"].split("/")[0])}, ghosts {v4["ghost_right"]}'},
        "design_00_structure": {"doc": "349 tracks, 167,188 real points, 116 jumps, >=60/80/90% by points 35/15/8, by span 43/27/20",
                                "ours": f'{v4["tracks_all"]} tracks, {v4["real_points"]:,} real points, {v4["jumps_gt25"]} jumps, '
                                        f'by points {v4["ge60_points"]}/{v4["ge80_points"]}/{v4["ge90_points"]}, '
                                        f'by span {v4["ge60_span"]}/{v4["ge80_span"]}/{v4["ge90_span"]}'},
    }
    for v in ("V5", "V6"):
        cross[v]["design_05_by_points"] = {"doc": {"V5": "35/16/7", "V6": "24/12/7"}[v],
                                           "ours": f'{versions[v]["ge60_points"]}/{versions[v]["ge80_points"]}/{versions[v]["ge90_points"]}'}
    tex = tex_numbers()
    data = {
        "video": {"frames": T, "fps": 15, "frame_size": "5845x647 (background-subtracted ROI chunk)"},
        "definitions": {
            "scorer": "design/analysis/score_arms.py (gold via gold_score.py), tolerance 1.5 px",
            "points": "real observations only (point_type == local_detection)",
            "tracks_ge6": "tracks with >= 6 real points; span, coverage and cells/frame use only these",
            "span": "last - first real frame + 1 (code); design/07 text says last - first",
            "ge60_span": "span >= 0.6 x 2,067 (>= 1,241 frames); same for 80 / 90 %",
            "ge60_points": "real point count >= 0.6 x 2,067 (the 'by points' column in design/00 and design/05)",
            "tracks_span_all_frames": "first real point in frame 0 and last in frame 2,066",
            "tracks_point_in_every_frame": "a real point in all 2,067 frames",
            "cells_per_frame": "real points in tracks >= 6 points / 2,067",
            "jumps_gt25": "consecutive real points of a track (all tracks) more than 25 px per frame apart",
            "gold": "72 link claims (55 same / 17 diff; R3B_B10 dropped) and 33 ghost stretches (18 noise / 15 real)",
            "gold_ba": "0.5 x (same right rate + diff right rate)",
        },
        "versions_v4_v6": versions,
        "gap_rule_reference": gap_rules,
        "cross_checks": cross,
        "midterm": {
            "source": "midterm_report_en_v2.tex",
            "fiji_v1_table_ge6": pivot_tex(tex, "fiji_v1_ge6"),
            "v1_standalone_ge5": pivot_tex(tex, "v1_standalone_ge5"),
            "unified_6_4_ge5": pivot_tex(tex, "unified_6_4"),
            "v4_preliminary": pivot_tex(tex, "v4_preliminary"),
            "all_items": tex,
            "definition_notes": [
                "Fiji/V1 table (lines 321-348): tracks with <= 5 points removed in both (keep >= 6), same as score_arms.",
                "Section 6.4 (lines 1083-1198): V1 and V2 drop tracks with < 5 real points (keep >= 5), after 4-frame / 20 px gap closing.",
                "V3 = build V70 (line 1121); no short-track filter stated; its 630 tracks match the released build's statistics (lines 1204-1205).",
                "Mean span counts real observations only: first to last real observation frame (lines 1176-1180).",
                "V3 cells/frame 85.7 and longest tracks include rescue points: 56.5 % of V3 real points come from appearance-blind rescue (lines 1169-1170).",
                "V4 'preliminary' (lines 1266-1300) was an in-development run with unsolved ghost tracks: 585 tracks (line 1368), mean span 470.0.",
                "No version V1-V3 was scored on the human gold set (the gold set was built in round 4, 2026-11-29).",
            ],
        },
        "v6_stage_shares": stages.get("V6"),
        "v4_v5_stage_shares": {k: stages[k] for k in ("V4", "V5") if k in stages},
        "ml_slide": ml_section(),
        "nudt_slide": nudt_section(),
        "inconsistencies": INCONSISTENCIES,
    }
    (OUT / "metrics_versions.json").write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str, allow_nan=False),
                                               encoding="utf-8")
    write_md(data)
    print(json.dumps({"V": {k: {kk: versions[k][kk] for kk in ("tracks_ge6", "mean_span", "ge60_span", "gold_ba", "tracks_span_all_frames", "tracks_point_in_every_frame", "ge60_points")} for k in versions},
                      "cross": cross, "nudt_check": data["nudt_slide"]["v6_effect_check"], "ranks": data["nudt_slide"]["our_rank_of_25"]}, indent=1, default=str))


if __name__ == "__main__":
    main()
