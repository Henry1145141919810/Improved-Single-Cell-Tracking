"""Score every arm and write Tables A/B (plan section 3) to design/ml_baseline/results_tables.md and results.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "analysis"))
from common import REC, T  # noqa: E402
import score_arms as sa  # noqa: E402

RUNS = {
    "fiji": (REC / "fiji", None),
    "simple": (REC / "simple", None),
    "t2_final": (sa.DEFAULT["t2_final"], 1.5),
    "t4_reversal": (sa.DEFAULT["t4_reversal"], 1.5),
    "dt1_reference": (REC / "dt1_reference", 1.5),
    "armL_C1": (REC / "armL_C1", 1.5),
    "armL_C2": (REC / "armL_C2", 1.5),
    "btours_T1": (REC / "btours_T1", 1.5),
    "btours_T2": (REC / "btours_T2", 1.5),
    "armD_T1": (REC / "armD_T1", None),
    "armD_T2": (REC / "armD_T2", None),
    "v7": (REC.parent / "v7/r5_final_strong", 1.5),   # V7 = r5_final_strong, teammate's delivered final table
}
SAME_NODES = {"t4_reversal", "dt1_reference", "armL_C1", "armL_C2", "btours_T1", "btours_T2"}


def detector_rows():
    sys.path.insert(0, str(HERE))
    from arm_d_yolo import CFG, load_dets
    d, side = load_dets()
    d = d[d.in_roi & (d.conf >= CFG["count_conf"])]
    det = pd.DataFrame({"frame": d.frame, "track_id": np.arange(len(d)), "x": d.cx, "y": d.cy, "point_type": "local_detection"})
    m = sa.match_to_ref(det, sa.load(sa.REF))
    g1 = json.loads((REC / "armD_train/gate_G1.json").read_text())
    return {"dets_per_frame": round(len(d) / T, 1), "match": m, "median_box_side": round(side, 1), "gate_G1": g1, "points": det}


def main():
    links = pd.read_csv(sa.ROOT / "design/gold/gold_links.csv", encoding="utf-8-sig")
    links = links[~links.gold_id.isin(sa.DROP_CLAIMS)].reset_index(drop=True)
    links["gap"] = links.b_frame - links.a_frame
    ghosts = pd.read_csv(sa.ROOT / "design/gold/gold_ghosts.csv", encoding="utf-8-sig")
    ref = sa.load(sa.REF)
    _, L_ref = sa.gold(ref, 1.5, links, ghosts)
    res = {"gap_rules": sa.gap_rules(links), "arms": {}}
    det = detector_rows() if (REC / "armD_train/raw_dets.npz").exists() else None
    if det:
        dp = det.pop("points")
        det["ghosts"] = {k: v for k, v in sa.gold(dp, 4.0, links, ghosts)[0].items() if k.startswith("ghost")}
    res["detector"] = det
    for name, (path, tol) in RUNS.items():
        if not Path(path).exists():
            continue
        d = sa.load(path)
        r = {**sa.structure(d)}
        if tol is None:
            mt = sa.match_to_ref(d, ref)
            r["match_tracks"] = mt
            tol = 4.0 if mt["median_offset"] <= 2 else 6.0
            r["gold_na_at_6"] = {k: v for k, v in sa.gold(d, 6.0, links, ghosts)[0].items() if k.endswith("_na")}
        r["gold"], L = sa.gold(d, tol, links, ghosts)
        r["sign_vs_t2_final"] = sa.sign_test(L_ref, L)
        if name in SAME_NODES:
            r["dt1_links"] = sa.link_agreement(d, ref)
        if name == "v7":   # own online points (96% shared with t2_final): report the agreement, score gold at 1.5 px
            r["match_tracks"] = sa.match_to_ref(d, ref)
        res["arms"][name] = r
    (HERE / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    (HERE / "results_tables.md").write_text(render(res), encoding="utf-8")
    write_full_table(res)
    print(render(res))


FULL_COLS = [
    ("fiji", "Fiji / TrackMate"), ("simple", "Simple baseline (V1)"),
    ("armD_T2", "YOLO26s + ByteTrack T2 (headline)"), ("armD_T1", "YOLO26s + ByteTrack T1 (stock)"),
    ("btours_T2", "ByteTrack T2 on our detections"), ("btours_T1", "ByteTrack T1 on our detections"),
    ("armL_C1", "Trackastra C1 on our detections (headline)"), ("armL_C2", "Trackastra C2 on our detections"),
    ("dt1_reference", "Δt=1 reference (ours cut at every gap)"),
    ("t2_final", "Ours: V5 t2_final"), ("t4_reversal", "Ours: V6 t4_reversal (tuned on gold)"),
    ("v7", "Ours: V7 r5_final_strong (final)"),
]
ROLE = {"fiji": "external baseline (classical)", "simple": "external baseline (our V1)",
        "armD_T2": "external ML baseline", "armD_T1": "external ML baseline, stock tracker",
        "btours_T2": "control: linker on our detections", "btours_T1": "control: linker on our detections",
        "armL_C1": "learned linker test (Δt=1 only)", "armL_C2": "learned linker test, footnote setting",
        "dt1_reference": "reference for the Δt=1 linker", "t2_final": "our V5 (reference for the controls)", "t4_reversal": "our V6, tuned on gold",
        "v7": "our final tracker"}
DETECTOR = {"armD_T2": "YOLO26s trained on our labels", "armD_T1": "YOLO26s trained on our labels",
            "fiji": "TrackMate LoG", "simple": "V1 rule detector", "v7": "ours, round-5 online"}
LINKER = {"fiji": "TrackMate Simple LAP", "simple": "V1 trackpy-style linking", "armD_T2": "ByteTrack, tuned (T2)", "armD_T1": "ByteTrack, stock (T1)", "btours_T2": "ByteTrack, tuned (T2)",
          "btours_T1": "ByteTrack, stock (T1)", "armL_C1": "Trackastra general_2d, img/5", "armL_C2": "Trackastra general_2d, img/20",
          "dt1_reference": "our links, cut at every gap", "t2_final": "ours (online + stitching)", "t4_reversal": "ours + wall direction check",
          "v7": "ours + soft stitching + dim-cell bridging"}


def full_rows(res):
    A, det = res["arms"], res.get("detector") or {}
    rt = runtimes()

    def g(c):
        return A[c]["gold"]

    def det_pf(c):
        if c.startswith("armD"):
            return f"{det['dets_per_frame']}"
        if c in ("fiji", "simple"):
            return f"{A[c]['points'] / T:.1f} (all spots in the export)"
        if c == "v7":
            return f"{A[c]['points'] / T:.1f} (final output)"
        return "83.5 (online)" if c in ("t2_final", "t4_reversal") else "80.9 (our final points)"

    def ba(c):
        if c.startswith("armL"):
            return "not shown: forced into 0.44–0.57 by construction"
        return "not shown (<10 diff scored)" if g(c)["ba"] is None else f"{g(c)['ba']:.3f} [{g(c)['ba_boot95'][0]:.2f}, {g(c)['ba_boot95'][1]:.2f}]"

    def ba_na(c):
        s = f"{g(c)['ba_na_unlinked']:.3f}"
        return s + f" (upper bound: {g(c)['diff_na']} n/a diff claims count as apart)" if g(c)["ba"] is None else s

    def na(c):
        s = f"{g(c)['tol']} px · {g(c)['same_na'] + g(c)['diff_na']}"
        if "gold_na_at_6" in A[c]:
            s += f" (6 px: {A[c]['gold_na_at_6']['same_na'] + A[c]['gold_na_at_6']['diff_na']})"
        return s

    def sign(c, key=None):
        if c == "t2_final":
            return "—"
        s = A[c]["sign_vs_t2_final"]
        s = s[key] if key else s
        p = "p < 0.0001" if s["p"] < 0.0001 else f"p = {s['p']:.4f}"
        return f"{s['ref_only_right']} / {s['arm_only_right']}, {p}"

    def runtime(c):
        if c in rt:
            return rt[c]
        tj = REC / c / "timings.json"
        t = json.loads(tj.read_text()) if tj.exists() else {}
        if c.startswith("btours"):
            return f"{t['track_wall_s']} s tracking (CPU, load not recorded)"
        if c.startswith("armL"):
            tot = t["masks_s_shared"] + t["features_s"] + t["windows_predict_s"] + t["graph_greedy_s"]
            return f"{tot / 60:.1f} min (CPU + ~20 s GPU; {idle_label(t['machine_at_start'])}, upper bound)"
        if c == "dt1_reference":
            return "seconds (CPU)"
        if c in ("fiji", "simple"):
            return "teammate run (see its settings)"
        if c == "v7":
            return "~1 h 37 min (CPU, teammate's laptop: r5_v4 run ~1 h 30 min + offline scripts 4.3 + 2.2 min)"
        return "~20–22 min (CPU, earlier record)"

    st = lambda c, k: f"{g(c)['strata'][k]['diff']} · {g(c)['strata'][k]['same']}"  # noqa: E731
    return [
        ("Role", lambda c: ROLE[c]),
        ("Detector", lambda c: DETECTOR.get(c, "ours (t2_final points)" if c not in ("t2_final", "t4_reversal") else "ours")),
        ("Linker", lambda c: LINKER[c]),
        ("Detections per frame (detector output)", det_pf),
        ("Detections matched to ours, 1:1 ≤4 px (recall / precision)",
         lambda c: f"{det['match']['shift+0']['recall4']:.3f} / {det['match']['shift+0']['precision4']:.3f}" if c.startswith("armD")
         else (f"{A[c]['match_tracks']['shift+0']['recall4']:.3f} / {A[c]['match_tracks']['shift+0']['precision4']:.3f}"
               if c in ("fiji", "simple") else ("%.3f / %.3f (against V5's points)" % (A[c]['match_tracks']['shift+0']['recall4'], A[c]['match_tracks']['shift+0']['precision4'])
                                                 if c == "v7" else "— (our points)"))),
        ("Points in output", lambda c: f"{A[c]['points']:,}"),
        ("Cells tracked per frame (tracks ≥6 points)", lambda c: f"{A[c]['cells_per_frame']}"),
        ("Tracks ≥6 points / all", lambda c: f"{A[c]['tracks']:,} / {A[c]['tracks_all']:,}"),
        ("Mean / median span (frames)", lambda c: f"{A[c]['mean_span']} / {A[c]['median_span']:.0f}"),
        ("Longest track (frames)", lambda c: f"{A[c]['longest']:,}"),
        ("Tracks ≥400 frames", lambda c: f"{A[c]['ge400']}"),
        ("Tracks ≥60 / 80 / 90% of video", lambda c: f"{A[c]['ge60']} / {A[c]['ge80']} / {A[c]['ge90']}"),
        ("Jumps >25 px/frame (all points)", lambda c: f"{A[c]['jumps_gt25']}"),
        ("Δt=1 links shared with t2_final / contradicting",
         lambda c: f"{A[c]['dt1_links']['shared_frac_of_ref']:.4f} / {A[c]['dt1_links']['contradicting']:,}" if "dt1_links" in A[c]
         else ("1.0000 / 0" if c == "t2_final" else "— (different points)")),
        ("Gold \"same\" kept together [Wilson 95%]",
         lambda c: f"{g(c)['same_right']}/{g(c)['same_scored']} [{g(c)['same_wilson'][0]:.2f}, {g(c)['same_wilson'][1]:.2f}]"),
        ("Gold \"diff\" kept apart [Wilson 95%]",
         lambda c: f"{g(c)['diff_right']}/{g(c)['diff_scored']} [{g(c)['diff_wilson'][0]:.2f}, {g(c)['diff_wilson'][1]:.2f}]"),
        ("Gold balanced accuracy [bootstrap 95%]", ba),
        ("Gold balanced accuracy, n/a as unlinked", ba_na),
        ("Gold tolerance · n/a claims", na),
        ("Gold gap ≤1 (diff · same)", lambda c: st(c, "gap<=1")),
        ("Gold gap 2–4 (diff · same)", lambda c: st(c, "gap 2-4")),
        ("Gold gap 5–30 (diff · same)", lambda c: st(c, "gap 5-30")),
        ("Gold gap >30 (diff · same)", lambda c: st(c, "gap>30")),
        ("Sign test vs t2_final, pooled (t2-only / arm-only right)", sign),
        ("Sign test, \"same\" claims", lambda c: sign(c, "same")),
        ("Sign test, \"diff\" claims", lambda c: sign(c, "diff")),
        ("Ghosts: noise removed · real kept (output points)", lambda c: f"{g(c)['ghost_noise_removed']} · {g(c)['ghost_real_kept']}"),
        ("Ghosts, detector level (YOLO boxes conf ≥0.25)",
         lambda c: f"{det['ghosts']['ghost_noise_removed']} · {det['ghosts']['ghost_real_kept']}" if c.startswith("armD") and "ghosts" in det else "—"),
        ("Training labels", lambda c: "27,345 pseudo-label boxes from t2_final" if c.startswith("armD")
         else ("none (pretrained)" if c.startswith("armL") else "none")),
        ("Runtime", runtime),
    ]


def write_full_table(res):
    import csv
    rows = full_rows(res)
    cells = [[label] + [fn(k) if k in res["arms"] else ("TBD" if k in ("fiji", "simple") else "not run")
                        for k, _ in FULL_COLS] for label, fn in rows]
    header = ["Metric (full 2,067 frames)"] + [h for _, h in FULL_COLS]
    with open(HERE / "full_table.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(cells)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in cells]
    (HERE / "full_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    refresh_doc({"full_table": "\n".join(md), "main_table": main_table_md(res), "control_table": control_table_md(res)})


DOC = sa.ROOT / "design/07_ML_baseline_results.md"


def md_table(cols, rows, res):
    A = res["arms"]
    out = ["| | " + " | ".join(h for _, h in cols) + " |", "|" + "---|" * (1 + len(cols))]
    for label, fn in rows:
        out.append(f"| {label} | " + " | ".join(fn(k) if k in A else ("TBD" if k in ("fiji", "simple") else "not run") for k, _ in cols) + " |")
    return "\n".join(out)


def short_runtime(c):
    if c == "armD_T2":
        trn = json.loads((REC / "armD_train/train_timings.json").read_text())["train_wall_s"]
        de = json.loads((REC / "armD_train/detect_timings.json").read_text())["detect_wall_s"]
        tk = json.loads((REC / "armD_T2/timings.json").read_text())["track_wall_s"]
        return f"{(trn + de) / 60:.0f} min GPU + {tk:.0f} s CPU"
    if c.startswith("armL"):
        t = json.loads((REC / c / "timings.json").read_text())
        return f"≤{(t['masks_s_shared'] + t['features_s'] + t['windows_predict_s'] + t['graph_greedy_s']) / 60:.1f} min (machine busy)"
    if c == "v7":
        return "~1 h 37 min CPU (other machine)"
    return "teammate run" if c in ("fiji", "simple") else "~21 min CPU"


def main_table_md(res):
    A, det = res["arms"], res["detector"]
    g1 = det["gate_G1"]
    what = {"fiji": "TrackMate LoG detector + LAP linker", "simple": "V1 rule detector + trackpy-style linking",
            "armD_T2": "YOLO26s detector trained on our labels + ByteTrack", "armL_C1": "pretrained Trackastra linker on our detections",
            "t2_final": "our tracker, V5", "v7": "our final tracker, V7 (round 5)"}
    cols = [("fiji", "Fiji / TrackMate"), ("simple", "Simple baseline (V1)"), ("armD_T2", "YOLO26s + ByteTrack"),
            ("armL_C1", "Trackastra on our detections"), ("t2_final", "Ours V5 (t2_final)"), ("v7", "**Ours V7 (final)**")]

    def dets(c):
        return {"armD_T2": f"{det['dets_per_frame']}", "armL_C1": "80.9 (ours)", "t2_final": "83.5"}.get(c, f"{A[c]['points'] / T:.1f}")

    def recall(c):
        if c == "armD_T2":
            return f"{g1['recall']:.3f} / {g1['precision']:.3f} (held-out frames)"
        if c in ("fiji", "simple"):
            m = A[c]["match_tracks"]["shift+0"]
            return f"{m['recall4']:.3f} / {m['precision4']:.3f}"
        if c == "v7":
            m = A[c]["match_tracks"]["shift+0"]
            return f"{m['recall4']:.3f} / {m['precision4']:.3f} (against V5)"
        return "—"

    gg = lambda c: A[c]["gold"]  # noqa: E731
    rows = [
        ("What it is", lambda c: what[c]),
        ("Detections per frame", dets),
        ("Detection recall / precision against our points", recall),
        ("Tracks (≥6 points)", lambda c: f"{A[c]['tracks']:,}"),
        ("Mean / median track span (frames)", lambda c: f"{A[c]['mean_span']:.0f} / {A[c]['median_span']:.0f}"),
        ("Tracks ≥400 frames", lambda c: f"{A[c]['ge400']}"),
        ("Tracks covering ≥60% of the video", lambda c: f"{A[c]['ge60']}"),
        ("Gold: same cell kept together", lambda c: f"{gg(c)['same_right']}/{gg(c)['same_scored']}"),
        ("Gold: different cells kept apart", lambda c: f"{gg(c)['diff_right']}/{gg(c)['diff_scored']}"),
        ("Training labels", lambda c: {"armD_T2": "27,345 pseudo-labels from ours", "armL_C1": "none (pretrained)"}.get(c, "none")),
        ("Runtime", short_runtime),
    ]
    return md_table(cols, rows, res)


def control_table_md(res):
    A = res["arms"]
    cols = [("armD_T2", "YOLO26s + ByteTrack"), ("btours_T2", "ByteTrack on our detections"), ("t2_final", "Ours (t2_final)"),
            ("armL_C1", "Trackastra on our detections"), ("dt1_reference", "Ours cut at every gap (Δt=1 reference)")]
    rows = [
        ("Detections", lambda c: "YOLO" if c == "armD_T2" else "ours"),
        ("Linker", lambda c: {"armD_T2": "ByteTrack", "btours_T2": "ByteTrack", "t2_final": "ours", "armL_C1": "Trackastra",
                              "dt1_reference": "ours, frame-to-frame links only"}[c]),
        ("Tracks (≥6 points)", lambda c: f"{A[c]['tracks']:,}"),
        ("Mean track span (frames)", lambda c: f"{A[c]['mean_span']:.0f}"),
        ("Tracks ≥400 frames / ≥60% of video", lambda c: f"{A[c]['ge400']} / {A[c]['ge60']}"),
        ("Frame-to-frame links shared with ours / contradicting",
         lambda c: f"{100 * A[c]['dt1_links']['shared_frac_of_ref']:.1f}% / {A[c]['dt1_links']['contradicting']:,}" if "dt1_links" in A[c]
         else ("100% / 0" if c == "t2_final" else "— (other detections)")),
        ("Jumps >25 px/frame", lambda c: f"{A[c]['jumps_gt25']}"),
    ]
    return md_table(cols, rows, res)


def refresh_doc(blocks):
    if not DOC.exists():
        return
    t = DOC.read_text(encoding="utf-8")
    for k, v in blocks.items():
        a, b = f"<!-- {k} -->", f"<!-- /{k} -->"
        if a in t and b in t:
            i, j = t.index(a) + len(a), t.index(b)
            t = t[:i] + "\n" + v + "\n" + t[j:]
    DOC.write_text(t, encoding="utf-8")


def idle_label(m):
    n = int(m.get("python_processes", 0)) - 2
    return "idle machine" if n <= 0 else f"{n} other python processes running"


def runtimes():
    tr = json.loads((REC / "armD_train/train_timings.json").read_text())
    de = json.loads((REC / "armD_train/detect_timings.json").read_text())
    base = (f"{tr['train_wall_s'] / 60:.1f} min training (GPU, {idle_label(tr['machine_at_start'])}) + "
            f"{de['detect_wall_s'] / 60:.1f} min detection (GPU, {idle_label(de['machine_at_start'])})")
    out = {}
    for c in ("armD_T1", "armD_T2"):
        p = REC / c / "timings.json"
        if p.exists():
            t = json.loads(p.read_text())
            out[c] = base + f" + {t['track_wall_s']} s tracking (CPU, {idle_label(t['machine'])})"
    return out


def cell_gold(g):
    return (f"{g['same_right']}/{g['same_scored']} [{g['same_wilson'][0]:.2f}, {g['same_wilson'][1]:.2f}]",
            f"{g['diff_right']}/{g['diff_scored']} [{g['diff_wilson'][0]:.2f}, {g['diff_wilson'][1]:.2f}]",
            "n/a (<10 diff scored)" if g["ba"] is None else f"{g['ba']:.3f} [{g['ba_boot95'][0]:.2f}, {g['ba_boot95'][1]:.2f}]")


def render(res):
    A = res["arms"]
    det = res.get("detector")
    tbd = [k for k in ("fiji", "simple") if k not in A]
    cols_a = [c for c in ("fiji", "simple", "armD_T2", "armD_T1", "t2_final", "t4_reversal") if c in A or c in tbd]
    head = {"armD_T2": "Arm D: YOLO26s + ByteTrack T2 (headline)", "armD_T1": "Arm D T1 (stock)", "t2_final": "Ours: t2_final",
            "t4_reversal": "Ours: t4_reversal (tuned on gold)", "btours_T2": "ByteTrack T2 on our detections",
            "btours_T1": "ByteTrack T1 on our detections", "armL_C1": "Arm L: Trackastra C1 (headline)",
            "armL_C2": "Arm L: Trackastra C2", "dt1_reference": "Δt=1 reference",
            "fiji": "Fiji / TrackMate", "simple": "Simple baseline"}
    out = ["## Table A: external baselines vs ours" + (" (TBD columns: teammate)" if tbd else ""), ""]
    out.append("| Metric | " + " | ".join(head[c] for c in cols_a) + " |")
    out.append("|" + "---|" * (1 + len(cols_a)))

    def row(label, fn):
        out.append(f"| {label} | " + " | ".join("TBD" if c in tbd else fn(c) for c in cols_a) + " |")

    def detrow(c, key):
        if c.startswith("armD") and det:
            return key(det)
        return "83.5" if c in ("t2_final", "t4_reversal") and key is DPF else "—"

    DPF = lambda x: f"{x['dets_per_frame']}"  # noqa: E731
    row("Detections per frame (detector output before linking)", lambda c: detrow(c, DPF))
    row("Points matched to ours, 1:1 within 4 px (recall / precision)",
        lambda c: f"{det['match']['shift+0']['recall4']:.3f} / {det['match']['shift+0']['precision4']:.3f}" if c.startswith("armD") and det else "—")
    row("Cells tracked per frame", lambda c: f"{A[c]['cells_per_frame']}")
    row("Tracks (≥6 points) / all", lambda c: f"{A[c]['tracks']:,} / {A[c]['tracks_all']:,}")
    row("Mean / median span (frames)", lambda c: f"{A[c]['mean_span']} / {A[c]['median_span']:.0f}")
    row("Longest track (frames)", lambda c: f"{A[c]['longest']:,}")
    row("Tracks ≥400 frames", lambda c: f"{A[c]['ge400']}")
    row("Tracks ≥60 / 80 / 90% of video", lambda c: f"{A[c]['ge60']} / {A[c]['ge80']} / {A[c]['ge90']}")
    row("Jumps >25 px/frame", lambda c: f"{A[c]['jumps_gt25']}")
    row("Gold \"same\" kept together", lambda c: cell_gold(A[c]["gold"])[0])
    row("Gold \"diff\" kept apart", lambda c: cell_gold(A[c]["gold"])[1])
    row("Gold balanced accuracy (bootstrap 95%)", lambda c: cell_gold(A[c]["gold"])[2])
    row("Gold BA with n/a as unlinked", lambda c: f"{A[c]['gold']['ba_na_unlinked']:.3f}" + (
        f" (upper bound: {A[c]['gold']['diff_na']} n/a diff claims count as kept apart)" if A[c]["gold"]["ba"] is None else ""))
    row("Gold tolerance (px) · n/a links (same + diff)",
        lambda c: f"{A[c]['gold']['tol']} · {A[c]['gold']['same_na'] + A[c]['gold']['diff_na']}"
        + (f" (at 6 px: {A[c]['gold_na_at_6']['same_na'] + A[c]['gold_na_at_6']['diff_na']})" if "gold_na_at_6" in A[c] else ""))
    row("Sign test vs t2_final (t2-only right / arm-only right, p)",
        lambda c: "—" if c == "t2_final" else f"{A[c]['sign_vs_t2_final']['ref_only_right']} / {A[c]['sign_vs_t2_final']['arm_only_right']}, p={A[c]['sign_vs_t2_final']['p']}")
    row("Ghosts: noise removed · real kept³ (tracker output)", lambda c: f"{A[c]['gold']['ghost_noise_removed']} · {A[c]['gold']['ghost_real_kept']}")
    row("Labels needed", lambda c: "27,345 pseudo-label boxes (from t2_final)" if c.startswith("armD") else "none (hand-set rules)")
    rt = runtimes()
    row("Runtime", lambda c: rt.get(c, "teammate run" if c in ("fiji", "simple") else "~20–22 min (CPU, earlier record)"))
    out += ["", "¹ Ours: online detections including track-guided ones (172,592 points); the final output keeps 80.9 per frame. "
            "YOLO: in-ROI boxes with conf ≥ 0.25 after merging exact duplicates.",
            "² On identical detections (ours) ByteTrack gives 15 (T1) and 77 (T2) jumps (Table B): the row mostly reflects linker settings.",
            "³ References: remove everything = 18/18 · 0/15; keep everything = 0/18 · 15/15. Scored on each run's output points."]
    gr = res["gap_rules"]
    out += ["", f"Gold gap-rule references: " + ", ".join(f"{k} → {v:.3f}" for k, v in gr["rules"].items())
            + f"; over all w: {gr['range'][0]:.2f}–{gr['range'][1]:.3f} (best w = {gr['best_w']}). Link nothing / everything → 0.500.", ""]
    cols_b = [c for c in ("btours_T2", "btours_T1", "armL_C1", "dt1_reference", "t2_final") if c in A]
    out += ["## Table B: controls", "", "| Metric | " + " | ".join(head[c] for c in cols_b) + " |", "|" + "---|" * (1 + len(cols_b))]

    def rowb(label, fn):
        out.append(f"| {label} | " + " | ".join(fn(c) for c in cols_b) + " |")

    rowb("Points output (of 167,172)", lambda c: f"{A[c]['points']:,}")
    rowb("Tracks (≥6 points) / all", lambda c: f"{A[c]['tracks']:,} / {A[c]['tracks_all']:,}")
    rowb("Mean / median span", lambda c: f"{A[c]['mean_span']} / {A[c]['median_span']:.0f}")
    rowb("Longest / ≥400 frames / ≥60%", lambda c: f"{A[c]['longest']:,} / {A[c]['ge400']} / {A[c]['ge60']}")
    rowb("Cells tracked per frame", lambda c: f"{A[c]['cells_per_frame']}")
    rowb("Jumps >25 px/frame", lambda c: f"{A[c]['jumps_gt25']}")
    rowb("Δt=1 links shared with t2_final / contradicting",
         lambda c: f"{A[c]['dt1_links']['shared_frac_of_ref']:.4f} / {A[c]['dt1_links']['contradicting']:,}" if "dt1_links" in A[c] else "1.0000 / 0")
    rowb("Gold same · diff · BA",
         lambda c: "only the gap ≤1 row tests a Δt=1 linker" if c.startswith("armL") else
         f"{A[c]['gold']['same_right']}/{A[c]['gold']['same_scored']} · {A[c]['gold']['diff_right']}/{A[c]['gold']['diff_scored']} · "
         + ("n/a" if A[c]['gold']['ba'] is None else f"{A[c]['gold']['ba']:.3f}"))
    rowb("Gold gap ≤1 stratum (diff · same)", lambda c: f"{A[c]['gold']['strata']['gap<=1']['diff']} · {A[c]['gold']['strata']['gap<=1']['same']}")
    if "armL_C2" in A and "armL_C1" in A:
        c1, c2 = A["armL_C1"], A["armL_C2"]
        dn = abs(c2["tracks_all"] - c1["tracks_all"]) / c1["tracks_all"]
        da = abs(c2["dt1_links"]["shared_frac_of_ref"] - c1["dt1_links"]["shared_frac_of_ref"])
        out += ["", f"Trackastra C2 (img/20), footnote by the pre-set rule (track count differs by {100 * dn:.1f}%, Δt=1 agreement by "
                f"{100 * da:.2f} points, both < 2%): tracks {c2['tracks']:,} / {c2['tracks_all']:,}, mean span {c2['mean_span']}, longest "
                f"{c2['longest']:,}, ≥60% {c2['ge60']}, jumps {c2['jumps_gt25']}, Δt=1 agreement {c2['dt1_links']['shared_frac_of_ref']:.4f} / "
                f"{c2['dt1_links']['contradicting']:,} contradicting."]
    out += ["", "## Gold claims by gap stratum (diff right/scored · same right/scored)", "",
            "| Arm | " + " | ".join(s[2] for s in sa.STRATA) + " |", "|" + "---|" * (1 + len(sa.STRATA))]
    for c in [k for k in A if k != "armL_C2"]:
        st = A[c]["gold"]["strata"]
        out.append(f"| {head.get(c, c)} | " + " | ".join(f"{st[s[2]]['diff']} · {st[s[2]]['same']}" for s in sa.STRATA) + " |")
    if det:
        g = det["gate_G1"]
        out += ["", f"Gate G1 (val block {g['frames'][0]}–{g['frames'][1]}): recall {g['recall']}, precision {g['precision']}, "
                f"dets/frame {g['dets_per_frame']} (ours {g['ours_per_frame']}), median centre error {g['median_centre_err_px']} px, "
                f"close pairs both found {g['close_pairs_both_found']}, PASS = {g['PASS']}. Median predicted box side {det['median_box_side']} px.",
                f"Detector alignment check (all frames, conf ≥ 0.25): recall at 4 px for frame shift −1/0/+1 = "
                f"{det['match']['shift-1']['recall4']}/{det['match']['shift+0']['recall4']}/{det['match']['shift+1']['recall4']}; "
                f"median dx {det['match']['median_dx']}, dy {det['match']['median_dy']} px."]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
