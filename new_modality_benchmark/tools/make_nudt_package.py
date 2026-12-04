"""Gather the NUDT-MIRSDT result into NUDT_result/: main table, per-sequence table, tuning grid, runtime, figures."""
import json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, cv2
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import nudt_score as NS
OUT = ROOT / "NUDT_result"
(OUT / "figures").mkdir(parents=True, exist_ok=True)

main = pd.read_csv(ROOT / "results/results_nudt_mirsdt.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
pub = main[main.method != "OURS"]
o = main[main.method == "OURS"].iloc[0]
def rank(col, high):
    v = float(o[col]); p = pub[col].astype(float)
    return int((p > v).sum() + 1) if high else int((p < v).sum() + 1)
main["rank_note"] = ""
main.loc[main.method == "OURS", "rank_note"] = (f"rank of 25: SNR<=3 Pd {rank('snr_le3_Pd_x1e-2', True)}, SNR<=3 Fa {rank('snr_le3_Fa_x1e-5', False)}, "
                                                f"all-20 Pd {rank('all_Pd_x1e-2', True)}, all-20 Fa {rank('all_Fa_x1e-5', False)}")
main.to_csv(OUT / "table_main_published_plus_ours.csv", index=False, encoding="utf-8-sig")

ev = json.loads((ROOT / "runs/nudt/TEST_FROZEN/eval.json").read_text())["eval"]
bt = json.loads((ROOT / "runs/nudt/TEST_FROZEN/batch_timing.json").read_text())
sec = {r["seq"]: r["seconds"] for r in bt["runs"]}
rows = []
for s in NS.TEST_ALL:
    r = ev["per_sequence"][str(s)]
    p = pd.read_csv(ROOT / f"runs/nudt/TEST_FROZEN/n{s}/port/all_track_points.csv")
    p = p[p.point_type == "local_detection"] if len(p) else p
    c = pd.read_csv(ROOT / f"runs/nudt/TEST_FROZEN/n{s}/comparison.csv").iloc[0]
    near = far = 0
    for i in range(1, 101):
        pr = cv2.imread(str(ROOT / f"runs/nudt/TEST_FROZEN/_pred/Sequence{s}/{i:05d}.png"), 0) > 0
        if not pr.any():
            continue
        cm = cv2.imread(str(ROOT / f"data/nudt/Sequence{s}/masks_centroid/{i:05d}.png"), 0) > 0
        win = np.zeros_like(pr)
        for y, x in zip(*np.nonzero(cm)):
            win[max(0, y - 4):y + 5, max(0, x - 4):x + 5] = True
        fp = pr & ~win
        n, lab = cv2.connectedComponents(pr.astype(np.uint8), connectivity=8)
        nm = np.isin(lab, list(set(np.unique(lab[win & pr])) - {0}))
        near += int((fp & nm).sum()); far += int((fp & ~nm).sum())
    rows.append({"sequence": s, "subset": "SNR<=3" if s in NS.LOW_SNR3 else "SNR>3", "targets": r["targets"],
                 "targets_hit": r["true"], "Pd_x1e-2": round(100 * r["true"] / r["targets"], 2),
                 "false_px": r["false_px"], "false_px_on_true_blob": near, "false_px_separate": far,
                 "image_px": r["pixels"], "Fa_x1e-5": round(1e5 * r["false_px"] / r["pixels"], 2),
                 "our_tracks": int(p.track_id.nunique()) if len(p) else 0, "our_points": len(p),
                 "online_seconds": float(c.get("tracking_seconds", 0.0)), "process_seconds": sec[f"n{s}"]})
per = pd.DataFrame(rows)
for name, sub in (("SNR<=3 pooled", NS.LOW_SNR3), ("SNR>3 pooled", NS.HIGH_SNR3), ("all 20 pooled", NS.TEST_ALL)):
    q = per[per.sequence.isin(sub)]
    rows.append({"sequence": name, "subset": "", "targets": int(q.targets.sum()), "targets_hit": int(q.targets_hit.sum()),
                 "Pd_x1e-2": round(100 * q.targets_hit.sum() / q.targets.sum(), 2), "false_px": int(q.false_px.sum()),
                 "false_px_on_true_blob": int(q.false_px_on_true_blob.sum()), "false_px_separate": int(q.false_px_separate.sum()),
                 "image_px": int(q.image_px.sum()), "Fa_x1e-5": round(1e5 * q.false_px.sum() / q.image_px.sum(), 2),
                 "our_tracks": int(q.our_tracks.sum()), "our_points": int(q.our_points.sum()),
                 "online_seconds": round(q.online_seconds.sum(), 1), "process_seconds": round(q.process_seconds.sum(), 1)})
pd.DataFrame(rows).to_csv(OUT / "table_per_sequence.csv", index=False)

grid = []
for label, run, k, gh, frozen in (("calibration", "calib", 1.0, "on", ""), ("G1", "G_k0.5_gh1", 0.5, "on", ""),
                                  ("G2", "G_k0.75_gh1", 0.75, "on", ""), ("G3", "G_k1.0_gh1", 1.0, "on", "frozen"),
                                  ("G4", "G_k1.0_gh0", 1.0, "off", "")):
    e = json.loads((ROOT / f"runs/nudt/{run}/eval.json").read_text())
    b = json.loads((ROOT / f"runs/nudt/{run}/batch_timing.json").read_text())
    grid.append({"run": label, "k": k, "ghost_trimming": gh, "scales": "first guess" if run == "calib" else "measured",
                 "Pd_x1e-2": round(e["eval"]["pooled"]["Pd_x1e2"], 2), "Fa_x1e-5": round(e["eval"]["pooled"]["Fa_x1e5"], 2),
                 "targets_hit": e["eval"]["pooled"]["true"], "targets": e["eval"]["pooled"]["targets"],
                 "false_px": e["eval"]["pooled"]["false_px"], "coverage_2px": round(e["eval"]["coverage_2px"], 3),
                 "wall_seconds": b["wall_seconds"], "cpu_seconds": b["cpu_seconds_sum"], "note": frozen})
pd.DataFrame(grid).to_csv(OUT / "table_tuning_grid.csv", index=False)

rt = [{"run": g["run"] + " (tuning, 20 training seq.)", "frames": 2000, "wall_seconds": g["wall_seconds"],
       "cpu_seconds": g["cpu_seconds"], "cpu_ms_per_frame": round(1000 * g["cpu_seconds"] / 2000)} for g in grid]
rt.append({"run": "TEST (frozen G3, 20 test seq.)", "frames": 2000, "wall_seconds": bt["wall_seconds"],
           "cpu_seconds": bt["cpu_seconds_sum"], "cpu_ms_per_frame": round(1000 * bt["cpu_seconds_sum"] / 2000)})
rt.append({"run": "total", "frames": 12000, "wall_seconds": round(sum(r["wall_seconds"] for r in rt), 1),
           "cpu_seconds": round(sum(r["cpu_seconds"] for r in rt), 1), "cpu_ms_per_frame": ""})
pd.DataFrame(rt).to_csv(OUT / "table_runtime.csv", index=False)
for f in ("nudt_pd_vs_fa.png", "nudt_overlays.png"):
    shutil.copy2(ROOT / "results/figures" / f, OUT / "figures" / f)
print(pd.DataFrame(grid).to_string()); print(pd.DataFrame(rt).to_string()); print(pd.DataFrame(rows).tail(3).to_string())
print(main[main.method == "OURS"].to_string())
