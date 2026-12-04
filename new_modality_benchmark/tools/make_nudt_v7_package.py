"""Gather the V7 NUDT-MIRSDT result into NUDT_result/V7/: main table (published + V5 + V7 with ranks), per-sequence
table, tuning grid, runtime and a Pd-vs-Fa figure with both of our rows. The V5 files in NUDT_result/ are untouched."""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import nudt_score as NS

OUT = ROOT / "NUDT_result" / "V7"
(OUT / "figures").mkdir(parents=True, exist_ok=True)
RUN = ROOT / "runs" / "nudt_v7"
TEST = RUN / "TEST_FROZEN"
FROZEN = json.loads((ROOT / "configs" / "nudt_v7" / "FROZEN" / "frozen.json").read_text())
COLS = ("snr_le3_Pd_x1e-2", "snr_le3_Fa_x1e-5", "all_Pd_x1e-2", "all_Fa_x1e-5")


def row_from_eval(ev, label):
    return {"group": "ours (no learned weights)", "method": label,
            "snr_le3_Pd_x1e-2": round(ev["snr_le3"]["Pd_x1e2"], 2), "snr_le3_Fa_x1e-5": round(ev["snr_le3"]["Fa_x1e5"], 2),
            "all_Pd_x1e-2": round(ev["pooled"]["Pd_x1e2"], 2), "all_Fa_x1e-5": round(ev["pooled"]["Fa_x1e5"], 2),
            "all_AUC": "n/a", "source": "this project"}


main = pd.read_csv(ROOT / "results/results_nudt_mirsdt.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
pub = main[main.method != "OURS"].copy()
ev5 = json.loads((ROOT / "runs/nudt/TEST_FROZEN/eval.json").read_text())["eval"]
ev7 = json.loads((TEST / "eval.json").read_text())["eval"]
ours = pd.DataFrame([row_from_eval(ev5, "Ours, V5 code (t2_final)"), row_from_eval(ev7, "Ours, V7 code (r5_final_strong)")])


def ranks(r):
    out = {}
    for c in COLS:
        p = pub[c].astype(float)
        v = float(r[c])
        out[c] = int((p > v).sum() + 1) if "Pd" in c else int((p < v).sum() + 1)
    return out


ours["rank_of_25"] = [json.dumps(ranks(r)) for _, r in ours.iterrows()]
tab = pd.concat([pub.assign(rank_of_25=""), ours.astype(str)], ignore_index=True)
tab.to_csv(OUT / "table_main_published_plus_v5_v7.csv", index=False, encoding="utf-8-sig")

bt = json.loads((TEST / "batch_timing.json").read_text())
sec = {r["seq"]: r["seconds"] for r in bt["runs"]}
rows = []
for s in NS.TEST_ALL:
    r = ev7["per_sequence"][str(s)]
    p = pd.read_csv(TEST / f"n{s}" / "port" / "all_track_points.csv")
    p = p[p.point_type == "local_detection"] if len(p) else p
    near = far = 0
    for i in range(1, 101):
        f = TEST / "_pred" / f"Sequence{s}" / f"{i:05d}.png"
        pr = cv2.imread(str(f), 0) > 0 if f.exists() else None
        if pr is None or not pr.any():
            continue
        cm = cv2.imread(str(ROOT / f"data/nudt/Sequence{s}/masks_centroid/{i:05d}.png"), 0) > 0
        win = np.zeros_like(pr)
        for y, x in zip(*np.nonzero(cm)):
            win[max(0, y - 4):y + 5, max(0, x - 4):x + 5] = True
        fp = pr & ~win
        n, lab = cv2.connectedComponents(pr.astype(np.uint8), connectivity=8)
        nm = np.isin(lab, list(set(np.unique(lab[win & pr])) - {0}))
        near += int((fp & nm).sum())
        far += int((fp & ~nm).sum())
    rows.append({"sequence": s, "subset": "SNR<=3" if s in NS.LOW_SNR3 else "SNR>3", "targets": r["targets"],
                 "targets_hit": r["true"], "Pd_x1e-2": round(100 * r["true"] / r["targets"], 2), "false_px": r["false_px"],
                 "false_px_on_true_blob": near, "false_px_separate": far, "image_px": r["pixels"],
                 "Fa_x1e-5": round(1e5 * r["false_px"] / r["pixels"], 2),
                 "our_tracks": int(p.track_id.nunique()) if len(p) else 0, "our_points": len(p),
                 "process_seconds": sec[f"n{s}"]})
per = pd.DataFrame(rows)
for name, sub in (("SNR<=3 pooled", NS.LOW_SNR3), ("SNR>3 pooled", NS.HIGH_SNR3), ("all 20 pooled", NS.TEST_ALL)):
    q = per[per.sequence.isin(sub)]
    rows.append({"sequence": name, "subset": "", "targets": int(q.targets.sum()), "targets_hit": int(q.targets_hit.sum()),
                 "Pd_x1e-2": round(100 * q.targets_hit.sum() / q.targets.sum(), 2), "false_px": int(q.false_px.sum()),
                 "false_px_on_true_blob": int(q.false_px_on_true_blob.sum()), "false_px_separate": int(q.false_px_separate.sum()),
                 "image_px": int(q.image_px.sum()), "Fa_x1e-5": round(1e5 * q.false_px.sum() / q.image_px.sum(), 2),
                 "our_tracks": int(q.our_tracks.sum()), "our_points": int(q.our_points.sum()),
                 "process_seconds": round(q.process_seconds.sum(), 1)})
pd.DataFrame(rows).to_csv(OUT / "table_per_sequence_v7.csv", index=False)

grid = []
for label, run, k, gh in (("G1", "G_k0.5_gh1", 0.5, "on"), ("G2", "G_k0.75_gh1", 0.75, "on"), ("G3", "G_k1.0_gh1", 1.0, "on"),
                          ("G4", FROZEN["g4_run"], FROZEN["g4_k"], "off")):
    e = json.loads((RUN / run / "eval.json").read_text())["eval"]
    b = json.loads((RUN / run / "batch_timing.json").read_text())
    grid.append({"run": label, "k": k, "ghost_cleaning": gh, "Pd_x1e-2": round(e["pooled"]["Pd_x1e2"], 2),
                 "Fa_x1e-5": round(e["pooled"]["Fa_x1e5"], 2), "targets_hit": e["pooled"]["true"],
                 "targets": e["pooled"]["targets"], "false_px": e["pooled"]["false_px"],
                 "coverage_2px": round(e["coverage_2px"], 3), "wall_seconds": b["wall_seconds"],
                 "cpu_seconds": b["cpu_seconds_sum"], "note": "frozen" if run == FROZEN["run"] else ""})
pd.DataFrame(grid).to_csv(OUT / "table_tuning_grid_v7.csv", index=False)
rt = [{"run": g["run"] + " (tuning, 20 training seq.)", "frames": 2000, "wall_seconds": g["wall_seconds"],
       "cpu_seconds": g["cpu_seconds"], "cpu_ms_per_frame": round(1000 * g["cpu_seconds"] / 2000)} for g in grid]
rt.append({"run": f"TEST (frozen {FROZEN['label']}, 20 test seq.)", "frames": 2000, "wall_seconds": bt["wall_seconds"],
           "cpu_seconds": bt["cpu_seconds_sum"], "cpu_ms_per_frame": round(1000 * bt["cpu_seconds_sum"] / 2000)})
pd.DataFrame(rt).to_csv(OUT / "table_runtime_v7.csv", index=False)

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = {"classical": "#257de0", "single-frame deep": "#f47230", "multi-frame deep": "#00b894"}
MK = {"classical": "o", "single-frame deep": "s", "multi-frame deep": "^"}
OURS = {"Ours, V5 code (t2_final)": ("#191919", "V5"), "Ours, V7 code (r5_final_strong)": ("#6a4ce2", "V7")}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, (pdc, fac, title) in zip(axes, (("snr_le3_Pd_x1e-2", "snr_le3_Fa_x1e-5", "SNR <= 3 (8 sequences)"),
                                        ("all_Pd_x1e-2", "all_Fa_x1e-5", "All 20 test sequences"))):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for g in C:
        s = pub[pub.group == g]
        ax.scatter(s[fac].astype(float), s[pdc].astype(float), s=42, marker=MK[g], color=C[g], edgecolor="white",
                   linewidth=1.5, label=g, zorder=3)
    for _, o in ours.iterrows():
        col, short = OURS[o.method]
        ax.scatter(float(o[fac]), float(o[pdc]), s=170, marker="*", color=col, edgecolor="white", linewidth=1.5,
                   label=f"Ours, {short} code", zorder=4)
        ax.annotate(f"Ours {short}", (float(o[fac]), float(o[pdc])), xytext=(8, -12 if short == "V5" else 6),
                    textcoords="offset points", color=INK, fontsize=10, fontweight="bold")
    for m in ("DeepPro", "SRSTT", "4D-TR"):
        r = pub[pub.method == m].iloc[0]
        ax.annotate(m, (float(r[fac]), float(r[pdc])), xytext=(6, 4), textcoords="offset points", color=INK2, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("False-alarm rate Fa (x1e-5, log scale, lower is better)")
    ax.set_title(title, color=INK, fontsize=11, loc="left")
axes[0].set_ylabel("Probability of detection Pd (x1e-2, higher is better)")
axes[0].set_ylim(-3, 103)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=9)
fig.suptitle("NUDT-MIRSDT: our two frozen settings vs the 24 published rows (DeepPro Table 2)", color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.07, 1, 0.95))
fig.savefig(OUT / "figures" / "nudt_pd_vs_fa_v5_v7.png", facecolor="white")
print(ours.to_string())
print(pd.DataFrame(grid).to_string())
print(pd.DataFrame(rows).tail(3).to_string())
