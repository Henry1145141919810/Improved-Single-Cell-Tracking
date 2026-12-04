"""W1 / N6 figures: NUDT Pd-vs-Fa against the published rows, ISBI alpha by SNR against the published range, and NUDT
overlays of three test frames (GT centroid and our exported mask)."""
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = {"classical": "#257de0", "single-frame deep": "#f47230", "multi-frame deep": "#00b894"}
MK = {"classical": "o", "single-frame deep": "s", "multi-frame deep": "^"}
OURS = "#191919"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def nudt_scatter():
    t = pd.read_csv(RES / "results_nudt_mirsdt.csv", encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (pdc, fac, title) in zip(axes, (("snr_le3_Pd_x1e-2", "snr_le3_Fa_x1e-5", "SNR <= 3 (8 sequences)"),
                                            ("all_Pd_x1e-2", "all_Fa_x1e-5", "All 20 test sequences"))):
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for g in C:
            s = t[t.group == g]
            ax.scatter(s[fac].astype(float), s[pdc].astype(float), s=42, marker=MK[g], color=C[g], edgecolor="white",
                       linewidth=1.5, label=g, zorder=3)
        o = t[t.method == "OURS"].iloc[0]
        ax.scatter(float(o[fac]), float(o[pdc]), s=170, marker="*", color=OURS, edgecolor="white", linewidth=1.5,
                   label="Ours (no learned weights)", zorder=4)
        ax.annotate("Ours", (float(o[fac]), float(o[pdc])), xytext=(8, -12), textcoords="offset points", color=INK,
                    fontsize=10, fontweight="bold")
        for m in ("DeepPro", "SRSTT", "4D-TR"):
            r = t[t.method == m].iloc[0]
            ax.annotate(m, (float(r[fac]), float(r[pdc])), xytext=(6, 4), textcoords="offset points", color=INK2, fontsize=8)
        ax.axvline(3.0, color=INK2, lw=1, ls=(0, (3, 3)))
        ax.text(2.9, 9, "Fa = 3: our tuning cap", color=INK2, fontsize=8, va="bottom", ha="right")
        ax.set_xscale("log")
        ax.set_xlabel("False-alarm rate Fa (x1e-5, log scale, lower is better)")
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    axes[0].set_ylabel("Probability of detection Pd (x1e-2, higher is better)")
    axes[0].set_ylim(-3, 103)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("NUDT-MIRSDT: our frozen setting vs the 24 published rows (DeepPro Table 2)", color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(FIG / "nudt_pd_vs_fa.png", facecolor="white")
    plt.close(fig)


def isbi_by_snr():
    t = pd.read_csv(RES / "results_isbi2012_low.csv", encoding="utf-8-sig")
    t["alpha_n"] = pd.to_numeric(t.alpha, errors="coerce")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    snrs = [1, 2, 4, 7]
    for ax, sc in zip(axes, ("VESICLE", "RECEPTOR", "MICROTUBULE")):
        ax.grid(True, axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        s = t[t.scenario == sc]
        pub = s[s.method != "OURS"]
        lo = [pub[pub.snr == k].alpha_n.min() for k in snrs]
        hi = [pub[pub.snr == k].alpha_n.max() for k in snrs]
        med = [pub[pub.snr == k].alpha_n.median() for k in snrs]
        m12 = [pub[(pub.snr == k) & pub.method.str.startswith("M12")].alpha_n.iloc[0] for k in snrs]
        ours = [s[(s.snr == k) & (s.method == "OURS")].alpha_n.iloc[0] for k in snrs]
        x = np.arange(4)
        ax.fill_between(x, lo, hi, color="#d9d9d9", lw=0, label="published range (9-13 methods)")
        ax.plot(x, med, color=INK2, lw=2, ls=(0, (4, 2)), label="published median")
        ax.plot(x, m12, color="#257de0", lw=2, marker="o", ms=6, mec="white", mew=1.5, label="M12 TrackMate-style")
        ax.plot(x, ours, color=OURS, lw=2, marker="*", ms=11, mec="white", mew=1.0, label="Ours (frozen)")
        ax.annotate(f"{ours[-1]:.2f}", (3, ours[-1]), xytext=(-26, -4), textcoords="offset points", color=INK, fontsize=9)
        ax.set_xticks(x, [str(k) for k in snrs])
        ax.set_xlabel("SNR")
        ax.set_title(sc, color=INK, fontsize=11, loc="left")
    axes[0].set_ylabel("alpha (higher is better)")
    axes[0].set_ylim(-0.02, 1.0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("ISBI 2012 PTC, low density: alpha by SNR (published: Chenouard 2014 Supp. Table 2)", color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(FIG / "isbi_alpha_by_snr.png", facecolor="white")
    plt.close(fig)


def _hit_frame(s, want_hit=True):
    for i in range(30, 101):
        pr = cv2.imread(str(ROOT / f"runs/nudt/TEST_FROZEN/_pred/Sequence{s}/{i:05d}.png"), 0) > 0
        cm = cv2.imread(str(ROOT / f"data/nudt/Sequence{s}/masks_centroid/{i:05d}.png"), 0) > 0
        if not cm.any():
            continue
        ys, xs = np.nonzero(cm)
        y, x = int(ys.mean()), int(xs.mean())
        hit = pr[max(0, y - 1):y + 2, max(0, x - 1):x + 2].any()
        far = (pr.sum() - pr[max(0, y - 4):y + 5, max(0, x - 4):x + 5].sum()) > 0
        if want_hit == "clutter" and hit and far:
            return i
        if want_hit is True and hit and not far:
            return i
        if want_hit is False and not pr.any():
            return i
    return 50


def nudt_overlays():
    picks = [(47, _hit_frame(47, True), "hit (SNR <= 3)"), (119, _hit_frame(119, "clutter"), "hit + clutter false tracks"),
             (95, _hit_frame(95, False), "missed (2-5 grey in residual)")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), gridspec_kw={"height_ratios": [1, 1]})
    for col, (s, i, lab) in enumerate(picks):
        im = cv2.imread(str(ROOT / f"data/nudt/Sequence{s}/images/{i:05d}.png"), 0)
        pr = cv2.imread(str(ROOT / f"runs/nudt/TEST_FROZEN/_pred/Sequence{s}/{i:05d}.png"), 0) > 0
        cm = cv2.imread(str(ROOT / f"data/nudt/Sequence{s}/masks_centroid/{i:05d}.png"), 0) > 0
        rgb = np.dstack([im] * 3).astype(np.float32)
        rgb[pr] = 0.3 * rgb[pr] + 0.7 * np.array([236, 70, 71])
        ys, xs = np.nonzero(cm)
        cx, cy = xs.mean(), ys.mean()
        for row, ax in enumerate(axes[:, col]):
            ax.imshow(rgb.astype(np.uint8), interpolation="nearest")
            ax.add_patch(plt.Circle((cx, cy), 6 if row == 0 else 3, fill=False, ec="#00b894", lw=1.6))
            if row == 1:
                ax.set_xlim(cx - 20, cx + 20); ax.set_ylim(cy + 20, cy - 20)
            ax.axis("off")
        axes[0, col].set_title(f"Seq {s}, frame {i}: {lab}", color=INK, fontsize=10, loc="left")
        axes[1, col].set_title("40 x 40 px around the GT centroid", color=INK2, fontsize=9, loc="left")
    fig.suptitle("NUDT test frames: green circle = GT centroid, red = our exported detection pixels", color=INK,
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "nudt_overlays.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    nudt_scatter()
    isbi_by_snr()
    nudt_overlays()
    print(sorted(p.name for p in FIG.iterdir()))
