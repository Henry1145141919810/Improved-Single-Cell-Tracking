"""Figure: mean track span and tracks covering >=60% of the video, baselines and V1-V7 (same 2,067-frame video).
Numbers: final_demo/data/metrics_v7.md section 1 (Fiji, V1-V3 from the midterm report; V4-V7 rescored)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "figures" / "fig_versions.pdf"
labels = ["Fiji /\nTrackMate", "V1", "V2", "V3", "V4", "V5", "V6", "V7"]
mean_span = [31.1, 52.1, 89.1, 338.8, 558.3, 549.0, 476.1, 651.0]
ge60 = [0, 0, 0, 27, 43, 43, 31, 54]
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
colors = [BLUE] * 7 + [ORANGE]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
for ax, vals, title, fmt in ((axes[0], mean_span, "Mean track span (frames)", "{:.0f}"),
                             (axes[1], ge60, "Tracks covering ≥60% of the video", "{:d}")):
    bars = ax.bar(range(len(vals)), vals, color=colors, width=0.62, edgecolor="white", linewidth=2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(vals) * 0.015, fmt.format(v), ha="center",
                va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(vals)), labels, fontsize=8)
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    ax.set_ylim(0, max(vals) * 1.15)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.tight_layout(w_pad=2.0)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
fig.savefig(OUT.with_suffix(".png"), dpi=200)
print(OUT)
