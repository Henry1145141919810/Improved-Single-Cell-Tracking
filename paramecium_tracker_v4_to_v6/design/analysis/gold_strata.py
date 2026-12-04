import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "design" / "analysis"))
import gold_score as gs
links = pd.read_csv(ROOT / "design/gold/gold_links.csv", encoding="utf-8-sig")
links["gap"] = links.b_frame - links.a_frame
bins = [(-999, 1, "gap<=1"), (2, 4, "gap 2-4"), (5, 30, "gap 5-30"), (31, 99999, "gap>30")]
def stratum(g):
    return next(n for lo, hi, n in bins if lo <= g <= hi)
links["stratum"] = links.gap.map(stratum)
print("claims per stratum x label:\n", pd.crosstab(links.stratum, links.label).reindex([b[2] for b in bins]))
runs = {"t2_final": ROOT / "design/local_runs/round3/t2_final_record/all_track_points.csv.gz",
        "t4_reversal": ROOT / "design/local_runs/round4/t4_reversal/all_track_points.csv.gz"}
for name, p in runs.items():
    d = pd.read_csv(p); d = d[d.point_type == "local_detection"]
    L = gs.score_links(links, gs.index(d)).merge(links[["gold_id", "stratum", "gap"]], on="gold_id")
    sc = L[L.result != "n/a"]
    same = sc[sc.label == "same"]; diff = sc[sc.label == "diff"]
    sr, dr = (same.result == "right").mean(), (diff.result == "right").mean()
    print(f"\n{name}: same recall {int((same.result=='right').sum())}/{len(same)} = {sr:.2f}; diff specificity {int((diff.result=='right').sum())}/{len(diff)} = {dr:.2f}; balanced acc {(sr+dr)/2:.2f}; n/a {int((L.result=='n/a').sum())}")
    t = sc.groupby(["stratum", "label"]).result.apply(lambda s: f"{int((s=='right').sum())}/{len(s)}").unstack().reindex([b[2] for b in bins])
    print(t.to_string())
