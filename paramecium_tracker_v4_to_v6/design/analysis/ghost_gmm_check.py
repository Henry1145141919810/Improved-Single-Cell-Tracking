import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding="utf-8")
PKG = Path(__file__).resolve().parents[3] / "43_幽灵剪audit包_给队友"
W = pd.read_csv(PKG / "04_全部窗口特征_W2前170帧.csv", encoding="utf-8-sig")
lab = pd.read_csv(PKG / "02_标注表_24段.csv", encoding="utf-8-sig")
lab.columns = ["id", "track", "f0", "f1", "n", "rule", "step", "acc", "bright", "area", "raw", "fdiff", "label"]
W["label"] = ""
for r in lab.itertuples():
    lbl = str(r.label)
    if lbl.startswith("真虫(") or "；" in lbl:
        continue
    m = (W.track == r.track) & W.mid.between(r.f0 - 1567, r.f1 - 1567)
    W.loc[m, "label"] = {"真虫": "real", "乱跳": "jump", "不动": "still"}.get(lbl, "")
print("windows", len(W), "labelled", (W.label != "").sum(), W.label.value_counts().to_dict())
print("trimmed", W.trimmed.fillna("").replace("", "kept").value_counts().to_dict())

kept = W.trimmed.isna() | (W.trimmed == "")
A0 = float(W.loc[kept, "area"].median())
B0 = float(W.loc[kept, "bright"].median())
L = np.sqrt(A0)
print(f"A0={A0:.1f} B0={B0:.1f} L={L:.2f}")
F = pd.DataFrame({
    "shape_rate": W.d_area,
    "acc_L": W.acc_px / L,
    "B_rel": W.bright / B0,
    "A_rel": W.area / A0,
    "raw_rel": W.raw / A0,
})
sets = {
    "handoff (shape, acc/L, B/B0, A/A0)": ["shape_rate", "acc_L", "B_rel", "A_rel"],
    "dynamics only (shape, acc/L)": ["shape_rate", "acc_L"],
    "signal only (B/B0, A/A0)": ["B_rel", "A_rel"],
    "handoff + raw": ["shape_rate", "acc_L", "B_rel", "A_rel", "raw_rel"],
}
for name, cols in sets.items():
    X = np.log(F[cols].clip(lower=1e-3).values)
    X = StandardScaler().fit_transform(X)
    for k in (2, 3):
        gm = GaussianMixture(k, n_init=5, random_state=0, covariance_type="full").fit(X)
        c = gm.predict(X)
        real_c = pd.Series(c[kept.values]).value_counts().idxmax()
        ghost = c != real_c
        out = {g: f"{ghost[(W.label == g).values].mean():.2f}" for g in ("real", "jump", "still")}
        print(f"{name:38s} k={k}: ghost-cluster rate kept={ghost[kept.values].mean():.3f} "
              f"trimmed={ghost[~kept.values].mean():.3f} | labelled real {out['real']} jump {out['jump']} still {out['still']}")


def auc(neg, pos):
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    r = pd.Series(np.concatenate([neg, pos])).rank().values
    return (r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos))


ghost_l = W.label.isin(["jump", "still"]).values
real_l = (W.label == "real").values
print("\nper-feature AUC (orientation: value higher for ghosts => AUC>0.5)")
print(f"{'feature':12s} {'ghost vs kept':>14s} {'ghost vs real-labelled':>24s} {'jump vs kept':>13s} {'still vs kept':>14s}")
for col in F.columns:
    v = F[col].values
    print(f"{col:12s} {auc(v[kept.values], v[ghost_l]):14.3f} {auc(v[real_l], v[ghost_l]):24.3f} "
          f"{auc(v[kept.values], v[(W.label == 'jump').values]):13.3f} {auc(v[kept.values], v[(W.label == 'still').values]):14.3f}")
X = np.log(F[["shape_rate", "acc_L", "B_rel", "A_rel", "raw_rel"]].clip(lower=1e-3).values)
sc = StandardScaler().fit(X[kept.values])
Xs = sc.transform(X)
hi = kept.values & (F.B_rel.values >= 1.0)
gm_real = GaussianMixture(3, n_init=3, random_state=0).fit(Xs[hi])
nll = -gm_real.score_samples(Xs)
print(f"\nanchored one-class (density of bright kept windows, B>=B0): AUC ghost vs kept {auc(nll[kept.values], nll[ghost_l]):.3f}, "
      f"ghost vs real-labelled {auc(nll[real_l], nll[ghost_l]):.3f}")
for q in (90, 95, 98):
    t = np.percentile(nll[kept.values], q)
    print(f"  threshold at kept p{q}: flags kept {np.mean(nll[kept.values] > t):.3f}, ghost-labelled {np.mean(nll[ghost_l] > t):.2f}, "
          f"real-labelled {np.mean(nll[real_l] > t):.2f}")
