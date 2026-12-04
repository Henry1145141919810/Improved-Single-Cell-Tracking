import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
run = Path(sys.argv[1])
feat = Path(sys.argv[2])
R_COMP = float(sys.argv[3]) if len(sys.argv) > 3 else 25.0
deg = 180 / np.pi

on = pd.read_csv(run / "online_points.csv.gz")
real = on[on.point_type == "local_detection"].copy()
cd = pd.read_csv(feat / "cands.csv.gz")
cd = cd[(cd.ox ** 2 + cd.oy ** 2) > 1e-12]
by_f = {f: d.reset_index(drop=True) for f, d in cd.groupby("frame")}
trees = {f: cKDTree(d[["bx", "by"]].values) for f, d in by_f.items()}

cid = np.full(len(real), -1)
fr, xs, ys = real.frame.values, real.x.values, real.y.values
for i in range(len(real)):
    t = trees.get(fr[i])
    if t is None:
        continue
    d, j = t.query((xs[i], ys[i]))
    if d <= 1.0:
        cid[i] = j
real["cidx"] = cid
print("real points", len(real), "matched to a shaped candidate", int((cid >= 0).sum()))
print(real.assign(m=cid >= 0).groupby("match_stage").m.mean().round(3).to_string())

m = real[real.cidx >= 0].copy()
f_arr = m.frame.values
idx = m.cidx.values
m["ox"] = [by_f[f].ox.values[j] for f, j in zip(f_arr, idx)]
m["oy"] = [by_f[f].oy.values[j] for f, j in zip(f_arr, idx)]
m["bar"] = [by_f[f].bar.values[j] for f, j in zip(f_arr, idx)]
m["barea"] = [by_f[f].barea.values[j] for f, j in zip(f_arr, idx)]
m = m.sort_values(["track_id", "frame"])
g = m.groupby("track_id")
for col in ("frame", "x", "y", "ox", "oy", "bar", "match_stage", "cidx"):
    m["p_" + col] = g[col].shift(1)
pair = m[m.frame - m.p_frame == 1].copy()
pair["mm"] = (pair.match_stage == "mutual_match") & (pair.p_match_stage == "mutual_match")


def dtheta(ax, ay, bx, by):
    return np.arccos(np.clip(np.abs(ax * bx + ay * by), 0, 1))


pair["dth"] = dtheta(pair.p_ox, pair.p_oy, pair.ox, pair.oy)
pair["armin"] = np.minimum(pair.p_bar, pair.bar)

cdth, car, cdist = np.full(len(pair), np.nan), np.full(len(pair), np.nan), np.full(len(pair), np.nan)
P = pair.reset_index(drop=True)
for k, r in enumerate(P.itertuples()):
    d = by_f[r.frame]
    js = trees[r.frame].query_ball_point((r.p_x, r.p_y), R_COMP)
    best, bd = -1, 1e9
    for j in js:
        if j == r.cidx:
            continue
        dd = np.hypot(d.bx.values[j] - r.p_x, d.by.values[j] - r.p_y)
        if dd < bd:
            best, bd = j, dd
    if best >= 0:
        cdth[k] = dtheta(r.p_ox, r.p_oy, d.ox.values[best], d.oy.values[best])
        car[k] = min(r.p_bar, d.bar.values[best])
        cdist[k] = bd
P["cdth"], P["car_c"], P["cdist"] = cdth, car, cdist
pair = P
print(f"\npairs {len(pair)}, mutual-mutual {int(pair.mm.sum())}, with competitor within {R_COMP:.0f}px {int(np.isfinite(cdth).sum())}")

bins = [1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 99]
pair["arbin"] = pd.cut(pair.armin, bins, right=False)
own = pair[pair.mm]
print("\nown dtheta (deg), mutual-mutual pairs, by min aspect ratio")
print((own.groupby("arbin", observed=True).dth.quantile([.5, .75, .9, .95, .99]).unstack() * deg).round(1)
      .assign(n=own.groupby("arbin", observed=True).size()).to_string())
cc = pair[np.isfinite(pair.cdth)].copy()
cc["carbin"] = pd.cut(cc.car_c, bins, right=False)
print("\ncompetitor dtheta (deg) by min aspect ratio")
print((cc.groupby("carbin", observed=True).cdth.quantile([.05, .1, .25, .5]).unstack() * deg).round(1)
      .assign(n=cc.groupby("carbin", observed=True).size()).to_string())
print("\naspect ratio of mutual-match blobs:",
      " ".join(f"p{q}={np.percentile(own.bar, q):.2f}" for q in (5, 10, 25, 50, 75, 90)))
own_abin = pd.cut(own.barea, [0, 20, 30, 45, 70, 10000])
print("\nown dtheta by area (mutual-mutual, ar>=2)")
o2 = own[own.armin >= 2]
print((o2.groupby(own_abin[own.armin >= 2], observed=True).dth.quantile([.5, .9, .95]).unstack() * deg).round(1).to_string())


def auc(neg, pos):
    neg, pos = np.asarray(neg), np.asarray(pos)
    r = pd.Series(np.concatenate([neg, pos])).rank().values
    return (r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos))


print("\nAUC(competitor dtheta > own dtheta) per ar bin")
for b in pair.arbin.cat.categories:
    o = own[own.arbin == b].dth
    c = cc[cc.carbin == b].cdth
    if len(o) > 30 and len(c) > 30:
        print(f"  {str(b):12s} own n={len(o):6d} comp n={len(c):6d} AUC={auc(o, c):.3f}")


def w_lin(ar):
    return np.clip((ar - 1.0) / (ar + 1.0), 0, 1)


def w_cur(ar):
    return np.clip((ar - 1.2) / 1.3, 0, 1)


def c_exp(th, th0, a):
    return (np.exp(a * np.clip(th - th0, 0, None)) - 1) / (np.exp(a * (np.pi / 2 - th0)) - 1)


cur_o = w_cur(own.armin) * (1 - np.cos(own.dth))
cur_c = w_cur(cc.car_c) * (1 - np.cos(cc.cdth))
print(f"\ncurrent rel(ar)*(1-|cos|): own mean {cur_o.mean():.4f} p99 {np.percentile(cur_o, 99):.4f} | comp mean {cur_c.mean():.4f} "
      f"| own>0.05 {np.mean(cur_o > 0.05):.4f} comp>0.05 {np.mean(cur_c > 0.05):.4f} | AUC {auc(cur_o, cur_c):.3f}")
rows = []
for th0d in (10, 15, 20, 25, 30, 40):
    for a in (2, 4, 6, 8):
        th0 = th0d / deg
        co = w_lin(own.armin) * c_exp(own.dth, th0, a)
        cc_ = w_lin(cc.car_c) * c_exp(cc.cdth, th0, a)
        rows.append((th0d, a, co.mean(), np.percentile(co, 99), cc_.mean(), (co > 0.05).mean(), (cc_ > 0.05).mean(),
                     (cc_ > 0.2).mean()))
print(pd.DataFrame(rows, columns=["theta0", "alpha", "own_mean", "own_p99", "comp_mean", "own>0.05", "comp>0.05",
                                  "comp>0.2"]).round(4).to_string(index=False))
print("\nw_lin at ar = 1, 1.5, 2, 3, 4, 6:", [round(float(w_lin(a)), 3) for a in (1, 1.5, 2, 3, 4, 6)])
print("w_cur at same:", [round(float(w_cur(a)), 3) for a in (1, 1.5, 2, 3, 4, 6)])
pair.to_csv(feat / "orient_pairs.csv.gz", index=False)
