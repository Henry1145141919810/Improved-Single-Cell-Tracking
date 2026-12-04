"""Score the round-3 review (design/review_R3) against its answer key.

Part A: share of "not the same worm" per category (S flagged, C random control, R refused by the interpolated tail check).
Part B: per version, how many clips show an identity error, split by the type written in the note
([跳] id moves to another worm, [噪声] track on a stationary noise blob, [丢失] worm lost after contact).
"""
import json
import sys
from math import comb
from pathlib import Path

import pandas as pd

D = Path(sys.argv[1] if len(sys.argv) > 1 else "design/review_R3")
key = json.loads((D / "_key/answer_key.json").read_text(encoding="utf-8"))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def sign_p(a, b):
    n = a + b
    k = min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


a = pd.read_csv(D / "A_links_标注表.csv", encoding="utf-8-sig", dtype=str).fillna("")
a["cat"] = a["编号"].map(lambda i: key["links"][i]["category"])
a["mode"] = a["编号"].map(lambda i: key["links"][i]["mode"])
lab = a.columns[5]
print("A: links")
for c, name in [("S", "flagged by speed checks"), ("C", "random control"), ("R", "refused by interp tail check")]:
    s = a[a.cat == c]
    wrong = int((s[lab] == "否").sum())
    unsure = int((s[lab] == "不确定").sum())
    lo, hi = wilson(wrong, len(s) - unsure)
    print(f"  {c} {name}: {wrong}/{len(s) - unsure} not same worm (95% CI {lo:.0%}-{hi:.0%}), unsure {unsure}")
    for _, r in s[s[lab] == "否"].iterrows():
        print(f"     {r['编号']} {r['源结束帧']}->{r['目标开始帧']} gap {r['间隔帧']} dist {r['距离px']} {r['mode']}: {r['备注']}")

b = pd.read_csv(D / "B_对比_标注表.csv", encoding="utf-8-sig", dtype=str).fillna("")
lcol, rcol = b.columns[2], b.columns[3]
vers = ["v2_clean_mainline", "v2_po30"]
tally = {v: {"跳": [], "噪声": [], "丢失": [], "有(未分类)": []} for v in vers}
only = {v: 0 for v in vers}
for _, r in b.iterrows():
    left = key["compare"][r["编号"]]["left"]
    right = vers[1] if left == vers[0] else vers[0]
    err = {}
    for side, col, v in [("左", lcol, left), ("右", rcol, right)]:
        err[v] = r[col] == "有"
        if err[v]:
            note = next((n for n in r["备注"].split("；") if n.startswith(side)), "")
            t = next((t for t in ("跳", "噪声", "丢失") if f"[{t}]" in note), "有(未分类)")
            tally[v][t].append(r["编号"])
    if err[vers[0]] != err[vers[1]]:
        only[vers[0] if err[vers[0]] else vers[1]] += 1
print("B: identity errors per version (14 clips)")
for v in vers:
    t = tally[v]
    n = sum(len(x) for x in t.values())
    print(f"  {v}: {n} clips with an error; " + ", ".join(f"{k} {len(x)} {x}" for k, x in t.items() if x))
print(f"  clips where only one side errs: mainline {only[vers[0]]}, po30 {only[vers[1]]}, sign test p={sign_p(only[vers[0]], only[vers[1]]):.2f}")
sw = {v: set(tally[v]["跳"]) for v in vers}
a_, b_ = len(sw[vers[0]] - sw[vers[1]]), len(sw[vers[1]] - sw[vers[0]])
print(f"  id jumps only: mainline-only {a_}, po30-only {b_}, sign test p={sign_p(a_, b_):.2f}")
