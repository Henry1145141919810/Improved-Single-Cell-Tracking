"""Audit page: where the new configuration breaks while the golden version continues.

Reads runs/<variant>/golden_compare_events.csv (golden_compare.py).  Picks examples of
  switch     - our track leaves this worm for another golden worm
  gap+new id - we lose the worm and pick it up later under another id
  id_change  - another of our tracks takes over the worm without a gap
Tiles: yellow = golden track (R = golden used dynamic SNR rescue there), green = our track before
the event, cyan = our track after, magenta = the golden worm our track switched to.
Output: runs/<variant>/golden_audit.html
"""

import base64
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
var = sys.argv[1] if len(sys.argv) > 1 else "st_time_lenient_space_strict"
D = ROOT / "runs" / var
E = pd.read_csv(D / "golden_compare_events.csv")
G = pd.read_csv(ROOT / "runs" / "baseline" / "all_track_points.csv")
N = pd.read_csv(D / "all_track_points.csv")
frames = ROOT / "data" / "frames" / "chunk_only"
NF = 500

rng = np.random.default_rng(7)
gaps_new = E[(E.kind == "gap") & (E.new_before != E.new_after)]
pick = pd.concat([
    E[E.kind == "switch"].sample(4, random_state=1).assign(label="ID 交换：我们的轨迹跑到了另一只虫上"),
    gaps_new[gaps_new.length >= 5].sample(4, random_state=2).assign(label="断开后换了编号：中间丢了，后面用新编号接上"),
    E[E.kind == "id_change"].sample(3, random_state=3).assign(label="无缝换编号：另一条轨迹直接接管了这只虫"),
])

T, S = 120, 3
cache = {}


def enh(f):
    if f not in cache:
        cache[f] = cv2.multiply(cv2.imread(str(frames / f"160_degrees_WithSC{f}.jpg"), 0), 2.0)
    return cache[f]


def tile(f, cx, cy, e):
    im = enh(f)
    pad = cv2.copyMakeBorder(im, T, T, T, T, cv2.BORDER_CONSTANT)
    x0, y0 = int(cx) - T // 2, int(cy) - T // 2
    c = np.clip(pad[y0 + T:y0 + 2 * T, x0 + T:x0 + 2 * T].astype(np.float32) * 5, 0, 255).astype(np.uint8)
    c = cv2.resize(cv2.cvtColor(c, cv2.COLOR_GRAY2BGR), (T * S, T * S), interpolation=cv2.INTER_NEAREST)
    P = lambda x, y: (int((x - x0) * S), int((y - y0) * S))
    gp = G[(G.track_id == e.golden) & (G.frame == f)]
    for q in gp.itertuples(index=False):
        cv2.circle(c, P(q.x, q.y), 13, (0, 220, 255), 2)
        if q.match_stage == "dynamic_snr_rescue":
            cv2.putText(c, "R", (P(q.x, q.y)[0] + 12, P(q.x, q.y)[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)
    if e.kind == "switch" and pd.notna(e.other_golden):
        for q in G[(G.track_id == int(e.other_golden)) & (G.frame == f)].itertuples(index=False):
            cv2.circle(c, P(q.x, q.y), 13, (255, 0, 255), 2)
    for tid, col in ((e.new_before, (0, 255, 0)), (e.new_after, (255, 255, 0))):
        if pd.isna(tid):
            continue
        for q in N[(N.track_id == int(tid)) & (N.frame == f)].itertuples(index=False):
            if q.point_type == "local_detection":
                cv2.circle(c, P(q.x, q.y), 6, col, -1)
            else:
                cv2.circle(c, P(q.x, q.y), 6, col, 1)
    cv2.putText(c, f"f{f}" + (" EVENT" if f == e.frame else ""), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 0, 255) if f == e.frame else (255, 255, 255), 1)
    ok, buf = cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode()


def stage_cn(s):
    return {"hungarian_match": "检测器", "dynamic_snr_rescue": "rescue", "new_free_seed": "新建",
            "dynamic_continuation": "动态续轨", "backward_seed_search": "倒搜"}.get(s, s)


sections = []
for k, e in enumerate(pick.itertuples(index=False), 1):
    f0 = int(e.frame)
    gp = G[(G.track_id == e.golden) & (G.frame.between(f0 - 6, f0 + 6))]
    anchor = gp.iloc[len(gp) // 2] if len(gp) else G[G.track_id == e.golden].iloc[0]
    frs = [f for f in range(f0 - 4, f0 + int(min(e.length, 6)) + 4) if 0 <= f < NF][:12]
    imgs = "".join(f'<img src="data:image/jpeg;base64,{tile(f, anchor.x, anchor.y, e)}">' for f in frs)
    rows = []
    for f in frs:
        g = G[(G.track_id == e.golden) & (G.frame == f)]
        gtxt = f"{stage_cn(g.iloc[0].match_stage)}，亮 {g.iloc[0].local_detection_median_intensity:.0f}" if len(g) else "—"
        cells = []
        for tid in (e.new_before, e.new_after):
            if pd.isna(tid):
                cells.append("—"); continue
            q = N[(N.track_id == int(tid)) & (N.frame == f)]
            if q.empty:
                cells.append("—"); continue
            q = q.iloc[0]
            dist = f"，离黄金点 {np.hypot(q.x - g.iloc[0].x, q.y - g.iloc[0].y):.0f} px" if len(g) else ""
            typ = "真实" if q.point_type == "local_detection" else {"extrapolated": "外推", "stitched_interp": "拼接插值",
                                                                    "backward_interp": "倒搜插值"}.get(q.point_type, q.point_type)
            cells.append(f"{typ}（{stage_cn(q.match_stage)}，亮 {q.local_detection_median_intensity:.0f}）{dist}")
        rows.append(f"<tr class='{'ev' if f == f0 else ''}'><td>f{f}</td><td>{gtxt}</td><td>{cells[0]}</td><td>{cells[1]}</td></tr>")
    extra = ""
    if e.kind == "switch":
        extra = f"我们的轨迹 {int(e.new_before)} 在这之后跑到了黄金轨迹 {int(e.other_golden)}（紫）那只虫上。"
    elif e.kind == "gap":
        extra = (f"我们丢了 {int(e.length)} 帧；这段里黄金版用了 rescue {int(e.golden_rescue)} 个点、检测器 "
                 f"{int(e.golden_detector)} 个点。")
    sections.append(f"""<section><h2>{k}. {e.label}</h2>
<p class="why">黄金轨迹 {int(e.golden)}，第 {f0} 帧。我们的编号 {int(e.new_before) if pd.notna(e.new_before) else '—'} → {int(e.new_after) if pd.notna(e.new_after) else '—'}。{extra}</p>
<div class="strip">{imgs}</div>
<div class="wrap"><table><thead><tr><th>帧</th><th>黄金版（黄圈）</th><th>我们之前的轨迹（绿）</th><th>我们之后的轨迹（青）</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div></section>""")

g = E[E.kind == "gap"]
summary = f"""<table class="dist"><tbody>
<tr><td>对上的黄金点</td><td>72%（长度 ≥30 的黄金轨迹，165 条）</td></tr>
<tr><td>每条黄金轨迹在我们这边被分成几段（中位数）</td><td>3</td></tr>
<tr><td>短暂丢点、编号不变（我们外推撑过去了）</td><td>{int((g.new_before == g.new_after).sum())} 次，中位 1 帧</td></tr>
<tr><td>丢点后换了编号</td><td>{int((g.new_before != g.new_after).sum())} 次，中位 7 帧</td></tr>
<tr><td>无缝换编号</td><td>{int((E.kind == 'id_change').sum())} 次</td></tr>
<tr><td>ID 交换（我们的轨迹跑到另一只黄金虫上）</td><td>{int((E.kind == 'switch').sum())} 次，涉及 {E[E.kind == 'switch'].golden.nunique()} 条黄金轨迹</td></tr>
<tr><td>我们丢点的那些帧里，黄金版用的是</td><td>rescue {int(g.golden_rescue.sum())} 点 / 检测器 {int(g.golden_detector.sum())} 点（97% 是 rescue）</td></tr>
</tbody></table>"""

page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Golden Comparison</title><style>
:root {{ --bg:#fbfaf8; --fg:#1d1d1f; --muted:#6b6b70; --line:#e3e1dc; --ev:#fff1ec; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#17171a; --fg:#ececef; --muted:#9a9aa2; --line:#2e2e33; --ev:#3a2620; }} }}
:root[data-theme="dark"] {{ --bg:#17171a; --fg:#ececef; --muted:#9a9aa2; --line:#2e2e33; --ev:#3a2620; }}
body {{ background:var(--bg); color:var(--fg); font:14px/1.55 -apple-system,"PingFang SC","Noto Sans SC",sans-serif; margin:0; padding:24px 16px 64px; }}
main {{ max-width:1180px; margin:0 auto; }} h1 {{ font-size:22px; margin:0 0 6px; }} h2 {{ font-size:16px; margin:34px 0 4px; }}
.sub {{ color:var(--muted); }} .strip {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:4px; margin-top:6px; }}
.strip img {{ width:100%; aspect-ratio:1; border-radius:4px; }} table {{ border-collapse:collapse; width:100%; margin-top:8px; font-size:12.5px; }}
th,td {{ border-bottom:1px solid var(--line); padding:5px 6px; text-align:left; vertical-align:top; }} th {{ color:var(--muted); font-weight:500; }}
tr.ev td {{ background:var(--ev); }} .wrap {{ overflow-x:auto; }} .dist {{ width:auto; }} .dist td {{ padding:3px 14px 3px 0; }}
</style></head><body><main>
<h1>对照黄金版：我们在哪里断</h1>
<p class="sub">黄金版 = 原 tracker（带 rescue）。对照配置：{var}（去 rescue、seed 20、动态续轨、形状只进相似度、倒搜、周长拼接，时间 90 帧、空间 30 px）。同一帧两边真实点相距 ≤6 px 算同一只虫。黄金版不是真值，下面的例子里它自己也可能是错的。</p>
{summary}
<p class="sub">图例：🟡 黄金轨迹（R = 黄金版这帧用的是 rescue）　🟢 我们之前的轨迹（实心 = 真实点，空心 = 外推/插值）　🔵 我们之后的轨迹　🟣 交换到的另一只黄金虫。每格 120×120 px，亮度 ×5。</p>
{''.join(sections)}
</main></body></html>"""
(D / "golden_audit.html").write_text(page, encoding="utf-8")
print(D / "golden_audit.html")
