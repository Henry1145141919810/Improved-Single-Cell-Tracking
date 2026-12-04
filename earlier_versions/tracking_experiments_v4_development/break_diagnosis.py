"""Why do online tracks break?  Trace the tracker, classify every break, render 10.

Config: rescue off, seed area 20 (the current experiment line).  For each track
with >= 5 real points whose last real point is >= 13 frames before the end
(so it really was retired online), look at the first missed frame e+1:

  no_blob_detector_rejected  no detector blob within 2R; the detector DID see a
                             component near the prediction but filtered it (reason given)
  no_blob_too_dim            nothing near the prediction even reaches the detector
                             threshold (candidate_intensity) -> worm faint / gone
  blob_outside_radius        nearest blob is within 2R but outside R (prediction off / fast)
  cost_over_gate             blob within R but similarity cost >= 0.70 (largest term given)
  taken_by_other_track       blob within R and under the gate, but the Hungarian gave it
                             to another track
Outputs: runs/break_diagnosis/{trace_*.csv, breaks.csv, break_report.html}
"""

from __future__ import annotations

import base64
import html
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from detection_library import DetectorConfig, detect_frame  # noqa: E402
from tracker_core import TrackerConfig, run_tracking  # noqa: E402

SHAPE = "--shape" in sys.argv
DYNAREA = "--dynarea" in sys.argv or SHAPE
DYN = "--dyn" in sys.argv or DYNAREA
OUT = ROOT / "runs" / ("break_diagnosis_shape" if SHAPE else "break_diagnosis_dynarea" if DYNAREA else "break_diagnosis_dyncont" if DYN else "break_diagnosis")
OUT.mkdir(parents=True, exist_ok=True)
frames_dir = ROOT / "data" / "frames" / "chunk_only"
roi_dir = frames_dir / "_roi_cropped"
N = len(list(frames_dir.glob("160_degrees_WithSC*.jpg")))
paths = [frames_dir / f"160_degrees_WithSC{i}.jpg" for i in range(N)]
roi = cv2.imread(str(roi_dir / "roi_mask.png"), cv2.IMREAD_GRAYSCALE)
wall = cv2.imread(str(roi_dir / "wall_mask.png"), cv2.IMREAD_GRAYSCALE)
det = DetectorConfig(**json.loads((ROOT / "data" / "detection_ui_config.json").read_text())["detector"])
CFG = TrackerConfig(rescue_enabled=False, min_seed_area=20, trace=True, dynamic_continuation=DYN,
                    cont_area_ratio=0.6 if DYNAREA else 0.0,
                    matcher="legacy_shape" if SHAPE else "legacy", cont_shape_filter=not SHAPE)
GATE = CFG.hungarian_gate

REASON_CN = {
    "no_blob_detector_rejected": "检测器看到了但过滤掉了",
    "no_blob_too_dim": "附近没有东西达到检测阈值（太暗或消失）",
    "blob_outside_radius": "有斑点但在搜索半径外",
    "cost_over_gate": "斑点在半径内但相似度代价超门槛",
    "taken_by_other_track": "被另一条轨迹抢走",
}
REJ_CN = {"post_median_intensity": "中值亮度不足", "tiny_intensity": "小块亮度不足", "post_median_area": "清理后面积不足"}

if (OUT / "trace_tracks.csv").exists() and "--retrace" not in sys.argv:
    pts = pd.read_csv(OUT / "points.csv")
    tt = pd.read_csv(OUT / "trace_tracks.csv")
    tc = pd.read_csv(OUT / "trace_cands.csv")
    tb = pd.read_csv(OUT / "trace_blobs.csv")
else:
    res = run_tracking(paths, roi, wall, det, CFG)
    pts, tt, tc, tb = res["points"], res["trace_tracks"], res["trace_cands"], res["trace_blobs"]
    pts.to_csv(OUT / "points.csv", index=False)
    tt.to_csv(OUT / "trace_tracks.csv", index=False)
    tc.to_csv(OUT / "trace_cands.csv", index=False)
    tb.to_csv(OUT / "trace_blobs.csv", index=False)

frame_cache: dict[int, np.ndarray] = {}


def enh(f):
    if f not in frame_cache:
        frame_cache[f] = cv2.multiply(cv2.imread(str(paths[f]), cv2.IMREAD_GRAYSCALE), CFG.contrast_factor)
    return frame_cache[f]


def gate_for(ref_brightness):
    """Median-intensity gate the tracker used for continuation (fixed 18, or dynamic)."""
    if not DYN:
        return det.post_median_min_median_intensity
    return max(CFG.cont_floor, min(det.post_median_min_median_intensity, CFG.cont_ratio * ref_brightness))


def area_gate_for(ref_area):
    if not DYNAREA or ref_area is None:
        return det.post_median_min_area
    return int(max(CFG.cont_area_floor, min(det.post_median_min_area, round(CFG.cont_area_ratio * ref_area))))


def detector_near(f, px, py, R, ref_brightness=None, ref_area=None):
    """Detections and rejected components of the detector (with the tracker's gate) around (px, py)."""
    from dataclasses import replace
    g = gate_for(ref_brightness) if ref_brightness is not None else det.post_median_min_median_intensity
    dc = replace(det, post_median_min_median_intensity=g, tiny_min_median_intensity=g, large_min_median_intensity=g,
                 candidate_intensity=int(min(det.candidate_intensity, max(1, math.floor(g)))))
    ag = area_gate_for(ref_area)
    dc = replace(dc, candidate_min_area=min(dc.candidate_min_area, ag), post_median_min_area=ag)
    if SHAPE and ref_area is not None:
        dc = replace(dc, enable_tiny_boundary_ellipse_filter=False, enable_candidate_solid_ratio_filter=False,
                     enable_candidate_compactness_filter=False, enable_ellipse_fill_filter=False,
                     enable_candidate_aspect_filter=False, enable_large_simple_filter=False,
                     enable_ellipse_fit_filter=False)
    im = enh(f)
    h, w = im.shape
    half = int(R) + 20
    x0, x1, y0, y1 = max(0, int(px) - half), min(w, int(px) + half), max(0, int(py) - half), min(h, int(py) + half)
    crop = im[y0:y1, x0:x1]
    res = detect_frame(crop, dc)
    _, labels, stats, cents = cv2.connectedComponentsWithStats((crop >= dc.candidate_intensity).astype(np.uint8),
                                                               connectivity=det.connectivity)
    rej = []
    for r in res.rejections:
        cx, cy = cents[r.component_id]
        rej.append({"x": cx + x0, "y": cy + y0, "reason": r.reason, "area": r.cleaned_area,
                    "median": r.cleaned_median_intensity, "d": math.hypot(cx + x0 - px, cy + y0 - py)})
    yy, xx = np.ogrid[y0:y1, x0:x1]
    inside = (xx - px) ** 2 + (yy - py) ** 2 <= R ** 2
    peak = int(crop[inside].max()) if inside.any() else 0
    return rej, peak


real = pts[pts.point_type == "local_detection"]
n_real = real.groupby("track_id").size()
last_real = real.groupby("track_id").frame.max()
breaks = []
for tid, e in last_real.items():
    if n_real[tid] < 5 or e > N - 1 - 13:
        continue
    f = e + 1
    trow = tt[(tt.track_id == tid) & (tt.frame == f)]
    if trow.empty:
        continue
    trow = trow.iloc[0]
    c = tc[(tc.track_id == tid) & (tc.frame == f)]
    inR = c[c.in_radius]
    ok = inR[inR.under_gate]
    detail = ""
    if not ok.empty:
        best = ok.sort_values("total").iloc[0]
        reason = "taken_by_other_track"
        detail = f"最佳斑点 #{int(best.blob)} 代价 {best.total:.2f}，给了轨迹 {int(best.taken_by)}"
    elif not inR.empty:
        best = inR.sort_values("total").iloc[0]
        terms = {"距离": best.dist_term, "面积": best.area_term, "亮度": best.bright_term}
        big = max(terms, key=terms.get)
        reason = "cost_over_gate"
        detail = (f"最佳斑点 #{int(best.blob)} 代价 {best.total:.2f} ≥ {GATE}；最大项是{big} {terms[big]:.2f}"
                  f"（面积 {best.area:.0f} vs 参考 {trow.ref_area:.0f}，亮度 {best.brightness:.0f} vs {trow.ref_brightness:.0f}）")
    elif not c.empty:
        best = c.sort_values("d").iloc[0]
        reason = "blob_outside_radius"
        detail = f"最近斑点 #{int(best.blob)} 距预测 {best.d:.1f} px > 半径 {trow.radius:.1f}"
    else:
        rej, peak = detector_near(f, trow.pred_x, trow.pred_y, trow.radius, trow.ref_brightness, trow.ref_area)
        rej_in = [r for r in rej if r["d"] <= trow.radius * 1.5]
        if rej_in:
            r0 = min(rej_in, key=lambda r: r["d"])
            reason = "no_blob_detector_rejected"
            med = f"{r0['median']:.0f}" if r0["median"] is not None and not math.isnan(r0["median"]) else "未计算"
            detail = (f"被过滤的连通块距预测 {r0['d']:.1f} px：{REJ_CN.get(r0['reason'], r0['reason'])}"
                      + (f"（清理后面积 {r0['area']}，中值亮度 {med}，门槛 {gate_for(trow.ref_brightness):.1f}"
                      + (f" = max(6, 0.6 × 上一帧亮度 {trow.ref_brightness:.0f})" if DYN else "，固定")
                      + (f"；面积门槛 {area_gate_for(trow.ref_area)} = max(6, 0.6 × 上一帧面积 {trow.ref_area:.0f})" if DYNAREA else "")
                      + "）"))
        else:
            reason = "no_blob_too_dim"
            detail = f"半径内最亮像素 {peak}；按本轨迹门槛 {gate_for(trow.ref_brightness):.1f} 附近没有任何连通块"
    breaks.append({"track_id": int(tid), "end_frame": int(e), "n_real": int(n_real[tid]), "reason": reason,
                   "detail": detail, "near_wall": bool(trow.near_wall), "radius": float(trow.radius)})
B = pd.DataFrame(breaks)
B.to_csv(OUT / "breaks.csv", index=False)
dist = B.reason.value_counts()
print(dist.to_string())

# ---- pick 10: proportional to the reason mix, at least 1 of each present reason ----
rng = np.random.default_rng(1)
quota = {r: max(1, int(round(10 * n / len(B)))) for r, n in dist.items()}
while sum(quota.values()) > 10:
    k = max(quota, key=quota.get); quota[k] -= 1
while sum(quota.values()) < 10:
    k = max(dist.index, key=lambda r: dist[r] - quota[r] * len(B) / 10); quota[k] += 1
pick = pd.concat([B[B.reason == r].sample(min(q, (B.reason == r).sum()), random_state=int(rng.integers(1e6)))
                  for r, q in quota.items()]).sort_values("end_frame")

# ---- render ----
T = 120


def tile(f, tid, cx, cy, e):
    im = enh(f)
    h, w = im.shape
    pad = cv2.copyMakeBorder(im, T, T, T, T, cv2.BORDER_CONSTANT)
    x0, y0 = int(cx) - T // 2, int(cy) - T // 2
    c = pad[y0 + T:y0 + 2 * T, x0 + T:x0 + 2 * T].astype(np.float32)
    c = np.clip(c * 6.0, 0, 255).astype(np.uint8)   # fixed display gain (x6 on the x2-enhanced frame)
    c = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
    c = cv2.resize(c, (T * 3, T * 3), interpolation=cv2.INTER_NEAREST)
    S = 3

    def P(x, y):
        return int((x - x0) * S), int((y - y0) * S)

    # other tracks' real points in this frame
    o = real[(real.frame == f) & (real.track_id != tid)]
    for r in o.itertuples(index=False):
        cv2.circle(c, P(r.x, r.y), 4, (255, 0, 255), -1)
        cv2.putText(c, f"T{r.track_id}", (P(r.x, r.y)[0] + 5, P(r.x, r.y)[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
    # candidate blobs of this frame near the crop
    bl = tb[(tb.frame == f)]
    for r in bl.itertuples(index=False):
        if abs(r.x - cx) < T / 2 and abs(r.y - cy) < T / 2:
            p = P(r.x, r.y)
            cv2.rectangle(c, (p[0] - 7, p[1] - 7), (p[0] + 7, p[1] + 7), (255, 255, 0), 1)
            cv2.putText(c, f"#{r.blob}", (p[0] - 7, p[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    # this track
    tr = tt[(tt.track_id == tid) & (tt.frame == f)]
    if not tr.empty and f > e:
        r = tr.iloc[0]
        cv2.circle(c, P(r.pred_x, r.pred_y), int(r.radius * S), (0, 255, 255), 1)
        cv2.drawMarker(c, P(r.pred_x, r.pred_y), (0, 255, 255), cv2.MARKER_CROSS, 10, 1)
        rej, _ = detector_near(f, r.pred_x, r.pred_y, r.radius, r.ref_brightness, r.ref_area)
        for q in rej:
            if q["d"] <= r.radius * 1.5:
                cv2.drawMarker(c, P(q["x"], q["y"]), (0, 140, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
    me = pts[(pts.track_id == tid) & (pts.frame == f)]
    for r in me.itertuples(index=False):
        col = (0, 255, 0) if r.point_type == "local_detection" else (0, 0, 255)
        cv2.circle(c, P(r.x, r.y), 9, col, 2)
    cv2.putText(c, f"f{f}" + (" BREAK" if f == e + 1 else ""), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 0, 255) if f == e + 1 else (255, 255, 255), 1)
    ok, buf = cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode()


def fmt(v, nd=2):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


sections = []
for k, b in enumerate(pick.itertuples(index=False), 1):
    tid, e = b.track_id, b.end_frame
    anchor = real[(real.track_id == tid) & (real.frame == e)].iloc[0]
    trn = tt[(tt.track_id == tid) & (tt.frame == e + 1)]
    cx, cy = anchor.x, anchor.y
    if not trn.empty:
        cx, cy = (anchor.x + trn.iloc[0].pred_x) / 2, (anchor.y + trn.iloc[0].pred_y) / 2
    frs = [f for f in range(e - 5, e + 6) if 0 <= f < N]
    imgs = "".join(f'<figure><img src="data:image/jpeg;base64,{tile(f, tid, cx, cy, e)}"></figure>' for f in frs)
    rows = []
    for f in frs:
        r = tt[(tt.track_id == tid) & (tt.frame == f)]
        if r.empty:
            continue
        r = r.iloc[0]
        status = (f"匹配 #{int(r.matched_blob)}（{r.matched_cost:.2f}）" if r.matched_blob >= 0
                  else ("丢失" if f > e else "未匹配"))
        cs = tc[(tc.track_id == tid) & (tc.frame == f)].sort_values("total")
        cand_html = []
        for q in cs.itertuples(index=False):
            flag = ("✓" if q.under_gate else ("半径外" if not q.in_radius else "超门槛"))
            owner = "" if q.taken_by < 0 else (" → 本轨迹" if q.taken_by == tid else f" → T{int(q.taken_by)}")
            cand_html.append(f"<span class='c {'ok' if q.under_gate else 'bad'}'>#{q.blob} d={q.d:.1f} "
                             f"距{q.dist_term:.2f}+面{q.area_term:.2f}+亮{q.bright_term:.2f}"
                             + (f"+形{q.aspect_term:.2f}+向{q.orient_term:.2f}" if SHAPE else "")
                             + f"=<b>{q.total:.2f}</b>{' (动态)' if getattr(q, 'source', '') == 'dynamic' else ''} "
                             f"[{flag}{owner}]</span>")
        if f > e and r.matched_blob < 0:
            rej, peak = detector_near(f, r.pred_x, r.pred_y, r.radius, r.ref_brightness, r.ref_area)
            for q in sorted([q for q in rej if q["d"] <= r.radius * 1.5], key=lambda q: q["d"])[:2]:
                med = "" if q["median"] is None or math.isnan(q["median"]) else f"，中值亮度 {q['median']:.0f}"
                cand_html.append(f"<span class='c rej'>× 被过滤 d={q['d']:.1f}：{REJ_CN.get(q['reason'], q['reason'])}"
                                 f"（面积 {q['area']}{med}）</span>")
            cand_html.append(f"<span class='c rej'>半径内最亮像素 {peak}</span>")
        rows.append(f"<tr class='{'brk' if f == e + 1 else ''}'><td>f{f}</td><td>{status}</td><td>{int(r.missed)}</td>"
                    f"<td>{r.radius:.1f}</td><td>{r.ref_area:.0f} / {r.ref_brightness:.0f}</td>"
                    f"<td>{'<br>'.join(cand_html) or '—'}</td></tr>")
    sections.append(f"""
<section>
<h2>{k}. 轨迹 T{tid} 在 f{e} 之后断开 <span class="tag">{REASON_CN[b.reason]}</span></h2>
<p class="why">{html.escape(b.detail)}。{'墙边' if b.near_wall else '开阔水域'}；断开前有 {b.n_real} 个真实点。</p>
<div class="strip">{imgs}</div>
<div class="wrap"><table><thead><tr><th>帧</th><th>结果</th><th>已丢</th><th>半径</th><th>参考 面积/亮度</th>
<th>候选斑点：距离 + 面积 + 亮度{" + 长宽比 + 朝向" if SHAPE else ""} = 代价（门槛 {GATE}）</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
</section>""")

dist_rows = "".join(f"<tr><td>{REASON_CN[r]}</td><td>{n}</td><td>{n / len(B) * 100:.0f}%</td></tr>" for r, n in dist.items())
page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Track Break Diagnosis</title>
<style>
:root {{ --bg:#fbfaf8; --fg:#1d1d1f; --muted:#6b6b70; --line:#e3e1dc; --ok:#1f7a4d; --bad:#b4442d; --brk:#fff1ec; --tag:#f3e9d7; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#17171a; --fg:#ececef; --muted:#9a9aa2; --line:#2e2e33; --ok:#5cc28c; --bad:#ef8a72; --brk:#3a2620; --tag:#3a3222; }} }}
:root[data-theme="dark"] {{ --bg:#17171a; --fg:#ececef; --muted:#9a9aa2; --line:#2e2e33; --ok:#5cc28c; --bad:#ef8a72; --brk:#3a2620; --tag:#3a3222; }}
body {{ background:var(--bg); color:var(--fg); font:14px/1.55 -apple-system, "PingFang SC", "Noto Sans SC", sans-serif; margin:0; padding:24px 16px 64px; }}
main {{ max-width:1180px; margin:0 auto; }}
h1 {{ font-size:22px; margin:0 0 6px; }} h2 {{ font-size:17px; margin:34px 0 4px; }}
.sub, .why {{ color:var(--muted); }} .why {{ margin:2px 0 10px; color:var(--fg); }}
.tag {{ font-size:12px; background:var(--tag); padding:2px 8px; border-radius:10px; margin-left:6px; font-weight:500; }}
.legend span {{ display:inline-block; margin-right:14px; }}
.strip {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(150px, 1fr)); gap:4px; }}
.strip figure {{ margin:0; flex:0 0 auto; }} .strip img {{ width:100%; aspect-ratio:1; display:block; border-radius:4px; }}
table {{ border-collapse:collapse; width:100%; margin-top:8px; font-size:12.5px; }}
th, td {{ border-bottom:1px solid var(--line); padding:5px 6px; text-align:left; vertical-align:top; }}
th {{ color:var(--muted); font-weight:500; }} tr.brk td {{ background:var(--brk); }}
.c {{ display:inline-block; font-family:ui-monospace, Menlo, monospace; font-size:12px; }} .c.ok {{ color:var(--ok); }} .c.bad {{ color:var(--bad); }} .c.rej {{ color:#c77a12; }}
.dist td {{ padding:3px 10px; }} .wrap {{ overflow-x:auto; }}
</style></head><body><main>
<h1>轨迹为什么断：断点前后 5 帧</h1>
<p class="sub">配置：去掉 rescue，seed 面积门槛 20，{("续轨用动态门槛（中值亮度 ≥ max(6, 0.6 × 上一帧亮度)" + ("，面积 ≥ max(6, 0.6 × 上一帧面积)" if DYNAREA else "")
                + ("；续轨不做形状过滤，长宽比和朝向进入相似度" if SHAPE else "") + "，seed 仍用固定门槛）") if DYN else "续轨和 seed 都用固定门槛 18"}，500 帧。共 {len(B)} 个在线断点（至少 5 个真实点，且在视频结束前 ≥13 帧被删除）。按原因比例抽了 10 个。</p>
<table class="dist" style="width:auto"><tbody>{dist_rows}</tbody></table>
<p class="sub legend"><span>🟢 本轨迹真实点</span><span>🔴 本轨迹外推点</span><span>🟡 预测位置和搜索半径（断开之后）</span>
<span>🟦 #n 检测器斑点</span><span>🟣 其它轨迹（T 编号）</span><span>🟠 × 检测器过滤掉的连通块</span>。每格是 120×120 px 的原图区域（放大 3 倍），亮度统一放大 6 倍显示。</p>
{''.join(sections)}
</main></body></html>"""
(OUT / "break_report.html").write_text(page, encoding="utf-8")
print(OUT / "break_report.html")
