"""How do tracks lock onto big dim clumps?  Audit page.

Uses the traced run in runs/break_diagnosis_shape (rescue off, seed area 20,
dynamic continuation for brightness AND area, shape only in the similarity).
A "lock" = a track matched to a dynamic-threshold blob with area >= 95.
An episode starts at a lock whose previous lock (same track) is > 3 frames earlier.
For 8 episodes: frames lock-5 .. lock+4 (image + candidates + gates), the full
brightness / area history of the track, and per-frame similarity data.
Output: runs/break_diagnosis_shape/lock_report.html
"""

import base64
import io
import json
import math
from dataclasses import replace
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from detection_library import DetectorConfig, detect_frame  # noqa: E402
from seed_local_detection_v70 import detection_to_blob  # noqa: E402
from tracker_core import TrackerConfig  # noqa: E402

D = ROOT / "runs" / "break_diagnosis_shape"
pts = pd.read_csv(D / "points.csv")
tc = pd.read_csv(D / "trace_cands.csv")
tt = pd.read_csv(D / "trace_tracks.csv")
tb = pd.read_csv(D / "trace_blobs.csv")
det = DetectorConfig(**json.loads((ROOT / "data" / "detection_ui_config.json").read_text())["detector"])
CFG = TrackerConfig(rescue_enabled=False, min_seed_area=20, dynamic_continuation=True, cont_area_ratio=0.6,
                    matcher="legacy_shape", cont_shape_filter=False)
frames_dir = ROOT / "data" / "frames" / "chunk_only"
N = len(list(frames_dir.glob("160_degrees_WithSC*.jpg")))


def gates(ref_b, ref_a):
    g = max(CFG.cont_floor, min(det.post_median_min_median_intensity, CFG.cont_ratio * ref_b))
    a = int(max(CFG.cont_area_floor, min(det.post_median_min_area, round(CFG.cont_area_ratio * ref_a))))
    return g, a


m = tc[tc.taken_by == tc.track_id].merge(tt[["frame", "track_id", "ref_area", "ref_brightness", "missed", "pred_x",
                                               "pred_y", "radius"]], on=["frame", "track_id"])
lock = m[(m.source == "dynamic") & (m.area >= 95)].sort_values(["track_id", "frame"]).copy()
lock["prev"] = lock.groupby("track_id").frame.shift()
ep = lock[(lock.prev.isna()) | (lock.frame - lock.prev > 3)].copy()

# episode length = frames until the track leaves big dynamic blobs for > 3 frames
def ep_len(r):
    fr = lock[lock.track_id == r.track_id].frame.to_numpy()
    fr = fr[fr >= r.frame]
    n = 1
    for a, b in zip(fr[:-1], fr[1:]):
        if b - a > 3:
            break
        n += 1
    return n
ep["n_lock_frames"] = ep.apply(ep_len, axis=1)

# stats for the page
real = pts[pts.point_type == "local_detection"]
stage_counts = None
hist_rows = []
for r in ep.itertuples(index=False):
    tr = real[(real.track_id == r.track_id) & (real.frame < r.frame)].sort_values("frame").tail(8)
    hist_rows.append({"from_detector_last8": int((tr.match_stage == "hungarian_match").sum()),
                      "bright_8_before": float(tr.local_detection_median_intensity.iloc[0]) if len(tr) else np.nan})
H = pd.DataFrame(hist_rows)

rng = np.random.default_rng(4)
first_ep = ep.drop_duplicates("track_id")          # one episode per track
small = first_ep[first_ep.ref_area < 60]
other = first_ep[first_ep.ref_area >= 60]
pick = pd.concat([small.sample(min(5, len(small)), random_state=1), other.sample(min(3, len(other)), random_state=2)])
pick = pick.sort_values("frame")

cache = {}


def enh(f):
    if f not in cache:
        cache[f] = cv2.multiply(cv2.imread(str(frames_dir / f"160_degrees_WithSC{f}.jpg"), 0), 2.0)
    return cache[f]


def blob_outline(f, x, y, ref_b, ref_a):
    """Re-detect the dynamic blob with the gates the tracker used, return its mask contour (global coords)."""
    g, a = gates(ref_b, ref_a)
    dc = replace(det, post_median_min_median_intensity=g, tiny_min_median_intensity=g, large_min_median_intensity=g,
                 candidate_intensity=int(min(det.candidate_intensity, max(1, math.floor(g)))),
                 candidate_min_area=min(det.candidate_min_area, a), post_median_min_area=a,
                 enable_tiny_boundary_ellipse_filter=False, enable_candidate_solid_ratio_filter=False,
                 enable_candidate_compactness_filter=False, enable_ellipse_fill_filter=False,
                 enable_candidate_aspect_filter=False, enable_large_simple_filter=False)
    im = enh(f)
    x0, y0 = max(0, int(x) - 45), max(0, int(y) - 45)
    bl = [detection_to_blob(q, x0, y0) for q in detect_frame(im[y0:y0 + 90, x0:x0 + 90], dc).detections]
    if not bl:
        return None
    b = min(bl, key=lambda b: math.hypot(b.x - x, b.y - y))
    cnt, _ = cv2.findContours(np.asarray(b.mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [c[:, 0, :] + [b.x0, b.y0] for c in cnt]


T, S = 120, 3


def tile(f, tid, cx, cy, lockf):
    im = enh(f)
    pad = cv2.copyMakeBorder(im, T, T, T, T, cv2.BORDER_CONSTANT)
    x0, y0 = int(cx) - T // 2, int(cy) - T // 2
    c = np.clip(pad[y0 + T:y0 + 2 * T, x0 + T:x0 + 2 * T].astype(np.float32) * 6, 0, 255).astype(np.uint8)
    c = cv2.resize(cv2.cvtColor(c, cv2.COLOR_GRAY2BGR), (T * S, T * S), interpolation=cv2.INTER_NEAREST)
    P = lambda x, y: (int((x - x0) * S), int((y - y0) * S))
    for r in real[(real.frame == f) & (real.track_id != tid)].itertuples(index=False):
        cv2.circle(c, P(r.x, r.y), 4, (255, 0, 255), -1)
    tr = tt[(tt.track_id == tid) & (tt.frame == f)]
    if not tr.empty:
        r = tr.iloc[0]
        cv2.circle(c, P(r.pred_x, r.pred_y), int(r.radius * S), (0, 255, 255), 1)
    mm = m[(m.track_id == tid) & (m.frame == f)]
    if not mm.empty:
        q = mm.iloc[0]
        if q.source == "dynamic":
            cont = blob_outline(f, q.bx, q.by, q.ref_brightness, q.ref_area)
            if cont is not None:
                for cc in cont:
                    cv2.polylines(c, [np.array([P(x, y) for x, y in cc], np.int32)], True,
                                  (0, 140, 255) if q.area >= 95 else (0, 255, 0), 1)
    for r in pts[(pts.track_id == tid) & (pts.frame == f)].itertuples(index=False):
        cv2.circle(c, P(r.x, r.y), 8, (0, 255, 0) if r.point_type == "local_detection" else (0, 0, 255), 2)
    cv2.putText(c, f"f{f}" + (" LOCK" if f == lockf else ""), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 140, 255) if f == lockf else (255, 255, 255), 1)
    ok, buf = cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode()


def history_png(tid, lockf):
    tr = pts[pts.track_id == tid].sort_values("frame")
    rr = tr[tr.point_type == "local_detection"]
    fig, ax = plt.subplots(1, 1, figsize=(9, 2.2), dpi=110)
    ax.plot(rr.frame, rr.local_detection_median_intensity, color="#2f6db5", lw=1.4, label="亮度（中值）")
    ax2 = ax.twinx()
    ax2.plot(rr.frame, rr.local_detection_area, color="#c26a1b", lw=1.2, label="面积")
    dyn = rr[rr.match_stage.str.startswith("dynamic")]
    ax.scatter(dyn.frame, dyn.local_detection_median_intensity, s=6, color="#2f6db5", alpha=0.6)
    ax.axhline(18, color="#2f6db5", ls=":", lw=0.8)
    ax.axhline(6, color="#2f6db5", ls="--", lw=0.8)
    ax2.axhline(95, color="#c26a1b", ls=":", lw=0.8)
    ax.axvline(lockf, color="#b4442d", lw=1)
    ax.set_ylabel("亮度", color="#2f6db5"); ax2.set_ylabel("面积 px", color="#c26a1b")
    ax.set_xlabel("帧（点 = 动态门槛续上的点；虚线 6 = 亮度门槛下限，点线 18 = 固定门槛；橙点线 = 面积 95；红线 = 锁上暗团）")
    for a in (ax, ax2):
        a.spines["top"].set_visible(False)
    fig.tight_layout()
    b = io.BytesIO(); fig.savefig(b, format="png"); plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()


plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sections = []
for k, e in enumerate(pick.itertuples(index=False), 1):
    tid, lf = int(e.track_id), int(e.frame)
    pre = real[(real.track_id == tid) & (real.frame < lf)].sort_values("frame")
    anchor = pre.iloc[-1] if len(pre) else real[(real.track_id == tid) & (real.frame == lf)].iloc[0]
    cx, cy = (anchor.x + e.bx) / 2, (anchor.y + e.by) / 2
    frs = [f for f in range(lf - 5, lf + 5) if 0 <= f < N]
    imgs = "".join(f'<img src="data:image/jpeg;base64,{tile(f, tid, cx, cy, lf)}">' for f in frs)
    rows = []
    for f in frs:
        r = tt[(tt.track_id == tid) & (tt.frame == f)]
        if r.empty:
            continue
        r = r.iloc[0]
        g, a = gates(r.ref_brightness, r.ref_area)
        cs = tc[(tc.track_id == tid) & (tc.frame == f)].sort_values("total")
        mine = cs[cs.taken_by == tid]
        res = (f"→ {mine.iloc[0].source == 'dynamic' and '动态' or '检测器'}斑点 面积 {mine.iloc[0].area:.0f} 亮度 {mine.iloc[0].brightness:.0f}"
               if len(mine) else "丢失")
        cand = []
        for q in cs.head(4).itertuples(index=False):
            tag = "动态" if q.source == "dynamic" else "检测器"
            own = "" if q.taken_by < 0 else (" ✓本轨迹" if q.taken_by == tid else f" →T{int(q.taken_by)}")
            cls = "ok" if q.taken_by == tid else ("bad" if not q.under_gate else "")
            cand.append(f"<span class='c {cls}'>#{q.blob} {tag} 面{q.area:.0f}/亮{q.brightness:.0f} d={q.d:.1f} "
                        f"距{q.dist_term:.2f}+面{q.area_term:.2f}+亮{q.bright_term:.2f}+形{q.aspect_term:.2f}+向{q.orient_term:.2f}"
                        f"=<b>{q.total:.2f}</b>{own}</span>")
        rows.append(f"<tr class='{'lk' if f == lf else ''}'><td>f{f}</td><td>{res}</td>"
                    f"<td>{r.ref_area:.0f} / {r.ref_brightness:.0f}</td><td>亮≥{g:.1f}，面≥{a}</td><td>{r.radius:.0f}</td>"
                    f"<td>{'<br>'.join(cand) or '—'}</td></tr>")
    tr_all = real[real.track_id == tid]
    after = real[(real.track_id == tid) & (real.frame >= lf)]
    big_after = int(((after.local_detection_area >= 95) & after.match_stage.str.startswith("dynamic")).sum())
    sections.append(f"""
<section><h2>{k}. 轨迹 T{tid}：f{lf} 锁上暗团 <span class="tag">锁上前参考面积 {e.ref_area:.0f}、亮度 {e.ref_brightness:.0f} → 暗团面积 {e.area:.0f}、亮度 {e.brightness:.0f}</span></h2>
<p class="why">这一段连续停在大暗团上 {e.n_lock_frames} 帧；此后共有 {big_after} 个点落在面积 ≥95 的动态斑点上。整条轨迹 {len(tr_all)} 个真实点，帧 {int(tr_all.frame.min())}–{int(tr_all.frame.max())}。</p>
<img class="hist" src="data:image/png;base64,{history_png(tid, lf)}">
<div class="strip">{imgs}</div>
<div class="wrap"><table><thead><tr><th>帧</th><th>本轨迹匹配到</th><th>参考 面积/亮度（上一帧）</th><th>动态门槛</th><th>半径</th>
<th>候选（最多 4 个）：距 + 面 + 亮 + 形 + 向 = 代价（门槛 0.70）</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>""")

summary = f"""<table class="dist"><tbody>
<tr><td>匹配到面积 ≥95 动态斑点的点</td><td>{len(lock)}</td></tr>
<tr><td>涉及轨迹</td><td>{lock.track_id.nunique()}</td></tr>
<tr><td>锁定段（相隔 >3 帧算新的一段）</td><td>{len(ep)}</td></tr>
<tr><td>锁上那一帧：参考亮度中位数</td><td>{ep.ref_brightness.median():.0f}（亮度门槛已经在下限 6 附近）</td></tr>
<tr><td>锁上那一帧：参考面积中位数</td><td>{ep.ref_area.median():.0f}（其中参考面积 &lt;60、一帧跳到 ≥95 的：{int((ep.ref_area < 60).sum())} 段）</td></tr>
<tr><td>暗团亮度中位数 / 面积中位数</td><td>{lock.brightness.median():.0f} / {lock.area.median():.0f}</td></tr>
<tr><td>锁上前 8 个点里来自正常检测器的平均个数</td><td>{H.from_detector_last8.mean():.1f}</td></tr>
<tr><td>锁上那一帧参考亮度已在下限（≤7）的段</td><td>{int((ep.ref_brightness <= 7).sum())} / {len(ep)}</td></tr>
<tr><td>暗团亮度 ≤7（几乎就是门槛下限）的点</td><td>{int((lock.brightness <= 7).sum())} / {len(lock)}</td></tr>
</tbody></table>"""

page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dim Clump Locks</title><style>
:root {{ --bg:#fbfaf8; --fg:#1d1d1f; --muted:#6b6b70; --line:#e3e1dc; --ok:#1f7a4d; --bad:#b4442d; --lk:#fff1e3; --tag:#f3e9d7; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#17171a; --fg:#ececef; --muted:#9a9aa2; --line:#2e2e33; --ok:#5cc28c; --bad:#ef8a72; --lk:#3a2a1a; --tag:#3a3222; }} }}
:root[data-theme="dark"] {{ --bg:#17171a; --fg:#ececef; --muted:#9a9aa2; --line:#2e2e33; --ok:#5cc28c; --bad:#ef8a72; --lk:#3a2a1a; --tag:#3a3222; }}
body {{ background:var(--bg); color:var(--fg); font:14px/1.55 -apple-system,"PingFang SC","Noto Sans SC",sans-serif; margin:0; padding:24px 16px 64px; }}
main {{ max-width:1180px; margin:0 auto; }} h1 {{ font-size:22px; margin:0 0 6px; }} h2 {{ font-size:16px; margin:34px 0 4px; }}
.sub {{ color:var(--muted); }} .tag {{ font-size:12px; background:var(--tag); padding:2px 8px; border-radius:10px; margin-left:4px; font-weight:500; }}
.strip {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:4px; margin-top:6px; }} .strip img {{ width:100%; aspect-ratio:1; border-radius:4px; }}
img.hist {{ width:100%; max-width:990px; background:#fff; border-radius:4px; }}
table {{ border-collapse:collapse; width:100%; margin-top:8px; font-size:12.5px; }} th,td {{ border-bottom:1px solid var(--line); padding:5px 6px; text-align:left; vertical-align:top; }}
th {{ color:var(--muted); font-weight:500; }} tr.lk td {{ background:var(--lk); }} .wrap {{ overflow-x:auto; }}
.c {{ display:inline-block; font-family:ui-monospace,Menlo,monospace; font-size:12px; }} .c.ok {{ color:var(--ok); }} .c.bad {{ color:var(--bad); }}
.dist {{ width:auto; }} .dist td {{ padding:3px 12px 3px 0; }}
</style></head><body><main>
<h1>轨迹是怎么锁到暗团上的</h1>
<p class="sub">配置：去掉 rescue，seed 面积 20，续轨亮度和面积都用动态门槛（max(6, 0.6×上一帧)），形状只进相似度不做过滤；500 帧。"锁上暗团" = 匹配到面积 ≥95 的动态门槛斑点。</p>
{summary}
<p class="sub">图例：🟢 本轨迹真实点　🔴 外推点　🟡 预测位置和搜索半径　🟠 轮廓 = 匹配到的大暗团（面积 ≥95），绿色轮廓 = 普通动态斑点　🟣 其它轨迹。每格 120×120 px，亮度统一 ×6。</p>
{''.join(sections)}
</main></body></html>"""
(D / "lock_report.html").write_text(page, encoding="utf-8")
print(D / "lock_report.html")
print(ep[["track_id", "frame", "ref_area", "ref_brightness", "area", "brightness", "n_lock_frames"]].describe().round(1))
