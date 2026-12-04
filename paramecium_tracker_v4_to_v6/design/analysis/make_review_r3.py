"""Round-3 review material.
A: stitch links of the final version that the speed checks flag, the joins the interpolated tail check refused, and
   random unflagged links as controls; each as a 6-frame strip and a short GIF clip (same worm or not).
B: blind side-by-side GIF clips where two versions disagree on a long track (does a colour jump to another worm).
Usage: make_review_r3.py <final_run> <t2_final_run> <alt_run> <out_dir>   (run folders hold the saved outputs)"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from frame_index import frame_index  # noqa: E402
from kinematics import own_speed_anomalies  # noqa: E402

FINAL, T2F, ALT, OUT = (Path(a) for a in sys.argv[1:5])
FRAMES = frame_index(ROOT / "data" / "frames" / "chunk_only")
T = 2067
TILE, CLIP, ROWS_PER_SHEET = 190, 230, 8
rng = np.random.default_rng(1128)
_cache = {}


def frame(f):
    f = int(min(max(f, 0), T - 1))
    if f not in _cache:
        if len(_cache) > 400:
            _cache.clear()
        img = cv2.imread(str(FRAMES[f]), cv2.IMREAD_GRAYSCALE)
        _cache[f] = cv2.cvtColor(cv2.convertScaleAbs(img, alpha=4.0), cv2.COLOR_GRAY2BGR)
    return _cache[f]


def crop(f, cx, cy, half, size):
    img = frame(f)
    h, w = img.shape[:2]
    x0, y0 = int(max(0, min(w - 2 * half, cx - half))), int(max(0, min(h - 2 * half, cy - half)))
    c = img[y0:y0 + 2 * half, x0:x0 + 2 * half].copy()
    k = size / c.shape[1]
    c = cv2.resize(c, (size, int(round(c.shape[0] * k))), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[:min(size, c.shape[0])] = c[:size]
    return canvas, (lambda x, y: (int((x - x0) * k), int((y - y0) * k)))


def label(img, text, y=14, scale=0.42):
    cv2.putText(img, text, (4, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def save_gif(frames, path, ms=160):
    ims = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0, optimize=True)


def save_sheets(rows, prefix):
    for i in range(0, len(rows), ROWS_PER_SHEET):
        block = rows[i:i + ROWS_PER_SHEET]
        sheet = np.vstack([np.hstack([np.full((TILE, 70, 3), 30, np.uint8)] + r[1]) for r in block])
        for j, r in enumerate(block):
            cv2.putText(sheet, r[0], (6, j * TILE + TILE // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imwrite(str(OUT / f"{prefix}_{i // ROWS_PER_SHEET + 1:02d}.png"), sheet)


# ---------------------------------------------------------------- A: links
def link_geometry(pre, r):
    a = pre[pre.track_id == int(r.source_track_id)].sort_values("frame").set_index("frame")
    b = pre[pre.track_id == int(r.target_track_id)].sort_values("frame").set_index("frame")
    a = a[a.point_type == "local_detection"]
    b = b[b.point_type == "local_detection"]
    end_f = int(a.index[a.index <= r.source_end_frame].max())
    start_f = int(b.index[b.index >= r.target_start_frame].min())
    ex, ey, sx, sy = a.loc[end_f, "x"], a.loc[end_f, "y"], b.loc[start_f, "x"], b.loc[start_f, "y"]
    half = int(max(50, 0.5 * np.hypot(sx - ex, sy - ey) + 40))
    return a, b, end_f, start_f, (ex, ey, sx, sy), ((ex + sx) / 2, (ey + sy) / 2), half


def link_marks(f, a, b, end_f, start_f, ends, to_px, img, r_big):
    ex, ey, sx, sy = ends
    if f in a.index and f <= end_f:
        cv2.circle(img, to_px(a.loc[f, "x"], a.loc[f, "y"]), r_big, (0, 0, 255), 1, cv2.LINE_AA)
    if f in b.index and f >= start_f:
        cv2.circle(img, to_px(b.loc[f, "x"], b.loc[f, "y"]), r_big, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.circle(img, to_px(ex, ey), 3, (0, 0, 160), 1, cv2.LINE_AA)
    cv2.circle(img, to_px(sx, sy), 3, (0, 160, 0), 1, cv2.LINE_AA)


def link_strip(pre, r):
    a, b, end_f, start_f, ends, (cx, cy), half = link_geometry(pre, r)
    tiles = []
    for f in (end_f - 4, end_f - 2, end_f, start_f, start_f + 2, start_f + 4):
        img, to_px = crop(f, cx, cy, half, TILE)
        link_marks(f, a, b, end_f, start_f, ends, to_px, img, 9)
        label(img, f"#{f}")
        tiles.append(img)
    return tiles


def link_clip(pre, r, path):
    a, b, end_f, start_f, ends, (cx, cy), half = link_geometry(pre, r)
    gap = start_f - end_f
    frames = list(range(end_f - 10, start_f + 11)) if gap <= 24 else \
        list(range(end_f - 10, end_f + 6)) + [None] + list(range(start_f - 5, start_f + 11))
    out = []
    for f in frames:
        if f is None:
            card = np.zeros((CLIP, CLIP, 3), np.uint8)
            label(card, f"... {gap - 11} frames skipped ...", y=CLIP // 2, scale=0.5)
            out += [card] * 4
            continue
        img, to_px = crop(f, cx, cy, half, CLIP)
        link_marks(f, a, b, end_f, start_f, ends, to_px, img, 10)
        label(img, f"#{f}" + ("  red ends" if f == end_f else "  green starts" if f == start_f else ""))
        out.append(img)
    save_gif(out, path)


def part_a():
    pre_f = pd.read_csv(FINAL / "prestitch_points.csv.gz")
    links = pd.read_csv(FINAL / "stitch_links.csv")
    pts = pd.read_csv(FINAL / "all_track_points.csv")
    scale = json.loads((FINAL / "scene_scale.json").read_text())
    r = pts[pts.point_type == "local_detection"].sort_values(["track_id", "frame"]).copy()
    r["bad"] = own_speed_anomalies(r, scale["v0"], scale["L"]).values
    g = r.groupby("track_id")
    r["prev_o"] = g.original_track_id.shift(1)
    r["sp"] = np.hypot(g.x.diff(), g.y.diff()) / g.frame.diff()
    seam = r[r.prev_o.notna() & (r.prev_o != r.original_track_id)]
    flagged = {(int(s.prev_o), int(s.original_track_id)) for s in seam.itertuples() if s.bad or s.sp > 25}
    # links already labelled in review_T1 are left out (their labels are known)
    t1 = pd.read_csv(ROOT / "design/review_T1/links_标注表.csv", encoding="utf-8-sig")
    t1.columns = ["id", "src_end", "tgt_start", "gap", "dist", "label", "note"]
    seen = set()
    for q in t1.itertuples():
        m = links[(links.source_end_frame == q.src_end) & (links.target_start_frame == q.tgt_start)]
        seen |= set(zip(m.source_track_id.astype(int), m.target_track_id.astype(int)))
    key = list(zip(links.source_track_id.astype(int), links.target_track_id.astype(int)))
    links = links.assign(pair=key)
    sus = links[links.pair.isin(flagged - seen)]
    ctrl_pool = links[~links.pair.isin(flagged | seen)]
    ctrl = ctrl_pool.iloc[rng.permutation(len(ctrl_pool))[:10]]
    pre_t = pd.read_csv(T2F / "prestitch_points.csv.gz")
    lt = pd.read_csv(T2F / "stitch_links.csv")
    refused = lt[[(int(s), int(t)) in {(576, 717), (1226, 459)} for s, t in zip(lt.source_track_id, lt.target_track_id)]]
    pool = [("S", pre_f, x) for x in sus.itertuples(index=False)] + [("C", pre_f, x) for x in ctrl.itertuples(index=False)] + \
           [("R", pre_t, x) for x in refused.itertuples(index=False)]
    pool = [pool[i] for i in rng.permutation(len(pool))]
    (OUT / "A_clips").mkdir(parents=True, exist_ok=True)
    rows, table, akey = [], [], {}
    for k, (tag, pre, x) in enumerate(pool, 1):
        iid = f"A{k:02d}"
        akey[iid] = {"category": tag, "source_track_id": int(x.source_track_id), "target_track_id": int(x.target_track_id),
                     "mode": x.mode}
        rows.append((iid, link_strip(pre, x)))
        link_clip(pre, x, OUT / "A_clips" / f"{iid}.gif")
        table.append({"编号": iid, "源结束帧": int(x.source_end_frame), "目标开始帧": int(x.target_start_frame),
                      "间隔帧": int(x.gap_frames), "距离px": round(float(x.distance), 1),
                      "标注_是否同一只虫(是/否/不确定)": "", "备注": ""})
    save_sheets(rows, "A_links")
    pd.DataFrame(table).to_csv(OUT / "A_links_标注表.csv", index=False, encoding="utf-8-sig")
    return akey


# ---------------------------------------------------------------- B: version disagreements
PALETTE = [(0, 0, 255), (0, 255, 0), (255, 128, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0), (128, 128, 255),
           (0, 165, 255), (180, 105, 255), (50, 205, 154)]


def real_points(run):
    p = pd.read_csv(run / "all_track_points.csv")
    p = p[p.point_type == "local_detection"].copy()
    p["k"] = list(zip(p.frame.astype(int), p.x.round(1), p.y.round(1)))
    return p


def disagreements(X, Y, min_run=20):
    span = X.groupby("track_id").frame.agg(lambda f: f.max() - f.min() + 1)
    ymap = dict(zip(Y.k, Y.track_id))
    yend = Y.groupby("track_id").frame.max()
    ev = []
    for tid in span[span >= 0.6 * T].index:
        a = X[X.track_id == tid].sort_values("frame")
        ids = [ymap.get(k) for k in a.k]
        runs = []                                   # [y id, first frame, last frame, n points]
        for f, y in zip(a.frame, ids):
            if y is None:
                continue
            if runs and runs[-1][0] == y:
                runs[-1][2], runs[-1][3] = f, runs[-1][3] + 1
            else:
                runs.append([y, f, f, 1])
        runs = [q for q in runs if q[3] >= min_run]
        for p_, n_ in zip(runs[:-1], runs[1:]):
            if p_[0] != n_[0]:
                kind = "swap" if yend[p_[0]] > p_[2] + 5 else "break"
                ev.append(dict(x_track=int(tid), y_from=int(p_[0]), y_to=int(n_[0]), f_from=int(p_[2]), f_to=int(n_[1]),
                               weight=min(p_[3], n_[3]), kind=kind))
    return pd.DataFrame(ev)


def panel(P, f, cx, cy, half, focus, title):
    img, to_px = crop(f, cx, cy, half, CLIP)
    q = P[(P.frame == f)]
    colours = {}
    for t in focus:
        colours[t] = PALETTE[len(colours) % len(PALETTE)]
    for row in q.itertuples():
        x, y = to_px(row.x, row.y)
        if not (0 <= x < CLIP and 0 <= y < CLIP):
            continue
        c = colours.get(int(row.track_id))
        if c is None:
            cv2.circle(img, (x, y), 6, (110, 110, 110), 1, cv2.LINE_AA)
        else:
            cv2.circle(img, (x, y), 10, c, 2, cv2.LINE_AA)
            cv2.putText(img, str(int(row.track_id)), (x + 9, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, c, 1, cv2.LINE_AA)
    label(img, f"{title}  #{f}")
    return img


def part_b():
    X, Y = real_points(FINAL), real_points(ALT)
    events = []
    for name, A, B in (("final", X, Y), ("alt", Y, X)):
        e = disagreements(A, B)
        if len(e):
            e["base"] = name
            events.append(e)
    E = pd.concat(events).sort_values("weight", ascending=False)
    picked = []
    for e in E.itertuples(index=False):
        A = X if e.base == "final" else Y
        pos = A[(A.track_id == e.x_track) & A.frame.between(e.f_from - 2, e.f_to + 2)]
        cx, cy = float(pos.x.mean()), float(pos.y.mean())
        if any(abs(cx - c[0]) < 60 and abs(cy - c[1]) < 60 and abs(e.f_to - c[2]) < 60 for c in picked):
            continue
        picked.append((cx, cy, e.f_to, e))
        if len(picked) >= 14:
            break
    (OUT / "B_clips").mkdir(parents=True, exist_ok=True)
    table, bkey = [], {}
    for k, (cx, cy, _, e) in enumerate(picked, 1):
        iid = f"B{k:02d}"
        f0, f1 = e.f_from - 15, e.f_to + 15
        win = lambda P: P[P.frame.between(f0, f1) & (np.hypot(P.x - cx, P.y - cy) < 120)]
        wx, wy = win(X), win(Y)
        ext = max(np.ptp(np.r_[wx.x, wy.x]) if len(wx) + len(wy) else 0, np.ptp(np.r_[wx.y, wy.y]) if len(wx) + len(wy) else 0)
        half = int(min(110, max(60, 0.5 * ext + 25)))

        def focus(P):
            near = P[P.frame.between(e.f_from - 3, e.f_to + 3) & (np.hypot(P.x - cx, P.y - cy) < 45)]
            return list(near.track_id.value_counts().index[:4].astype(int))
        left_is_final = bool(rng.integers(2))
        L, R = (X, Y) if left_is_final else (Y, X)
        fl, fr = focus(L), focus(R)
        frames = []
        for f in range(f0, f1 + 1):
            pl = panel(L, f, cx, cy, half, fl, "LEFT")
            pr = panel(R, f, cx, cy, half, fr, "RIGHT")
            frames.append(np.hstack([pl, np.full((CLIP, 6, 3), 255, np.uint8), pr]))
        save_gif(frames, OUT / "B_clips" / f"{iid}.gif", ms=180)
        bkey[iid] = {"left": "v2_clean_mainline" if left_is_final else "v2_po30", "kind_in_other": e.kind,
                     "long_track_in": "v2_clean_mainline" if e.base == "final" else "v2_po30", "frames": [int(f0), int(f1)]}
        table.append({"编号": iid, "帧范围": f"{f0}-{f1}", "左_有编号跳到别的虫吗(有/没有/不确定)": "",
                      "右_有编号跳到别的虫吗(有/没有/不确定)": "", "备注": ""})
    pd.DataFrame(table).to_csv(OUT / "B_对比_标注表.csv", index=False, encoding="utf-8-sig")
    return bkey


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    akey = part_a()
    bkey = part_b()
    (OUT / "_key").mkdir(exist_ok=True)
    (OUT / "_key" / "answer_key.json").write_text(json.dumps({
        "categories": {"S": "link in the final version flagged by the own-speed or >25 px/frame check (not in review_T1)",
                       "C": "random unflagged link in the final version (control)",
                       "R": "join refused by the interpolated tail check (present in t2_final, absent in the final version)"},
        "links": akey, "compare": bkey}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(akey), "links;", len(bkey), "comparison clips")


if __name__ == "__main__":
    main()
