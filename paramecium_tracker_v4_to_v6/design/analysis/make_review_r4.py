"""Round-4 review material (same format as round 3).
A: links to label blind (same worm or not): links the new direction check removed (D), links the repair step made
   instead (N), random unchanged links of the new version (C), and the joins t2_final's tail check refuses (T).
B: blind side-by-side clips where the old and the new version disagree on a long track (does a number jump).
C: before / after clips (not blind) for every gold item either version gets wrong, with the automatic verdict;
   written to a separate folder (<out_dir>_C_旧错对照) that is opened only after A and B are labelled, because its
   OLD / NEW titles and verdicts would give the blind parts away.
Usage: make_review_r4.py <old_run> <new_run> <t1_final_run> <out_dir>
  old_run / new_run: all_track_points.csv(.gz) + stitch_links.csv; old_run also prestitch_points.csv.gz (the new
  version stitches the same fragments); t1_final_run: prestitch_points.csv.gz + stitch_links.csv."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from frame_index import frame_index  # noqa: E402
from gold_score import index, score_links, side_track  # noqa: E402

OLD, NEW, T1F, OUT = (Path(a) for a in sys.argv[1:5])
OUT_C = OUT.parent / f"{OUT.name}_C_旧错对照"
FRAMES = frame_index(ROOT / "data" / "frames" / "chunk_only")
T = 2067
TILE, CLIP, ROWS_PER_SHEET = 190, 230, 8
REAL = "local_detection"
rng = np.random.default_rng(1129)
N_D, N_N, N_C, N_B = 15, 8, 12, 14
_cache = {}


def read(run, name):
    for p in (run / name, run / (name + ".gz")):
        if p.exists():
            return pd.read_csv(p)
    raise FileNotFoundError(run / name)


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


def labelled_pairs(pre):
    """Fragment pairs already covered by a gold claim (their labels are known)."""
    idx = index(pre)
    gold = pd.read_csv(ROOT / "design/gold/gold_links.csv", encoding="utf-8-sig")
    out = set()
    for g in gold.itertuples():
        a, b = side_track(idx, g.a_points), side_track(idx, g.b_points)
        if a is not None and b is not None:
            out.add((a, b))
    return out


def part_a(pre_old, old_links, new_links, pre_t1, t1_links, t2_links):
    key = lambda d: list(zip(d.source_track_id.astype(int), d.target_track_id.astype(int)))
    old_links, new_links = old_links.assign(pair=key(old_links)), new_links.assign(pair=key(new_links))
    seen = labelled_pairs(pre_old[pre_old.point_type == REAL])
    dropped = old_links[~old_links.pair.isin(set(new_links.pair))]
    made = new_links[~new_links.pair.isin(set(old_links.pair)) & ~new_links.pair.isin(seen)]
    same = new_links[new_links.pair.isin(set(old_links.pair)) & ~new_links.pair.isin(seen)
                     & ~new_links["mode"].isin(["reverse_join", "flex_overlap"])]
    d = dropped[~dropped.pair.isin(seen)]
    d = d.iloc[rng.permutation(len(d))[:N_D]]
    # repair links that start from / end in a fragment of a gold item go in first, the rest at random
    gold_frags = {x for p in seen for x in p}
    first = made[made.source_track_id.isin(gold_frags) | made.target_track_id.isin(gold_frags)]
    rest = made.drop(first.index)
    n = pd.concat([first, rest.iloc[rng.permutation(len(rest))]]).head(max(N_N, len(first)))
    c = same.iloc[rng.permutation(len(same))[:N_C]]
    k2 = set(zip(t2_links.source_end_frame, t2_links.target_start_frame))
    t = t1_links[t1_links["mode"].eq("reverse_join") & ~pd.Series(list(zip(t1_links.source_end_frame, t1_links.target_start_frame))).isin(k2).values]
    pool = ([("D", pre_old, x) for x in d.itertuples(index=False)] + [("N", pre_old, x) for x in n.itertuples(index=False)]
            + [("C", pre_old, x) for x in c.itertuples(index=False)] + [("T", pre_t1, x) for x in t.itertuples(index=False)])
    pool = [pool[i] for i in rng.permutation(len(pool))]
    (OUT / "A_clips").mkdir(parents=True, exist_ok=True)
    rows, table, akey = [], [], {}
    for k, (tag, pre, x) in enumerate(pool, 1):
        iid = f"A{k:02d}"
        akey[iid] = {"category": tag, "source_track_id": int(x.source_track_id), "target_track_id": int(x.target_track_id),
                     "source_end_frame": int(x.source_end_frame), "target_start_frame": int(x.target_start_frame), "mode": x.mode}
        real = pre[pre.point_type == REAL]
        rows.append((iid, link_strip(real, x)))
        link_clip(real, x, OUT / "A_clips" / f"{iid}.gif")
        table.append({"编号": iid, "源结束帧": int(x.source_end_frame), "目标开始帧": int(x.target_start_frame),
                      "间隔帧": int(x.gap_frames), "距离px": round(float(x.distance), 1),
                      "标注_是否同一只虫(是/否/不确定)": "", "备注": ""})
    save_sheets(rows, "A_links")
    pd.DataFrame(table).to_csv(OUT / "A_links_标注表.csv", index=False, encoding="utf-8-sig")
    counts = {"dropped_total": len(dropped), "made_total": len(made), "D": len(d), "N": len(n), "C": len(c), "T": len(t)}
    return akey, counts


# ---------------------------------------------------------------- B: version disagreements
PALETTE = [(0, 0, 255), (0, 255, 0), (255, 128, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0), (128, 128, 255),
           (0, 165, 255), (180, 105, 255), (50, 205, 154)]


def real_points(run):
    p = read(run, "all_track_points.csv")
    p = p[p.point_type == REAL].copy()
    p["k"] = list(zip(p.frame.astype(int), p.x.round(1), p.y.round(1)))
    return p


def disagreements(X, Y, min_run=20):
    span = X.groupby("track_id").frame.agg(lambda f: f.max() - f.min() + 1)
    ymap = dict(zip(Y.k, Y.track_id))
    yend = Y.groupby("track_id").frame.max()
    ev = []
    for tid in span[span >= 0.6 * T].index:
        a = X[X.track_id == tid].sort_values("frame")
        runs = []
        for f, y in zip(a.frame, [ymap.get(k) for k in a.k]):
            if y is None:
                continue
            if runs and runs[-1][0] == y:
                runs[-1][2], runs[-1][3] = f, runs[-1][3] + 1
            else:
                runs.append([y, f, f, 1])
        runs = [q for q in runs if q[3] >= min_run]
        for p_, n_ in zip(runs[:-1], runs[1:]):
            if p_[0] != n_[0]:
                ev.append(dict(x_track=int(tid), y_from=int(p_[0]), y_to=int(n_[0]), f_from=int(p_[2]), f_to=int(n_[1]),
                               weight=min(p_[3], n_[3]), kind="swap" if yend[p_[0]] > p_[2] + 5 else "break"))
    return pd.DataFrame(ev)


def panel(P, f, cx, cy, half, focus, title):
    img, to_px = crop(f, cx, cy, half, CLIP)
    colours = {t: PALETTE[i % len(PALETTE)] for i, t in enumerate(focus)}
    for row in P[P.frame == f].itertuples():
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


def pair_clip(L, R, f0, f1, cx, cy, half, fl, fr, titles, path, skip=None):
    frames = []
    for f in range(f0, f1 + 1):
        if skip and skip[0] < f < skip[1]:
            if f == skip[0] + 1:
                card = np.zeros((CLIP, 2 * CLIP + 6, 3), np.uint8)
                label(card, f"... frames {skip[0] + 1}-{skip[1] - 1} skipped ...", y=CLIP // 2, scale=0.5)
                frames += [card] * 4
            continue
        frames.append(np.hstack([panel(L, f, cx, cy, half, fl, titles[0]), np.full((CLIP, 6, 3), 255, np.uint8),
                                 panel(R, f, cx, cy, half, fr, titles[1])]))
    save_gif(frames, path, ms=180)


def part_b(X, Y):
    events = []
    for name, A, B in (("old", X, Y), ("new", Y, X)):
        e = disagreements(A, B)
        if len(e):
            events.append(e.assign(base=name))
    if not events:
        return {}
    E = pd.concat(events).sort_values(["weight", "x_track", "f_from"], ascending=[False, True, True])
    picked = []
    for e in E.itertuples(index=False):
        A = X if e.base == "old" else Y
        pos = A[(A.track_id == e.x_track) & A.frame.between(e.f_from - 2, e.f_to + 2)]
        cx, cy = float(pos.x.mean()), float(pos.y.mean())
        if any(abs(cx - c[0]) < 60 and abs(cy - c[1]) < 60 and abs(e.f_to - c[2]) < 60 for c in picked):
            continue
        picked.append((cx, cy, e.f_to, e))
        if len(picked) >= N_B:
            break
    (OUT / "B_clips").mkdir(parents=True, exist_ok=True)
    table, bkey = [], {}
    for k, (cx, cy, _, e) in enumerate(picked, 1):
        iid = f"B{k:02d}"
        f0, f1 = e.f_from - 15, e.f_to + 15
        skip = (e.f_from + 10, e.f_to - 10) if e.f_to - e.f_from > 60 else None
        win = lambda P: P[P.frame.between(f0, f1) & (np.hypot(P.x - cx, P.y - cy) < 120)]
        wx, wy = win(X), win(Y)
        both = pd.concat([wx, wy])
        ext = max(np.ptp(both.x), np.ptp(both.y)) if len(both) else 0
        half = int(min(200, max(60, 0.5 * ext + 25)))

        def focus(P):
            near = P[P.frame.between(e.f_from - 3, e.f_to + 3) & (np.hypot(P.x - cx, P.y - cy) < 45)]
            return list(near.track_id.value_counts().index[:4].astype(int))
        left_is_old = bool(rng.integers(2))
        L, R = (X, Y) if left_is_old else (Y, X)
        pair_clip(L, R, f0, f1, cx, cy, half, focus(L), focus(R), ("LEFT", "RIGHT"), OUT / "B_clips" / f"{iid}.gif", skip)
        bkey[iid] = {"left": "old" if left_is_old else "new", "kind_in_other": e.kind, "long_track_in": e.base,
                     "x_track": e.x_track, "f_from": e.f_from, "f_to": e.f_to, "frames": [int(f0), int(f1)]}
        table.append({"编号": iid, "帧范围": f"{f0}-{f1}", "左_有编号跳到别的虫吗(有/没有/不确定)": "",
                      "右_有编号跳到别的虫吗(有/没有/不确定)": "", "备注": ""})
    pd.DataFrame(table).to_csv(OUT / "B_对比_标注表.csv", index=False, encoding="utf-8-sig")
    return bkey


# ---------------------------------------------------------------- C: previously wrong gold items, before / after
def part_c(X, Y):
    gold = pd.read_csv(ROOT / "design/gold/gold_links.csv", encoding="utf-8-sig")
    ix, iy = index(X), index(Y)
    so, sn = score_links(gold, ix), score_links(gold, iy)
    m = gold.merge(so[["gold_id", "result", "a_track", "b_track"]], on="gold_id").merge(
        sn[["gold_id", "result", "a_track", "b_track"]], on="gold_id", suffixes=("_old", "_new"))
    m = m[(m.result_old.isin(["wrong", "missed"])) | (m.result_new.isin(["wrong", "missed"]))]
    (OUT_C / "C_clips").mkdir(parents=True, exist_ok=True)
    rows = []
    for k, g in enumerate(m.itertuples(index=False), 1):
        cid = f"C{k:02d}"
        pts = [tuple(map(float, s.split(":"))) for s in (g.a_points + ";" + g.b_points).split(";")]
        fa, fb = int(g.a_frame), int(g.b_frame)
        xs, ys = [p[1] for p in pts], [p[2] for p in pts]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        half = int(max(60, 0.5 * max(np.ptp([p[1] for p in pts]), np.ptp([p[2] for p in pts])) + 45))
        skip = (fa + 6, fb - 6) if fb - fa > 30 else None
        fl = [t for t in (g.a_track_old, g.b_track_old) if pd.notna(t)]
        fr = [t for t in (g.a_track_new, g.b_track_new) if pd.notna(t)]
        pair_clip(X, Y, fa - 12, fb + 12, cx, cy, half, list(dict.fromkeys(int(t) for t in fl)),
                  list(dict.fromkeys(int(t) for t in fr)), ("OLD t2_final", "NEW"), OUT_C / "C_clips" / f"{cid}.gif", skip)
        rows.append({"编号": cid, "金标准": g.gold_id, "人工结论": {"same": "同一只虫", "diff": "不是同一只虫"}[g.label],
                     "帧": f"{fa}->{fb}", "旧版": g.result_old, "新版": g.result_new,
                     "说明": g.note if isinstance(g.note, str) else "", "备注": ""})
    pd.DataFrame(rows).to_csv(OUT_C / "C_旧错对照.csv", index=False, encoding="utf-8-sig")
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pre_old = read(OLD, "prestitch_points.csv")
    akey, counts = part_a(pre_old, read(OLD, "stitch_links.csv"), read(NEW, "stitch_links.csv"),
                          read(T1F, "prestitch_points.csv"), read(T1F, "stitch_links.csv"), read(OLD, "stitch_links.csv"))
    key = {"categories": {"D": "link of t2_final that the new direction check removes",
                          "N": "link the repair step makes instead (new version only)",
                          "C": "random link that both versions make, not labelled before (control)",
                          "T": "reverse join that t2_final's tail check refuses (present in t1_final only)"},
           "counts": counts, "links": akey, "compare": {}}
    (OUT / "_key").mkdir(exist_ok=True)
    write = lambda: (OUT / "_key" / "answer_key.json").write_text(json.dumps(key, indent=1, ensure_ascii=False), encoding="utf-8")
    write()
    X, Y = real_points(OLD), real_points(NEW)
    key["compare"] = part_b(X, Y)
    write()
    crows = part_c(X, Y)
    print(counts, len(akey), "links;", len(key["compare"]), "comparison clips;", len(crows), "before/after clips in", OUT_C)


if __name__ == "__main__":
    main()
