"""Build visual review sheets (6-frame strips) for stitch links and ghost segments that the T1 variants disagree on.
Usage: make_review.py <scratch_root> <out_dir>"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from frame_index import frame_index  # noqa: E402
from ghost_cluster import ClusterGhostConfig, GhostModel, cluster_trim  # noqa: E402
from ghost_trim import ContactEvidence  # noqa: E402
from scene_scale import estimate  # noqa: E402

S, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FRAMES = frame_index(ROOT / "data" / "frames" / "chunk_only")
TILE, ROWS_PER_SHEET = 190, 8
rng = np.random.default_rng(1127)


def frame(f):
    img = cv2.imread(str(FRAMES[int(f)]), cv2.IMREAD_GRAYSCALE)
    return cv2.cvtColor(cv2.convertScaleAbs(img, alpha=4.0), cv2.COLOR_GRAY2BGR)


def tile(f, cx, cy, half, marks, label):
    img = frame(f)
    h, w = img.shape[:2]
    x0, y0 = int(max(0, min(w - 2 * half, cx - half))), int(max(0, min(h - 2 * half, cy - half)))
    crop = img[y0:y0 + 2 * half, x0:x0 + 2 * half].copy()
    k = TILE / crop.shape[1]
    crop = cv2.resize(crop, (TILE, int(round(crop.shape[0] * k))), interpolation=cv2.INTER_NEAREST)
    for x, y, color, r in marks:
        cv2.circle(crop, (int((x - x0) * k), int((y - y0) * k)), r, color, 1, cv2.LINE_AA)
    canvas = np.zeros((TILE, TILE, 3), np.uint8)
    canvas[:crop.shape[0]] = crop[:TILE]
    cv2.putText(canvas, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def save_sheets(rows, prefix):
    for i in range(0, len(rows), ROWS_PER_SHEET):
        block = rows[i:i + ROWS_PER_SHEET]
        sheet = np.vstack([np.hstack([np.full((TILE, 70, 3), 30, np.uint8)] + r[1]) for r in block])
        for j, r in enumerate(block):
            cv2.putText(sheet, r[0], (6, j * TILE + TILE // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        name = OUT / f"{prefix}_{i // ROWS_PER_SHEET + 1:02d}.png"
        cv2.imwrite(str(name), sheet)


def link_rows(pre, items):
    frag = {int(t): g.sort_values("frame").set_index("frame") for t, g in pre.groupby("track_id")}
    rows = []
    for item_id, r in items:
        a, b = frag[int(r.source_track_id)], frag[int(r.target_track_id)]
        end_f = int(a.index[a.index <= r.source_end_frame].max())
        start_f = int(b.index[b.index >= r.target_start_frame].min())
        ex, ey, sx, sy = a.loc[end_f, "x"], a.loc[end_f, "y"], b.loc[start_f, "x"], b.loc[start_f, "y"]
        cx, cy = (ex + sx) / 2, (ey + sy) / 2
        half = int(max(50, 0.5 * np.hypot(sx - ex, sy - ey) + 40))
        tiles = []
        for f in (end_f - 4, end_f - 2, end_f, start_f, start_f + 2, start_f + 4):
            marks = []
            if f in a.index and f <= end_f:
                marks.append((a.loc[f, "x"], a.loc[f, "y"], (0, 0, 255), 9))
            if f in b.index and f >= start_f:
                marks.append((b.loc[f, "x"], b.loc[f, "y"], (0, 255, 0), 9))
            marks += [(ex, ey, (0, 0, 160), 3), (sx, sy, (0, 160, 0), 3)]
            tiles.append(tile(f, cx, cy, half, marks, f"#{f}"))
        rows.append((item_id, tiles))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pre = pd.read_csv(S / "t1_base/rs69_fix_stitch/prestitch_points.csv.gz")
    read = lambda d: pd.read_csv(S / d / "stitch_links.csv")
    base, core = read("replay/rs69_fix_stitch"), read("replay_sweep2/t1a_core")
    mix = read("replay_sweep/t1a_wall@wall_decay_L=2,mixture_tau=0.15")
    pairs = lambda d: set(zip(d.source_track_id, d.target_track_id))
    base_pairs = list(zip(base.source_track_id, base.target_track_id))
    in_core = np.array([p in pairs(core) for p in base_pairs])
    in_mix = np.array([p in pairs(mix) for p in base_pairs])
    is_rev = base["mode"].eq("reverse_join").to_numpy()
    gate_removed = base[is_rev & ~in_core]
    mix_removed = base[~in_mix & ~is_rev]
    keep_all = base[in_core & in_mix]
    picks = [("G", gate_removed), ("M", mix_removed.iloc[rng.permutation(len(mix_removed))[:12]]),
             ("C", keep_all.iloc[rng.permutation(len(keep_all))[:6]])]
    pool = [(tag, r) for tag, part in picks for r in part.itertuples(index=False)]
    pool = [pool[i] for i in rng.permutation(len(pool))]
    items, table, link_key = [], [], {}
    for k, (tag, r) in enumerate(pool, 1):
        iid = f"L{k:02d}"
        link_key[iid] = tag
        items.append((iid, r))
        table.append({"编号": iid, "源结束帧": int(r.source_end_frame), "目标开始帧": int(r.target_start_frame),
                      "间隔帧": int(r.gap_frames), "距离px": round(float(r.distance), 1),
                      "标注_是否同一只虫(是/否/不确定)": ""})
    save_sheets(link_rows(pre, items), "links")
    pd.DataFrame(table).to_csv(OUT / "links_标注表.csv", index=False, encoding="utf-8-sig")

    on = pd.read_csv(S / "t0_full/rs69_fix_stitch/online_points.csv.gz")
    on["online_track_id"] = on.track_id
    scale = estimate(on)
    model = GhostModel(ClusterGhostConfig(norm="global", anchor="established", contact_guard=False), scale["L"]).fit(on)
    after, _, _ = cluster_trim(on, model, None, [])
    real = on[on.point_type == "local_detection"].copy()
    kept_new = set(zip(after.online_track_id[after.point_type == "local_detection"].astype(int),
                       after.frame[after.point_type == "local_detection"].astype(int)))
    real["cut_new"] = [(int(t), int(f)) not in kept_new for t, f in zip(real.track_id, real.frame)]
    old = pd.read_csv(ROOT / "baseline/rs69_fix_stitch/ghost_segments.csv")
    parent = {int(r.remainder_track_id): int(r.segment_track_id) for r in old.itertuples() if pd.notna(r.remainder_track_id)}
    parent.update({int(r.segment_track_id): int(r.track_id) for r in old.itertuples() if r.segment_track_id != r.track_id})

    def root(t):
        seen = set()
        while t in parent and t not in seen:
            seen.add(t)
            t = parent[t]
        return t

    real["cut_old"] = False
    for r in old.itertuples():
        m = (real.track_id == root(int(r.segment_track_id))) & real.frame.between(r.trim_start, r.ghost_end)
        real.loc[m, "cut_old"] = True
    segs = []
    for tid, g in real.sort_values("frame").groupby("track_id"):
        state = g.cut_new.astype(int) * 2 + g.cut_old.astype(int)
        block = (state != state.shift()).cumsum()
        for _, q in g.groupby(block):
            if len(q) >= 6:
                segs.append((int(tid), int(q.frame.min()), int(q.frame.max()), int(q.cut_new.iloc[0]) * 2 + int(q.cut_old.iloc[0])))
    segs = pd.DataFrame(segs, columns=["track", "f0", "f1", "state"])
    names = {2: "N", 1: "O", 3: "B", 0: "K"}
    chosen = pd.concat([segs[segs.state == s].sample(min(8, int((segs.state == s).sum())), random_state=1127) for s in (2, 1, 3, 0)])
    chosen = chosen.sample(frac=1, random_state=1127)
    rows, table, ghost_key = [], [], {}
    byt = {int(t): g.set_index("frame") for t, g in real.groupby("track_id")}
    for k, r in enumerate(chosen.itertuples(index=False), 1):
        iid = f"H{k:02d}"
        ghost_key[iid] = names[r.state]
        g = byt[r.track]
        frames = np.unique(np.linspace(r.f0, r.f1, 6).round().astype(int))
        tiles = []
        for f in frames:
            near = g.index[np.abs(g.index - f) <= 3]
            ff = int(near[np.argmin(np.abs(near - f))]) if len(near) else int(f)
            cx, cy = (g.loc[ff, "x"], g.loc[ff, "y"]) if ff in g.index else (g.x.iloc[0], g.y.iloc[0])
            marks = [(g.loc[ff, "x"], g.loc[ff, "y"], (0, 255, 255), 10)] if ff in g.index else []
            tiles.append(tile(ff, cx, cy, 45, marks, f"#{ff}"))
        while len(tiles) < 6:
            tiles.append(np.zeros((TILE, TILE, 3), np.uint8))
        rows.append((iid, tiles))
        table.append({"编号": iid, "在线轨道": r.track, "起始帧": r.f0, "结束帧": r.f1, "标注_真虫或乱跳或不动": ""})
    save_sheets(rows, "ghosts")
    pd.DataFrame(table).to_csv(OUT / "ghosts_标注表.csv", index=False, encoding="utf-8-sig")
    key = {"categories": {"G": "link removed by the reverse-join speed gate (t1a_core)",
                          "M": "link removed by the smooth wall weight (lambda=2L, tau=0.15)",
                          "C": "link kept by every variant (control)",
                          "N": "segment cut only by ghost_cluster (t1b_cluster_gen: global norm, established anchors, no contact guard)",
                          "O": "segment cut only by the old ghost_trim", "B": "segment cut by both",
                          "K": "segment kept by both (control)"},
           "links": link_key, "ghosts": ghost_key}
    (OUT / "_key").mkdir(exist_ok=True)
    (OUT / "_key" / "answer_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(len(items), "links;", len(rows), "ghost segments")


if __name__ == "__main__":
    main()
