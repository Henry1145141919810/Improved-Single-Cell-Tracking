import json
import sys

sys.path.insert(0, "scripts")
import numpy as np
import pandas as pd

import render_lib as R

RUN = R.HO / "design/local_runs/round4/t4_reversal"
GHOSTS = RUN / "ghost_segments.csv"
GOLD = R.HO / "design/gold/gold_ghosts.csv"
NAME = "ghost_trim"

FOCUS = 458
GOLD_ID = "T1_H32"
F0, F1 = 968, 1042
POSTER_F = 1037
BOX = (1160, 555, 256, 70)
W = 1100
R_FOCUS, R_OTHER = 30, 26
OTHER_GHOST = "#A8564F"


def seg_trail(img, pts, cols, thick=3, lo=0.45):
    n = len(pts)
    bg = np.array(R.hex_rgb(R.C["bg"]), np.float32)
    for i in range(1, n):
        a = lo + (1 - lo) * (i / (n - 1))
        c = np.array(R.hex_rgb(cols[i]), np.float32)
        c = tuple(int(v) for v in bg + (c - bg) * a)
        R.cv2.line(img, pts[i - 1], pts[i], c, thick, lineType=R.cv2.LINE_AA)


def end_cap(img, p, q, color, half=16, thick=4):
    d = np.array(q, float) - np.array(p, float)
    L = np.linalg.norm(d)
    if L < 1e-6:
        d, L = np.array([1.0, 0.0]), 1.0
    n = np.array([-d[1], d[0]]) / L
    a = tuple(int(v) for v in np.array(q) + n * half)
    b = tuple(int(v) for v in np.array(q) - n * half)
    R.line(img, a, b, color, thick)


def legend(img, items, right, y, size=26):
    fnt = R.font(size)
    widths = [16 + int(fnt.getlength(lab)) for _, lab in items]
    total = sum(widths) + 26 * (len(items) - 1)
    x = right - total
    pil = R.Image.fromarray(img)
    R.ImageDraw.Draw(pil).rounded_rectangle((x - 14, y - 17, right + 14, y + 17), radius=8,
                                            fill=R.hex_rgb(R.C["panel"]))
    img[:] = np.asarray(pil)
    for (col, lab), w in zip(items, widths):
        R.dot(img, (x + 6, y), 7, col)
        R.text(img, (x + 18, y), lab, color=R.C["text"], size=size, anchor="lm")
        x += w + 26


def removed_mask(on, pre, gs):
    key = set(zip(pre.frame.values, np.round(pre.x.values, 3), np.round(pre.y.values, 3)))
    in_seg = np.zeros(len(on), bool)
    tid = on.track_id.values
    fr = on.frame.values
    for r in gs.itertuples():
        hi = r.ghost_end if not pd.isna(r.remainder_track_id) else 10 ** 6
        in_seg |= (tid == r.track_id) & (fr >= min(r.trim_start, r.ghost_start)) & (fr <= hi)
    gone = np.array([(f, x, y) not in key for f, x, y in
                     zip(fr, np.round(on.x.values, 3), np.round(on.y.values, 3))])
    return in_seg & gone


def main():
    on = R.load_points("online_v2").copy()
    pre = R.load_points("t2_prestitch")
    gs = pd.read_csv(GHOSTS)
    gold = pd.read_csv(GOLD, encoding="utf-8-sig").set_index("gold_id").loc[GOLD_ID]

    seg = gs[gs.track_id == FOCUS].iloc[0]
    assert len(gs[gs.track_id == FOCUS]) == 1
    on["ghost"] = removed_mask(on, pre, gs)

    foc_on = on[on.track_id == FOCUS].set_index("frame")
    foc_pre = pre[pre.original_track_id == FOCUS].set_index("frame")
    trim = int(seg.trim_start)
    assert foc_on.index.min() == F0 and foc_on.index.max() == F1
    assert foc_on.loc[trim:, "ghost"].all() and not foc_on.loc[:trim - 1, "ghost"].any()
    kept = foc_on.loc[:trim - 1]
    assert np.allclose(foc_pre.loc[F0:trim - 1, ["x", "y"]].values, kept[["x", "y"]].values)
    assert foc_pre.index.max() == trim - 1

    t4 = R.load_points("t4")
    gpts = [tuple(map(float, s.split(":"))) for s in gold.points.split(";")]
    hits = 0
    for f, x, y in gpts:
        q = t4[t4.frame == int(f)]
        hits += int((np.hypot(q.x - x, q.y - y) <= 1.5).any())
    foc_pre_frames = set(foc_pre.index)

    M = R.Mapper(BOX, W / BOX[2])
    s = W / BOX[2]
    on_by_f = {f: g for f, g in on.groupby("frame")}
    pre_by_f = {f: g for f, g in pre.groupby("frame")}

    def panel(f, which):
        img, _ = R.frame_view(f, BOX, W)
        if which == "before":
            cur = R.in_box(on_by_f.get(f, on.iloc[0:0]), BOX, margin=20)
            for r in cur.itertuples():
                if r.track_id == FOCUS:
                    continue
                col = OTHER_GHOST if r.ghost else R.C["gray"]
                R.ring(img, M(r.x, r.y), R_OTHER, col, 2)
            h = foc_on.loc[F0:f]
            pts = [M(x, y) for x, y in zip(h.x.values, h.y.values)]
            cols = [R.C["coral"] if fr >= trim else R.C["blue"] for fr in h.index]
            seg_trail(img, pts, cols, 3)
            if f in foc_on.index:
                p = M(foc_on.at[f, "x"], foc_on.at[f, "y"])
                R.ring(img, p, R_FOCUS, R.C["coral"] if f >= trim else R.C["blue"], 3)
            R.chip(img, (20, 20), "BEFORE", R.C["ice"], size=26)
            legend(img, [(R.C["blue"], "kept"), (R.C["coral"], "ghost (cut)")], W - 24, 37)
        else:
            cur = R.in_box(pre_by_f.get(f, pre.iloc[0:0]), BOX, margin=20)
            for r in cur.itertuples():
                if r.original_track_id == FOCUS:
                    continue
                R.ring(img, M(r.x, r.y), R_OTHER, R.C["gray"], 2)
            h = kept.loc[F0:min(f, trim - 1)]
            pts = [M(x, y) for x, y in zip(h.x.values, h.y.values)]
            seg_trail(img, pts, [R.C["blue"]] * len(pts), 3)
            if f < trim:
                R.ring(img, M(kept.at[f, "x"], kept.at[f, "y"]), R_FOCUS, R.C["blue"], 3)
            elif len(pts) > 1:
                end_cap(img, pts[-2], pts[-1], R.C["blue"])
            R.chip(img, (20, 20), "AFTER", R.C["ice"], size=26)
            R.hud_time(img, f, size=26)
        return img

    frames, poster = [], None
    for f in range(F0, F1 + 1):
        fr = R.stack(panel(f, "before"), panel(f, "after"), gap=10)
        frames.append(fr)
        if f == POSTER_F:
            poster = fr

    gif = R.write_gif(frames, R.GIF_DIR / f"{NAME}.gif", fps=12, hold_last=800)
    R.write_png(poster, R.STILL_DIR / f"{NAME}.png")
    R.write_mp4(frames + [frames[-1]] * 10, R.VIDEO_DIR / f"{NAME}.mp4", fps=12)
    R.contact_sheet(frames, R.QA_DIR / f"{NAME}_sheet.png", n=8)
    rep = R.gif_report(gif)
    print(rep)

    ghost = foc_on.loc[trim:]
    facts = {
        "focus_online_track": FOCUS,
        "gold_id": GOLD_ID,
        "gold_label": gold.label,
        "gold_frames": [int(gold.f0), int(gold.f1)],
        "gold_points": len(gpts),
        "gold_points_in_v6_output": hits,
        "online_track_frames": [F0, F1],
        "kept_frames": [F0, trim - 1],
        "trim_start": trim,
        "ghost_run": [int(seg.ghost_start), int(seg.ghost_end)],
        "removed_points": int(seg.removed_points),
        "ghost_points_real_detections": int((ghost.point_type == "local_detection").sum()),
        "ghost_points_extrapolated": int((ghost.point_type == "extrapolated").sum()),
        "ghost_median_intensity": float(ghost[ghost.point_type == "local_detection"].local_detection_median_intensity.median()),
        "kept_median_intensity": float(kept.local_detection_median_intensity.median()),
        "ghost_path_px": float(np.hypot(np.diff(ghost.x), np.diff(ghost.y)).sum()),
        "ghost_net_px": float(np.hypot(ghost.x.iloc[-1] - ghost.x.iloc[0], ghost.y.iloc[-1] - ghost.y.iloc[0])),
        "prestitch_fragment_frames": [int(min(foc_pre_frames)), int(max(foc_pre_frames))],
        "ghost_segments_total": int(len(gs)),
        "ghost_points_removed_total": int(gs.removed_points.sum()),
        "segments_rule_counts": gs.rule.value_counts().to_dict(),
        "gif": rep,
    }
    (R.DEMO / "data").mkdir(exist_ok=True)
    (R.DEMO / "data" / f"{NAME}_facts.json").write_text(json.dumps(facts, indent=1, default=str), encoding="utf-8")
    print(json.dumps(facts, indent=1, default=str))


if __name__ == "__main__":
    main()
