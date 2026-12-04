"""Module 3 GIF: rescue through a crossing (V6 = t4_reversal).

Event: bright cell 587 (moving left) crosses dim cell 544 (moving up-right) at frames 1314-1316.
587 loses its own detection inside the merged blob; it is reacquired by coast_reacquire at 1316
(coast from the last clean point at 1313), lost again at 1324-1326 while accelerating and reacquired
ahead of its hold position by fast_reacquire at 1327. Both ids leave in their pre-contact directions.

Outputs: assets/gifs/rescue.gif, assets/stills/rescue.png, assets/video/rescue.mp4,
data/rescue_counts.csv, data/rescue_event_points.csv, qa/rescue_sheet.png, qa/rescue_check.png.
"""
import sys

sys.path.insert(0, "scripts")

import cv2
import numpy as np
import pandas as pd

import render_lib as R

NAME = "rescue"
A, B = 587, 544
COL = {A: R.C["violet"], B: R.C["blue"]}
F0, F1 = 1303, 1323
SLOW = {1313: 2, 1314: 2, 1315: 2, 1316: 5, 1317: 2}
PULSE = (1316,)
BOX = (912, 290, 352, 190)
OUT_W = 1100
RING = 30
RESCUE = ("coast_reacquire", "fast_reacquire", "dipole_continuation", "backtrack_free")
TAG = {"coast_reacquire": "coasting", "fast_reacquire": "coasting",
       "dipole_continuation": "frame difference", "backtrack_free": "replay from saved state"}
TAG_FRAMES = 4
ID_SIZE, CHIP_SIZE, HUD_SIZE = 22, 20, 20

V4 = R.HO / "baseline/rs69_fix_stitch"
ONLINE_V6 = R.HO / "design/local_runs/round3/online_base_v2"


def dashed_ring(img, p, r, color, thick=2, n=14):
    for k in range(n):
        if k % 2:
            continue
        a0 = 360.0 * k / n
        cv2.ellipse(img, p, (int(r), int(r)), 0, a0, a0 + 360.0 / n, R._bgr(color), thick, lineType=cv2.LINE_AA)


def legend(img):
    x, y = 16, 16
    h = 40
    items = [("ring", "rescued point"), ("dash", "lost (prediction)")]
    widths = []
    for _, s in items:
        l, t, r_, b = R.ImageDraw.Draw(R.Image.new("RGB", (4, 4))).textbbox((0, 0), s, font=R.font(19))
        widths.append(r_ - l)
    w = 16 + sum(44 + wd + 22 for wd in widths)
    ov = img.copy()
    cv2.rectangle(ov, (x, y), (x + w, y + h), R._bgr(R.C["panel"]), -1)
    img[:] = R.blend(img, ov, 0.82)
    cx = x + 14
    cy = y + h // 2
    for (kind, s), wd in zip(items, widths):
        if kind == "ring":
            R.ring(img, (cx + 14, cy), 11, R.C["cyan"], 3)
        else:
            R.dashed(img, (cx, cy), (cx + 32, cy), R.C["cyan"], 3, dash=7)
        R.text(img, (cx + 42, cy), s, color=R.C["text"], size=19, anchor="lm")
        cx += 44 + wd + 22


def clean_velocity(g, anchor_f, n=6):
    pre = g.loc[(g.index <= anchor_f) & (~g.match_stage.astype(str).str.startswith("pos_split"))].tail(n)
    fr = pre.index.values
    steps = [((pre.x.values[i + 1] - pre.x.values[i]) / (fr[i + 1] - fr[i]),
              (pre.y.values[i + 1] - pre.y.values[i]) / (fr[i + 1] - fr[i]))
             for i in range(len(pre) - 1) if 1 <= fr[i + 1] - fr[i] <= 3]
    return float(np.median([s[0] for s in steps])), float(np.median([s[1] for s in steps]))


def build_gaps(T, online):
    """for every missing stretch of a focus track inside the clip: the predicted position per lost frame.
    coast_reacquire gaps use the logged coast anchor and the median clean pre-contact velocity
    (constant-velocity coast, as in tracker_core); other gaps use the online run's own extrapolated points."""
    coast = pd.read_csv(V4 / "coast_log.csv")
    gaps = {}
    for t in (A, B):
        g = T.by_track[t]
        fr = g.loc[F0:F1].index.values
        on = online[(online.track_id == t) & (online.point_type == "extrapolated")].set_index("frame")
        for f_prev, f_next in zip(fr[:-1], fr[1:]):
            if f_next - f_prev <= 1:
                continue
            stage = g.loc[f_next].match_stage
            pred = {}
            if stage == "coast_reacquire":
                row = coast[(coast.frame == f_next) & (np.hypot(coast.x - g.loc[f_next].x, coast.y - g.loc[f_next].y) < 0.5)]
                anchor_f = int(row.anchor_f.iloc[0]) if len(row) else int(f_prev)
                vx, vy = clean_velocity(g, anchor_f)
                ax, ay = g.loc[anchor_f].x, g.loc[anchor_f].y
                for f in range(f_prev + 1, f_next + 1):
                    pred[f] = (ax + vx * (f - anchor_f), ay + vy * (f - anchor_f))
                start = (ax, ay)
            else:
                for f in range(f_prev + 1, f_next):
                    if f in on.index:
                        pred[f] = (float(on.loc[f].x), float(on.loc[f].y))
                start = (g.loc[f_prev].x, g.loc[f_prev].y)
            gaps[(t, int(f_prev), int(f_next))] = dict(stage=stage, start=start, pred=pred)
    return gaps


def id_label(img, p, t, other_p):
    left = other_p is not None and other_p[0] > p[0]
    if left:
        R.text(img, (p[0] - RING + 4, p[1] - RING - 4), str(t), color=COL[t], size=ID_SIZE, weight="bold", anchor="rs")
    else:
        R.text(img, (p[0] + RING - 4, p[1] - RING - 4), str(t), color=COL[t], size=ID_SIZE, weight="bold", anchor="ls")


def pulse(img, p, k):
    if k <= 0:
        return
    ov = img.copy()
    R.ring(ov, p, RING + 4 + 6 * k, R.C["cyan"], 3)
    img[:] = R.blend(img, ov, max(0.35, 1.0 - 0.15 * k))


def render(T, gaps, f, tags=True, hud=True, k=0):
    img, s = R.frame_view(f, BOX, OUT_W)
    M = R.Mapper(BOX, s)
    cur = R.in_box(T.at(f), BOX, margin=12)
    for row in cur.itertuples():
        if row.track_id not in (A, B):
            R.ring(img, M(row.x, row.y), RING - 4, R.C["gray"], 2)
    where = {}
    for t in (A, B):
        g = T.by_track[t]
        if f in g.index:
            where[t] = M(g.loc[f].x, g.loc[f].y)
        for (tt, fa, fb), G in gaps.items():
            if tt == t and fa < f < fb and f in G["pred"]:
                where[t] = M(*G["pred"][f])
    for t in (A, B):
        g = T.by_track[t].loc[F0:f]
        col = COL[t]
        fr = g.index.values
        pts = [M(x, y) for x, y in zip(g.x.values, g.y.values)]
        for i in range(1, len(fr)):
            if fr[i] - fr[i - 1] == 1:
                R.line(img, pts[i - 1], pts[i], col, 3)
        for (tt, fa, fb), G in gaps.items():
            if tt != t or fa >= f:
                continue
            p0 = M(*G["start"])
            q_end = M(T.by_track[t].loc[fb].x, T.by_track[t].loc[fb].y)
            if f >= fb:
                if G["stage"] in RESCUE:
                    R.dashed(img, p0, q_end, R.C["cyan"], 3, dash=9)
                else:
                    R.dashed(img, pts[list(fr).index(fa)], q_end, col, 2, dash=9)
            elif f in G["pred"]:
                q = M(*G["pred"][f])
                c = R.C["cyan"] if G["stage"] in RESCUE else col
                R.dashed(img, p0, q, c, 3, dash=9)
                dashed_ring(img, q, RING, c, 2)
        resc = g[g.match_stage.isin(RESCUE)]
        for rf, rr in resc.iterrows():
            R.dot(img, M(rr.x, rr.y), 7, R.C["cyan"])
        if f in g.index:
            p = where[t]
            if g.loc[f].match_stage in RESCUE:
                R.ring(img, p, RING, R.C["cyan"], 4)
                pulse(img, p, k)
            else:
                R.ring(img, p, RING, col, 3)
        if t in where:
            other = where.get(B if t == A else A)
            id_label(img, where[t], t, other)
    if tags:
        H = img.shape[0]
        for t in (A, B):
            g = T.by_track[t].loc[F0:f]
            for rf, rr in g[g.match_stage.isin(RESCUE)].iterrows():
                if rf <= f < rf + TAG_FRAMES:
                    R.chip(img, (23, H - 50), f"{t}  {TAG[rr.match_stage]}", R.C["cyan"], size=CHIP_SIZE)
    legend(img)
    if hud:
        R.hud_time(img, f, size=HUD_SIZE)
    return img


def counts(T6):
    d = T6.df
    rows = []
    total = len(d)
    for st in RESCUE:
        sub = d[d.match_stage == st].sort_values(["track_id", "frame"])
        runs = int(((sub.track_id != sub.track_id.shift()) | (sub.frame.diff() != 1)).sum())
        rows.append(dict(stage=st, run="V6 t4_reversal", points=len(sub), events=runs, tracks=int(sub.track_id.nunique()),
                         share_of_points_pct=round(100 * len(sub) / total, 3),
                         source="design/local_runs/round4/t4_reversal/all_track_points.csv.gz"))
    bt = pd.read_csv(ONLINE_V6 / "backtrack_log.csv")
    vc = bt.chosen.value_counts()
    for k in ("event_free", "conflict", "event_owned", "base"):
        rows.append(dict(stage=f"event_recovery:{k}", run="V6 online (online_base_v2)", points=None, events=int(vc.get(k, 0)),
                         tracks=int(bt[bt.chosen == k].track_id.nunique()), share_of_points_pct=None,
                         source="design/local_runs/round3/online_base_v2/backtrack_log.csv"))
    for fn, st in (("coast_log.csv", "coast_reacquire"), ("fast_reacquire_log.csv", "fast_reacquire"),
                   ("dipole_continuation_log.csv", "dipole_continuation")):
        lg = pd.read_csv(V4 / fn)
        rows.append(dict(stage=f"{st} (online log)", run="V4 rs69_fix_stitch", points=None, events=len(lg),
                         tracks=int(lg.track_id.nunique()), share_of_points_pct=None, source=f"baseline/rs69_fix_stitch/{fn}"))
    ep = pd.read_csv(V4 / "episode_log.csv")
    rows.append(dict(stage="episode_check (contacts checked)", run="V4 rs69_fix_stitch", points=None, events=len(ep),
                     tracks=None, share_of_points_pct=None, source="baseline/rs69_fix_stitch/episode_log.csv"))
    rows.append(dict(stage="episode_swap (ids exchanged)", run="V4 rs69_fix_stitch", points=None, events=int((ep.swap == 1).sum()),
                     tracks=None, share_of_points_pct=None, source="baseline/rs69_fix_stitch/episode_log.csv"))
    out = pd.DataFrame(rows)
    out.to_csv(R.DEMO / "data" / "rescue_counts.csv", index=False)
    return out


def main():
    d6 = R.load_points("t4")
    T = R.Tracks(d6)
    online = pd.read_csv(R.RUNS["online_v2"])
    gaps = build_gaps(T, online)

    ev = d6[d6.track_id.isin([A, B]) & d6.frame.between(F0, F1)].sort_values(["track_id", "frame"])
    ev.to_csv(R.DEMO / "data" / "rescue_event_points.csv", index=False)
    print(counts(T).to_string())

    order = []
    for f in range(F0, F1 + 1):
        order += [f] * SLOW.get(f, 1)
    cache = {}
    frames = []
    seen = {}
    for f in order:
        k = seen.get(f, 0)
        seen[f] = k + 1
        key = (f, k if f in PULSE else 0)
        if key not in cache:
            cache[key] = render(T, gaps, f, k=key[1])
        frames.append(cache[key])
    gif = R.write_gif(frames, R.GIF_DIR / f"{NAME}.gif", fps=12, hold_last=800)
    print(R.gif_report(gif))
    R.write_png(render(T, gaps, F1, tags=False), R.STILL_DIR / f"{NAME}.png")
    mp4 = R.write_mp4(frames + [frames[-1]] * 10, R.VIDEO_DIR / f"{NAME}.mp4", fps=12)
    print(mp4, mp4.stat().st_size)
    R.contact_sheet(frames, R.QA_DIR / f"{NAME}_sheet.png", n=12)

    check_box = (880, 270, 420, 230)
    tiles = []
    for f in range(1311, 1331):
        img, s = R.frame_view(f, check_box, 520)
        M = R.Mapper(check_box, s)
        for row in R.in_box(T.at(f), check_box, margin=10).itertuples():
            c = COL.get(row.track_id, R.C["gray"])
            if row.match_stage in RESCUE:
                c = R.C["cyan"]
            R.ring(img, M(row.x, row.y), 14, c, 2)
            R.text(img, (M(row.x, row.y)[0] + 14, M(row.x, row.y)[1] - 14), f"{row.track_id}", color=c, size=16, anchor="ls")
        for (tt, fa, fb), G in gaps.items():
            if f in G["pred"] and f < fb:
                dashed_ring(img, M(*G["pred"][f]), 14, R.C["cyan"], 2)
        R.text(img, (8, 8), f"{f}", size=18, bg=R.C["panel"])
        tiles.append(img)
    rows_ = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    R.write_png(np.vstack(rows_), R.QA_DIR / f"{NAME}_check.png")
    for k, G in gaps.items():
        print(k, G["stage"], {f: tuple(round(v, 1) for v in p) for f, p in G["pred"].items()})


if __name__ == "__main__":
    main()
