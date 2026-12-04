import json
import math
import sys

sys.path.insert(0, "scripts")

import cv2
import numpy as np
import pandas as pd

import render_lib as R

NAME = "stitch"
RUN_DIR = R.HO / "design/local_runs/round4/t4_reversal"
V5_DIR = R.HO / "design/local_runs/round3/t2_final_record"
ROI_DIR = R.HO / "data/frames/chunk_only/_roi_cropped"
DATA_DIR = R.DEMO / "data"

TRACK, SRC, DST = 4, 1227, 1228
BOX = (1060, 232, 500, 270)
OUT_W = 1100
FPS = 12
VELOCITY_POINTS = 6
NEIGHBOUR_TICK = 10

A_FROM, A_TO = 1217, 1231
B_TO, RECOLOR_TO = 1254, 1260
FREEZE = 8
WALL_LABEL = (OUT_W - 18, 548)
ENHANCE = dict(span=12.0)

COL_A, COL_B, COL_CHAIN = R.C["violet"], R.C["blue"], R.C["green"]
COL_PRED = R.C["violet"]
WALL_FILL = "#18202B"


def mix(c1, c2, t):
    a, b = np.array(R.hex_rgb(c1), float), np.array(R.hex_rgb(c2), float)
    v = np.clip(a + (b - a) * t, 0, 255).astype(int)
    return "#%02X%02X%02X" % tuple(v)


def wall_model():
    roi = cv2.imread(str(ROI_DIR / "roi_mask.png"), cv2.IMREAD_GRAYSCALE)
    wall = cv2.imread(str(ROI_DIR / "wall_mask.png"), cv2.IMREAD_GRAYSCALE)
    wall_dt = cv2.distanceTransform(1 - (wall == 255).astype(np.uint8), cv2.DIST_L2, 5)
    cs, _ = cv2.findContours((roi > 0).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    cpts = [c[:, 0, :].astype(np.float64) for c in cs if len(c) > 50]
    return roi, wall_dt, cpts


def wall_tangent(x, y, wall_dt, cpts):
    d = float(wall_dt[int(round(y)), int(round(x))])
    best, t = 1e9, (1.0, 0.0)
    for c in cpts:
        dd = np.hypot(c[:, 0] - x, c[:, 1] - y)
        k = int(np.argmin(dd))
        if dd[k] < best:
            best = dd[k]
            v = c[(k + 10) % len(c)] - c[(k - 10) % len(c)]
            n = math.hypot(*v)
            t = (v[0] / n, v[1] / n)
    return d, t


def end_velocity(frag):
    a = frag.tail(VELOCITY_POINTS + 1)
    df = np.diff(a.frame.to_numpy()).astype(float)
    return float(np.median(np.diff(a.x.to_numpy()) / df)), float(np.median(np.diff(a.y.to_numpy()) / df))


def joins_from_points(d):
    d = d.sort_values(["track_id", "frame"])
    prev = d.groupby("track_id").shift(1)
    m = prev.original_track_id.notna() & (prev.original_track_id != d.original_track_id)
    return pd.DataFrame({"track_id": d.track_id[m], "src": prev.original_track_id[m].astype(int),
                         "dst": d.original_track_id[m].astype(int), "gap": (d.frame - prev.frame)[m].astype(int)})


def stats(d, links):
    J = joins_from_points(d)
    k = J.merge(links, left_on=["src", "dst"], right_on=["source_track_id", "target_track_id"], how="left")
    assert len(J) == len(links) and k["mode"].notna().all() and (k.gap == k.gap_frames).all()
    by = links.groupby("mode").gap_frames.agg(["size", "median", "mean"]).rename(columns={"size": "links"})
    by["share"] = by.links / len(links)
    by = by.sort_values("links", ascending=False).reset_index()
    by["median"] = by["median"].astype(float)
    by["mean"] = by["mean"].round(2)
    by["share"] = by.share.round(4)
    v5 = pd.read_csv(V5_DIR / "stitch_links.csv")
    log = (RUN_DIR / "run_log.txt").read_text(encoding="utf-8", errors="ignore")
    dropped = len(pd.read_csv(RUN_DIR / "reversal_dropped_links.csv"))
    wall = links["mode"].isin(["wall_tangent", "perimeter"])
    chained = J.track_id.nunique()
    out = {
        "v6_stitch_joins": int(len(links)),
        "v6_stitch_joins_from_points": int(len(J)),
        "v6_gap_median_frames": float(links.gap_frames.median()),
        "v6_gap_mean_frames": round(float(links.gap_frames.mean()), 2),
        "v6_gap_median_wall_modes_frames": float(links.gap_frames[wall].median()),
        "v6_wall_mode_share": round(float(wall.mean()), 4),
        "v6_gap_max_frames": int(links.gap_frames.max()),
        "v6_final_tracks": int(d.track_id.nunique()),
        "v6_tracks_with_a_join": int(chained),
        "v6_reversal_dropped_links": int(dropped),
        "v5_stitch_joins": int(len(v5)),
        "run_log_mentions_596": "stitch_links                               596" in log,
    }
    return by, out


def dashed_circle(img, c, r, color, thick=2, seg_deg=10):
    for a0 in range(0, 360, 2 * seg_deg):
        cv2.ellipse(img, c, (int(r), int(r)), 0, a0, a0 + seg_deg, R.hex_rgb(color), thick, lineType=cv2.LINE_AA)


def chip_row(img, items, x=18, y=18, size=22, gap=12):
    fnt = R.font(size, "bold")
    for s, col in items:
        R.chip(img, (x + 7, y + 7), s, col, size=size)
        x += int(fnt.getlength(s)) + 14 + gap
    return x


def prediction_key(img, x, y=18):
    cy = y + 16
    R.dashed(img, (x + 6, cy), (x + 46, cy), COL_PRED, 2, dash=8)
    R.ring(img, (x + 52, cy), 6, COL_PRED, 2)
    R.text(img, (x + 66, cy), "wall-tangent prediction", color=R.C["muted"], size=20, anchor="lm")


def wall_layer(cpts, box=BOX, out_w=OUT_W):
    x0, y0, w, h = box
    s = out_w / w
    oh = int(round(h * s))
    M = R.Mapper(box, s)
    polys = []
    for c in cpts:
        a = cv2.approxPolyDP(c.astype(np.float32).reshape(-1, 1, 2), 1.5, True)[:, 0, :]
        polys.append(np.array([M(x, y) for x, y in a], np.int32))
    roi_big = np.zeros((oh, out_w), np.uint8)
    cv2.fillPoly(roi_big, [polys[0]], 1, lineType=cv2.LINE_AA)
    for p in polys[1:]:
        cv2.fillPoly(roi_big, [p], 0, lineType=cv2.LINE_AA)
    outside = 1.0 - cv2.GaussianBlur(roi_big.astype(np.float32), (0, 0), 0.8)
    return outside, polys


def apply_walls(img, outside, polys, alpha=0.9):
    col = np.array(R.hex_rgb(WALL_FILL), np.float32)
    a = (outside * alpha)[..., None]
    out = (img.astype(np.float32) * (1 - a) + col * a).astype(np.uint8)
    cv2.polylines(out, polys, True, R.hex_rgb(R.C["line"]), 2, lineType=cv2.LINE_AA)
    return out


def overlay(img, draw, alpha):
    if alpha <= 0:
        return img
    ov = img.copy()
    draw(ov)
    return R.blend(img, ov, min(alpha, 1.0))


def main():
    d = R.load_points("t4")
    links = pd.read_csv(RUN_DIR / "stitch_links.csv")
    link = links[(links.source_track_id == SRC) & (links.target_track_id == DST)]
    assert len(link) == 1
    link = link.iloc[0]
    assert link["mode"] == "wall_tangent" and int(link.gap_frames) == 14

    T = R.Tracks(d)
    trk = d[d.track_id == TRACK].sort_values("frame")
    A = trk[trk.original_track_id == SRC]
    B = trk[trk.original_track_id == DST]
    e, b0 = A.iloc[-1], B.iloc[0]
    f_end, f_start = int(e.frame), int(b0.frame)
    assert (f_end, f_start) == (int(link.source_end_frame), int(link.target_start_frame))
    assert not trk.frame.between(f_end + 1, f_start - 1).any()
    gap = f_start - f_end

    roi, wall_dt, cpts = wall_model()
    vx, vy = end_velocity(A)
    dwall, (tx, ty) = wall_tangent(e.x, e.y, wall_dt, cpts)
    vt = vx * tx + vy * ty
    pred = (e.x + vt * tx * gap, e.y + vt * ty * gap)
    d_pred = math.hypot(b0.x - pred[0], b0.y - pred[1])
    assert abs(d_pred - link.distance) < 0.05, (d_pred, link.distance)
    assert dwall <= 38.0

    seg_p, seg_q = np.array([e.x, e.y]), np.array([b0.x, b0.y])
    G = d[d.frame.between(f_end + 1, f_start - 1) & (d.track_id != TRACK)]
    P = G[["x", "y"]].to_numpy()
    v = seg_q - seg_p
    t = np.clip(((P - seg_p) @ v) / (v @ v), 0, 1)
    nearest_other = float(np.hypot(*(P - (seg_p + t[:, None] * v)).T).min()) if len(P) else float("nan")

    v4 = R.load_points("rs69")
    v5 = R.load_points("t2")

    gold = pd.read_csv(R.HO / "design/gold/gold_links.csv", encoding="utf-8-sig")

    def ends(pts, i):
        f, x, y = pts.split(";")[i].split(":")
        return int(f), float(x), float(y)

    in_gold = []
    for r in gold.itertuples():
        fa, xa, ya = ends(r.a_points, -1)
        fb, xb, yb = ends(r.b_points, 0)
        if (abs(fa - f_end) <= 3 and math.hypot(xa - e.x, ya - e.y) < 15
                and abs(fb - f_start) <= 3 and math.hypot(xb - b0.x, yb - b0.y) < 15):
            in_gold.append((r.gold_id, r.label))

    def same_track(run):
        a = run[(run.frame == f_end) & (np.hypot(run.x - e.x, run.y - e.y) < 1)]
        bb = run[(run.frame == f_start) & (np.hypot(run.x - b0.x, run.y - b0.y) < 1)]
        return bool(len(a) == 1 and len(bb) == 1 and a.track_id.iloc[0] == bb.track_id.iloc[0])

    by_mode, summary = stats(d, links)
    outside, polys = wall_layer(cpts)

    s = OUT_W / BOX[2]
    M = R.Mapper(BOX, s)
    ring_r = 20
    E = M(e.x, e.y)
    Bp = M(b0.x, b0.y)
    Pp = M(*pred)
    gate_r = link.radius * s

    def pred_tip(k):
        return M(e.x + vt * tx * k, e.y + vt * ty * k)

    plan = [(f, "A", 0.0) for f in range(A_FROM, f_end + 1)]
    plan += [(f, "gap", (f - f_end) / gap) for f in range(f_end + 1, f_start)]
    plan += [(f, "B", (f - f_start) / max(1, B_TO - f_start)) for f in range(f_start, B_TO + 1)]
    plan += [(f, "recolor", (f - B_TO) / (RECOLOR_TO - B_TO)) for f in range(B_TO + 1, RECOLOR_TO + 1)]
    plan += [(RECOLOR_TO, "final", 1.0)] * FREEZE

    a_all = A[A.frame >= A_FROM - 12]
    frames = []
    poster = None
    for f, phase, u in plan:
        img, _ = R.frame_view(f, BOX, OUT_W, **ENHANCE)
        img = apply_walls(img, outside, polys)
        others = R.in_box(T.at(f), BOX, margin=20)
        for r in others.itertuples():
            if r.track_id != TRACK:
                R.ring(img, M(r.x, r.y), 16, R.C["gray"], 2)

        recolor = {"A": 0.0, "gap": 0.0, "B": 0.0, "recolor": u, "final": 1.0}[phase]
        ca, cb = mix(COL_A, COL_CHAIN, recolor), mix(COL_B, COL_CHAIN, recolor)

        a_pts = [M(x, y) for x, y in zip(a_all.x, a_all.y)]
        a_upto = a_all[a_all.frame <= f]
        trail_a = [M(x, y) for x, y in zip(a_upto.x, a_upto.y)]
        if phase == "A":
            R.trail(img, trail_a, ca, 3)
            R.ring(img, M(a_upto.x.iloc[-1], a_upto.y.iloc[-1]), ring_r, ca, 3)
        else:
            R.trail(img, a_pts, ca, 3, fade=phase in ("gap", "B"))
            R.dot(img, E, 5, ca)
            if phase == "gap":
                fade = max(0.0, 1.0 - (f - f_end) / 4.0)
                img = overlay(img, lambda o: R.ring(o, E, ring_r, ca, 3), fade)

        if phase in ("gap", "B", "recolor"):
            k = min(f - f_end, gap)
            pa = 1.0 if phase != "recolor" else 1.0 - u
            tip = pred_tip(k)
            img = overlay(img, lambda o: (R.dashed(o, E, tip, COL_PRED, 2, dash=12),
                                          R.ring(o, tip, 7, COL_PRED, 2)), 0.9 * pa)
            if phase != "gap" or f == f_start - 1:
                img = overlay(img, lambda o: dashed_circle(o, Pp, gate_r, COL_PRED, 2), 0.55 * pa)

        if phase in ("recolor", "final"):
            img = overlay(img, lambda o: R.dashed(o, E, Bp, COL_CHAIN, 3, dash=12), recolor)

        if phase in ("B", "recolor", "final"):
            b_upto = B[B.frame <= f]
            trail_b = [M(x, y) for x, y in zip(b_upto.x, b_upto.y)]
            R.trail(img, trail_b, cb, 3, fade=phase == "B")
            R.ring(img, trail_b[-1], ring_r, cb, 3)
            if phase == "B" and f == f_start:
                R.ring(img, Bp, ring_r + 8, cb, 2)

        if phase == "A":
            chip_row(img, [("fragment A", COL_A)])
        elif phase == "gap":
            prediction_key(img, chip_row(img, [("fragment A", COL_A), ("no detection", R.C["muted"])]))
        elif phase == "B":
            prediction_key(img, chip_row(img, [("fragment A", COL_A), ("fragment B", COL_B)]))
        elif phase == "recolor":
            chip_row(img, [("fragment A", ca), ("fragment B", cb)])
        else:
            chip_row(img, [(f"stitched across {gap} frames", COL_CHAIN)])
        R.hud_time(img, f)
        frames.append(img)
        if phase == "B" and f == f_start + 5:
            poster = img.copy()

    gif = R.write_gif(frames, R.GIF_DIR / f"{NAME}.gif", fps=FPS, hold_last=800)
    R.write_png(poster, R.STILL_DIR / f"{NAME}.png")
    R.write_png(frames[-1], R.STILL_DIR / f"{NAME}_final.png")
    R.write_mp4(frames + [frames[-1]] * int(0.8 * FPS), R.VIDEO_DIR / f"{NAME}.mp4", fps=FPS)
    R.contact_sheet(frames, R.QA_DIR / f"{NAME}_sheet.png", n=8)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    by_mode.to_csv(DATA_DIR / "stitch_modes_v6.csv", index=False)
    showcase = {
        "final_track_id": TRACK,
        "fragment_a": SRC, "fragment_b": DST,
        "fragment_a_frames": [int(A.frame.min()), f_end], "fragment_b_frames": [f_start, int(B.frame.max())],
        "gap_frames": gap, "frames_without_detection": gap - 1, "gap_seconds": round(gap / R.FPS_VIDEO, 2),
        "mode": link["mode"], "cost": round(float(link.cost), 3), "gate": 0.70,
        "displacement_px": round(float(math.hypot(b0.x - e.x, b0.y - e.y)), 1),
        "end_speed_px_per_frame": round(math.hypot(vx, vy), 2),
        "tangential_speed_px_per_frame": round(abs(vt), 2),
        "predicted_xy": [round(pred[0], 1), round(pred[1], 1)],
        "prediction_error_px": round(d_pred, 2), "gate_radius_px": round(float(link.radius), 1),
        "wall_distance_at_end_px": round(dwall, 1),
        "nearest_other_tracked_cell_to_gap_path_px": round(nearest_other, 1),
        "same_link_in_v5": same_track(v5), "same_link_in_v4": same_track(v4),
        "final_track_frames": [int(trk.frame.min()), int(trk.frame.max())], "final_track_points": int(len(trk)),
        "final_track_fragments": int(trk.original_track_id.nunique()),
        "final_track_join_modes": links[links.source_track_id.isin(trk.original_track_id.unique())]["mode"].tolist(),
        "gold_set_matches": in_gold,
    }
    (DATA_DIR / "stitch_summary_v6.json").write_text(json.dumps({"summary": summary, "showcase": showcase}, indent=1))
    print(json.dumps(summary, indent=1))
    print(json.dumps(showcase, indent=1))
    print(by_mode.to_string())
    print(R.gif_report(gif), len(frames))


V7_NAME = "stitch_v7"
V7_TRACK, V7_SRC, V7_DST, V7_GAP = 560, 560, 765, 10
V7_BOX = (3331, 72, 400, 216)
V7_LEAD, V7_TAIL, V7_RECOLOR = 14, 12, 6
V7_CHIP, V7_KEY, V7_HUD = 26, 24, 24
V7_ARROW_FRAMES = 4


def joins_v7(d):
    d = d.sort_values(["track_id", "frame"])
    prev = d.groupby("track_id").shift(1)
    m = prev.original_track_id.notna() & (prev.original_track_id != d.original_track_id)
    br = "offline_dim_bridge"
    return pd.DataFrame({"track_id": d.track_id[m], "src": prev.original_track_id[m].astype(int),
                         "dst": d.original_track_id[m].astype(int), "f_end": prev.frame[m].astype(int),
                         "f_start": d.frame[m].astype(int), "gap": (d.frame - prev.frame)[m].astype(int),
                         "bridge": ((prev.match_stage == br) | (d.match_stage == br))[m],
                         "head_stage": d.match_stage[m]})


def v6_showcase_in_v7(d):
    t4 = R.load_points("t4")
    trk = t4[t4.track_id == TRACK]
    e = trk[trk.original_track_id == SRC].iloc[-1]
    b0 = trk[trk.original_track_id == DST].iloc[0]
    pa = d[(d.frame == e.frame) & (np.hypot(d.x - e.x, d.y - e.y) < 0.5)]
    pb = d[(d.frame == b0.frame) & (np.hypot(d.x - b0.x, d.y - b0.y) < 0.5)]
    assert len(pa) == 1 and len(pb) == 1
    t = d[(d.track_id == pa.track_id.iloc[0]) & d.frame.between(int(e.frame), int(b0.frame))]
    return {"v6_join_frames": [int(e.frame), int(b0.frame)],
            "v7_track_at_both_ends": [int(pa.track_id.iloc[0]), int(pb.track_id.iloc[0])],
            "v7_fragment_at_both_ends": [int(pa.original_track_id.iloc[0]), int(pb.original_track_id.iloc[0])],
            "v7_points_inside_v6_gap": int(len(t) - 2),
            "v7_largest_frame_gap_there": int(np.diff(t.frame.to_numpy()).max()),
            "is_v7_stitch_join": bool(pa.original_track_id.iloc[0] != pb.original_track_id.iloc[0])}


def stats_v7(d, J):
    L1 = J[~J.bridge]
    br = pd.read_csv(R.V7_BRIDGES)
    v6 = pd.read_csv(RUN_DIR / "stitch_links.csv")
    return {
        "v7_layer1_stitch_joins": int(len(L1)),
        "v7_layer1_gap_median_frames": float(L1.gap.median()),
        "v7_layer1_gap_mean_frames": round(float(L1.gap.mean()), 2),
        "v7_layer1_gap_max_frames": int(L1.gap.max()),
        "v7_layer1_joins_with_no_missing_frame": int((L1.gap == 1).sum()),
        "v7_layer1_joins_onto_reverse_tracked_head": int((L1.head_stage == "reverse_track").sum()),
        "v7_tracks_with_layer1_join": int(L1.track_id.nunique()),
        "v7_final_tracks": int(d.track_id.nunique()),
        "v7_fragment_changes_at_dim_bridges_excluded": int(J.bridge.sum()),
        "v7_dim_bridges": int(len(br)),
        "v7_dim_bridge_gap_median_frames": float(br.gap.median()),
        "v7_dim_bridge_gap_max_frames": int(br.gap.max()),
        "v7_dim_bridge_points": int((d.match_stage == "offline_dim_bridge").sum()),
        "v6_stitch_joins": int(len(v6)),
        "v6_gap_median_frames": float(v6.gap_frames.median()),
        "v6_gap_max_frames": int(v6.gap_frames.max()),
    }


def arrow(img, p, q, color, thick=3):
    cv2.arrowedLine(img, p, q, R.hex_rgb(color), thick, line_type=cv2.LINE_AA, tipLength=0.28)


def velocity_key(img, x, y=18):
    cy = y + 17
    arrow(img, (x + 6, cy), (x + 50, cy), R.C["muted"], 3)
    R.text(img, (x + 62, cy), "own velocity", color=R.C["muted"], size=V7_KEY, anchor="lm")


def main_v7():
    d = R.load_points("v7")
    J = joins_v7(d)
    j = J[(J.track_id == V7_TRACK) & (J.src == V7_SRC) & (J.dst == V7_DST)]
    assert len(j) == 1 and not j.bridge.iloc[0] and int(j.gap.iloc[0]) == V7_GAP
    j = j.iloc[0]
    f_end, f_start, gap = int(j.f_end), int(j.f_start), V7_GAP

    T = R.Tracks(d)
    trk = d[d.track_id == V7_TRACK].sort_values("frame")
    A = trk[(trk.original_track_id == V7_SRC) & (trk.frame <= f_end)]
    B = trk[(trk.original_track_id == V7_DST) & (trk.frame >= f_start)]
    e, b0 = A.iloc[-1], B.iloc[0]
    assert int(e.frame) == f_end and int(b0.frame) == f_start
    assert not trk.frame.between(f_end + 1, f_start - 1).any()
    assert (A.frame.iloc[-V7_LEAD - 1:].diff().dropna() == 1).all() and (B.frame.iloc[:V7_TAIL + 1].diff().dropna() == 1).all()

    vx, vy = end_velocity(A)
    sp = math.hypot(vx, vy)
    ux, uy = vx / sp, vy / sp
    h = B.head(VELOCITY_POINTS + 1)
    bf = np.diff(h.frame.to_numpy()).astype(float)
    b_speed = math.hypot(float(np.median(np.diff(h.x.to_numpy()) / bf)), float(np.median(np.diff(h.y.to_numpy()) / bf)))
    dx, dy = b0.x - e.x, b0.y - e.y
    along, side = dx * ux + dy * uy, abs(dx * uy - dy * ux)

    seg_p, seg_q = np.array([e.x, e.y]), np.array([b0.x, b0.y])
    G = d[d.frame.between(f_end - 2, f_start + 2) & (d.track_id != V7_TRACK)]
    P = G[["x", "y"]].to_numpy()
    v = seg_q - seg_p
    t = np.clip(((P - seg_p) @ v) / (v @ v), 0, 1)
    nearest_other = float(np.hypot(*(P - (seg_p + t[:, None] * v)).T).min())

    def same_track(run):
        a = run[(run.frame == f_end) & (np.hypot(run.x - e.x, run.y - e.y) < 1)]
        bb = run[(run.frame == f_start) & (np.hypot(run.x - b0.x, run.y - b0.y) < 1)]
        if len(a) != 1 or len(bb) != 1:
            return None
        return bool(a.track_id.iloc[0] == bb.track_id.iloc[0])

    gold = pd.read_csv(R.HO / "design/gold/gold_links.csv", encoding="utf-8-sig")
    in_gold = []
    for r in gold.itertuples():
        fa, xa, ya = (float(v) for v in r.a_points.split(";")[-1].split(":"))
        fb, xb, yb = (float(v) for v in r.b_points.split(";")[0].split(":"))
        if (abs(fa - f_end) <= 3 and math.hypot(xa - e.x, ya - e.y) < 15
                and abs(fb - f_start) <= 3 and math.hypot(xb - b0.x, yb - b0.y) < 15):
            in_gold.append((r.gold_id, r.label))

    summary = stats_v7(d, J)
    summary["v6_showcase_1227_to_1228"] = v6_showcase_in_v7(d)

    roi, wall_dt, cpts = wall_model()
    outside, polys = wall_layer(cpts, V7_BOX, OUT_W)
    s = OUT_W / V7_BOX[2]
    M = R.Mapper(V7_BOX, s)
    ring_r = 20
    E, Bp = M(e.x, e.y), M(b0.x, b0.y)
    k = V7_ARROW_FRAMES
    hv = B.head(VELOCITY_POINTS + 1)
    bvx = float(np.median(np.diff(hv.x.to_numpy()) / np.diff(hv.frame.to_numpy())))
    bvy = float(np.median(np.diff(hv.y.to_numpy()) / np.diff(hv.frame.to_numpy())))
    A_tip = M(e.x + vx * k, e.y + vy * k)
    B_tail = M(b0.x - bvx * k, b0.y - bvy * k)

    a_from, b_to = f_end - V7_LEAD, f_start + V7_TAIL
    rec_to = b_to + V7_RECOLOR
    plan = [(f, "A", 0.0) for f in range(a_from, f_end + 1)]
    plan += [(f, "gap", (f - f_end) / gap) for f in range(f_end + 1, f_start)]
    plan += [(f, "B", 0.0) for f in range(f_start, b_to + 1)]
    plan += [(f, "recolor", (f - b_to) / V7_RECOLOR) for f in range(b_to + 1, rec_to + 1)]
    plan += [(rec_to, "final", 1.0)] * FREEZE

    a_all = A[A.frame >= a_from - 12]
    frames, poster = [], None
    for f, phase, u in plan:
        img, _ = R.frame_view(f, V7_BOX, OUT_W, **ENHANCE)
        img = apply_walls(img, outside, polys)
        for r in R.in_box(T.at(f), V7_BOX, margin=20).itertuples():
            if r.track_id != V7_TRACK:
                R.ring(img, M(r.x, r.y), 16, R.C["gray"], 2)

        recolor = {"A": 0.0, "gap": 0.0, "B": 0.0, "recolor": u, "final": 1.0}[phase]
        cb = mix(COL_B, COL_A, recolor)

        a_pts = [M(x, y) for x, y in zip(a_all.x, a_all.y)]
        a_upto = a_all[a_all.frame <= f]
        if phase == "A":
            R.trail(img, [M(x, y) for x, y in zip(a_upto.x, a_upto.y)], COL_A, 3)
            R.ring(img, M(a_upto.x.iloc[-1], a_upto.y.iloc[-1]), ring_r, COL_A, 3)
        else:
            R.trail(img, a_pts, COL_A, 3, fade=phase in ("gap", "B"))
            R.dot(img, E, 5, COL_A)
            if phase == "gap":
                fade = max(0.0, 1.0 - (f - f_end) / 4.0)
                img = overlay(img, lambda o: R.ring(o, E, ring_r, COL_A, 3), fade)

        if phase in ("gap", "B", "recolor"):
            ha = min(1.0, (f - f_end) / 3.0) if phase == "gap" else (1.0 if phase == "B" else 1.0 - u)
            img = overlay(img, lambda o: arrow(o, E, A_tip, COL_A, 3), ha)
        if phase in ("B", "recolor"):
            hb = min(1.0, (f - f_start + 1) / 3.0) if phase == "B" else 1.0 - u
            img = overlay(img, lambda o: arrow(o, B_tail, Bp, COL_B, 3), hb)

        if phase in ("recolor", "final"):
            img = overlay(img, lambda o: R.dashed(o, E, Bp, COL_A, 3, dash=12), recolor)

        if phase in ("B", "recolor", "final"):
            b_upto = B[B.frame <= f]
            trail_b = [M(x, y) for x, y in zip(b_upto.x, b_upto.y)]
            R.trail(img, trail_b, cb, 3, fade=phase == "B")
            R.ring(img, trail_b[-1], ring_r, cb, 3)
            if phase == "B" and f == f_start:
                R.ring(img, Bp, ring_r + 8, cb, 2)

        if phase == "A":
            chip_row(img, [("fragment A", COL_A)], size=V7_CHIP)
        elif phase == "gap":
            velocity_key(img, chip_row(img, [("fragment A", COL_A), ("no detection", R.C["muted"])], size=V7_CHIP))
        elif phase == "B":
            velocity_key(img, chip_row(img, [("fragment A", COL_A), ("fragment B", COL_B)], size=V7_CHIP))
        elif phase == "recolor":
            chip_row(img, [("fragment A", COL_A), ("fragment B", cb)], size=V7_CHIP)
        else:
            chip_row(img, [(f"one track: stitched across {gap} frames", COL_A)], size=V7_CHIP)
        R.hud_time(img, f, size=V7_HUD)
        frames.append(img)
        if phase == "B" and f == f_start + 4:
            poster = img.copy()

    gif = R.write_gif(frames, R.GIF_DIR / f"{V7_NAME}.gif", fps=FPS, hold_last=800)
    R.write_png(poster, R.STILL_DIR / f"{V7_NAME}.png")
    R.write_mp4(frames + [frames[-1]] * int(0.8 * FPS), R.VIDEO_DIR / f"{V7_NAME}.mp4", fps=FPS)
    R.contact_sheet(frames, R.QA_DIR / f"{V7_NAME}_sheet.png", n=8)

    showcase = {
        "final_track_id": V7_TRACK, "fragment_a": V7_SRC, "fragment_b": V7_DST,
        "fragment_a_frames": [int(A.frame.min()), f_end], "fragment_b_frames": [f_start, int(B.frame.max())],
        "gap_frames": gap, "frames_without_point": gap - 1, "gap_seconds": round(gap / R.FPS_VIDEO, 2),
        "fragment_b_first_point_stage": b0.match_stage,
        "displacement_px": round(math.hypot(dx, dy), 1),
        "a_end_speed_px_per_frame": round(sp, 2), "b_start_speed_px_per_frame": round(b_speed, 2),
        "b_start_along_a_heading_px": round(along, 1), "b_start_off_a_heading_px": round(side, 1),
        "nearest_other_tracked_cell_to_gap_path_px": round(nearest_other, 1),
        "same_link_in_v6": same_track(R.load_points("t4")), "same_link_in_v5": same_track(R.load_points("t2")),
        "same_link_in_v4": same_track(R.load_points("rs69")),
        "final_track_frames": [int(trk.frame.min()), int(trk.frame.max())], "final_track_points": int(len(trk)),
        "final_track_fragments": int(trk.original_track_id.nunique()),
        "gold_set_matches": in_gold, "frames": len(frames),
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "stitch_summary_v7.json").write_text(json.dumps({"summary": summary, "showcase": showcase}, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))
    print(json.dumps(showcase, indent=1, default=str))
    print(R.gif_report(gif))


if __name__ == "__main__":
    main_v7() if "--v7" in sys.argv[1:] else main()
