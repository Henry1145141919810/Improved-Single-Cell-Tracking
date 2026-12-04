from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_lib as R

NAME = "association"
TID = 26
F0, F1 = 67, 109
BOX = (4370, 492, 360, 154)
OUT_W = 1100
STRIP_H = 150
POSTER_F = 96
CHIP_SIZE, HUD_SIZE = 20, 20

V6_DIR = R.HO / "design/local_runs/round4/t4_reversal"
ONLINE_DIR = R.HO / "design/local_runs/round3/online_base_v2"
DATA_DIR = R.DEMO / "data"


def load_cfg():
    v6 = json.loads((V6_DIR / "config_resolved.json").read_text(encoding="utf-8"))
    on = json.loads((ONLINE_DIR / "online_cfg.json").read_text(encoding="utf-8"))
    c6, d6 = json.loads(v6["cfg"]), json.loads(v6["detector"])
    con = on["cfg"] if isinstance(on["cfg"], dict) else json.loads(on["cfg"])
    don = on["detector"] if isinstance(on["detector"], dict) else json.loads(on["detector"])
    assert c6 == con and d6 == don, "V6 config differs from the online run it loads"
    return c6, d6


def stage_group(stage: str) -> str:
    return R.STAGE_GROUP.get(stage, "detect")


def ema_prediction(on_pts: pd.DataFrame) -> pd.DataFrame:
    g = on_pts.sort_values("frame").reset_index(drop=True)
    vx = vy = 0.0
    rows = []
    for i, r in enumerate(g.itertuples()):
        if i == 0:
            pvx = pvy = 0.0
        else:
            dt = max(1, r.frame - g.frame[i - 1])
            ivx, ivy = (r.x - g.x[i - 1]) / dt, (r.y - g.y[i - 1]) / dt
            if i == 1:
                vx, vy = ivx, ivy
            else:
                vx, vy = 0.7 * vx + 0.3 * ivx, 0.7 * vy + 0.3 * ivy
        rows.append((r.frame, r.x + vx, r.y + vy))
    p = pd.DataFrame(rows, columns=["frame", "next_pred_x", "next_pred_y"])
    p["frame"] = p.frame + 1
    return p.rename(columns={"next_pred_x": "pred_x", "next_pred_y": "pred_y"})


def event_table(cfg, det):
    pts = R.load_points("t4")
    on = R.load_points("online_v2")
    g = pts[(pts.track_id == TID) & (pts.frame >= F0 - 1) & (pts.frame <= F1)].sort_values("frame").reset_index(drop=True)
    go = on[on.track_id == TID]
    chk = g.merge(go[["frame", "x", "y", "match_stage", "local_detection_median_intensity"]], on="frame",
                  suffixes=("", "_on"))
    assert len(chk) == len(g)
    assert np.allclose(chk.x, chk.x_on) and np.allclose(chk.y, chk.y_on)
    assert (chk.match_stage == chk.match_stage_on).all()
    assert (g.original_track_id == TID).all() and (g.online_track_id == TID).all()
    assert (np.diff(g.frame) == 1).all()
    pred = ema_prediction(go)
    g = g.merge(pred, on="frame", how="left")
    prev_b = g.local_detection_median_intensity.shift(1)
    gate_full = float(det["post_median_min_median_intensity"])
    g["local_gate"] = np.maximum(cfg["cont_floor"], np.minimum(gate_full, cfg["cont_ratio"] * prev_b))
    g["group"] = g.match_stage.map(stage_group)
    g = g[g.frame >= F0].reset_index(drop=True)
    return g, gate_full


def draw_window(img, M, s, px, py, half, strong):
    x0, y0 = M(int(px) - half, int(py) - half)
    x1, y1 = M(int(px) + half + 1, int(py) + half + 1)
    ov = img.copy()
    R.box_rect(ov, (x0, y0), (x1, y1), R.C["amber"], 2)
    return R.blend(img, ov, 1.0 if strong else 0.42)


def render_main(f, ev, T, half):
    img, s = R.frame_view(f, BOX, OUT_W)
    M = R.Mapper(BOX, s)
    r = max(8, int(round(7 * s)))
    for row in R.in_box(T.at(f), BOX, margin=20).itertuples():
        if row.track_id == TID:
            continue
        R.ring(img, M(row.x, row.y), r, R.C["gray"], 2)
    cur = ev[ev.frame == f].iloc[0]
    img[:] = draw_window(img, M, s, cur.pred_x, cur.pred_y, half, cur.group == "local")
    hist = ev[ev.frame <= f]
    pts = [M(x, y) for x, y in zip(hist.x, hist.y)]
    n = len(pts)
    bg = np.array(R.hex_rgb(R.C["bg"]), np.float32)
    base = img.copy()
    for i in range(1, n):
        col = np.array(R.hex_rgb(R.GROUP_COLOR[hist.group.iloc[i]]), np.float32)
        a = 0.5 + 0.5 * (i / max(1, n - 1))
        c = tuple(int(v) for v in bg + (col - bg) * a)
        cv2.line(img, pts[i - 1], pts[i], c, 3, lineType=cv2.LINE_AA)
    hole = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(hole, M(cur.x, cur.y), r, 255, -1)
    img[hole > 0] = base[hole > 0]
    R.ring(img, M(cur.x, cur.y), r, R.GROUP_COLOR[cur.group], 3)
    R.chip(img, (18, 20), "full-frame detection", R.C["ice"], size=CHIP_SIZE)
    w = int(R.font(CHIP_SIZE, "bold").getlength("full-frame detection"))
    R.chip(img, (18 + w + 30, 20), "local re-detection", R.C["amber"], size=CHIP_SIZE)
    R.hud_time(img, f, size=HUD_SIZE)
    return img


def render_strip(f, ev, gate_full):
    h, w = STRIP_H, OUT_W
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = R.hex_rgb(R.C["bg"])
    R.line(img, (0, 0), (w, 0), R.C["line"], 2)
    xl, xr = 26, w - 190
    yt, yb = 40, h - 18
    lo, hi = 6.0, 26.0

    def X(fr):
        return int(round(xl + (fr - F0) / (F1 - F0) * (xr - xl)))

    def Y(v):
        return int(round(yb - (v - lo) / (hi - lo) * (yb - yt)))

    R.text(img, (xl, 8), "cell brightness", color=R.C["muted"], size=18, anchor="lt")
    R.dashed(img, (xl, Y(gate_full)), (xr, Y(gate_full)), R.C["muted"], 2, dash=9)
    R.text(img, (xr + 14, Y(gate_full)), "full-frame threshold", color=R.C["muted"], size=18, anchor="lm")
    gp = [(X(fr), Y(v)) for fr, v in zip(ev.frame, ev.local_gate)]
    step = []
    for i, p in enumerate(gp):
        if i:
            step.append((p[0], gp[i - 1][1]))
        step.append(p)
    ov = img.copy()
    for a, b in zip(step[:-1], step[1:]):
        R.line(ov, a, b, R.C["amber"], 2)
    img[:] = R.blend(img, ov, 0.55)
    R.text(img, (xr + 14, gp[-1][1]), "local threshold", color=R.C["amber"], size=18, anchor="lm")
    hist = ev[ev.frame <= f]
    bp = [(X(fr), Y(v)) for fr, v in zip(hist.frame, hist.local_detection_median_intensity)]
    for a, b in zip(bp[:-1], bp[1:]):
        R.line(img, a, b, R.C["gray"], 2)
    for p, gname in zip(bp, hist.group):
        R.dot(img, p, 4, R.GROUP_COLOR[gname])
    R.line(img, (bp[-1][0], yt - 6), (bp[-1][0], yb + 6), R.C["line"], 1)
    R.dot(img, bp[-1], 7, R.GROUP_COLOR[hist.group.iloc[-1]])
    return img


def facts(cfg, det, ev, gate_full):
    pts = R.load_points("t4")
    n = len(pts)
    vc = pts.match_stage.value_counts()
    grp = pts.match_stage.map(stage_group).value_counts()
    dyn = pts[pts.match_stage == "dynamic_continuation"]
    mm = pts[pts.match_stage == "mutual_match"]
    amber = ev[ev.group == "local"]
    runs = []
    for tid, g in pts.groupby("track_id"):
        st = (g.match_stage == "dynamic_continuation").to_numpy()
        fr = g.frame.to_numpy()
        i = 0
        while i < len(st):
            if st[i]:
                j = i
                while j + 1 < len(st) and st[j + 1] and fr[j + 1] == fr[j] + 1:
                    j += 1
                runs.append(j - i + 1)
                i = j + 1
            else:
                i += 1
    runs = np.array(runs)
    sb = float(cfg["search_base_radius"])
    half = int(sb) + int(cfg["cont_margin"])
    out = {
        "points_total": int(n),
        "tracks_total": int(pts.track_id.nunique()),
        "stage_counts": {k: int(v) for k, v in vc.items()},
        "stage_share_pct": {k: round(100 * v / n, 1) for k, v in vc.items()},
        "group_counts": {k: int(v) for k, v in grp.items()},
        "group_share_pct": {k: round(100 * v / n, 1) for k, v in grp.items()},
        "full_frame_gate_median_intensity_x2": gate_full,
        "full_frame_gate_area_px": int(det["post_median_min_area"]),
        "full_frame_candidate_threshold": int(det["candidate_intensity"]),
        "contrast_factor": float(cfg["contrast_factor"]),
        "local_gate_rule": f"max({cfg['cont_floor']}, min({gate_full}, {cfg['cont_ratio']} x previous median intensity))",
        "local_area_gate_rule": f"max({cfg['cont_area_floor']}, min({det['post_median_min_area']}, round({cfg['cont_area_ratio']} x reference area)))",
        "local_shape_filters": "off" if not cfg["cont_shape_filter"] else "on",
        "search_radius_px_missed0": sb,
        "window_half_px": half,
        "window_side_px": 2 * half + 1,
        "duplicate_radius_px": 6.0,
        "matcher": cfg["matcher"],
        "cost_weights_dist_area_bright_aspect_orient": cfg["shape_weights"],
        "mutual_ratio_test": cfg["mutual"].get("ratio"),
        "cost_gate": cfg["hungarian_gate"],
        "dyn_points_below_full_gate_pct": round(100 * float((dyn.local_detection_median_intensity < gate_full).mean()), 1),
        "dyn_median_intensity": float(dyn.local_detection_median_intensity.median()),
        "mutual_median_intensity": float(mm.local_detection_median_intensity.median()),
        "mutual_min_intensity": float(mm.local_detection_median_intensity.min()),
        "tracks_with_dyn": int(dyn.track_id.nunique()),
        "dyn_runs": int(len(runs)),
        "dyn_runs_ge_15": int((runs >= 15).sum()),
        "dyn_run_max": int(runs.max()),
        "event": {
            "track_id": TID,
            "online_track_id": TID,
            "frames_shown": [F0, F1],
            "local_frames": [int(amber.frame.min()), int(amber.frame.max())],
            "local_n": int(len(amber)),
            "local_seconds": round(len(amber) / R.FPS_VIDEO, 2),
            "local_brightness_range": [float(amber.local_detection_median_intensity.min()),
                                       float(amber.local_detection_median_intensity.max())],
            "local_ge_local_gate": bool((amber.local_detection_median_intensity >= amber.local_gate - 1e-9).all()),
            "path_px_during_local": round(float(np.hypot(np.diff(amber.x), np.diff(amber.y)).sum()), 1),
            "box": list(BOX),
        },
    }
    return out, half


def main():
    cfg, det = load_cfg()
    ev, gate_full = event_table(cfg, det)
    fx, half = facts(cfg, det, ev, gate_full)
    T = R.Tracks(R.load_points("t4"))
    frames = []
    for f in range(F0, F1 + 1):
        main_v = render_main(f, ev, T, half)
        frames.append(R.stack(main_v, render_strip(f, ev, gate_full), gap=0))
    gif = R.write_gif(frames, R.GIF_DIR / f"{NAME}.gif", fps=12, hold_last=800)
    R.write_png(frames[POSTER_F - F0], R.STILL_DIR / f"{NAME}.png")
    R.write_mp4(frames, R.VIDEO_DIR / f"{NAME}.mp4", fps=12)
    R.contact_sheet(frames, R.QA_DIR / f"{NAME}_sheet.png", n=8)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ev[["frame", "x", "y", "match_stage", "group", "local_detection_median_intensity", "local_detection_area",
        "local_gate", "pred_x", "pred_y", "original_track_id", "online_track_id"]].to_csv(
        DATA_DIR / f"{NAME}_event.csv", index=False)
    fx["gif"] = R.gif_report(gif)
    fx["gif"]["size"] = list(fx["gif"]["size"])
    (DATA_DIR / f"{NAME}_facts.json").write_text(json.dumps(fx, indent=1), encoding="utf-8")
    print(json.dumps(fx, indent=1))


if __name__ == "__main__":
    main()
