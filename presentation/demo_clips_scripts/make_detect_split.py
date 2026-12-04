import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_lib as R

NAME = "detect_split"
OUT_W, OUT_H = 1100, 580
TRACK_A, TRACK_B = 246, 426
MERGE_S, MERGE_E = 1101, 1105
PRE, POST = 15, 17
SLOW_PAD = 1
POSTER_FRAME = 1104
ONLINE_LOG = R.HO / "design/local_runs/round3/online_base_v2/overlap_split_log.csv"
RS69_LOG = R.HO / "baseline/rs69_fix_stitch/split_log.csv"
CFG = R.HO / "design/local_runs/round4/t4_reversal/config_resolved.json"
CONTOUR_GRAY = "#7F8EA3"
ID_SIZE, CHIP_SIZE, HUD_SIZE = 22, 20, 20


def detector_params():
    c = json.load(open(CFG, encoding="utf-8"))
    det = json.loads(c["detector"]) if isinstance(c["detector"], str) else c["detector"]
    cfg = json.loads(c["cfg"]) if isinstance(c["cfg"], str) else c["cfg"]
    return float(cfg["contrast_factor"]), int(det["candidate_intensity"]), int(det["candidate_min_area"]), \
        int(det["connectivity"])


CONTRAST, THRESH, MIN_AREA, CONN = detector_params()


def components(gray):
    enh = cv2.multiply(np.clip(gray, 0, 255).astype(np.uint8), CONTRAST)
    n, lab, st, _ = cv2.connectedComponentsWithStats((enh >= THRESH).astype(np.uint8), connectivity=CONN)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= MIN_AREA
    return np.where(keep[lab], lab, 0), st


def label_at(lab, x, y, r=3):
    xi, yi = int(round(x)), int(round(y))
    best, bd = 0, 1e9
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            yy, xx = yi + dy, xi + dx
            if 0 <= yy < lab.shape[0] and 0 <= xx < lab.shape[1] and lab[yy, xx] > 0 and dx * dx + dy * dy < bd:
                bd, best = dx * dx + dy * dy, int(lab[yy, xx])
    return best


def fit_box(xs, ys, margin, aspect):
    x0, x1 = xs.min() - margin, xs.max() + margin
    y0, y1 = ys.min() - margin, ys.max() + margin
    w, h = x1 - x0, y1 - y0
    if w / h < aspect:
        x0 -= (h * aspect - w) / 2
        w = h * aspect
    else:
        y0 -= (w / aspect - h) / 2
        h = w / aspect
    w, h = int(round(w)), int(round(h))
    x0 = int(round(min(max(x0, 0), R.CHUNK_W - w)))
    y0 = int(round(min(max(y0, 0), R.CHUNK_H - h)))
    return (x0, y0, w, h)


def contours(mask, box, out_w, out_h):
    x0, y0, w, h = box
    sub = np.zeros((h, w), np.float32)
    H, W = mask.shape
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    sub[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = mask[sy0:sy1, sx0:sx1]
    up = cv2.resize(sub, (out_w, out_h), interpolation=cv2.INTER_LINEAR) > 0.4
    cs, _ = cv2.findContours(up.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cs


def draw_contours(img, cs, color, thick):
    if cs:
        cv2.drawContours(img, cs, -1, R.hex_rgb(color), thick, lineType=cv2.LINE_AA)


def chip_row(img, x, y, items, size=20):
    for label, fill, fg in items:
        fnt = R.font(size, "bold")
        l, t, r, b = fnt.getbbox(label)
        R.text(img, (x + 8, y + 8), label, color=fg, size=size, weight="bold", anchor="lt", bg=fill, pad=8)
        x += (r - l) + 16 + 10
    return img


def legend(img, size=18):
    h = img.shape[0]
    y = h - 26
    x = 18
    R.line(img, (x, y), (x + 30, y), CONTOUR_GRAY, 2)
    R.text(img, (x + 40, y), "threshold blob", color=R.C["muted"], size=size, anchor="lm")
    x += 40 + int(R.font(size).getlength("threshold blob")) + 28
    R.ring(img, (x + 11, y), 10, R.C["pink"], 3)
    R.text(img, (x + 30, y), "split point", color=R.C["muted"], size=size, anchor="lm")
    return img


def render(a=TRACK_A, b=TRACK_B, s=MERGE_S, e=MERGE_E, pre=PRE, post=POST, margin=20, out_w=OUT_W, out_h=OUT_H,
           T=None):
    T = T or R.Tracks(R.load_points("t4"))
    A, B = T.by_track[a], T.by_track[b]
    f0, f1 = s - pre, e + post
    xs = np.r_[A.loc[f0:f1].x.values, B.loc[f0:f1].x.values]
    ys = np.r_[A.loc[f0:f1].y.values, B.loc[f0:f1].y.values]
    box = fit_box(xs, ys, margin, out_w / out_h)
    col = {a: R.C["violet"], b: R.C["blue"]}
    below = {a: A.loc[f0:f1].y.mean() > B.loc[f0:f1].y.mean()}
    below[b] = not below[a]
    frames, meta = [], []
    for f in range(f0, f1 + 1):
        gray = R.load_chunk(f)
        img, sc = R.crop_scaled(R.enhance(gray), box, out_w, out_h)
        M = R.Mapper(box, sc)
        lab, st = components(gray)
        pa, pb = A.loc[f], B.loc[f]
        la, lb = label_at(lab, pa.x, pa.y), label_at(lab, pb.x, pb.y)
        merged = la > 0 and la == lb
        split = {a: pa.match_stage == "pos_split", b: pb.match_stage == "pos_split"}
        x0, y0, w, h = box
        ids = [i for i in np.unique(lab[max(y0, 0):y0 + h, max(x0, 0):x0 + w]) if i > 0]
        rest = np.isin(lab, [i for i in ids if not (merged and i == la)])
        draw_contours(img, contours(rest.astype(np.float32), box, out_w, out_h), CONTOUR_GRAY, 2)
        if merged:
            draw_contours(img, contours((lab == la).astype(np.float32), box, out_w, out_h), R.C["pink"], 3)
        r_ring = max(13, int(round(4.2 * sc)))
        for row in R.in_box(T.at(f), box, margin=10).itertuples():
            if row.track_id not in (a, b):
                R.ring(img, M(row.x, row.y), r_ring, R.C["gray"], 2)
        for tid in (a, b):
            hh = T.history(tid, f, 14)
            R.trail(img, [M(x, y) for x, y in zip(hh.x.values, hh.y.values)], col[tid], 3)
        for tid, p in ((a, pa), (b, pb)):
            q = M(p.x, p.y)
            R.ring(img, q, r_ring, R.C["pink"] if split[tid] else col[tid], 3)
            R.dot(img, q, 5, col[tid])
        for tid, p in ((a, pa), (b, pb)):
            q = M(p.x, p.y)
            ty = q[1] + r_ring + 26 if below[tid] else q[1] - r_ring - 8
            R.text(img, (q[0], ty), f"#{tid}", color=col[tid], size=ID_SIZE, weight="bold", anchor="ms")
        if merged and split[a] and split[b]:
            chip_row(img, 18, 18, [("1 BLOB  →  SPLIT", R.C["pink"], R.C["bg"])], size=CHIP_SIZE)
        elif f > e:
            chip_row(img, 18, 18, [("2 BLOBS", R.C["panel"], R.C["ice"]), ("IDS KEPT", R.C["green"], R.C["bg"])], size=CHIP_SIZE)
        else:
            chip_row(img, 18, 18, [("2 BLOBS", R.C["panel"], R.C["ice"])], size=CHIP_SIZE)
        legend(img)
        R.hud_time(img, f, size=HUD_SIZE)
        frames.append(img)
        meta.append(dict(frame=f, merged=bool(merged), stage_a=pa.match_stage, stage_b=pb.match_stage,
                         x_a=round(pa.x, 2), y_a=round(pa.y, 2), x_b=round(pb.x, 2), y_b=round(pb.y, 2),
                         blob_area_a=int(st[la, cv2.CC_STAT_AREA]) if la > 0 else None,
                         blob_area_b=int(st[lb, cv2.CC_STAT_AREA]) if lb > 0 else None,
                         original_track_a=int(pa.original_track_id), original_track_b=int(pb.original_track_id),
                         online_track_a=int(pa.online_track_id), online_track_b=int(pb.online_track_id)))
    return frames, pd.DataFrame(meta), box


def verify(meta, a=TRACK_A, b=TRACK_B, s=MERGE_S, e=MERGE_E):
    mid = meta[(meta.frame >= s) & (meta.frame <= e)]
    out = meta[(meta.frame < s) | (meta.frame > e)]
    assert mid.merged.all() and not out.merged.any()
    assert (mid.stage_a == "pos_split").all() and (mid.stage_b == "pos_split").all()
    assert meta.original_track_a.nunique() == 1 and meta.original_track_b.nunique() == 1
    assert meta.online_track_a.nunique() == 1 and meta.online_track_b.nunique() == 1
    oa, ob = int(meta.online_track_a.iloc[0]), int(meta.online_track_b.iloc[0])
    log = pd.read_csv(ONLINE_LOG)
    log = log[(log.frame >= s) & (log.frame <= e) & (log.action == "split")]
    log = log[log.tracks.astype(str).apply(lambda t: set(t.split(";")) == {str(oa), str(ob)})]
    assert sorted(log.frame.tolist()) == list(range(s, e + 1))
    rows = []
    for r in log.itertuples():
        m = mid[mid.frame == r.frame].iloc[0]
        assert int(r.area) == int(m.blob_area_a)
        kids = [tuple(map(float, c.split(",")[:2])) for c in r.children.split(";")]
        for x, y in ((m.x_a, m.y_a), (m.x_b, m.y_b)):
            assert min(np.hypot(x - kx, y - ky) for kx, ky in kids) < 0.06
        rows.append(dict(frame=r.frame, log_blob_area=int(r.area), log_children=r.children, log_rs_cut=r.rs_cut
                         if "rs_cut" in log.columns else None))
    diag = pd.read_csv(ONLINE_LOG)
    diag = diag[(diag.frame >= s) & (diag.frame <= e) & (diag.action == "diag")]
    diag = diag[diag.tracks.astype(str).apply(lambda t: set(t.split(";")) == {str(oa), str(ob)})]
    rs_cut = dict(zip(diag.frame, diag.rs_cut))
    for r in rows:
        r["recursive_split_cut"] = int(rs_cut.get(r["frame"], -1))
        del r["log_rs_cut"]
    return pd.DataFrame(rows)


def facts(meta, logv):
    d = R.load_points("t4")
    ps = d[d.match_stage == "pos_split"]
    log = pd.read_csv(ONLINE_LOG)
    pre = meta[meta.frame < MERGE_S]
    post = meta[meta.frame > MERGE_E]
    mid = meta[(meta.frame >= MERGE_S) & (meta.frame <= MERGE_E)]

    def vel(c, part):
        return round(float(np.polyfit(part.frame, part[c], 1)[0]), 1)

    same = {}
    for run in ("rs69", "t2"):
        p = R.load_points(run)
        p = p[p.frame.between(MERGE_S - 2, MERGE_E + 2) & p.track_id.isin([TRACK_A, TRACK_B])]
        q = R.load_points("t4")
        q = q[q.frame.between(MERGE_S - 2, MERGE_E + 2) & q.track_id.isin([TRACK_A, TRACK_B])]
        k = ["frame", "track_id", "x", "y", "match_stage"]
        same[run] = bool(p[k].reset_index(drop=True).round(3).equals(q[k].reset_index(drop=True).round(3)))
    out = {
        "detector_threshold": f"{CONTRAST:g} x gray >= {THRESH} (gray >= {THRESH / CONTRAST:g} of 255), "
                              f"component >= {MIN_AREA} px, {CONN}-connectivity",
        "v6_points": int(len(d)),
        "v6_pos_split_points": int(len(ps)),
        "v6_pos_split_share_pct": round(100 * len(ps) / len(d), 1),
        "v6_frames_with_pos_split": int(ps.frame.nunique()),
        "online_overlap_split_actions": {k: int(v) for k, v in log.action.value_counts().items()},
        "event_tracks": [TRACK_A, TRACK_B],
        "event_merge_frames": [MERGE_S, MERGE_E],
        "event_merge_seconds": [round(MERGE_S / R.FPS_VIDEO, 1), round(MERGE_E / R.FPS_VIDEO, 1)],
        "event_merged_blob_area_px": [int(mid.blob_area_a.min()), int(mid.blob_area_a.max())],
        "event_single_blob_area_px_before": [int(pre[["blob_area_a", "blob_area_b"]].stack().min()),
                                             int(pre[["blob_area_a", "blob_area_b"]].stack().max())],
        "event_recursive_split_cut_frames": logv[logv.recursive_split_cut == 1].frame.tolist(),
        "event_velocity_x_px_per_frame_6_frames_before_after": {
            str(TRACK_A): [vel("x_a", pre.tail(6)), vel("x_a", post.head(6))],
            str(TRACK_B): [vel("x_b", pre.tail(6)), vel("x_b", post.head(6))]},
        "event_fragment_ids": [int(meta.original_track_a.iloc[0]), int(meta.original_track_b.iloc[0])],
        "event_same_in_v4_rs69": same["rs69"],
        "event_same_in_v5_t2": same["t2"],
    }
    with open(R.DEMO / "data" / f"{NAME}_facts.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


def main():
    T = R.Tracks(R.load_points("t4"))
    frames, meta, box = render(T=T)
    logv = verify(meta)
    print(json.dumps(facts(meta, logv), indent=1))
    pre_area = meta[(meta.frame < MERGE_S)][["blob_area_a", "blob_area_b"]].stack()
    print("box", box, "single-cell blob area range before merge", int(pre_area.min()), int(pre_area.max()))
    print(logv.to_string())
    data = meta.merge(logv, on="frame", how="left")
    R.DEMO.joinpath("data").mkdir(exist_ok=True)
    data.to_csv(R.DEMO / "data" / f"{NAME}_event.csv", index=False)
    seq = []
    for img, f in zip(frames, meta.frame):
        seq.append(img)
        if MERGE_S - SLOW_PAD <= f <= MERGE_E + SLOW_PAD:
            seq.append(img)
    gif = R.write_gif(seq, R.GIF_DIR / f"{NAME}.gif", fps=12, hold_last=800)
    poster = frames[list(meta.frame).index(POSTER_FRAME)]
    R.write_png(poster, R.STILL_DIR / f"{NAME}.png")
    R.write_mp4(seq, R.VIDEO_DIR / f"{NAME}.mp4", fps=12)
    sub = [frames[list(meta.frame).index(f)] for f in (1086, 1094, 1100, 1101, 1102, 1103, 1104, 1105, 1106, 1110,
                                                       1116, 1122)]
    R.contact_sheet(sub, R.QA_DIR / f"{NAME}_sheet.png", n=len(sub))
    print(R.gif_report(gif), "seq frames", len(seq))


if __name__ == "__main__":
    main()
