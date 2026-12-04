from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_lib as R

T2_DIR = R.HO / "design/local_runs/round3/t2_final_record"
T4_DIR = R.HO / "design/local_runs/round4/t4_reversal"
GOLD = R.HO / "design/gold/gold_links.csv"
DATA_DIR = R.DEMO / "data"

PANEL_W, PANEL_H, GAP = 795, 480, 10
ROI_MASK = R.CHUNK_DIR / "_roi_cropped" / "roi_mask.png"
V5_COL = R.C["coral"]
SRC_COL = R.C["violet"]
TGT_COL = R.C["blue"]

CASES = {
    "B13": dict(gold="R3B_B13", src=377, tgt=756, f0=1658, f1=1704, step=1, enh=dict(span=12.0)),
    "A14": dict(gold="R3A_A14", src=30, tgt=926, f0=62, f1=116, step=1, enh=dict(span=12.0)),
    "L12": dict(gold="T1_L12", src=710, tgt=800, f0=1732, f1=1796, step=1),
    "L06": dict(gold="T1_L06", src=1055, tgt=1056, f0=2030, f1=2066, step=1),
    "L16": dict(gold="T1_L16", src=1242, tgt=704, f0=1450, f1=1574, step=2),
    "L01": dict(gold="T1_L01", src=575, tgt=655, f0=1330, f1=1430, step=2),
    "L07": dict(gold="T1_L07", src=118, tgt=158, f0=88, f1=214, step=2),
}


def arrow_head(img, tip, d, color, size=16):
    d = np.asarray(d, float)
    n = np.linalg.norm(d)
    if n < 1e-6:
        return
    d /= n
    o = np.array([-d[1], d[0]])
    tip = np.asarray(tip, float)
    base = tip - d * size
    pts = np.array([tip, base + o * size * 0.55, base - o * size * 0.55]).round().astype(np.int32)
    cv2.fillPoly(img, [pts], R.hex_rgb(color), lineType=cv2.LINE_AA)


def head_dir(xs, ys, k=5):
    if len(xs) < 2:
        return None
    k = min(k, len(xs) - 1)
    return np.array([xs[-1] - xs[-1 - k], ys[-1] - ys[-1 - k]], float)


def solid_trail(img, M, g, color, thick):
    pts = [M(x, y) for x, y in zip(g.x.values, g.y.values)]
    for i in range(1, len(pts)):
        R.line(img, pts[i - 1], pts[i], color, thick)


def cross(img, p, color, size=11, thick=3):
    x, y = p
    R.line(img, (x - size, y - size), (x + size, y + size), color, thick)
    R.line(img, (x - size, y + size), (x + size, y - size), color, thick)


def parse_pts(s):
    return [(int(a), float(b), float(c)) for a, b, c in (p.split(":") for p in s.split(";"))]


def lookup(df, pts, tol=1.5):
    out = []
    for f, x, y in pts:
        g = df[df.frame == f]
        if len(g) == 0:
            continue
        d = np.hypot(g.x - x, g.y - y)
        if d.min() < tol:
            r = g.loc[d.idxmin()]
            out.append((int(r.track_id), int(r.original_track_id)))
    return out


def motion(df, frag, end):
    g = df[df.original_track_id == frag].sort_values("frame")
    g = g.tail(7) if end else g.head(7)
    xy = g[["x", "y"]].values
    step = np.median(np.hypot(*np.diff(xy, axis=0).T))
    disp = xy[-1] - xy[0]
    return step, disp / (np.linalg.norm(disp) + 1e-9)


def verify(name, c, t2, t4):
    gold = pd.read_csv(GOLD, encoding="utf-8-sig").set_index("gold_id").loc[c["gold"]]
    sl2 = pd.read_csv(T2_DIR / "stitch_links.csv")
    sl4 = pd.read_csv(T4_DIR / "stitch_links.csv")
    dr = pd.read_csv(T4_DIR / "reversal_dropped_links.csv")
    a2, b2 = lookup(t2, parse_pts(gold.a_points)), lookup(t2, parse_pts(gold.b_points))
    a4, b4 = lookup(t4, parse_pts(gold.a_points)), lookup(t4, parse_pts(gold.b_points))
    key = (sl2.source_track_id == c["src"]) & (sl2.target_track_id == c["tgt"])
    link = sl2[key].iloc[0]
    se = t2[t2.original_track_id == c["src"]].sort_values("frame").iloc[-1]
    ts = t2[t2.original_track_id == c["tgt"]].sort_values("frame").iloc[0]
    sa, da = motion(t2, c["src"], True)
    sb, db = motion(t2, c["tgt"], False)
    rec = dict(
        case=name, gold_id=c["gold"], gold_label=gold.label, gold_note=gold.note,
        src_fragment=c["src"], tgt_fragment=c["tgt"],
        src_end_frame=int(link.source_end_frame), tgt_start_frame=int(link.target_start_frame),
        gap_frames=int(link.gap_frames), link_mode=link["mode"], link_distance_px=round(float(link.distance), 1),
        v5_link_present=bool(key.any()),
        v6_link_present=bool(((sl4.source_track_id == c["src"]) & (sl4.target_track_id == c["tgt"])).any()),
        v6_in_reversal_dropped=bool(((dr.source_track_id == c["src"]) & (dr.target_track_id == c["tgt"])).any()),
        v5_ids_a=sorted({t for t, _ in a2}), v5_ids_b=sorted({t for t, _ in b2}),
        v6_ids_a=sorted({t for t, _ in a4}), v6_ids_b=sorted({t for t, _ in b4}),
        src_speed_px_per_frame=round(float(sa), 1), tgt_speed_px_per_frame=round(float(sb), 1),
        cos_image_frame=round(float(da @ db), 2),
        src_end_xy=f"{se.x:.0f},{se.y:.0f}", tgt_start_xy=f"{ts.x:.0f},{ts.y:.0f}",
        endpoint_separation_px=round(float(np.hypot(ts.x - se.x, ts.y - se.y)), 1),
    )
    rec["v5_wrong_join"] = rec["v5_ids_a"] == rec["v5_ids_b"] and len(rec["v5_ids_a"]) == 1
    rec["v6_kept_apart"] = len(set(rec["v6_ids_a"]) & set(rec["v6_ids_b"])) == 0
    return rec


_ROI = {}


def roi():
    if "m" not in _ROI:
        m = np.array(Image.open(ROI_MASK)) > 0
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        _ROI["m"], _ROI["c"] = m, [c[:, 0, :].astype(float) for c in cs]
    return _ROI["m"], _ROI["c"]


def channel(img, box, s):
    m, cs = roi()
    x0, y0, w, h = box
    pad = np.zeros((h, w), np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + w, m.shape[1]), min(y0 + h, m.shape[0])
    pad[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = m[sy0:sy1, sx0:sx1]
    big = cv2.resize(pad * 255, (img.shape[1], int(round(h * s))), interpolation=cv2.INTER_LINEAR)[:img.shape[0]]
    a = (big.astype(np.float32) / 255.0)[..., None]
    bg = np.array(R.hex_rgb(R.C["bg"]), np.float32)
    img[:] = (img * (0.35 + 0.65 * a) + bg * (0.65 * (1 - a))).astype(np.uint8)
    M = R.Mapper(box, s)
    for c in cs:
        sel = (c[:, 0] > x0 - 5) & (c[:, 0] < x0 + w + 5) & (c[:, 1] > y0 - 5) & (c[:, 1] < y0 + h + 5)
        if sel.sum() < 2:
            continue
        pts = np.array([M(x, y) for x, y in c[sel]], np.int32)
        jumps = np.where(np.abs(np.diff(pts, axis=0)).max(axis=1) > 40)[0] + 1
        for seg in np.split(pts, jumps):
            if len(seg) > 1:
                cv2.polylines(img, [seg], False, R.hex_rgb("#3C4A5C"), 2, lineType=cv2.LINE_AA)


def write_gif(frames, path, fps=12, hold_last=800):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    idx = np.linspace(0, len(frames) - 1, min(10, len(frames))).astype(int)
    tiles = [Image.fromarray(frames[i]).resize((frames[i].shape[1] // 2, frames[i].shape[0] // 2)) for i in idx]
    accents = [V5_COL, SRC_COL, TGT_COL, R.C["green"], R.C["muted"], R.C["gray"], R.C["text"], "#3C4A5C"]
    sw = 48
    strip = Image.new("RGB", (tiles[0].width, sw))
    for k, hc in enumerate(accents):
        strip.paste(Image.new("RGB", (sw * 2, sw), R.hex_rgb(hc)), (k * sw * 2, 0))
    big = Image.new("RGB", (tiles[0].width, sum(t.height for t in tiles) + sw))
    y = 0
    for t in tiles:
        big.paste(t, (0, y))
        y += t.height
    big.paste(strip, (0, y))
    pal = big.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    q = [Image.fromarray(fr).quantize(palette=pal, dither=Image.Dither.NONE) for fr in frames]
    dur = [int(round(1000 / fps))] * len(q)
    dur[-1] += hold_last
    q[0].save(path, save_all=True, append_images=q[1:], duration=dur, loop=0, optimize=False, disposal=1)
    return path


def track_of(df, frag):
    return int(df[df.original_track_id == frag].track_id.mode().iloc[0])


def choose_box(c, t2, aspect):
    src = t2[(t2.original_track_id == c["src"]) & (t2.frame >= c["f0"])]
    tgt = t2[(t2.original_track_id == c["tgt"]) & (t2.frame <= c["f1"])]
    pts = pd.concat([src, tgt])
    x0, x1 = pts.x.min() - c.get("mx", 45), pts.x.max() + c.get("mx", 45)
    y0, y1 = pts.y.min() - 40, pts.y.max() + 40
    w, h = x1 - x0, y1 - y0
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    cx, cy = (x0 + x1) / 2 + c.get("dx", 0), (y0 + y1) / 2 + c.get("dy", 0)
    return (int(round(cx - w / 2)), int(round(cy - h / 2)), int(round(w)), int(round(h)))


def panel(f, box, T, focus, refused=None, chip_text="", chip_col=None, enh=None):
    img, s = R.frame_view(f, box, PANEL_W, **(enh or {}))
    img = np.ascontiguousarray(img[:PANEL_H])
    channel(img, box, s)
    M = R.Mapper(box, s)
    r = max(17, int(round(6.5 * s)))
    cur = R.in_box(T.at(f), box, margin=20)
    for row in cur.itertuples():
        if row.track_id not in focus:
            R.ring(img, M(row.x, row.y), int(r * 0.8), R.C["gray"], 2)
    heads = []
    for tid in focus:
        g = T.by_track.get(tid)
        if g is not None and f in g.index:
            heads.append(M(g.at[f, "x"], g.at[f, "y"]))
    labels = []
    for tid, (col, fstart) in focus.items():
        g = T.by_track.get(tid)
        if g is None:
            continue
        g = g.loc[(g.index >= fstart) & (g.index <= f)]
        if len(g) == 0:
            continue
        segs = np.split(np.arange(len(g)), np.where(np.diff(g.index.values) > 1)[0] + 1)
        for si, idx in enumerate(segs):
            sg = g.iloc[idx]
            solid_trail(img, M, sg, col, 4)
            if si > 0:
                prev = g.iloc[segs[si - 1][-1]]
                R.dashed(img, M(prev.x, prev.y), M(sg.x.iloc[0], sg.y.iloc[0]), col, 3, dash=12)
            if len(sg) >= 12:
                k = len(sg) // 2
                arrow_head(img, M(sg.x.iloc[k], sg.y.iloc[k]), (sg.x.iloc[k + 2] - sg.x.iloc[k - 2], sg.y.iloc[k + 2] - sg.y.iloc[k - 2]), col, size=15)
            dvec = head_dir(sg.x.values, sg.y.values)
            last = sg.iloc[-1]
            if dvec is not None and (si < len(segs) - 1 or sg.index[-1] != f):
                arrow_head(img, M(last.x, last.y), dvec, col, size=20)
                q = M(last.x, last.y)
                if sg.index[-1] != f and all(np.hypot(h[0] - q[0], h[1] - q[1]) > 80 for h in heads):
                    labels.append(((q[0], q[1] - 18), str(tid), col, 20, "ms"))
        if g.index[-1] == f:
            p = M(g.x.iloc[-1], g.y.iloc[-1])
            R.ring(img, p, r, col, 3)
            hs = g.iloc[segs[-1]]
            dvec = head_dir(hs.x.values, hs.y.values)
            if dvec is not None and np.linalg.norm(dvec) > 3:
                u = dvec / np.linalg.norm(dvec)
                tip = (int(p[0] + u[0] * (r + 22)), int(p[1] + u[1] * (r + 22)))
                arrow_head(img, tip, dvec, col, size=18)
            labels.append(((p[0], p[1] - r - 10), str(tid), col, 22, "ms"))
    for xy, t, col, size, anc in labels:
        R.text(img, xy, t, color=col, size=size, weight="bold", anchor=anc, bg=R.C["bg"], pad=3)
    if refused is not None:
        p, q = M(*refused[0]), M(*refused[1])
        R.dashed(img, p, q, R.C["muted"], 2, dash=10)
        cross(img, ((p[0] + q[0]) // 2, (p[1] + q[1]) // 2), R.C["coral"])
    if chip_text:
        R.chip(img, (22, 22 + 7), chip_text, chip_col, size=22)
    return img


def render(name, c, t2, t4, Tt2, Tt4):
    box = choose_box(c, t2, PANEL_W / PANEL_H)
    wrong = track_of(t2, c["src"])
    v6_src = track_of(t4, c["src"])
    v6_tgt = track_of(t4, c["tgt"])
    src_pts = t2[t2.original_track_id == c["src"]].sort_values("frame")
    tgt_pts = t2[t2.original_track_id == c["tgt"]].sort_values("frame")
    end_xy = (src_pts.x.iloc[-1], src_pts.y.iloc[-1])
    start_xy = (tgt_pts.x.iloc[0], tgt_pts.y.iloc[0])
    t_start = int(tgt_pts.frame.iloc[0])
    frames = []
    for f in range(c["f0"], c["f1"] + 1, c["step"]):
        enh = c.get("enh")
        L = panel(f, box, Tt2, {wrong: (V5_COL, c["f0"])}, chip_text="V5  joined", chip_col=V5_COL, enh=enh)
        Rt = panel(f, box, Tt4, {v6_src: (SRC_COL, c["f0"]), v6_tgt: (TGT_COL, c["f0"])},
                   refused=(end_xy, start_xy) if f >= t_start else None,
                   chip_text="V6  kept apart", chip_col=R.C["green"], enh=enh)
        out = R.side_by_side(L, Rt, gap=GAP)
        R.hud_time(out, f, size=20)
        frames.extend([out] * (1 + (c.get("pause", 4) if f == t_start else 0)))
    return frames, box, dict(wrong=wrong, v6_src=v6_src, v6_tgt=v6_tgt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--survey", action="store_true")
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--out", nargs="*", default=["B13", "A14"])
    a = ap.parse_args()
    t2 = R.load_points("t2")
    t4 = R.load_points("t4")
    Tt2, Tt4 = R.Tracks(t2), R.Tracks(t4)
    names = a.cases or list(CASES)
    recs = [verify(n, CASES[n], t2, t4) for n in CASES]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(recs).to_csv(DATA_DIR / "reversal_check_claims.csv", index=False, encoding="utf-8-sig")
    for rec in recs:
        print(rec)
    if a.survey:
        for n in names:
            frames, box, ids = render(n, CASES[n], t2, t4, Tt2, Tt4)
            print(n, box, ids, len(frames))
            R.contact_sheet(frames, R.QA_DIR / f"reversal_survey_{n}.png", n=6, width=1600)
        return
    for i, n in enumerate(a.out):
        frames, box, ids = render(n, CASES[n], t2, t4, Tt2, Tt4)
        stem = "reversal_check" if i == 0 else f"reversal_check_{i + 1}"
        p = write_gif(frames, R.GIF_DIR / f"{stem}.gif", fps=12, hold_last=800)
        R.write_png(frames[CASES[n].get("poster", -1)], R.STILL_DIR / f"{stem}.png")
        R.write_mp4(frames, R.VIDEO_DIR / f"{stem}.mp4", fps=12)
        R.contact_sheet(frames, R.QA_DIR / f"{stem}_sheet.png", n=8, width=1600)
        print(n, box, ids, R.gif_report(p))


if __name__ == "__main__":
    main()
