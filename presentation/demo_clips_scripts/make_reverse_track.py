import json
import sys

sys.path.insert(0, "scripts")
import numpy as np
import pandas as pd

import render_lib as R

RUN = R.HO / "design/local_runs/round4/t4_reversal"
VARIANTS = {
    "v6": dict(run="t4", frag=612, name="reverse_track", box=(875, 483, 300, 164)),
    "v7": dict(run="v7", frag=614, name="reverse_track_v7", box=(817, 450, 360, 197)),
}

W = 1100
LEAD, FWD_LEN = 6, 14
FAST = [12, 9, 6, 3, 0]
R_FOCUS, R_OTHER = 28, 24


def seg_trail(img, pts, cols, thick=3, lo=0.5):
    n = len(pts)
    bg = np.array(R.hex_rgb(R.C["bg"]), np.float32)
    for i in range(1, n):
        a = lo + (1 - lo) * (i / (n - 1))
        c = np.array(R.hex_rgb(cols[i]), np.float32)
        c = tuple(int(v) for v in bg + (c - bg) * a)
        R.cv2.line(img, pts[i - 1], pts[i], c, thick, lineType=R.cv2.LINE_AA)


def rewind_icon(img, x, y, color, h=16):
    c = R.hex_rgb(color)
    for dx in (0, h):
        p = np.array([[x + dx + h, y - h // 2], [x + dx + h, y + h // 2], [x + dx, y]], np.int32)
        R.cv2.fillPoly(img, [p], c, lineType=R.cv2.LINE_AA)


def dashed_ring(img, c, r, color, thick=2, seg_deg=12):
    for a0 in range(0, 360, 2 * seg_deg):
        R.cv2.ellipse(img, c, (int(r), int(r)), 0, a0, a0 + seg_deg, R.hex_rgb(color), thick, lineType=R.cv2.LINE_AA)


def play_icon(img, x, y, color, h=16):
    c = R.hex_rgb(color)
    p = np.array([[x, y - h // 2], [x, y + h // 2], [x + h, y]], np.int32)
    R.cv2.fillPoly(img, [p], c, lineType=R.cv2.LINE_AA)


def icon_x(label, size=26):
    return 20 + int(R.font(size, "bold").getlength(label)) + 7 + 14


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


LEGEND = [(R.C["blue"], "forward track"), (R.C["ice"], "first point"), (R.C["green"], "recovered")]


def main(variant="v6"):
    cfg = VARIANTS[variant]
    NAME, FRAG, BOX, v6 = cfg["name"], cfg["frag"], cfg["box"], variant == "v6"
    t4 = R.load_points(cfg["run"])

    frag = t4[t4.original_track_id == FRAG].set_index("frame").sort_index()
    tid = int(frag.track_id.iloc[0])
    assert (frag.track_id == tid).all()
    rv = frag[frag.match_stage == "reverse_track"]
    fw = frag[frag.match_stage != "reverse_track"]
    seed = int(fw.index.min())
    f0 = int(rv.index.min())
    if v6:
        seeds = pd.read_csv(RUN / "reverse_seeds.csv").set_index("track_id")
        srow = seeds.loc[FRAG]
        assert seed == int(srow.seed_frame) and f0 == int(srow.new_start) and len(rv) == int(srow.found)
    holes = sorted(set(range(f0, seed)) - set(rv.index))
    assert set(rv.index) <= set(range(f0, seed)) and (not v6 or not holes)
    assert fw.loc[seed, "match_stage"] in ("dim_seed", "new_free_seed")
    assert (fw.index[:FWD_LEN + 1] == np.arange(seed, seed + FWD_LEN + 1)).all()
    end_f = seed + FWD_LEN

    if v6:
        on = R.load_points("online_v2")
        otr = on[on.track_id == int(fw.online_track_id.iloc[0])].set_index("frame").sort_index()
        assert int(otr.index.min()) == seed
        assert np.allclose(otr.loc[seed:end_f, ["x", "y"]].values, fw.loc[seed:end_f, ["x", "y"]].values)
        online_gap = []
        for f, r in rv.iterrows():
            q = on[on.frame == f]
            online_gap.append(float(np.hypot(q.x - r.x, q.y - r.y).min()))
    else:
        assert (frag.online_track_id == FRAG).all()
        other_gap = []
        for f, r in rv.iterrows():
            q = t4[(t4.frame == f) & (t4.track_id != tid)]
            other_gap.append(float(np.hypot(q.x - r.x, q.y - r.y).min()))
        t4ref = R.load_points("t4")
        ref = t4ref[t4ref.original_track_id == VARIANTS["v6"]["frag"]].set_index("frame")
        ref = ref[ref.index <= int(ref[ref.match_stage != "reverse_track"].index.min())]
        same_as_v6 = all(f in frag.index and abs(frag.at[f, "x"] - r.x) < 0.01 and abs(frag.at[f, "y"] - r.y) < 0.01
                         and frag.at[f, "match_stage"] == r.match_stage for f, r in ref.iterrows())
        v6_first = int(ref.index.min())

    M = R.Mapper(BOX, W / BOX[2])
    by_f = {f: g for f, g in t4.groupby("frame")}

    def base(f):
        img, _ = R.frame_view(f, BOX, W)
        cur = R.in_box(by_f.get(f, t4.iloc[0:0]), BOX, margin=20)
        for r in cur.itertuples():
            if r.track_id == tid:
                continue
            R.ring(img, M(r.x, r.y), R_OTHER, R.C["gray"], 2)
        return img

    fw_pts = lambda a, b: [M(x, y) for x, y in zip(fw.loc[a:b].x.values, fw.loc[a:b].y.values)]
    seed_p = M(fw.at[seed, "x"], fw.at[seed, "y"])

    frames = []
    for f in range(seed - LEAD, end_f + 1):
        img = base(f)
        if f >= seed:
            pts = fw_pts(seed, f)
            seg_trail(img, pts, [R.C["blue"]] * len(pts), 3)
            R.dot(img, seed_p, 6, R.C["ice"])
            R.ring(img, pts[-1], R_FOCUS, R.C["blue"], 3)
            legend(img, LEGEND[:2], W - 24, 37)
        R.chip(img, (20, 20), "FORWARD", R.C["blue"], size=26)
        play_icon(img, icon_x("FORWARD"), 33, R.C["blue"])
        R.hud_time(img, f, size=26)
        frames.append(img)

    full_fw = fw_pts(seed, end_f)
    for k in FAST:
        f = seed + k
        img = base(f)
        seg_trail(img, full_fw, [R.C["blue"]] * len(full_fw), 3, lo=0.35)
        R.dot(img, seed_p, 6, R.C["ice"])
        R.ring(img, M(fw.at[f, "x"], fw.at[f, "y"]), R_FOCUS, R.C["blue"], 3)
        R.chip(img, (20, 20), "REVERSE", R.C["green"], size=26)
        rewind_icon(img, icon_x("REVERSE"), 33, R.C["green"])
        legend(img, LEGEND, W - 24, 37)
        R.hud_time(img, f, size=26)
        frames.append(img)

    for f in range(seed - 1, f0 - 1, -1):
        img = base(f)
        seg_trail(img, full_fw, [R.C["blue"]] * len(full_fw), 3, lo=0.35)
        back = rv.loc[f:seed - 1]
        pts = [M(x, y) for x, y in zip(back.x.values, back.y.values)] + [seed_p]
        seg_trail(img, pts[::-1], [R.C["green"]] * len(pts), 3, lo=0.5)
        R.dot(img, seed_p, 6, R.C["ice"])
        if f in rv.index:
            R.ring(img, pts[0], R_FOCUS, R.C["green"], 3)
        else:
            dashed_ring(img, pts[0], R_FOCUS, R.C["green"], 3)
        R.chip(img, (20, 20), "REVERSE", R.C["green"], size=26)
        rewind_icon(img, icon_x("REVERSE"), 33, R.C["green"])
        legend(img, LEGEND, W - 24, 37)
        R.hud_time(img, f, size=26)
        frames.append(img)

    poster = frames[-1]
    gif = R.write_gif(frames, R.GIF_DIR / f"{NAME}.gif", fps=12, hold_last=800)
    R.write_png(poster, R.STILL_DIR / f"{NAME}.png")
    R.write_mp4(frames + [frames[-1]] * 10, R.VIDEO_DIR / f"{NAME}.mp4", fps=12)
    R.contact_sheet(frames, R.QA_DIR / f"{NAME}_sheet.png", n=8)
    rep = R.gif_report(gif)

    allrv = t4[t4.match_stage == "reverse_track"]
    facts = {
        "fragment": FRAG,
        f"final_track_{variant}": tid,
        "forward_seed_frame": seed,
        "forward_seed_stage": fw.at[seed, "match_stage"],
        "recovered_frames": [f0, seed - 1],
        "recovered_points": int(len(rv)),
        "recovered_seconds": round(len(rv) / R.FPS_VIDEO, 2),
        "recovered_path_px": round(float(np.hypot(np.diff(rv.x), np.diff(rv.y)).sum()), 1),
    }
    if v6:
        facts.update({
            "reverse_stop_reason": srow.stop,
            "min_distance_to_any_online_point_px": round(min(online_gap), 1),
            "v6_reverse_track_points_total": int(len(allrv)),
            "v6_fragments_with_reverse_points": int(allrv.original_track_id.nunique()),
            "v6_reverse_seeds": int(len(seeds)),
            "v6_reverse_seed_stops": seeds.stop.value_counts().to_dict(),
            "v6_reverse_joins": int(len(pd.read_csv(RUN / "reverse_endpoint_joins.csv"))),
        })
    else:
        runs = allrv.groupby("original_track_id").frame.agg(["size", "min"])
        heads = t4[t4.match_stage != "offline_dim_bridge"].sort_values("frame").groupby("original_track_id").head(1)
        facts.update({
            "online_track_id": FRAG,
            "same_points_and_stages_as_v6_fragment_612": bool(same_as_v6),
            "v6_reverse_started_at_frame": v6_first,
            "extra_reverse_points_vs_v6": int((rv.index < v6_first).sum()),
            "frames_without_point_in_reverse_run": holes,
            "min_distance_to_other_v7_track_px": round(min(other_gap), 1),
            "v7_reverse_track_points_total": int(len(allrv)),
            "v7_fragments_with_reverse_points": int(len(runs)),
            "v7_final_tracks_with_reverse_points": int(allrv.track_id.nunique()),
            "v7_reverse_points_per_fragment_median": float(runs["size"].median()),
            "v7_reverse_points_per_fragment_max": int(runs["size"].max()),
            "v7_fragments_whose_first_point_is_reverse": int((heads.match_stage == "reverse_track").sum()),
            "v7_fragments_total": int(len(heads)),
        })
    facts["gif"] = rep
    (R.DEMO / "data" / f"{NAME}_facts.json").write_text(json.dumps(facts, indent=1, default=str), encoding="utf-8")
    print(json.dumps(facts, indent=1, default=str))


if __name__ == "__main__":
    main("v7" if "--v7" in sys.argv[1:] else "v6")
