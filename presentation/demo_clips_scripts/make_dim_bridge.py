import json
import sys

sys.path.insert(0, "scripts")

import numpy as np
import pandas as pd

import make_stitch as S
import render_lib as R

BRIDGES = {
    (632, 1023): ("dim_bridge_v7", (131, 504, 240, 130), 7, 10),
    (53, 981): ("dim_bridge_v7_53_981", (310, 484, 280, 152), 15, 14),
}
OUT_W = 1100
FPS = 12
RECOLOR, FREEZE = 6, 8
ENHANCE = dict(floor=1.0, span=8.0, gamma=0.6, blur=0.9)
CHIP, HUD = 26, 24
R_FOCUS, R_OTHER = 34, 28
BRIDGE = "offline_dim_bridge"

COL_A, COL_BR, COL_B = R.C["violet"], R.C["green"], R.C["blue"]


def bridge_table(d, br):
    rows = []
    for b in br.itertuples():
        tid = d[d.original_track_id == b.tgt].track_id.unique()
        assert len(tid) == 1
        t = d[d.track_id == tid[0]].set_index("frame")
        rows.append({"src": b.src, "tgt": b.tgt, "track_id": int(tid[0]),
                     "points_in_gap": int(((t.index > b.src_cut) & (t.index < b.tgt_cut) & (t.match_stage == BRIDGE)).sum()),
                     "online_id_src_side": int(t.at[b.src_cut, "online_track_id"]),
                     "online_id_tgt_side": int(t.at[b.tgt_cut, "online_track_id"])})
    return pd.DataFrame(rows)


def covered_by(run, pts, tol=5.0):
    by_f = {f: g for f, g in run[run.frame.isin(pts.frame)].groupby("frame")}
    hits = []
    for r in pts.itertuples():
        q = by_f.get(r.frame)
        if q is None:
            continue
        dd = np.hypot(q.x - r.x, q.y - r.y)
        if dd.min() <= tol:
            hits.append(int(q.track_id.iloc[int(np.argmin(dd.to_numpy()))]))
    return {"points_matched": len(hits), "tracks": sorted(set(hits))}


def main(SRC=632, TGT=1023):
    NAME, BOX, LEAD, TAIL = BRIDGES[(SRC, TGT)]
    d = pd.read_csv(R.RUNS["v7"]).sort_values(["track_id", "frame"]).reset_index(drop=True)
    br = pd.read_csv(R.V7_BRIDGES)
    b = br[(br.src == SRC) & (br.tgt == TGT)]
    assert len(b) == 1
    b = b.iloc[0]
    tab = bridge_table(d, br)
    assert (tab.points_in_gap == br.n_hits).all() and int(br.n_hits.sum()) == int((d.match_stage == BRIDGE).sum())

    tid = int(tab[(tab.src == SRC) & (tab.tgt == TGT)].track_id.iloc[0])
    trk = d[d.track_id == tid].set_index("frame")
    s_cut, t_cut = int(b.src_cut), int(b.tgt_cut)
    BR = trk[(trk.index > s_cut) & (trk.index < t_cut)]
    assert (BR.match_stage == BRIDGE).all() and len(BR) == int(b.n_hits)
    assert BR.blob_source.isna().all()
    A = trk[(trk.index <= s_cut) & (trk.index >= s_cut - LEAD)]
    B = trk[(trk.index >= t_cut) & (trk.index <= t_cut + TAIL)]
    assert list(A.index) == list(range(s_cut - LEAD, s_cut + 1)) and (A.match_stage != BRIDGE).all()
    assert list(B.index) == list(range(t_cut, t_cut + TAIL + 1)) and (B.original_track_id == TGT).all()
    assert trk.at[t_cut, "original_track_id"] == TGT

    others = d[(d.track_id != tid) & d.frame.isin(BR.index)]
    near = min(float(np.hypot(others[others.frame == f].x - r.x, others[others.frame == f].y - r.y).min())
               for f, r in BR.iterrows())

    bp = BR.reset_index()
    pts = R.load_points("v7")
    T = R.Tracks(pts)
    s = OUT_W / BOX[2]
    M = R.Mapper(BOX, s)

    def P(df):
        return [M(x, y) for x, y in zip(df.x, df.y)]

    a_pts, br_pts = P(A), P(BR)
    E = a_pts[-1]

    plan = [(f, "A", 0.0) for f in range(s_cut - LEAD, s_cut + 1)]
    plan += [(f, "bridge", 0.0) for f in range(s_cut + 1, t_cut)]
    plan += [(f, "B", 0.0) for f in range(t_cut, t_cut + TAIL + 1)]
    plan += [(t_cut + TAIL, "recolor", k / RECOLOR) for k in range(1, RECOLOR + 1)]
    plan += [(t_cut + TAIL, "final", 1.0)] * FREEZE

    frames, poster = [], None
    for f, phase, u in plan:
        img, _ = R.frame_view(f, BOX, OUT_W, **ENHANCE)
        for r in R.in_box(T.at(f), BOX, margin=30).itertuples():
            if r.track_id != tid:
                R.ring(img, M(r.x, r.y), R_OTHER, R.C["gray"], 2)

        rc = {"A": 0.0, "bridge": 0.0, "B": 0.0, "recolor": u, "final": 1.0}[phase]
        cbr, cb = S.mix(COL_BR, COL_A, rc), S.mix(COL_B, COL_A, rc)

        if phase == "A":
            k = f - (s_cut - LEAD) + 1
            R.trail(img, a_pts[:k], COL_A, 3)
            R.ring(img, a_pts[k - 1], R_FOCUS, COL_A, 3)
        else:
            R.trail(img, a_pts, COL_A, 3, fade=False)
            R.dot(img, E, 6, COL_A)

        if phase == "bridge":
            k = int((bp.frame <= f).sum())
            R.trail(img, [E] + br_pts[:k], cbr, 3, fade=False)
            for p in br_pts[:k]:
                R.dot(img, p, 3, cbr)
            if f in BR.index:
                R.ring(img, br_pts[k - 1], R_FOCUS, cbr, 3)
            else:
                S.dashed_circle(img, br_pts[k - 1] if k else E, R_FOCUS, cbr, 3)
        elif phase != "A":
            R.trail(img, [E] + br_pts, cbr, 3, fade=False)
            for p in br_pts:
                R.dot(img, p, 3, cbr)

        if phase in ("B", "recolor", "final"):
            k = f - t_cut + 1 if phase == "B" else len(B)
            b_pts = P(B.iloc[:k])
            R.trail(img, [br_pts[-1]] + b_pts, cb, 3, fade=False)
            R.ring(img, b_pts[-1], R_FOCUS, cb, 3)

        if phase == "A":
            S.chip_row(img, [("fragment A", COL_A)], size=CHIP)
        elif phase == "bridge":
            S.chip_row(img, [("fragment A", COL_A), ("dim bridge", COL_BR)], size=CHIP)
        elif phase in ("B", "recolor"):
            S.chip_row(img, [("fragment A", COL_A), ("dim bridge", cbr), ("fragment B", cb)], size=CHIP)
        else:
            S.chip_row(img, [(f"one track: {len(BR)} dim frames bridged", COL_A)], size=CHIP)
        R.hud_time(img, f, size=HUD)
        frames.append(img)
        if phase == "B" and f == t_cut + 6:
            poster = img.copy()

    gif = R.write_gif(frames, R.GIF_DIR / f"{NAME}.gif", fps=FPS, hold_last=800)
    R.write_png(poster, R.STILL_DIR / f"{NAME}.png")
    R.write_mp4(frames + [frames[-1]] * int(0.8 * FPS), R.VIDEO_DIR / f"{NAME}.mp4", fps=FPS)
    R.contact_sheet(frames, R.QA_DIR / f"{NAME}_sheet.png", n=8)

    lock = br.via == "mid_lock"
    same_online = tab.online_id_src_side == tab.online_id_tgt_side
    allbr = d[d.match_stage == BRIDGE]
    summary = {
        "v7_dim_bridges": int(len(br)),
        "v7_dim_bridge_points": int(len(allbr)),
        "v7_bridges_with_two_way_lock_mid_lock": int(lock.sum()),
        "v7_bridges_other_via": br.via[~lock].value_counts().to_dict(),
        "v7_bridge_gap_median_frames": float(br.gap.median()),
        "v7_bridge_gap_min_max_frames": [int(br.gap.min()), int(br.gap.max())],
        "v7_bridge_lock_frames_median": float(br.lock_frames.median()),
        "v7_bridge_hit_ratio_median": float(br.hit_ratio.median()),
        "v7_bridges_with_same_online_id_on_both_sides": int(same_online.sum()),
        "v7_final_tracks_with_a_bridge": int(tab.track_id.nunique()),
        "bridge_point_intensity_median": float(allbr.local_detection_median_intensity.median()),
        "all_point_intensity_median": float(d.local_detection_median_intensity.median()),
        "bridge_point_blob_source_missing": int(allbr.blob_source.isna().sum()),
    }
    showcase = {
        "final_track_id": tid, "src": SRC, "tgt": TGT, "via": b.via,
        "src_cut": s_cut, "tgt_cut": t_cut, "gap_frames": int(b.gap), "bridge_points": int(len(BR)),
        "bridge_frames": [int(BR.index.min()), int(BR.index.max())], "hit_ratio": float(b.hit_ratio),
        "lock_frames": int(b.lock_frames), "mean_dim_llr": float(b.mean_dim_llr), "max_step_px": float(b.max_sp),
        "fragment_before": int(trk.at[s_cut, "original_track_id"]), "fragment_after": int(trk.at[t_cut, "original_track_id"]),
        "online_id_before": int(trk.at[s_cut, "online_track_id"]), "online_id_after": int(trk.at[t_cut, "online_track_id"]),
        "bridge_intensity_median": float(BR.local_detection_median_intensity.median()),
        "fragment_a_shown_points_intensity_median": float(A.local_detection_median_intensity.median()),
        "fragment_b_shown_points_intensity_median": float(B.local_detection_median_intensity.median()),
        "bridge_path_px": round(float(np.hypot(np.diff(BR.x), np.diff(BR.y)).sum()), 1),
        "displacement_src_cut_to_tgt_cut_px": round(float(np.hypot(trk.at[t_cut, "x"] - trk.at[s_cut, "x"],
                                                                   trk.at[t_cut, "y"] - trk.at[s_cut, "y"])), 1),
        "nearest_other_v7_track_to_bridge_points_px": round(near, 1),
        "final_track_points": int(len(trk)), "final_track_frames": [int(trk.index.min()), int(trk.index.max())],
        "v6_points_on_bridge_within_5px": covered_by(R.load_points("t4"), bp),
        "v5_points_on_bridge_within_5px": covered_by(R.load_points("t2"), bp),
        "display_contrast": ENHANCE,
        "frames": len(frames),
    }
    out = {"summary": summary, "showcase": showcase, "bridges": tab.merge(br, on=["src", "tgt"]).to_dict("records")}
    (R.DEMO / "data" / f"{NAME}_facts.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"summary": summary, "showcase": showcase}, indent=1, default=str))
    print(tab.to_string())
    print(R.gif_report(gif))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(*map(int, a[a.index("--bridge") + 1:a.index("--bridge") + 3])) if "--bridge" in a else main()
