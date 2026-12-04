"""Online-module clips from V7 (r5_final_strong; online pass = r5_v4), same events and look as the V6 clips.

Usage: python -B scripts/make_online_v7.py [detect_split] [association] [rescue] [stats]   (default: all four)

detect_split: split of two touching cells (V6 246/426 = V7 40/312, frames 1101-1105)
association:  dim cell kept by local re-detection (track 26, frames 67-109; identical in V6 and V7)
rescue:       crossing at frames 1303-1323 (V6 587/544 = V7 587/551). In V7 the bright cell 587 stays matched
              through the contact (pos_split) and the dim cell 551 is the one lost and reacquired by
              coast_reacquire at 1317; in V6 it was the other way round (587 reacquired at 1316).
stats:        whole-video stage statistics for the online modules, V7 next to V6

Outputs (never the V6 files): assets/gifs|video|stills/<name>_v7.*, qa/<name>_v7_sheet.png, qa/rescue_v7_check.png,
data/<name>_v7_event.csv, data/<name>_v7_facts.json, data/rescue_v7_counts.csv, data/online_modules_v7_stats.json
"""
import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_lib as R
import make_association as AS
import make_detect_split as DS
import make_rescue as RS

RUN = "v7"
DATA = R.DEMO / "data"
V7_PKG = R.RUNS["v7"].parents[1]
V7_SRC = V7_PKG / "05_完整源码"
V6_CFG = R.HO / "design/local_runs/round4/t4_reversal/config_resolved.json"
FULL_GATE_KEYS = ("candidate_intensity", "candidate_min_area", "connectivity", "post_median_min_median_intensity",
                  "post_median_min_area")
CFG_KEYS = ("contrast_factor", "cont_floor", "cont_ratio", "cont_margin", "search_base_radius", "cont_area_floor",
            "cont_area_ratio", "cont_shape_filter", "matcher", "shape_weights", "hungarian_gate", "contact_coast",
            "contact_coast_max", "clean_state_anchor", "bk_event_cost")
RESCUE = RS.RESCUE
DS.ID_SIZE, DS.CHIP_SIZE, DS.HUD_SIZE = 26, 24, 24
AS.CHIP_SIZE, AS.HUD_SIZE = 24, 24
RS.ID_SIZE, RS.CHIP_SIZE, RS.HUD_SIZE = 26, 24, 24


def v7_full():
    return pd.read_csv(R.RUNS[RUN])


def v7_online_cfg():
    """V7's online cfg = t2_final (= the V6 online cfg) + the r5 switches. Check that no r5 switch touches the
    parameters these clips use, and that V7's detector file has the same full-frame gates as V6."""
    c = json.loads(V6_CFG.read_text(encoding="utf-8"))
    cfg, det6 = json.loads(c["cfg"]), json.loads(c["detector"])
    src = (V7_SRC / "run_experiments.py").read_text(encoding="utf-8")
    i0 = src.index('VARIANTS["r5_mainline_on"] = dict(')
    i1 = src.index('VARIANTS["r5_final_strong"] = dict(')
    i1 = src.index("\n\n", i1) if "\n\n" in src[i1:] else len(src)
    block = src[i0:i1] + src[src.index("_PCA_ON = dict("):].split("\n", 1)[0]
    touched = [k for k in CFG_KEYS if re.search(rf"\b{k}\s*=", block)]
    assert not touched, f"r5 switches change {touched}"
    assert 'det = DetectorConfig(**json.loads((ROOT / "data" / "detection_ui_config.json")' in src
    det7 = json.loads((R.HO / "data" / "detection_ui_config.json").read_text(encoding="utf-8"))["detector"]
    assert all(det6[k] == det7[k] for k in FULL_GATE_KEYS)
    r5 = dict(mutual_defer=bool(re.search(r"defer=True", block)),
              orient_cost=float(re.search(r"orient_cost=([0-9.]+)", block).group(1)),
              patch_sim=re.search(r'patch_sim="(\w+)"', block).group(1),
              split_vel_alpha=float(re.search(r"split_vel_alpha=([0-9.]+)", block).group(1)),
              flux_wait=int(re.search(r"flux_wait=(\d+)", block).group(1)),
              flux_wait_damp=float(re.search(r"flux_wait_damp=([0-9.]+)", block).group(1)))
    return cfg, det6, r5


def match_v6_track(d6, d7, tid6, f0, f1, skip_stages=("pos_split",)):
    """V7 track at the V6 track's own positions (contact frames skipped): (v7 id, share of frames, max distance)"""
    a = d6[(d6.track_id == tid6) & d6.frame.between(f0, f1) & ~d6.match_stage.isin(skip_stages)]
    by_f = {f: g for f, g in d7[d7.frame.between(f0, f1)].groupby("frame")}
    hits, dist = [], []
    for r in a.itertuples():
        b = by_f[r.frame]
        dd = np.hypot(b.x.values - r.x, b.y.values - r.y)
        j = int(dd.argmin())
        hits.append(int(b.track_id.values[j]))
        dist.append(float(dd[j]))
    ids, n = np.unique(hits, return_counts=True)
    best = int(ids[n.argmax()])
    sel = [d for h, d in zip(hits, dist) if h == best]
    return best, round(float(n.max() / len(hits)), 3), round(float(np.median(sel)), 3)


@contextmanager
def run_as(module, run):
    """base scripts call R.load_points("t4"); point them at another run for the duration"""
    class _Proxy:
        def __getattr__(self, k):
            return getattr(R, k)

        @staticmethod
        def load_points(r):
            return R.load_points(run if r in ("t4", "online_v2") else r)

    old = module.R
    module.R = _Proxy()
    try:
        yield
    finally:
        module.R = old


def save_json(obj, name):
    DATA.mkdir(exist_ok=True)
    (DATA / name).write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                             encoding="utf-8")


def outputs(name, seq, poster, sheet_frames, fps=12, hold_last=800, mp4_tail=None, sheet_n=None):
    gif = R.write_gif(seq, R.GIF_DIR / f"{name}_v7.gif", fps=fps, hold_last=hold_last)
    R.write_png(poster, R.STILL_DIR / f"{name}_v7.png")
    mp4 = R.write_mp4(seq + (mp4_tail or []), R.VIDEO_DIR / f"{name}_v7.mp4", fps=fps)
    R.contact_sheet(sheet_frames, R.QA_DIR / f"{name}_v7_sheet.png", n=sheet_n or len(sheet_frames))
    rep = R.gif_report(gif)
    rep["size"] = list(rep["size"])
    rep["mp4"] = str(mp4)
    rep["mp4_bytes"] = mp4.stat().st_size
    rep["mp4_frames"] = len(seq) + len(mp4_tail or [])
    rep["fps"] = fps
    rep["poster"] = str(R.STILL_DIR / f"{name}_v7.png")
    return rep


# ---------------------------------------------------------------- detect_split

DS_V6 = (DS.TRACK_A, DS.TRACK_B)
DS_WIN = (1086, 1122)
DS_PRE = 15
DS_POST = 10
DS_POSTER = 1104
DS_SHEET = (1086, 1094, 1100, 1101, 1102, 1103, 1104, 1105, 1106, 1109, 1112, 1115)


def ds_merge_window(d7, a, b, f0, f1):
    ps = d7[d7.track_id.isin([a, b]) & d7.frame.between(f0, f1) & (d7.match_stage == "pos_split")]
    both = sorted(f for f, g in ps.groupby("frame") if g.track_id.nunique() == 2)
    assert both and both == list(range(both[0], both[-1] + 1)), both
    only = sorted(set(ps.frame) - set(both))
    assert not only, f"one-sided pos_split frames {only}"
    return both[0], both[-1]


def ds_verify(meta, d6, d7, a, b, s, e):
    f0, f1 = int(meta.frame.min()), int(meta.frame.max())
    assert len(meta) == f1 - f0 + 1
    mid = meta[(meta.frame >= s) & (meta.frame <= e)]
    out = meta[(meta.frame < s) | (meta.frame > e)]
    assert mid.merged.all() and not out.merged.any()
    assert (mid.stage_a == "pos_split").all() and (mid.stage_b == "pos_split").all()
    assert not (out.stage_a == "pos_split").any() and not (out.stage_b == "pos_split").any()
    assert meta.original_track_a.nunique() == 1 and meta.original_track_b.nunique() == 1
    assert meta.online_track_a.nunique() == 1 and meta.online_track_b.nunique() == 1
    sep = np.hypot(mid.x_a - mid.x_b, mid.y_a - mid.y_b)
    pre = meta[meta.frame < s]
    post = meta[meta.frame > e]
    single = pre[["blob_area_a", "blob_area_b"]].stack()
    assert mid.blob_area_a.min() > single.max()
    vel = {}
    for c in ("x_a", "x_b"):
        v0 = float(np.polyfit(pre.tail(6).frame, pre.tail(6)[c], 1)[0])
        v1 = float(np.polyfit(post.head(6).frame, post.head(6)[c], 1)[0])
        assert np.sign(v0) == np.sign(v1) and abs(v0) > 2 and abs(v1) > 2
        vel[c] = [round(v0, 1), round(v1, 1)]
    k = ["frame", "x", "y", "match_stage"]
    p6 = d6[d6.track_id.isin(DS_V6) & d6.frame.between(s - 2, e + 2)]
    p7 = d7[d7.track_id.isin([a, b]) & d7.frame.between(s - 2, e + 2)]
    diff = []
    for t6, t7 in zip(DS_V6, (a, b)):
        m = p6[p6.track_id == t6][k].merge(p7[p7.track_id == t7][k], on="frame", suffixes=("_6", "_7"))
        assert len(m) == e - s + 5 and (m.match_stage_6 == m.match_stage_7).all()
        diff.append(float(np.hypot(m.x_6 - m.x_7, m.y_6 - m.y_7).max()))
    return dict(min_split_separation_px=round(float(sep.min()), 1), max_split_separation_px=round(float(sep.max()), 1),
                vel=vel, max_position_diff_vs_v6_px=round(max(diff), 2))


def ds_post_hiccup(d7, b, e, f_end):
    """frames after the clip where track b's step is far above its own recent speed (reported, not shown)"""
    g = d7[(d7.track_id == b) & d7.frame.between(e + 1, f_end)].sort_values("frame")
    st = np.hypot(np.diff(g.x), np.diff(g.y))
    return [dict(frame=int(f), step_px=round(float(s), 1), stage=str(m)) for f, s, m in
            zip(g.frame.values[1:], st, g.match_stage.values[1:]) if s > 15]


def detect_split():
    d6 = R.load_points("t4")
    d7f = v7_full()
    d7 = R.load_points(RUN)
    ids = {}
    for t6 in DS_V6:
        ids[t6] = match_v6_track(d6, d7, t6, *DS_WIN)
        assert ids[t6][1] >= 0.95 and ids[t6][2] < 0.5, ids
    a, b = ids[DS_V6[0]][0], ids[DS_V6[1]][0]
    s, e = ds_merge_window(d7, a, b, *DS_WIN)
    T = R.Tracks(d7)
    frames, meta, box = DS.render(a=a, b=b, s=s, e=e, pre=DS_PRE, post=DS_POST, T=T)
    chk = ds_verify(meta, d6, d7, a, b, s, e)
    pre = meta[meta.frame < s]
    mid = meta[(meta.frame >= s) & (meta.frame <= e)]
    ps = d7[d7.match_stage == "pos_split"]
    bs = d7f[d7f.match_stage == "pos_split"].blob_source.value_counts()
    fx = {
        "run": "V7 r5_final_strong (online pass r5_v4)",
        "detector_threshold": f"{DS.CONTRAST:g} x gray >= {DS.THRESH} (gray >= {DS.THRESH / DS.CONTRAST:g} of 255), "
                              f"component >= {DS.MIN_AREA} px, {DS.CONN}-connectivity",
        "v7_points": int(len(d7)),
        "v7_pos_split_points": int(len(ps)),
        "v7_pos_split_share_pct": round(100 * len(ps) / len(d7), 1),
        "v7_frames_with_pos_split": int(ps.frame.nunique()),
        "v7_tracks_with_pos_split": int(ps.track_id.nunique()),
        "v7_pos_split_blob_source": {k: int(v) for k, v in bs.items()},
        "event_v6_tracks": list(DS_V6),
        "event_v7_tracks": [a, b],
        "event_v7_match_share_maxdist": {str(k): v for k, v in ids.items()},
        "event_v7_online_tracks": [int(meta.online_track_a.iloc[0]), int(meta.online_track_b.iloc[0])],
        "event_merge_frames": [s, e],
        "event_merge_seconds": [round(s / R.FPS_VIDEO, 1), round(e / R.FPS_VIDEO, 1)],
        "event_frames_shown": [int(meta.frame.min()), int(meta.frame.max())],
        "event_merged_blob_area_px": [int(mid.blob_area_a.min()), int(mid.blob_area_a.max())],
        "event_single_blob_area_px_before": [int(pre[["blob_area_a", "blob_area_b"]].stack().min()),
                                             int(pre[["blob_area_a", "blob_area_b"]].stack().max())],
        "event_split_point_separation_px": [chk["min_split_separation_px"], chk["max_split_separation_px"]],
        "event_velocity_x_px_per_frame_6_frames_before_after": {str(a): chk["vel"]["x_a"], str(b): chk["vel"]["x_b"]},
        "event_same_stages_as_v6_merge_pm2": True,
        "event_max_position_diff_vs_v6_px_merge_pm2": chk["max_position_diff_vs_v6_px"],
        "event_after_clip_large_steps": ds_post_hiccup(d7, b, e, DS_WIN[1]),
        "box": list(box),
    }
    meta.to_csv(DATA / "detect_split_v7_event.csv", index=False)
    seq = []
    for img, f in zip(frames, meta.frame):
        seq.append(img)
        if s - DS.SLOW_PAD <= f <= e + DS.SLOW_PAD:
            seq.append(img)
    fl = list(meta.frame)
    fx["asset"] = outputs("detect_split", seq, frames[fl.index(DS_POSTER)], [frames[fl.index(f)] for f in DS_SHEET])
    fx["asset"]["seq_frames"] = len(seq)
    save_json(fx, "detect_split_v7_facts.json")
    print(json.dumps(fx, indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- association

ONLINE_STAGES_EXCLUDE = ("reverse_track", "offline_dim_bridge")


def as_event_table(cfg, det):
    d6 = R.load_points("t4")
    d7 = R.load_points(RUN)
    tid7, share, dmax = match_v6_track(d6, d7, AS.TID, AS.F0, AS.F1, skip_stages=())
    assert tid7 == AS.TID and share == 1.0 and dmax == 0.0
    g = d7[(d7.track_id == AS.TID) & d7.frame.between(AS.F0 - 1, AS.F1)].sort_values("frame").reset_index(drop=True)
    g6 = d6[(d6.track_id == AS.TID) & d6.frame.between(AS.F0 - 1, AS.F1)].sort_values("frame").reset_index(drop=True)
    assert len(g) == len(g6) and np.allclose(g.x, g6.x) and np.allclose(g.y, g6.y)
    assert (g.match_stage.values == g6.match_stage.values).all()
    assert np.allclose(g.local_detection_median_intensity, g6.local_detection_median_intensity)
    assert (g.original_track_id == AS.TID).all() and (g.online_track_id == AS.TID).all()
    assert (np.diff(g.frame) == 1).all()
    on = d7[(d7.track_id == AS.TID) & (d7.online_track_id == AS.TID) & ~d7.match_stage.isin(ONLINE_STAGES_EXCLUDE)]
    on = on[on.frame <= AS.F1]
    assert (np.diff(on[on.frame >= AS.F0 - 10].frame.values) == 1).all()
    g = g.merge(AS.ema_prediction(on), on="frame", how="left")
    prev_b = g.local_detection_median_intensity.shift(1)
    gate_full = float(det["post_median_min_median_intensity"])
    g["local_gate"] = np.maximum(cfg["cont_floor"], np.minimum(gate_full, cfg["cont_ratio"] * prev_b))
    g["group"] = g.match_stage.map(AS.stage_group)
    g = g[g.frame >= AS.F0].reset_index(drop=True)
    loc = g[g.group == "local"]
    assert (loc.local_detection_median_intensity >= loc.local_gate - 1e-9).all()
    assert (loc.local_detection_median_intensity < gate_full).all()
    return g, gate_full


def association():
    cfg, det, r5 = v7_online_cfg()
    ev, gate_full = as_event_table(cfg, det)
    with run_as(AS, RUN):
        fx, half = AS.facts(cfg, det, ev, gate_full)
    fx = {"run": "V7 r5_final_strong (online pass r5_v4)", **fx,
          "v7_r5_online_switches_relevant": r5,
          "event_identical_to_v6": True}
    T = R.Tracks(R.load_points(RUN))
    frames = [R.stack(AS.render_main(f, ev, T, half), AS.render_strip(f, ev, gate_full), gap=0)
              for f in range(AS.F0, AS.F1 + 1)]
    ev[["frame", "x", "y", "match_stage", "group", "local_detection_median_intensity", "local_detection_area",
        "local_gate", "pred_x", "pred_y", "original_track_id", "online_track_id"]].to_csv(
        DATA / "association_v7_event.csv", index=False)
    fx["asset"] = outputs("association", frames, frames[AS.POSTER_F - AS.F0], frames, sheet_n=8)
    save_json(fx, "association_v7_facts.json")
    print(json.dumps(fx, indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- rescue

RS_V6 = (RS.A, RS.B)
RS_PRE = (1300, 1313)
RS_SLOW = {1313: 2, 1314: 2, 1315: 2, 1316: 2, 1317: 5, 1318: 2}
RS_PULSE = (1317,)


def rs_build_gaps(T, bk_event_cost):
    """missing stretches of the focus tracks inside the clip. coast_reacquire gaps: anchor = last clean point
    (local detection, not pos_split, match_cost <= bk_event_cost, as tracker_core sets _coast), constant
    velocity = median clean pre-contact step (the V6 clip's approximation of the coast velocity)."""
    gaps = {}
    for t in (RS.A, RS.B):
        g = T.by_track[t]
        fr = g.loc[RS.F0:RS.F1].index.values
        for f_prev, f_next in zip(fr[:-1], fr[1:]):
            if f_next - f_prev <= 1:
                continue
            stage = g.loc[f_next].match_stage
            pred = {}
            if stage == "coast_reacquire":
                clean = g.loc[:f_prev]
                clean = clean[(clean.point_type == "local_detection")
                              & ~clean.match_stage.astype(str).str.startswith("pos_split")
                              & (clean.match_cost <= bk_event_cost)]
                anchor_f = int(clean.index.max())
                vx, vy = RS.clean_velocity(g, anchor_f)
                ax, ay = g.loc[anchor_f].x, g.loc[anchor_f].y
                for f in range(f_prev + 1, f_next + 1):
                    pred[f] = (ax + vx * (f - anchor_f), ay + vy * (f - anchor_f))
                start = (ax, ay)
            else:
                anchor_f, vx, vy = int(f_prev), None, None
                start = (g.loc[f_prev].x, g.loc[f_prev].y)
            gaps[(t, int(f_prev), int(f_next))] = dict(stage=stage, start=start, pred=pred, anchor_f=anchor_f,
                                                       v=(vx, vy))
    return gaps


def rs_merged(T, d6, f):
    """is the dim cell inside the bright cell's threshold blob? (V7 point of B, else V6's point of the dim cell)"""
    lab, _ = DS.components(R.load_chunk(f))
    pa = T.by_track[RS.A].loc[f] if f in T.by_track[RS.A].index else None
    gb = T.by_track[RS.B]
    if f in gb.index:
        pb, src = gb.loc[f], "v7"
    else:
        q = d6[(d6.track_id == RS_V6[1]) & (d6.frame == f)]
        pb, src = (q.iloc[0], "v6") if len(q) else (None, None)
    if pa is None or pb is None:
        return None, src
    la, lb = DS.label_at(lab, pa.x, pa.y), DS.label_at(lab, pb.x, pb.y)
    return bool(la > 0 and la == lb), src


def rs_verify(T, d6, d7f, gaps, cfg):
    A, B, F0, F1 = RS.A, RS.B, RS.F0, RS.F1
    ga, gb = T.by_track[A].loc[F0:F1], T.by_track[B].loc[F0:F1]
    assert list(ga.index) == list(range(F0, F1 + 1))
    assert set(ga[ga.match_stage == "pos_split"].index) == {1314, 1315}
    assert set(range(F0, F1 + 1)) - set(gb.index) == {1314, 1315, 1316}
    assert gb.loc[1317].match_stage == "coast_reacquire"
    assert not ga.match_stage.isin(RESCUE).any() and (gb.match_stage.isin(RESCUE)).sum() == 1
    (key, G), = [(k, v) for k, v in gaps.items() if v["stage"] == "coast_reacquire"]
    assert key == (B, 1313, 1317) and G["anchor_f"] == 1313
    dt = 1317 - G["anchor_f"]
    rc = min(40.0 if cfg["clean_state_anchor"] else 36.0, cfg["search_base_radius"] + 3.2 * dt)
    px, py = G["pred"][1317]
    miss = float(np.hypot(gb.loc[1317].x - px, gb.loc[1317].y - py))
    assert miss <= rc
    wide = d7f[d7f.track_id.isin([A, B]) & d7f.frame.between(1290, 1340)]
    assert (wide.groupby("track_id").online_track_id.nunique() == 1).all()
    assert (wide.groupby("track_id").original_track_id.nunique() == 1).all()
    dirs = {}
    for t in (A, B):
        g = T.by_track[t]
        pre, post = g.loc[1308:1313], g.loc[1317:F1]
        v0 = np.array([np.polyfit(pre.index, pre.x, 1)[0], np.polyfit(pre.index, pre.y, 1)[0]])
        v1 = np.array([np.polyfit(post.index, post.x, 1)[0], np.polyfit(post.index, post.y, 1)[0]])
        cos = float(v0 @ v1 / np.linalg.norm(v0) / np.linalg.norm(v1))
        assert cos > 0.7
        dirs[str(t)] = dict(pre=[round(float(v), 1) for v in v0], post=[round(float(v), 1) for v in v1],
                            cos=round(cos, 2))
    agree = {}
    for t6, t7 in zip(RS_V6, (A, B)):
        p6 = d6[(d6.track_id == t6) & d6.frame.between(1317, F1)].set_index("frame")
        p7 = T.by_track[t7].loc[1317:F1]
        assert list(p6.index) == list(p7.index)
        agree[f"{t6}->{t7}"] = round(float(np.hypot(p6.x - p7.x, p6.y - p7.y).max()), 3)
        assert agree[f"{t6}->{t7}"] < 0.01
    merged = {f: rs_merged(T, d6, f) for f in range(1311, 1319)}
    assert merged[1313][0] is False and all(merged[f][0] for f in (1314, 1315))
    return dict(coast_anchor_frame=G["anchor_f"], coast_velocity_px_per_frame=[round(v, 2) for v in G["v"]],
                coast_search_radius_px=round(rc, 1), reacquire_offset_from_prediction_px=round(miss, 1),
                reacquire_match_cost=round(float(gb.loc[1317].match_cost), 3),
                anchor_match_cost=round(float(T.by_track[B].loc[1313].match_cost), 3),
                directions=dirs, post_contact_positions_vs_v6_max_px=agree,
                dim_cell_in_bright_blob={str(f): v for f, v in merged.items()})


def rs_counts(d7, d6):
    rows = []
    for run, d in (("V7 r5_final_strong", d7), ("V6 t4_reversal", d6)):
        for st in RESCUE:
            sub = d[d.match_stage == st].sort_values(["track_id", "frame"])
            runs = int(((sub.track_id != sub.track_id.shift()) | (sub.frame.diff() != 1)).sum())
            rows.append(dict(stage=st, run=run, points=len(sub), events=runs, tracks=int(sub.track_id.nunique()),
                             share_of_points_pct=round(100 * len(sub) / len(d), 3)))
    out = pd.DataFrame(rows)
    out.to_csv(DATA / "rescue_v7_counts.csv", index=False)
    return out


def rs_check_sheet(T, gaps):
    check_box = (880, 270, 420, 230)
    col = {RS.A: R.C["violet"], RS.B: R.C["blue"]}
    tiles = []
    for f in range(1311, 1331):
        img, s = R.frame_view(f, check_box, 520)
        M = R.Mapper(check_box, s)
        for row in R.in_box(T.at(f), check_box, margin=10).itertuples():
            c = R.C["cyan"] if row.match_stage in RESCUE else col.get(row.track_id, R.C["gray"])
            R.ring(img, M(row.x, row.y), 14, c, 2)
            R.text(img, (M(row.x, row.y)[0] + 14, M(row.x, row.y)[1] - 14), f"{row.track_id}", color=c, size=16,
                   anchor="ls")
        for (tt, fa, fb), G in gaps.items():
            if f in G["pred"] and f < fb:
                RS.dashed_ring(img, M(*G["pred"][f]), 14, R.C["cyan"], 2)
        R.text(img, (8, 8), f"{f}", size=18, bg=R.C["panel"])
        tiles.append(img)
    R.write_png(np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]),
                R.QA_DIR / "rescue_v7_check.png")


def rescue():
    cfg, det, r5 = v7_online_cfg()
    d6 = R.load_points("t4")
    d7f = v7_full()
    d7 = R.load_points(RUN)
    ids = {t6: match_v6_track(d6, d7, t6, *RS_PRE) for t6 in RS_V6}
    assert all(v[1] == 1.0 and v[2] < 0.01 for v in ids.values()), ids
    RS.A, RS.B = ids[RS_V6[0]][0], ids[RS_V6[1]][0]
    RS.COL = {RS.A: R.C["violet"], RS.B: R.C["blue"]}
    T = R.Tracks(d7f[["frame", "track_id", "x", "y", "match_stage", "match_cost", "point_type", "original_track_id",
                      "online_track_id"]].sort_values(["track_id", "frame"]).reset_index(drop=True))
    gaps = rs_build_gaps(T, cfg["bk_event_cost"])
    chk = rs_verify(T, d6, d7f, gaps, cfg)
    counts = rs_counts(d7, d6)
    ev = d7f[d7f.track_id.isin([RS.A, RS.B]) & d7f.frame.between(RS.F0, RS.F1)].sort_values(["track_id", "frame"])
    ev.to_csv(DATA / "rescue_v7_event_points.csv", index=False)
    order = []
    for f in range(RS.F0, RS.F1 + 1):
        order += [f] * RS_SLOW.get(f, 1)
    cache, frames, seen = {}, [], {}
    for f in order:
        k = seen.get(f, 0)
        seen[f] = k + 1
        key = (f, k if f in RS_PULSE else 0)
        if key not in cache:
            cache[key] = RS.render(T, gaps, f, k=key[1])
        frames.append(cache[key])
    poster = RS.render(T, gaps, RS.F1, tags=False)
    fx = {"run": "V7 r5_final_strong (online pass r5_v4)",
          "v6_tracks": list(RS_V6), "v7_tracks": [RS.A, RS.B],
          "v7_match_share_dist": {str(k): v for k, v in ids.items()},
          "v7_online_tracks_in_clip": [int(T.by_track[t].loc[RS.F0:RS.F1].online_track_id.iloc[0]) for t in (RS.A, RS.B)],
          "frames_shown": [RS.F0, RS.F1],
          "bright_cell": dict(track=RS.A, pos_split_frames=[1314, 1315], gap_frames=[]),
          "dim_cell": dict(track=RS.B, gap_frames=[1314, 1316], coast_reacquire_frame=1317),
          "v6_behaviour": "587 pos_split 1314, lost 1315, coast_reacquire 1316; 544 pos_split 1314-1315, lost 1316, "
                          "rsplit_dim_continuation 1317",
          **chk,
          "counts": counts.to_dict(orient="records")}
    fx["asset"] = outputs("rescue", frames, poster, frames, mp4_tail=[frames[-1]] * 10, sheet_n=12)
    rs_check_sheet(T, gaps)
    save_json(fx, "rescue_v7_facts.json")
    print(json.dumps(fx, indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- stats

def stage_stats(d, gate_full):
    n = len(d)
    vc = d.match_stage.value_counts()
    dyn = d[d.match_stage == "dynamic_continuation"]
    ps = d[d.match_stage == "pos_split"]
    out = {"points": int(n), "tracks": int(d.track_id.nunique()),
           "pos_split_points": int(len(ps)), "pos_split_share_pct": round(100 * len(ps) / n, 2),
           "pos_split_frames": int(ps.frame.nunique()),
           "dynamic_continuation_points": int(len(dyn)),
           "dynamic_continuation_share_pct": round(100 * len(dyn) / n, 2),
           "dynamic_continuation_below_full_gate_pct": round(
               100 * float((dyn.local_detection_median_intensity < gate_full).mean()), 1),
           "local_group_share_pct": round(100 * float(d.match_stage.map(AS.stage_group).eq("local").mean()), 2),
           "rescue": {}}
    for st in RESCUE:
        sub = d[d.match_stage == st].sort_values(["track_id", "frame"])
        out["rescue"][st] = dict(points=int(len(sub)),
                                 events=int(((sub.track_id != sub.track_id.shift()) | (sub.frame.diff() != 1)).sum()),
                                 tracks=int(sub.track_id.nunique()))
    out["stage_counts"] = {k: int(v) for k, v in vc.items()}
    out["stage_share_pct"] = {k: round(100 * v / n, 2) for k, v in vc.items()}
    return out


def stats():
    cfg, det, r5 = v7_online_cfg()
    gate = float(det["post_median_min_median_intensity"])
    d7 = R.load_points(RUN)
    on7 = d7[~d7.match_stage.isin(ONLINE_STAGES_EXCLUDE)]
    out = {"full_frame_gate_median_intensity_x2": gate,
           "v7": stage_stats(d7, gate),
           "v7_online_stages_only": stage_stats(on7, gate),
           "v6": stage_stats(R.load_points("t4"), gate),
           "v7_r5_online_switches_relevant": r5}
    save_json(out, "online_modules_v7_stats.json")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    todo = sys.argv[1:] or ["detect_split", "association", "rescue", "stats"]
    for job in todo:
        {"detect_split": detect_split, "association": association, "rescue": rescue, "stats": stats}[job]()
