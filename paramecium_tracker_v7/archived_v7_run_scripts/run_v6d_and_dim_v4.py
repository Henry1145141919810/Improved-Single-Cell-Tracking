"""Layer 1 of the archived V7 run (step 2 of 3), strict and strong branches.

Reads the finished online + reverse run (V7_ONLINE_RUN), re-cleans ghost track ends with the HMM ghost model
(contact evidence from overlap_split_log.csv, healthy-tail guard), stitches with the soft global stitch, and
tries a first dim-gap rescue. Writes <V7_OUT>/dim_rescue_v4/{F1_v6d_strict,F2_v6d_strong}/.

Paths come from environment variables; see README.md in this folder.
"""
import json
import os
import math
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

REPO = Path(os.environ.get("V7_CODE_DIR", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from frame_index import frame_paths  # noqa: E402
from ghost_cluster import (  # noqa: E402
    ClusterGhostConfig, GhostModel, _compute_visual_cues, _track_visual_windows, _viterbi_2state, cluster_trim,
)
from ghost_trim import ContactEvidence  # noqa: E402
from mainline_stitch import stitch_confirmed  # noqa: E402
from metrics import jump_attribution, own_speed_jumps, summarize  # noqa: E402
from stitching import StitchConfig, WallModel, _soft_dir_loss  # noqa: E402
from tracker_core import export_tables  # noqa: E402

R5V4 = Path(os.environ.get("V7_ONLINE_RUN", "runs/r5_v4"))
OUT_ROOT = Path(os.environ.get("V7_OUT", "runs/archived_v7")) / "dim_rescue_v4"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
FRAMES_DIR = Path(os.environ.get("TRACK_FRAMES", REPO / "data" / "frames" / "chunk_only"))
ROI_DIR = FRAMES_DIR / "_roi_cropped"
CACHE_DIR = Path(os.environ.get("V7_FRAME_CACHE", OUT_ROOT / "frame_cache"))


def make_diff_reader(paths):
    def read_fn(fi):
        fi = int(fi)
        if not (0 <= fi < len(paths)):
            return None
        p = paths[fi]
        npy = CACHE_DIR / f"{p.stem}.npy"
        return np.load(str(npy)) if npy.exists() else cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return read_fn


def local_dim_candidates(enh, roi, cx, cy, R, occ_xy, L, smooth_thr=4.2, min_area=10):
    """Whole-component occupied-track exclusion (V03 root fix!):
    Computes smooth dim components FIRST, then rejects ANY entire connected component that contains
    or lies within 1.5*L of an already-confirmed other track (plus rejects centroids within 2.2*L)."""
    H, W = enh.shape
    rad = int(math.ceil(R)) + 10
    x0, x1 = max(0, int(round(cx)) - rad), min(W, int(round(cx)) + rad + 1)
    y0, y1 = max(0, int(round(cy)) - rad), min(H, int(round(cy)) + rad + 1)
    if x1 - x0 < 9 or y1 - y0 < 9:
        return []
    crop = enh[y0:y1, x0:x1].astype(np.float32)
    roi_c = roi[y0:y1, x0:x1] > 0
    bg_vals = crop[roi_c]
    bg = float(np.median(bg_vals)) if bg_vals.size > 20 else 0.0
    sm = cv2.GaussianBlur(crop - bg, (0, 0), 1.0)
    mask = roi_c & (sm >= smooth_thr)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return []

    # Mark EVERY connected component touched by any already-confirmed other track!
    ch, cw = mask.shape
    banned = set()
    if occ_xy:
        touch_r = int(round(1.5 * L))
        for ox, oy in occ_xy:
            lx, ly = int(round(ox)) - x0, int(round(oy)) - y0
            if -touch_r <= lx < cw + touch_r and -touch_r <= ly < ch + touch_r:
                xa, xb = max(0, lx - touch_r), min(cw, lx + touch_r + 1)
                ya, yb = max(0, ly - touch_r), min(ch, ly + touch_r + 1)
                lbls = np.unique(lab[ya:yb, xa:xb])
                for lb in lbls:
                    if lb > 0:
                        banned.add(int(lb))

    cands = []
    min_occ_d = 2.2 * L
    for i in range(1, n):
        if i in banned:
            continue
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > 420:
            continue
        bx0, by0, bw, bh = stats[i, :4]
        sub_m = (lab[by0:by0 + bh, bx0:bx0 + bw] == i)
        sub_w = np.maximum(0.0, sm[by0:by0 + bh, bx0:bx0 + bw]) * sub_m
        wsum = float(sub_w.sum())
        if wsum <= 1e-6:
            continue
        ys, xs = np.mgrid[by0:by0 + bh, bx0:bx0 + bw]
        gx = x0 + float((xs * sub_w).sum() / wsum)
        gy = y0 + float((ys * sub_w).sum() / wsum)
        d_c = math.hypot(gx - cx, gy - cy)
        if d_c > R:
            continue
        if occ_xy and any(math.hypot(gx - ox, gy - oy) < min_occ_d for ox, oy in occ_xy):
            continue
        raw_vals = crop[by0:by0 + bh, bx0:bx0 + bw][sub_m]
        sm_vals = sm[by0:by0 + bh, bx0:bx0 + bw][sub_m]
        cands.append((gx, gy, area, float(np.median(raw_vals)), float(sm_vals.max()), d_c))
    return cands


class SweepState:
    def __init__(self, label, pts, strong_mode, total_frames):
        self.label = label
        self.pts = pts
        self.strong_mode = strong_mode
        real = pts[pts.point_type == "local_detection"].sort_values(["track_id", "frame"]).reset_index(drop=True)
        self.by_tid = {int(t): g.sort_values("frame").reset_index(drop=True) for t, g in real.groupby("track_id", sort=False)}
        self.by_frame = defaultdict(list)
        for r in real.itertuples(index=False):
            self.by_frame[int(r.frame)].append((int(r.track_id), float(r.x), float(r.y)))
        self.ends, self.starts = {}, {}
        for tid, g in self.by_tid.items():
            sf, ef = int(g.frame.iloc[0]), int(g.frame.iloc[-1])
            if ef < total_frames - 10:
                k = min(5, len(g))
                df = max(1, int(g.frame.iloc[-1] - g.frame.iloc[-k]))
                vx = float(g.x.iloc[-1] - g.x.iloc[-k]) / df
                vy = float(g.y.iloc[-1] - g.y.iloc[-k]) / df
                self.ends[tid] = dict(tid=tid, f=ef, x=float(g.x.iloc[-1]), y=float(g.y.iloc[-1]),
                                      vx=vx, vy=vy, n=len(g))
            if sf > 10:
                k = min(5, len(g))
                df = max(1, int(g.frame.iloc[k - 1] - g.frame.iloc[0]))
                vx = float(g.x.iloc[k - 1] - g.x.iloc[0]) / df
                vy = float(g.y.iloc[k - 1] - g.y.iloc[0]) / df
                self.starts[tid] = dict(tid=tid, f=sf, x=float(g.x.iloc[0]), y=float(g.y.iloc[0]),
                                        vx=vx, vy=vy, n=len(g),
                                        head_pts=[(int(r.frame), float(r.x), float(r.y)) for r in g.head(6).itertuples(index=False)])
        self.starts_by_f = defaultdict(list)
        for tid, s in self.starts.items():
            for hf, hx, hy in s["head_pts"]:
                self.starts_by_f[hf].append((tid, hx, hy))
        self.ends_by_f = defaultdict(list)
        for tid, e in self.ends.items():
            for r in self.by_tid[tid].tail(6).itertuples(index=False):
                self.ends_by_f[int(r.frame)].append((tid, float(r.x), float(r.y)))
        self.fwd_hits, self.fwd_trajs = [], {}
        self.bwd_hits, self.bwd_trajs = [], {}


def shared_walk_sweeps(states, roi, wall, read_diff, L, v0, total_frames,
                       max_walk=155, max_missed=12, smooth_thr=4.2):
    for direction in (+1, -1):
        frame_iter = range(0, total_frames) if direction == 1 else range(total_frames - 1, -1, -1)
        runners = []
        for st in states:
            seed_map = st.ends if direction == 1 else st.starts
            tgt_by_f = st.starts_by_f if direction == 1 else st.ends_by_f
            tgt_meta = st.starts if direction == 1 else st.ends
            spawn_at = defaultdict(list)
            for info in seed_map.values():
                spawn_at[info["f"]].append(info)
            hits_out = st.fwd_hits if direction == 1 else st.bwd_hits
            trajs_out = st.fwd_trajs if direction == 1 else st.bwd_trajs
            runners.append((st, tgt_by_f, tgt_meta, spawn_at, [], hits_out, trajs_out))

        for f in frame_iter:
            any_active = any(len(r[4]) > 0 for r in runners)
            enh = None
            if any_active:
                raw = read_diff(f)
                enh = np.clip(raw.astype(np.int16) * 2, 0, 255).astype(np.uint8)
            for st, tgt_by_f, tgt_meta, spawn_at, active, hits_out, trajs_out in runners:
                if active:
                    occ_all = st.by_frame.get(f, [])
                    tgt_here = tgt_by_f.get(f, [])
                    next_active = []
                    for w in active:
                        steps = abs(f - w["f0"])
                        if steps > max_walk:
                            continue
                        damp = 0.85 ** w["missed"]
                        px = w["x"] + direction * w["vx"] * damp
                        py = w["y"] + direction * w["vy"] * damp
                        sp = math.hypot(w["vx"], w["vy"])
                        R = min(4.5 * L, max(2.4 * L, 1.5 * sp + 1.8 * L) + 0.5 * L * w["missed"])
                        df_last = abs(f - w["last_f"])
                        max_step = min(22.0 * df_last, max(2.8 * L, 1.8 * max(sp, 0.55 * v0) * df_last + 1.2 * L))

                        # Check direct meeting with dangling target (+ endpoint direction check!)
                        hit_tgt = None
                        best_hd = 1e9
                        for t_tid, tx, ty in tgt_here:
                            if t_tid == w["tid"]:
                                continue
                            d_step = math.hypot(tx - w["x"], ty - w["y"])
                            d_pred = math.hypot(tx - px, ty - py)
                            if d_step > max_step or min(d_pred, d_step) > 2.0 * L:
                                continue
                            if wall.phi is not None and wall.crossing_depth(w["x"], w["y"], tx, ty) > 2.0:
                                continue
                            # Endpoint velocity direction consistency (V03 fix!)
                            tm = tgt_meta.get(t_tid)
                            if tm is not None:
                                if direction == 1:
                                    # forward walker (ev = w.v) -> target start (sv = tm.v)
                                    _, rev_p = _soft_dir_loss(w["vx"], w["vy"], tm["vx"], tm["vy"],
                                                              tx - w["x"], ty - w["y"], v0, L,
                                                              max(3, len(w["pts"]) + 2), tm["n"], wall_mode=False)
                                else:
                                    # backward walker arrived at source end: source end (ev = tm.v) -> walker (sv = w.v)
                                    _, rev_p = _soft_dir_loss(tm["vx"], tm["vy"], w["vx"], w["vy"],
                                                              w["x"] - tx, w["y"] - ty, v0, L,
                                                              tm["n"], max(3, len(w["pts"]) + 2), wall_mode=False)
                                if rev_p > 0.25:
                                    continue
                            if min(d_pred, d_step) < best_hd:
                                best_hd = min(d_pred, d_step)
                                hit_tgt = (t_tid, tx, ty, d_step)
                        if hit_tgt is not None:
                            t_tid, tx, ty, d_step = hit_tgt
                            s_id, d_id = (w["tid"], t_tid) if direction == 1 else (t_tid, w["tid"])
                            hits_out.append(dict(
                                src=s_id, tgt=d_id, via="fwd" if direction == 1 else "bwd",
                                meet_f=f, hit_dist=d_step, pts=list(w["pts"]),
                            ))
                            continue

                        occ_xy = [(ox, oy) for otid, ox, oy in occ_all
                                  if otid != w["tid"] and abs(ox - px) < R + 30 and abs(oy - py) < R + 30]
                        cands = local_dim_candidates(enh, roi, px, py, R, occ_xy, L, smooth_thr=smooth_thr, min_area=10)
                        if sp > 1.5:
                            cands_s = local_dim_candidates(enh, roi, w["x"], w["y"], min(R, 2.8 * L), occ_xy, L, smooth_thr=smooth_thr, min_area=10)
                            for cs in cands_s:
                                if all(math.hypot(cs[0] - c[0], cs[1] - c[1]) > 4.0 for c in cands):
                                    cands.append(cs)

                        best_c = None
                        best_sc = 1e9
                        for gx, gy, area, med_int, peak, _ in cands:
                            step_d = math.hypot(gx - w["x"], gy - w["y"])
                            if step_d > max_step:
                                continue
                            if wall.phi is not None and wall.crossing_depth(w["x"], w["y"], gx, gy) > 2.0:
                                continue
                            dp = math.hypot(gx - px, gy - py)
                            sc = min(dp, step_d + 0.4 * L) / max(L, 1.0) - 0.04 * min(peak, 20.0)
                            if sc < best_sc:
                                best_sc = sc
                                best_c = (gx, gy, area, med_int, peak)

                        if best_c is not None:
                            gx, gy, area, med_int, peak = best_c
                            new_vx = (gx - w["x"]) / max(1, df_last) * direction
                            new_vy = (gy - w["y"]) / max(1, df_last) * direction
                            w["vx"] = 0.55 * w["vx"] + 0.45 * new_vx
                            w["vy"] = 0.55 * w["vy"] + 0.45 * new_vy
                            w["x"], w["y"] = gx, gy
                            w["last_f"] = f
                            w["missed"] = 0
                            w["pts"].append((f, gx, gy, area, peak, med_int))
                            trajs_out[w["tid"]][f] = (gx, gy, area, peak, med_int, w["vx"], w["vy"])
                            next_active.append(w)
                        else:
                            w["missed"] += 1
                            if w["missed"] <= max_missed:
                                w["x"], w["y"] = px, py
                                next_active.append(w)
                    active[:] = next_active

                for info in spawn_at.get(f, []):
                    trajs_out[info["tid"]] = {}
                    active.append(dict(
                        tid=info["tid"], f0=f, last_f=f, x=info["x"], y=info["y"],
                        vx=info["vx"], vy=info["vy"], missed=0, pts=[],
                    ))


def finalize_variant(st: SweepState, wall, gm, read_diff, L, v0, total_frames, max_walk=155, max_missed=12):
    bwd_by_f = defaultdict(list)
    for t_tid, mp in st.bwd_trajs.items():
        for fi, vals in mp.items():
            bwd_by_f[fi].append((t_tid, vals[0], vals[1], vals[5], vals[6]))

    shared_frames = defaultdict(list)
    for s_tid, mp in st.fwd_trajs.items():
        for fi, (fx, fy, fa, fpk, fmi, fvx, fvy) in mp.items():
            for t_tid, bx, by, bvx, bvy in bwd_by_f.get(fi, []):
                if t_tid == s_tid or st.starts[t_tid]["f"] <= st.ends[s_tid]["f"]:
                    continue
                d = math.hypot(fx - bx, fy - by)
                if d <= 1.5 * L:
                    fsp, bsp = math.hypot(fvx, fvy), math.hypot(bvx, bvy)
                    cos_v = (fvx * bvx + fvy * bvy) / (fsp * bsp) if (fsp > 1.5 and bsp > 1.5) else 1.0
                    if cos_v >= -0.2:
                        shared_frames[(s_tid, t_tid)].append((fi, d, cos_v))

    mid_props = []
    for (s_tid, t_tid), hits in shared_frames.items():
        ef, sf = st.ends[s_tid]["f"], st.starts[t_tid]["f"]
        gap = sf - ef
        if gap >= 30:
            min_lock = max(3, int(round(0.10 * gap)))
        elif gap >= 8:
            min_lock = 3
        elif gap >= 4:
            min_lock = 2
        else:
            min_lock = 1
        if len(hits) < min_lock:
            continue
        hits.sort(key=lambda z: z[0])
        mid_f, mid_d, _ = hits[len(hits) // 2]
        f_pts = [(ff, *vv[:5]) for ff, vv in sorted(st.fwd_trajs[s_tid].items()) if ef < ff <= mid_f]
        b_pts = [(ff, *vv[:5]) for ff, vv in sorted(st.bwd_trajs[t_tid].items()) if mid_f < ff < sf]
        mid_props.append(dict(
            src=s_tid, tgt=t_tid, via="mid_lock",
            meet_f=mid_f, lock_frames=len(hits), hit_dist=mid_d,
            pts=f_pts + b_pts,
        ))

    raw_props = []
    for p in st.fwd_hits + st.bwd_hits + mid_props:
        s_tid, t_tid = p["src"], p["tgt"]
        if s_tid not in st.ends or t_tid not in st.starts:
            continue
        gs, gt = st.by_tid[s_tid], st.by_tid[t_tid]
        ef, sf = st.ends[s_tid]["f"], st.starts[t_tid]["f"]
        src_cut, tgt_cut = ef, sf
        if p["via"] == "fwd" and p["meet_f"] > sf:
            tgt_cut = int(p["meet_f"])
        elif p["via"] == "bwd" and p["meet_f"] < ef:
            src_cut = int(p["meet_f"])
        gs_c = gs[gs.frame <= src_cut]
        gt_c = gt[gt.frame >= tgt_cut]
        if len(gs_c) < 2 or len(gt_c) < 2:
            continue
        src_cut = int(gs_c.frame.iloc[-1])
        tgt_cut = int(gt_c.frame.iloc[0])
        gap = tgt_cut - src_cut
        if gap <= 0 or gap > max_walk:
            continue
        bpts = sorted([pt for pt in p["pts"] if src_cut < pt[0] < tgt_cut], key=lambda z: z[0])
        ex, ey = float(gs_c.x.iloc[-1]), float(gs_c.y.iloc[-1])
        sx, sy = float(gt_c.x.iloc[0]), float(gt_c.y.iloc[0])
        chain_f = [src_cut] + [int(q[0]) for q in bpts] + [tgt_cut]
        chain_x = [ex] + [float(q[1]) for q in bpts] + [sx]
        chain_y = [ey] + [float(q[2]) for q in bpts] + [sy]
        dfs = np.diff(chain_f)
        if np.any(dfs <= 0) or np.any(dfs > max_missed + 1):
            continue
        steps = np.hypot(np.diff(chain_x), np.diff(chain_y))
        sps = steps / dfs
        if float(sps.max()) > 22.0:
            continue
        if wall.phi is not None:
            if any(wall.crossing_depth(chain_x[i], chain_y[i], chain_x[i + 1], chain_y[i + 1]) > 2.0
                   for i in range(len(dfs))):
                continue
        n_obs = len(bpts)
        hit_ratio = n_obs / max(1, gap - 1) if gap > 1 else 1.0
        mean_pk = float(np.mean([q[4] for q in bpts])) if bpts else 10.0
        if gap >= 5 and (n_obs < 3 or hit_ratio < 0.45 or mean_pk < 5.0):
            continue
        net_d = math.hypot(sx - ex, sy - ey)
        path_l = float(steps.sum())
        tort = path_l / max(net_d, 3.0 * L)
        if gap > 60 and tort > 7.5 and path_l > 300.0:
            continue
        detour_pen = 0.06 * max(0.0, tort - 2.5)
        gap_pen = 0.12 * (gap / max_walk)
        base_score = (1.0 - min(1.0, hit_ratio)) + 0.12 * (float(sps.max()) / 22.0) - 0.015 * min(mean_pk, 25.0) + detour_pen + gap_pen
        if p["via"] == "mid_lock":
            base_score -= 0.08 * min(1.0, p.get("lock_frames", 0) / 8.0)
        raw_props.append(dict(
            src=s_tid, tgt=t_tid, via=p["via"], src_cut=src_cut, tgt_cut=tgt_cut,
            gap=gap, n_hits=n_obs, hit_ratio=round(hit_ratio, 2), mean_peak=round(mean_pk, 1),
            lock_frames=p.get("lock_frames", 0), max_sp=round(float(sps.max()), 1),
            net_d=round(net_d, 1), path=round(path_l, 1), tort=round(tort, 2),
            ghost_frac=0.0, mean_llr=0.0,
            score=round(base_score, 3), pts=bpts,
        ))

    best_by_pair = {}
    for p in raw_props:
        key = (p["src"], p["tgt"])
        if key not in best_by_pair or p["score"] < best_by_pair[key]["score"]:
            best_by_pair[key] = p
    props_pre = list(best_by_pair.values())

    props, rejected_log = [], []
    if gm is not None and props_pre:
        W_gm = gm.cfg.window
        logA = np.log(np.maximum(gm.A_tr, 1e-12))
        logPi = np.log(np.maximum(gm.pi0, 1e-12))
        batch_rows = []
        for idx, p in enumerate(props_pre):
            if len(p["pts"]) >= W_gm:
                for q in p["pts"]:
                    batch_rows.append({
                        "frame": int(q[0]), "track_id": idx, "x": float(q[1]), "y": float(q[2]),
                        "local_detection_area": float(q[3]), "local_detection_median_intensity": float(q[5]),
                        "point_type": "local_detection", "match_stage": "offline_dim_bridge",
                    })
        vis_map = {}
        if batch_rows:
            bdf_all = pd.DataFrame(batch_rows)
            pr_all, nc_all = _compute_visual_cues(bdf_all, read_diff, gm.L)
            pr_s = pd.Series(pr_all, index=bdf_all.index)
            nc_s = pd.Series(nc_all, index=bdf_all.index)
            for idx, g in bdf_all.groupby("track_id", sort=True):
                g = g.sort_values("frame")
                V = _track_visual_windows(g, pr_s.loc[g.index].to_numpy(), nc_s.loc[g.index].to_numpy(), W_gm, gm.L)
                if len(V):
                    lr = gm.gmm_real.score_samples(V)
                    lg = gm.gmm_bg.score_samples(V)
                    st_v = _viterbi_2state(lr, lg, logA, logPi)
                    vis_map[int(idx)] = (float(np.mean(st_v == 1)), float(np.mean(lg - lr)))
        for idx, p in enumerate(props_pre):
            gf, llr = vis_map.get(idx, (0.0, -1.0))
            p["ghost_frac"] = round(gf, 2)
            p["mean_llr"] = round(llr, 2)
            if (llr > 0.65) or (gf > 0.70 and llr > 0.10):
                rejected_log.append(p)
                continue
            p["score"] = round(p["score"] + 0.18 * max(0.0, llr), 3)
            props.append(p)
        print(f"  [{st.label}] visual check: {len(props_pre)} candidates -> rejected {len(rejected_log)} ghost-like, kept {len(props)}")
    else:
        props = props_pre

    chosen = []
    if props:
        srcs = sorted({p["src"] for p in props})
        tgts = sorted({p["tgt"] for p in props})
        si = {s: i for i, s in enumerate(srcs)}
        ti = {t: i for i, t in enumerate(tgts)}
        big = 1e6
        M = np.full((len(srcs), len(tgts) + len(srcs)), big)
        for i in range(len(srcs)):
            M[i, len(tgts) + i] = 0.75
        lut = {}
        for p in props:
            r, c = si[p["src"]], ti[p["tgt"]]
            if p["score"] < M[r, c]:
                M[r, c] = p["score"]
                lut[(r, c)] = p
        rr, cc = linear_sum_assignment(M)
        opt_total = float(M[rr, cc].sum())
        for r, c in zip(rr, cc):
            if c < len(tgts) and (r, c) in lut:
                p = lut[(r, c)]
                has_comp = (np.sum(M[r, :len(tgts)] < big) > 1) or (np.sum(M[:, c] < big) > 1)
                margin, is_amb = math.inf, False
                if has_comp:
                    saved = M[r, c]
                    M[r, c] = big
                    ar, ac = linear_sum_assignment(M)
                    alt_total = float(M[ar, ac].sum())
                    M[r, c] = saved
                    if int(ac[r]) < len(tgts) or any(int(v) == c for v in ac):
                        margin = max(0.0, alt_total - opt_total)
                        is_amb = margin < 0.08
                p["margin"] = round(margin, 3) if math.isfinite(margin) else 999.0
                p["is_amb"] = is_amb
                if st.strong_mode or (not is_amb):
                    chosen.append(p)

    prev = {p["tgt"]: p["src"] for p in chosen}
    def root(tid):
        seen = set()
        while tid in prev and tid not in seen:
            seen.add(tid)
            tid = prev[tid]
        return tid

    out_pts = st.pts.copy()
    bridge_rows = []
    for p in chosen:
        s_tid, t_tid = p["src"], p["tgt"]
        out_pts = out_pts[~((out_pts.track_id == s_tid) & (out_pts.frame > p["src_cut"]))]
        out_pts = out_pts[~((out_pts.track_id == t_tid) & (out_pts.frame < p["tgt_cut"]))]
        for ff, gx, gy, area, peak, med_int in p["pts"]:
            bridge_rows.append({
                "frame": int(ff), "track_id": int(s_tid), "x": float(gx), "y": float(gy),
                "local_detection_area": float(area),
                "local_detection_median_intensity": float(med_int),
                "match_stage": "offline_dim_bridge", "match_cost": float(p["score"]),
                "point_type": "local_detection", "original_track_id": int(s_tid),
                "online_track_id": int(s_tid),
            })
    if bridge_rows:
        bdf = pd.DataFrame(bridge_rows)
        for c in out_pts.columns:
            if c not in bdf.columns:
                bdf[c] = np.nan
        bdf = bdf[out_pts.columns]
        out_pts = pd.concat([out_pts, bdf], ignore_index=True)
    out_pts["track_id"] = out_pts["track_id"].map(lambda t: root(int(t)))
    out_pts = out_pts.sort_values(["track_id", "frame"]).drop_duplicates(["track_id", "frame"], keep="first").reset_index(drop=True)

    pts_exp, st_exp = export_tables(out_pts, total_frames, min_points=1)
    summ = summarize(pts_exp, total_frames)
    for pct in (60, 80, 90):
        summ[f"ge_{pct}pct_real"] = int((100 * st_exp.points >= pct * total_frames).sum())
    summ["bridges"] = len(chosen)
    summ["bridge_pts"] = len(bridge_rows)

    pts_exp.to_csv(OUT_ROOT / f"{st.label}_rescued.csv.gz", index=False)
    bmeta = pd.DataFrame([{k: v for k, v in p.items() if k != "pts"} for p in chosen])
    lens = st.pts[st.pts.point_type == "local_detection"].groupby("track_id").size().to_dict()
    if len(bmeta):
        bmeta["n_src"] = bmeta["src"].map(lens)
        bmeta["n_tgt"] = bmeta["tgt"].map(lens)
        bmeta["sum_n"] = bmeta["n_src"] + bmeta["n_tgt"] + bmeta["n_hits"]
    bmeta.to_csv(OUT_ROOT / f"{st.label}_bridges.csv", index=False)
    return summ, bmeta, pts_exp


def main():
    t0 = time.time()
    paths = frame_paths(FRAMES_DIR)
    total_frames = len(paths)
    read_diff = make_diff_reader(paths)
    roi = cv2.imread(str(ROI_DIR / "roi_mask.png"), cv2.IMREAD_GRAYSCALE)
    wall = cv2.imread(str(ROI_DIR / "wall_mask.png"), cv2.IMREAD_GRAYSCALE)
    wall_dt = cv2.distanceTransform(1 - (wall == 255).astype(np.uint8), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours((roi > 0).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    cpts = [c[:, 0, :].astype(np.float64) for c in contours if len(c) > 50]
    roi_phi = (cv2.distanceTransform((roi > 0).astype(np.uint8), cv2.DIST_L2, 5)
               - cv2.distanceTransform((roi == 0).astype(np.uint8), cv2.DIST_L2, 5))
    wall_m = WallModel(wall_dt, cpts, phi=roi_phi)
    scale = json.loads((R5V4 / "scene_scale.json").read_text(encoding="utf-8"))
    L, v0 = float(scale["L"]), float(scale["v0"])

    # Load exact contacts from r5_v4 overlap_split_log.csv (fixes V03 T46 false tail cut!)
    ov_log = pd.read_csv(R5V4 / "overlap_split_log.csv")
    contacts = ContactEvidence(ov_log)

    cfg_json = json.loads((R5V4 / "config_resolved.json").read_text(encoding="utf-8"))
    scfg_raw = cfg_json["spec"]["stitch_cfg"]
    valid_fields = set(StitchConfig.__dataclass_fields__.keys())
    scfg_v4 = replace(StitchConfig(**{k: v for k, v in scfg_raw.items() if k in valid_fields}), body_L=L, speed_v0=v0)
    scfg_strict = replace(scfg_v4, wall_slide_physical=True, speed_scaled_radius=True, soft_stitch=True, strong_stitch=False)
    scfg_strong = replace(scfg_strict, strong_stitch=True)

    final_v4 = pd.read_csv(R5V4 / "all_track_points.csv")
    pre_v4 = final_v4.copy()
    pre_v4["track_id"] = pre_v4["original_track_id"].astype(int)
    pre_v4 = pre_v4.sort_values(["track_id", "frame"]).reset_index(drop=True)
    seeds = pd.read_csv(R5V4 / "reverse_seeds.csv")
    met = pd.read_csv(R5V4 / "reverse_met_tracks.csv")
    ghosts = pd.read_csv(R5V4 / "ghost_segments.csv")
    rp = pd.read_csv(R5V4 / "reverse_points.csv.gz")

    on_pts = pd.read_csv(R5V4 / "online_points.csv.gz")
    on_pts["online_track_id"] = on_pts["track_id"]
    ccfg_v6 = ClusterGhostConfig(
        mode="bg_visual_hmm", tail_only_cut=True, orient=False,
        contact_guard=False, contact_mode="interp",
        trim_end_burr=True, cut_strong_mid_ghost=True,
    )
    gm = GhostModel(ccfg_v6, L, v0).fit(on_pts, contacts=contacts, read_frame=read_diff, roi=roi, total_frames=total_frames)
    on_trim, _, _ = cluster_trim(on_pts, gm, contacts=contacts, read_frame=read_diff)
    surv_p1 = set(zip(on_trim.loc[on_trim.point_type == "local_detection", "online_track_id"].astype(int),
                      on_trim.loc[on_trim.point_type == "local_detection", "frame"].astype(int)))
    pre_clean, g_pre, _ = cluster_trim(pre_v4, gm, contacts=contacts, read_frame=read_diff,
                                       next_track_id=int(pre_v4["track_id"].max()) + 1)
    is_rev = pre_clean["match_stage"] == "reverse_track"
    keep_fwd = np.array([(int(o), int(f)) in surv_p1 for o, f in zip(pre_clean["online_track_id"], pre_clean["frame"])], bool)
    pre_e = pre_clean[is_rev | keep_fwd].copy().reset_index(drop=True)
    ghosts_e = pd.concat([ghosts, g_pre], ignore_index=True) if len(g_pre) else ghosts

    # Verify V03 T46 (online 512) is INTACT to f=2006!
    t512 = pre_e[pre_e.online_track_id == 512]
    print(f"V03 sanity check: online 512 in pre_e -> max_frame={int(t512.frame.max())}, count={len(t512)}")

    states, results = [], []
    for label, scfg, strong_mode in [("F1_v6d_strict", scfg_strict, False), ("F2_v6d_strong", scfg_strong, True)]:
        d = OUT_ROOT / label
        d.mkdir(parents=True, exist_ok=True)
        merged, info = stitch_confirmed(pre_e.copy(), seeds, met, ghosts_e, scfg, wall_m, d, reverse_points=rp)
        pts_b, st_b = export_tables(merged, total_frames, min_points=1)
        pts_b.to_csv(d / "all_track_points.csv.gz", index=False)
        sb = summarize(pts_b, total_frames)
        for pct in (60, 80, 90):
            sb[f"ge_{pct}pct_real"] = int((100 * st_b.points >= pct * total_frames).sum())
        sb["bridges"] = 0
        sb["bridge_pts"] = 0
        results.append({"variant": label, **sb})
        states.append(SweepState(label, pts_b, strong_mode, total_frames))

    t_sw = time.time()
    shared_walk_sweeps(states, roi, wall_m, read_diff, L, v0, total_frames)
    print(f"Shared hardened sweeps done in {time.time() - t_sw:.1f}s")

    for st in states:
        sr, bmeta, pts_r = finalize_variant(st, wall_m, gm, read_diff, L, v0, total_frames)
        results.append({"variant": f"{st.label}+dim_v4", **sr})
        print(f"\n=== {st.label}+dim_v4: {len(bmeta)} bridges ({sr['bridge_pts']} dim pts) ===")
        if len(bmeta):
            show = ["src", "tgt", "via", "gap", "n_hits", "lock_frames", "hit_ratio", "mean_peak",
                    "max_sp", "tort", "ghost_frac", "mean_llr", "sum_n", "score"]
            print(bmeta.sort_values("sum_n", ascending=False)[show].head(30).to_string(index=False))
        # Verify V03 (46->889) is NOT falsely bridged and T46 stays healthy to 2006!
        t46_r = pts_r[pts_r.online_track_id == 512]
        t889_r = pts_r[pts_r.online_track_id == 889]
        print(f"  V03 check: online 512 final_tid={t46_r.track_id.unique().tolist()} max_f={int(t46_r.frame.max())}, "
              f"online 889 final_tid={t889_r.track_id.unique().tolist()}")

    cols = ["variant", "tracks", "ge_90pct_real", "ge_80pct_real", "ge_60pct_real",
            "mean_real_span", "median_real_span", "interior_ends", "jumps_gt_25px_per_frame",
            "bridges", "bridge_pts"]
    print(f"\n=== HARDENED v4 SUMMARY (total elapsed {time.time() - t0:.1f}s) ===")
    comp = pd.DataFrame(results)[cols]
    print(comp.to_string(index=False))
    comp.to_csv(OUT_ROOT / "comparison_v4.csv", index=False)


if __name__ == "__main__":
    main()
