# -*- coding: utf-8 -*-
"""
Full-Video (2,067-frame) Controlled A/B Experiment:
Resistance to Parameter, Resolution/Magnification, and Contrast Perturbations
BEFORE vs. AFTER Dimensionless & Parameter-Free Formulation
(没有无量纲化前后 对参数扰动 / 尺度缩放 / 亮度漂移 抗性对比实验)

Outputs (saved in the same Desktop folder):
  - results_all_suites.csv                (incrementally flushed after every task)
  - fig_dimensionless_robustness_ab.png   (3-panel comparison plot, 300 dpi)
  - fig_dimensionless_robustness_ab.pdf   (vector PDF)
  - 无量纲化前后_参数扰动抗性对比报告.md   (structured Chinese summary report)
  - run.log / run_err.log                 (live progress logs)
  - DONE.flag                             (created upon full completion)
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import sys
import json
import time
import math
import pickle
import traceback
from pathlib import Path
from dataclasses import replace
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
import pandas as pd

# Input locations (set through environment variables):
#   HANDOFF_REPO  V4-V6 code base (ParameciumTracking_Handoff_20261127; its src/ is imported)
#   FRAMES_DIR    background-subtracted frames (data/frames/chunk_only)
#   BASE_DIR      offline-stage run folder of the hardened V7 ablation (r5_s9_s4_hold)
#   ONLINE_DIR    online-stage run folder of the same ablation
REPO = Path(os.environ.get("HANDOFF_REPO", "ParameciumTracking_Handoff_20261127"))
FRAMES_DIR = Path(os.environ.get("FRAMES_DIR", "data/frames/chunk_only"))
BASE_DIR = Path(os.environ.get("BASE_DIR", "runs/r5_s9_s4_hold/offline"))
ONLINE_DIR = Path(os.environ.get("ONLINE_DIR", "runs/r5_s9_s4_hold/online"))
OUT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(REPO / "src"))

# Worker-local cached state (populated once per process in _init_worker)
_W = {}


def _imread_gray_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Failed to decode image: {path}")
    return img


def _build_wall(roi_img: np.ndarray, wall_img: np.ndarray, scale: float = 1.0):
    import stitching as ST

    if abs(scale - 1.0) > 1e-6:
        new_w = max(16, int(round(roi_img.shape[1] * scale)))
        new_h = max(16, int(round(roi_img.shape[0] * scale)))
        roi_s = cv2.resize(roi_img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        wall_s = cv2.resize(wall_img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    else:
        roi_s, wall_s = roi_img, wall_img

    wall_dt = cv2.distanceTransform(1 - (wall_s == 255).astype(np.uint8), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours((roi_s > 0).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    min_len = max(10, int(round(50 * scale)))
    cpts = [c[:, 0, :].astype(np.float64) for c in contours if len(c) > min_len]
    roi_phi = (
        cv2.distanceTransform((roi_s > 0).astype(np.uint8), cv2.DIST_L2, 5)
        - cv2.distanceTransform((roi_s == 0).astype(np.uint8), cv2.DIST_L2, 5)
    )
    return ST.WallModel(wall_dt, cpts, phi=roi_phi)


def _init_worker():
    sys.path.insert(0, str(REPO / "src"))
    import stitching as ST
    import mainline_stitch as MS
    import scene_scale as SS
    import ghost_trim as GT
    import ghost_cluster as GC

    roi = _imread_gray_unicode(FRAMES_DIR / "_roi_cropped" / "roi_mask.png")
    wall_img = _imread_gray_unicode(FRAMES_DIR / "_roi_cropped" / "wall_mask.png")
    wall_1x = _build_wall(roi, wall_img, 1.0)

    off = pd.read_csv(BASE_DIR / "all_track_points.csv")
    gs = pd.read_csv(BASE_DIR / "ghost_segments.csv")
    rj = pd.read_csv(BASE_DIR / "reverse_endpoint_joins.csv")
    rp = pd.read_csv(BASE_DIR / "reverse_points.csv.gz")
    c_j = json.loads((BASE_DIR / "config_resolved.json").read_text(encoding="utf-8"))
    scale = json.loads((BASE_DIR / "scene_scale.json").read_text(encoding="utf-8"))
    online_pts = pd.read_csv(ONLINE_DIR / "online_points.csv.gz")

    pre = off[
        (off.point_type == "local_detection")
        & (~off.match_stage.astype(str).str.startswith("offline_"))
    ].copy()
    pre["track_id"] = pre["original_track_id"].astype(int)
    pre = (
        pre.sort_values(["track_id", "frame"])
        .drop_duplicates(["track_id", "frame"])
        .reset_index(drop=True)
    )

    flex = {
        int(r.segment_track_id): int(min(60, max(0, r.ghost_end - r.trim_start + 1)))
        for r in gs.itertuples()
        if r.trim_start > 0
    }
    by_frame = defaultdict(list)
    for r in pre.itertuples():
        by_frame[int(r.online_track_id), int(r.frame)].append(r)
    parents = {
        int(r.remainder_track_id): int(r.track_id)
        for r in gs.itertuples()
        if pd.notna(r.remainder_track_id)
    }

    def source(tid):
        while tid in parents:
            tid = parents[tid]
        return tid

    valid_tids = set(pre.track_id.unique())
    forced = (
        rj[rj.source_track_id.isin(valid_tids) & rj.target_track_id.isin(valid_tids)].copy()
        if len(rj)
        else None
    )

    base_stitch_kwargs = dict(c_j["spec"]["stitch_cfg"])
    v5_base_cfg = replace(
        ST.StitchConfig(**base_stitch_kwargs),
        fill_gaps=False,
        body_L=float(scale["L"]),
        speed_v0=float(scale["v0"]),
        iterative_bidirectional=True,
        iter_wall_pool=True,
        strong_stitch=True,
    )
    # Before dimensionless: V4 hard-pixel stitcher on the exact same fragments
    v4_base_cfg = replace(
        ST.StitchConfig(**base_stitch_kwargs),
        fill_gaps=False,
        body_L=0.0,
        speed_v0=0.0,
        soft_stitch=False,
        strong_stitch=False,
        iterative_bidirectional=False,
        iter_wall_pool=False,
        wall_slide_physical=False,
        speed_scaled_radius=False,
    )

    extra_cands_1x = MS.reverse_near_tail_candidates(
        pre, rp, by_frame, source, v5_base_cfg, wall_1x
    )

    # Ghost configs
    # V4 rule-based ghost_trim (disable external raw-image / overlap-log guards so table perturbations are self-contained)
    gcfg_raw = dict(c_j["spec"].get("ghost_cfg", {}))
    gcfg_valid = {
        k: v for k, v in gcfg_raw.items() if hasattr(GT.GhostConfig, k)
    }
    ghost_v4_cfg = replace(
        GT.GhostConfig(**gcfg_valid),
        var_contact_guard=False,
        var_raw_spot_guard=False,
        var_peak_motion_guard=False,
        motion_raw_area=0.0,
    )
    ghost_v5_cfg = GC.ClusterGhostConfig(
        window=8,
        enter_k=4,
        q_hi=0.99,
        q_lo=0.95,
        components=3,
        features=("shape", "step", "bright", "area"),
        anchor="mutual",
        norm="stage",
        contact_guard=False,
        mode="oneclass",
        random_state=0,
    )

    _W.update(
        roi=roi,
        wall_img=wall_img,
        wall_1x=wall_1x,
        pre=pre,
        rp=rp,
        gs=gs,
        parents=parents,
        flex=flex,
        forced=forced,
        extra_cands_1x=extra_cands_1x,
        v5_base_cfg=v5_base_cfg,
        v4_base_cfg=v4_base_cfg,
        scale=scale,
        online_pts=online_pts,
        ghost_v4_cfg=ghost_v4_cfg,
        ghost_v5_cfg=ghost_v5_cfg,
    )


def _scale_stitch_cfg_dimensionless(cfg, s_L: float, s_v: float):
    """Scale every length/speed parameter proportionally to auto-estimated (L_s/L_0, v0_s/v0_0)."""
    return replace(
        cfg,
        body_L=cfg.body_L * s_L,
        speed_v0=cfg.speed_v0 * s_v,
        base_radius=cfg.base_radius * s_L,
        max_radius=cfg.max_radius * s_L,
        max_radius_wall=cfg.max_radius_wall * s_L,
        growth_wall=cfg.growth_wall * s_v,
        growth_open=cfg.growth_open * s_v,
        wall_buffer=cfg.wall_buffer * s_L,
        transverse_max=cfg.transverse_max * s_L,
        transverse_min_speed=cfg.transverse_min_speed * s_v,
        occupancy_px=cfg.occupancy_px * s_L,
        stay_max_speed=cfg.stay_max_speed * s_v,
        flex_same_worm_px=cfg.flex_same_worm_px * s_L,
        flex_max_step_px=cfg.flex_max_step_px * s_v,
        perim_flat_growth=cfg.perim_flat_growth * s_v,
        perim_flat_max=cfg.perim_flat_max * s_L,
        perim_exp_scale=cfg.perim_exp_scale * s_L,
        perim_max=cfg.perim_max * s_L,
        iter_wall_flat_max=cfg.iter_wall_flat_max * s_L,
        iter_wall_exp_scale=cfg.iter_wall_exp_scale * s_L,
        iter_wall_occ_px=cfg.iter_wall_occ_px * s_L,
    )


def _eval_stitch_output(pts: pd.DataFrame, links: pd.DataFrame, jump_px_thresh: float = 25.0):
    non_forced = links[links["forced"] == False] if "forced" in links.columns else links
    lset = set(
        zip(
            non_forced["source_end_frame"].astype(int),
            non_forced["target_start_frame"].astype(int),
            non_forced["source_track_id"].astype(int),
            non_forced["target_track_id"].astype(int),
        )
    )
    real = (
        pts[pts["point_type"] == "local_detection"]
        .sort_values(["track_id", "frame"])
        .drop_duplicates(["track_id", "frame"])
    )
    g = real.groupby("track_id")
    npts = g["frame"].count()
    span = g["frame"].max() - g["frame"].min() + 1
    k6 = npts >= 6
    s6, n6 = span[k6], npts[k6]
    jumps = 0
    for _, grp in g:
        if len(grp) < 2:
            continue
        f = grp["frame"].to_numpy(float)
        d = np.hypot(np.diff(grp["x"].to_numpy(float)), np.diff(grp["y"].to_numpy(float)))
        jumps += int(np.sum((d / np.maximum(np.diff(f), 1.0)) > jump_px_thresh))
    return {
        "tracks_ge6": int(k6.sum()),
        "mean_span": round(float(s6.mean()), 2),
        "ge60": int((s6 >= 1241).sum()),
        "ge90": int((s6 >= 1861).sum()),
        "det90": int((n6 >= 1861).sum()),
        "jumps": jumps,
        "n_links": len(lset),
    }, lset


def _run_task(task: dict) -> dict:
    import stitching as ST
    import mainline_stitch as MS
    import scene_scale as SS
    import ghost_trim as GT
    import ghost_cluster as GC

    t_start = time.time()
    suite = task["suite"]
    system = task["system"]
    axis = task["axis"]
    factor = float(task["factor"])
    delta_label = task["delta_label"]

    try:
        # ------------------------------------------------------------------
        # SUITE 1: Direct Internal Parameter Perturbation (-30% .. +30%)
        # ------------------------------------------------------------------
        if suite == "S1_param_perturb":
            if system == "Before_PixelHard":
                cfg = _W["v4_base_cfg"]
                if axis == "nominal":
                    pass
                elif axis == "cost_gate":
                    cfg = replace(cfg, gate=cfg.gate * factor)
                elif axis == "spatial_params":
                    cfg = replace(
                        cfg,
                        base_radius=cfg.base_radius * factor,
                        max_radius=cfg.max_radius * factor,
                        max_radius_wall=cfg.max_radius_wall * factor,
                        growth_open=cfg.growth_open * factor,
                        growth_wall=cfg.growth_wall * factor,
                        transverse_max=cfg.transverse_max * factor,
                        wall_buffer=cfg.wall_buffer * factor,
                        perim_flat_max=cfg.perim_flat_max * factor,
                        perim_exp_scale=cfg.perim_exp_scale * factor,
                    )
                elif axis == "joint_all":
                    cfg = replace(
                        cfg,
                        gate=cfg.gate * factor,
                        base_radius=cfg.base_radius * factor,
                        max_radius=cfg.max_radius * factor,
                        max_radius_wall=cfg.max_radius_wall * factor,
                        growth_open=cfg.growth_open * factor,
                        growth_wall=cfg.growth_wall * factor,
                        transverse_max=cfg.transverse_max * factor,
                        wall_buffer=cfg.wall_buffer * factor,
                        perim_flat_max=cfg.perim_flat_max * factor,
                        perim_exp_scale=cfg.perim_exp_scale * factor,
                    )
                else:
                    raise ValueError(f"Unknown S1 Before axis: {axis}")
            elif system == "After_DimlessV5":
                cfg = _W["v5_base_cfg"]
                if axis == "nominal":
                    pass
                elif axis == "cost_gate":
                    cfg = replace(cfg, gate=cfg.gate * factor)
                elif axis == "body_L":
                    cfg = replace(cfg, body_L=cfg.body_L * factor)
                elif axis == "speed_v0":
                    cfg = replace(cfg, speed_v0=cfg.speed_v0 * factor)
                elif axis == "spatial_params":
                    cfg = replace(
                        cfg,
                        body_L=cfg.body_L * factor,
                        speed_v0=cfg.speed_v0 * factor,
                        iter_wall_flat_max=cfg.iter_wall_flat_max * factor,
                        iter_wall_exp_scale=cfg.iter_wall_exp_scale * factor,
                        iter_wall_occ_px=cfg.iter_wall_occ_px * factor,
                    )
                elif axis == "joint_all":
                    cfg = replace(
                        cfg,
                        gate=cfg.gate * factor,
                        body_L=cfg.body_L * factor,
                        speed_v0=cfg.speed_v0 * factor,
                        iter_wall_flat_max=cfg.iter_wall_flat_max * factor,
                        iter_wall_exp_scale=cfg.iter_wall_exp_scale * factor,
                        iter_wall_occ_px=cfg.iter_wall_occ_px * factor,
                    )
                else:
                    raise ValueError(f"Unknown S1 After axis: {axis}")
            else:
                raise ValueError(f"Unknown S1 system: {system}")

            pts, info = ST.stitch(
                _W["pre"],
                cfg,
                _W["wall_1x"],
                forced=_W["forced"],
                flex=_W["flex"],
                extra_cands=_W["extra_cands_1x"],
            )
            metrics, lset = _eval_stitch_output(pts, info["links"], jump_px_thresh=25.0)
            return {
                "suite": suite,
                "system": system,
                "axis": axis,
                "factor": factor,
                "delta_label": delta_label,
                "elapsed_s": round(time.time() - t_start, 2),
                **metrics,
                "ref_key": (suite, system),
                "_links": lset,
                "_kept_pts": None,
                "_rem_pts": None,
            }

        # ------------------------------------------------------------------
        # SUITE 2: Cross-Magnification / Resolution Rescaling (0.7x .. 1.3x)
        #          Zero manual parameter retuning!
        # ------------------------------------------------------------------
        elif suite == "S2_resolution_rescale":
            s = factor
            if abs(s - 1.0) < 1e-6:
                pre_s = _W["pre"]
                wall_s = _W["wall_1x"]
                extra_s = _W["extra_cands_1x"]
                L_s = float(_W["scale"]["L"])
                v0_s = float(_W["scale"]["v0"])
            else:
                pre_s = _W["pre"].copy()
                pre_s["x"] = pre_s["x"] * s
                pre_s["y"] = pre_s["y"] * s
                pre_s["local_detection_area"] = pre_s["local_detection_area"] * (s * s)

                rp_s = _W["rp"].copy()
                rp_s["x"] = rp_s["x"] * s
                rp_s["y"] = rp_s["y"] * s
                if "local_detection_area" in rp_s.columns:
                    rp_s["local_detection_area"] = rp_s["local_detection_area"] * (s * s)

                wall_s = _build_wall(_W["roi"], _W["wall_img"], scale=s)

                # Re-estimate physical scales automatically via scene_scale.estimate
                on_s = _W["online_pts"].copy()
                on_s["x"] = on_s["x"] * s
                on_s["y"] = on_s["y"] * s
                on_s["local_detection_area"] = on_s["local_detection_area"] * (s * s)
                sc_s = SS.estimate(on_s)
                L_s = float(sc_s["L"])
                v0_s = float(sc_s["v0"])

                by_frame_s = defaultdict(list)
                for r in pre_s.itertuples():
                    by_frame_s[int(r.online_track_id), int(r.frame)].append(r)
                parents = _W["parents"]

                def source_s(tid):
                    while tid in parents:
                        tid = parents[tid]
                    return tid

                # Use appropriate config to generate reverse near-tail candidates
                if system == "After_DimlessV5_FullDimless":
                    s_L = L_s / float(_W["scale"]["L"])
                    s_v = v0_s / float(_W["scale"]["v0"])
                    cand_cfg = _scale_stitch_cfg_dimensionless(_W["v5_base_cfg"], s_L, s_v)
                elif system == "After_DimlessV5_AutoLV":
                    cand_cfg = replace(_W["v5_base_cfg"], body_L=L_s, speed_v0=v0_s)
                else:
                    cand_cfg = _W["v4_base_cfg"]

                extra_s = MS.reverse_near_tail_candidates(
                    pre_s, rp_s, by_frame_s, source_s, cand_cfg, wall_s
                )

            if system == "Before_PixelHard":
                cfg = _W["v4_base_cfg"]
            elif system == "After_DimlessV5_AutoLV":
                cfg = replace(_W["v5_base_cfg"], body_L=L_s, speed_v0=v0_s)
            elif system == "After_DimlessV5_FullDimless":
                s_L = L_s / float(_W["scale"]["L"])
                s_v = v0_s / float(_W["scale"]["v0"])
                cfg = _scale_stitch_cfg_dimensionless(_W["v5_base_cfg"], s_L, s_v)
            else:
                raise ValueError(f"Unknown S2 system: {system}")

            pts, info = ST.stitch(
                pre_s,
                cfg,
                wall_s,
                forced=_W["forced"],
                flex=_W["flex"],
                extra_cands=extra_s,
            )
            metrics, lset = _eval_stitch_output(pts, info["links"], jump_px_thresh=25.0 * s)
            return {
                "suite": suite,
                "system": system,
                "axis": axis,
                "factor": factor,
                "delta_label": delta_label,
                "elapsed_s": round(time.time() - t_start, 2),
                **metrics,
                "ref_key": (suite, system),
                "_links": lset,
                "_kept_pts": None,
                "_rem_pts": None,
            }

        # ------------------------------------------------------------------
        # SUITE 3: Ghost Pruning under Contrast/Brightness & Scale Drift
        #          Before (V4 hard rules) vs. After (V5 dimensionless cluster)
        # ------------------------------------------------------------------
        elif suite in ("S3A_ghost_brightness", "S3B_ghost_bright_and_scale"):
            pts_in = _W["online_pts"].copy()
            pts_in["local_detection_median_intensity"] = (
                pts_in["local_detection_median_intensity"] * factor
            )
            if suite == "S3B_ghost_bright_and_scale":
                pts_in["x"] = pts_in["x"] * factor
                pts_in["y"] = pts_in["y"] * factor
                pts_in["local_detection_area"] = (
                    pts_in["local_detection_area"] * (factor * factor)
                )

            real_in = pts_in[pts_in["point_type"] == "local_detection"]
            if "original_track_id" in real_in.columns:
                id_col = "original_track_id"
            else:
                id_col = "track_id"
            all_real_set = set(
                zip(real_in[id_col].astype(int), real_in["frame"].astype(int))
            )

            if system == "Before_GhostRules":
                out_pts, segs = GT.trim_ghosts(pts_in, _W["ghost_v4_cfg"])
            elif system == "After_GhostDimless":
                sc_p = SS.estimate(pts_in)
                gm = GC.GhostModel(
                    _W["ghost_v5_cfg"], L=float(sc_p["L"]), v0=float(sc_p["v0"])
                )
                gm.fit(pts_in)
                out_pts, segs, _ = GC.cluster_trim(pts_in, gm)
            else:
                raise ValueError(f"Unknown S3 system: {system}")

            real_out = out_pts[out_pts["point_type"] == "local_detection"]
            out_id_col = "original_track_id" if "original_track_id" in real_out.columns else "track_id"
            kept_set = set(
                zip(real_out[out_id_col].astype(int), real_out["frame"].astype(int))
            )
            rem_set = all_real_set - kept_set
            g = real_out.groupby("track_id")
            npts = g["frame"].count()
            span = g["frame"].max() - g["frame"].min() + 1
            k6 = npts >= 6
            s6 = span[k6]

            return {
                "suite": suite,
                "system": system,
                "axis": axis,
                "factor": factor,
                "delta_label": delta_label,
                "elapsed_s": round(time.time() - t_start, 2),
                "tracks_ge6": int(k6.sum()),
                "mean_span": round(float(s6.mean()), 2) if len(s6) else 0.0,
                "ge60": int((s6 >= 1241).sum()),
                "ge90": int((s6 >= 1861).sum()),
                "det90": int((npts[k6] >= 1861).sum()),
                "jumps": int(len(segs)),       # stores n_ghost_segments for S3
                "n_links": int(len(rem_set)),  # stores removed_real_points for S3
                "ref_key": (suite, system),
                "_links": None,
                "_kept_pts": kept_set,
                "_rem_pts": rem_set,
            }
        else:
            raise ValueError(f"Unknown suite: {suite}")
    except Exception as exc:
        return {
            "suite": suite,
            "system": system,
            "axis": axis,
            "factor": factor,
            "delta_label": delta_label,
            "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        }


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 100.0
    return round(100.0 * len(a & b) / max(1, len(a | b)), 2)


def _generate_plots_and_report(df: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
    plt.subplots_adjust(wspace=0.28, top=0.83, bottom=0.16, left=0.06, right=0.98)

    c_v4 = "#C0392B"
    c_v5 = "#1F618D"
    c_v5_auto = "#2E86C1"
    c_v5_full = "#148F77"
    c_gray = "#7F8C8D"

    # ---------------- Panel A: Suite 1 Parameter Perturbation ----------------
    ax = axes[0]
    s1 = df[df["suite"] == "S1_param_perturb"].copy()
    plot_specs_s1 = [
        ("After_DimlessV5", "spatial_params", "无量纲化后 (V5 尺度联合扰动)", c_v5_full, "o", "-"),
        ("After_DimlessV5", "cost_gate", "无量纲化后 (V5 代价门槛扰动)", c_v5, "s", "-"),
        ("After_DimlessV5", "joint_all", "无量纲化后 (V5 全参数联合扰动)", "#2980B9", "^", "--"),
        ("Before_PixelHard", "spatial_params", "无量纲化前 (V4 像素半径扰动)", c_v4, "D", "-"),
        ("Before_PixelHard", "cost_gate", "无量纲化前 (V4 代价门槛扰动)", "#E67E22", "v", "-"),
        ("Before_PixelHard", "joint_all", "无量纲化前 (V4 全参数联合扰动)", "#7B241C", "x", "--"),
    ]
    for sys_name, ax_name, label, col, mk, ls in plot_specs_s1:
        sub = s1[(s1["system"] == sys_name) & ((s1["axis"] == ax_name) | (s1["axis"] == "nominal"))]
        sub = sub.sort_values("factor")
        if len(sub):
            x = (sub["factor"] - 1.0) * 100.0
            ax.plot(x, sub["jaccard_pct"], marker=mk, linestyle=ls, color=col, lw=2.0, ms=5.5, label=label)
    ax.axvline(0, color=c_gray, ls=":", lw=1)
    ax.set_title("(A) 内部参数扰动 (±30%)\n拼接决策一致率 (Link Jaccard %)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("参数扰动幅度 (%)", fontsize=10.5)
    ax.set_ylabel("与基准的决策一致率 (%)", fontsize=10.5)
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower left", framealpha=0.9)

    # ---------------- Panel B: Suite 2 Spatial Magnification Rescaling ----------------
    ax = axes[1]
    s2 = df[df["suite"] == "S2_resolution_rescale"].copy()
    plot_specs_s2 = [
        ("After_DimlessV5_FullDimless", "完全无量纲化 (全长度按 L,v0 自标定)", c_v5_full, "o", "-"),
        ("After_DimlessV5_AutoLV", "当前 V5 代码 (L,v0 自标定 + 多轮)", c_v5_auto, "s", "-"),
        ("Before_PixelHard", "无量纲化前 (V4 固定像素常数)", c_v4, "D", "-"),
    ]
    for sys_name, label, col, mk, ls in plot_specs_s2:
        sub = s2[s2["system"] == sys_name].sort_values("factor")
        if len(sub):
            ax.plot(sub["factor"], sub["jaccard_pct"], marker=mk, linestyle=ls, color=col, lw=2.2, ms=6.0, label=label)
    ax.axvline(1.0, color=c_gray, ls=":", lw=1)
    ax.set_title("(B) 空间倍率/分辨率缩放 (0.7×–1.3×, 零调参)\n跨尺度拼接决策一致率 (Link Jaccard %)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("空间缩放倍率 s (x,y × s, 面积 × s²)", fontsize=10.5)
    ax.set_ylabel("与 1.0× 基准的决策一致率 (%)", fontsize=10.5)
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower left", framealpha=0.9)

    # ---------------- Panel C: Suite 3 Ghost Pruning Contrast & Scale Drift ----------------
    ax = axes[2]
    s3a = df[df["suite"] == "S3A_ghost_brightness"].copy()
    s3b = df[df["suite"] == "S3B_ghost_bright_and_scale"].copy()
    plot_specs_s3 = [
        (s3a, "After_GhostDimless", "无量纲化后 (V5 亮度漂移)", c_v5_full, "o", "-"),
        (s3b, "After_GhostDimless", "无量纲化后 (V5 亮度+尺度联合漂移)", c_v5_auto, "s", "--"),
        (s3a, "Before_GhostRules", "无量纲化前 (V4 固定规则 · 亮度漂移)", c_v4, "D", "-"),
        (s3b, "Before_GhostRules", "无量纲化前 (V4 固定规则 · 亮度+尺度)", "#7B241C", "x", "--"),
    ]
    for sub_df, sys_name, label, col, mk, ls in plot_specs_s3:
        sub = sub_df[sub_df["system"] == sys_name].sort_values("factor")
        if len(sub):
            ax.plot(sub["factor"], sub["jaccard_pct"], marker=mk, linestyle=ls, color=col, lw=2.2, ms=6.0, label=label)
    ax.axvline(1.0, color=c_gray, ls=":", lw=1)
    ax.set_title("(C) 幽灵段识别: 亮度/尺度漂移 (0.7×–1.3×, 零调参)\n幽灵判别集合一致率 (Removed-Ghost Jaccard %)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("亮度 / 联合尺度漂移倍率", fontsize=10.5)
    ax.set_ylabel("与 1.0× 基准的幽灵判别一致率 (%)", fontsize=10.5)
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower left", framealpha=0.9)

    fig.suptitle(
        "无量纲化前后对参数扰动、分辨率缩放与亮度漂移的抗性对比 (全长 2,067 帧实测)",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.savefig(OUT_DIR / "fig_dimensionless_robustness_ab.png", dpi=300)
    fig.savefig(OUT_DIR / "fig_dimensionless_robustness_ab.pdf")
    plt.close(fig)

    # ---------------- Markdown Summary Report ----------------
    lines = [
        "# 无量纲化前后对参数扰动与尺度漂移的抗性对比实验报告（全长 2,067 帧）",
        "",
        "## 实验设计总览",
        "",
        "本实验在同一段完整 **2,067 帧**草履虫微流控视频上，严格控制输入片段一致，从三个维度系统对比 **无量纲化前（固定像素/固定灰度硬门槛）** 与 **无量纲化后（自标定物理尺度 + 连续软代价 + 多轮消除 + 无监督聚类）** 对扰动的抗性差异：",
        "",
        "1. **实验一（内部参数扰动 `±10% / ±20% / ±30%`）**：分别扰动代价门槛、空间尺度参数及全参数联合扰动，对比拼接决策一致率（Link Jaccard）与平均轨迹跨度漂移。",
        "2. **实验二（空间倍率/分辨率缩放 `0.7× ~ 1.3×`，零人工调参）**：等比例缩放坐标 `(x, y) → s·(x, y)`、面积 `A → s²·A` 与通道/墙体掩膜，直接检验系统在更换物镜倍率或分辨率时是否保持物理尺度不变性。",
        "3. **实验三（幽灵段识别：亮度漂移与亮度+尺度联合漂移 `0.7× ~ 1.3×`，零人工调参）**：对比固定灰度/面积规则（V4）与无量纲自标定特征（V5 `B/B0, A/A0, ΔA/A, Δs/L`）在光照漂移及联合尺度变化下的幽灵剪除稳定性。",
        "",
        "![无量纲化前后抗性对比总览图](./fig_dimensionless_robustness_ab.png)",
        "",
    ]

    for suite_id, title in [
        ("S1_param_perturb", "## 实验一：内部参数扰动（±10% / ±20% / ±30%）"),
        ("S2_resolution_rescale", "## 实验二：空间倍率/分辨率缩放（0.7× ~ 1.3×，零人工调参）"),
        ("S3A_ghost_brightness", "## 实验三 A：幽灵剪除 —— 亮度/对比度漂移（0.7× ~ 1.3×，零人工调参）"),
        ("S3B_ghost_bright_and_scale", "## 实验三 B：幽灵剪除 —— 亮度 + 空间尺度联合漂移（0.7× ~ 1.3×，零人工调参）"),
    ]:
        sub = df[df["suite"] == suite_id].copy()
        if sub.empty:
            continue
        lines.append(title)
        lines.append("")
        if suite_id.startswith("S3"):
            lines.append("| 方案 | 漂移倍率 | 剩余轨迹(≥6点) | 剪除幽灵段数 | 剪除点数 | 剪除点数漂移 | 保留点一致率 | 幽灵判别一致率(Jaccard) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for r in sub.itertuples():
                lines.append(
                    f"| `{r.system}` | {r.delta_label} | {r.tracks_ge6} | {r.jumps} | {r.n_links} "
                    f"| {r.span_drift_pct:+.1f}% | {r.kept_jaccard_pct:.1f}% | **{r.jaccard_pct:.1f}%** |"
                )
        else:
            lines.append("| 方案 | 扰动轴 | 幅度 | 轨迹(≥6点) | 平均跨度(帧) | 跨度漂移 | ≥60% | ≥90% | 跳变数 | 拼接数 | 决策一致率(Jaccard) |")
            lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for r in sub.itertuples():
                lines.append(
                    f"| `{r.system}` | `{r.axis}` | {r.delta_label} | {r.tracks_ge6} | {r.mean_span:.1f} "
                    f"| {r.span_drift_pct:+.1f}% | {r.ge60} | {r.ge90} | {r.jumps} | {r.n_links} | **{r.jaccard_pct:.1f}%** |"
                )
        lines.append("")

    # Compact headline summary comparing max degradation at ±20% and ±30%
    lines.append("## 核心量化对比摘要（最大退化幅度）")
    lines.append("")
    lines.append("| 实验场景 | 方案 | ±20% 最低一致率 | ±30% 最低一致率 | 最大跨度/点数漂移 |")
    lines.append("| :--- | :--- | :---: | :---: | :---: |")
    for suite_id, sc_label in [
        ("S1_param_perturb", "S1 内部参数-空间尺度"),
        ("S1_param_perturb", "S1 内部参数-代价门槛"),
        ("S1_param_perturb", "S1 内部参数-联合扰动"),
        ("S2_resolution_rescale", "S2 分辨率缩放(零调参)"),
        ("S3A_ghost_brightness", "S3A 幽灵亮度漂移(零调参)"),
        ("S3B_ghost_bright_and_scale", "S3B 幽灵亮度+尺度漂移"),
    ]:
        sub = df[df["suite"] == suite_id]
        if sc_label.endswith("空间尺度"):
            sub = sub[sub["axis"] == "spatial_params"]
        elif sc_label.endswith("代价门槛"):
            sub = sub[sub["axis"] == "cost_gate"]
        elif sc_label.endswith("联合扰动"):
            sub = sub[sub["axis"] == "joint_all"]
        for sys_name in sub["system"].unique():
            ss = sub[sub["system"] == sys_name]
            s20 = ss[ss["factor"].isin([0.8, 0.9, 1.1, 1.2])]
            s30 = ss[ss["factor"].isin([0.7, 0.8, 0.9, 1.1, 1.2, 1.3])]
            j20 = f"{s20['jaccard_pct'].min():.1f}%" if len(s20) else "-"
            j30 = f"{s30['jaccard_pct'].min():.1f}%" if len(s30) else "-"
            md = f"{s30['span_drift_pct'].abs().max():.1f}%" if len(s30) else "-"
            lines.append(f"| {sc_label} | `{sys_name}` | {j20} | **{j30}** | {md} |")

    (OUT_DIR / "无量纲化前后_参数扰动抗性对比报告.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def build_task_list():
    tasks = []
    # ---- Suite 3 first (fast ~4-19s each so live results appear immediately) ----
    for suite_id, ax in [
        ("S3A_ghost_brightness", "brightness_scale"),
        ("S3B_ghost_bright_and_scale", "bright_and_mag_scale"),
    ]:
        for sys_name in ("After_GhostDimless", "Before_GhostRules"):
            for fac in (1.0, 0.7, 0.8, 0.9, 1.1, 1.2, 1.3):
                tasks.append({
                    "suite": suite_id,
                    "system": sys_name,
                    "axis": ax,
                    "factor": fac,
                    "delta_label": f"{fac:.1f}x",
                })

    # ---- Suite 1: Direct parameter perturbations (-30% .. +30%) ----
    tasks.append({"suite": "S1_param_perturb", "system": "Before_PixelHard", "axis": "nominal", "factor": 1.0, "delta_label": "0%"})
    tasks.append({"suite": "S1_param_perturb", "system": "After_DimlessV5", "axis": "nominal", "factor": 1.0, "delta_label": "0%"})
    for fac, lbl in [(0.7, "-30%"), (0.8, "-20%"), (0.9, "-10%"), (1.1, "+10%"), (1.2, "+20%"), (1.3, "+30%")]:
        for ax in ("cost_gate", "spatial_params", "joint_all"):
            tasks.append({"suite": "S1_param_perturb", "system": "Before_PixelHard", "axis": ax, "factor": fac, "delta_label": lbl})
        for ax in ("cost_gate", "body_L", "speed_v0", "spatial_params", "joint_all"):
            tasks.append({"suite": "S1_param_perturb", "system": "After_DimlessV5", "axis": ax, "factor": fac, "delta_label": lbl})

    # ---- Suite 2: Spatial magnification / resolution rescaling (0.7x .. 1.3x) ----
    for sys_name in ("Before_PixelHard", "After_DimlessV5_AutoLV", "After_DimlessV5_FullDimless"):
        for fac in (1.0, 0.7, 0.8, 0.9, 1.1, 1.2, 1.3):
            tasks.append({
                "suite": "S2_resolution_rescale",
                "system": sys_name,
                "axis": "mag_scale",
                "factor": fac,
                "delta_label": f"{fac:.1f}x",
            })
    return tasks


class _Tee:
    def __init__(self, stream, log_path: Path):
        self._stream = stream
        self._fp = open(log_path, "w", encoding="utf-8", buffering=1)

    def write(self, s):
        self._stream.write(s)
        self._fp.write(s)
        return len(s)

    def flush(self):
        self._stream.flush()
        self._fp.flush()

    def close(self):
        self._fp.close()


def _task_key(t: dict):
    return (t["suite"], t["system"], t["axis"], t["delta_label"])


def main():
    tee = _Tee(sys.stdout, OUT_DIR / "run.log")
    sys.stdout = tee
    sys.stderr = tee
    t0 = time.time()
    tasks = build_task_list()
    max_workers = min(10, max(2, (os.cpu_count() or 4) // 3))
    print(f"[{time.strftime('%H:%M:%S')}] Starting Dimensionless Before-vs-After Robustness A/B Experiment", flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] Output Dir : {OUT_DIR}", flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] Total tasks: {len(tasks)} | Parallel workers: {max_workers}", flush=True)

    done_flag = OUT_DIR / "DONE.flag"
    if done_flag.exists():
        done_flag.unlink()

    cache_path = OUT_DIR / ".cache_results.pkl"
    cached = {}
    if cache_path.exists():
        try:
            cached = pickle.loads(cache_path.read_bytes())
            print(f"[{time.strftime('%H:%M:%S')}] Loaded {len(cached)} cached tasks from checkpoint.", flush=True)
        except Exception:
            cached = {}

    raw_results = [cached[_task_key(t)] for t in tasks if _task_key(t) in cached]
    pending = [t for t in tasks if _task_key(t) not in cached]
    completed = len(raw_results)
    errors = 0

    if pending:
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as ex:
            futs = [ex.submit(_run_task, t) for t in pending]
            for fut in as_completed(futs):
                res = fut.result()
                completed += 1
                if "error" in res:
                    errors += 1
                    print(
                        f"[{time.strftime('%H:%M:%S')}] [{completed:03d}/{len(tasks)}] ERROR "
                        f"{res['suite']} | {res['system']} | {res['axis']}={res['delta_label']} -> {res['error']}",
                        flush=True,
                    )
                    continue

                raw_results.append(res)
                cached[_task_key(res)] = res
                cache_path.write_bytes(pickle.dumps(cached))
                print(
                    f"[{time.strftime('%H:%M:%S')}] [{completed:03d}/{len(tasks)}] DONE "
                    f"{res['suite']} | {res['system']} | {res['axis']}={res['delta_label']} "
                    f"| trk6={res['tracks_ge6']} span={res['mean_span']} n={res['n_links']} ({res['elapsed_s']}s)",
                    flush=True,
                )
                prog_rows = [{k: v for k, v in r.items() if not k.startswith("_") and k != "ref_key"} for r in raw_results]
                pd.DataFrame(prog_rows).to_csv(OUT_DIR / "results_partial.csv", index=False, encoding="utf-8-sig")

    # Compute Jaccard & drift against each (suite, system)'s 1.0x nominal reference
    refs = {}
    for r in raw_results:
        if abs(r["factor"] - 1.0) < 1e-6 and r["axis"] in ("nominal", "mag_scale", "brightness_scale", "bright_and_mag_scale"):
            refs[r["ref_key"]] = r

    final_rows = []
    for r in raw_results:
        ref = refs.get(r["ref_key"])
        row = {k: v for k, v in r.items() if not k.startswith("_") and k != "ref_key"}
        if r["suite"].startswith("S3"):
            if ref is not None:
                row["jaccard_pct"] = _jaccard(r["_rem_pts"], ref["_rem_pts"])
                row["kept_jaccard_pct"] = _jaccard(r["_kept_pts"], ref["_kept_pts"])
                ref_rem = max(1, ref["n_links"])
                row["span_drift_pct"] = round(100.0 * (r["n_links"] - ref["n_links"]) / ref_rem, 2)
            else:
                row["jaccard_pct"] = float("nan")
                row["kept_jaccard_pct"] = float("nan")
                row["span_drift_pct"] = float("nan")
        else:
            if ref is not None:
                row["jaccard_pct"] = _jaccard(r["_links"], ref["_links"])
                row["kept_jaccard_pct"] = float("nan")
                row["span_drift_pct"] = round(
                    100.0 * (r["mean_span"] - ref["mean_span"]) / max(1e-6, ref["mean_span"]), 2
                )
            else:
                row["jaccard_pct"] = float("nan")
                row["kept_jaccard_pct"] = float("nan")
                row["span_drift_pct"] = float("nan")
        final_rows.append(row)

    df = pd.DataFrame(final_rows).sort_values(["suite", "system", "axis", "factor"]).reset_index(drop=True)
    df.to_csv(OUT_DIR / "results_all_suites.csv", index=False, encoding="utf-8-sig")
    if (OUT_DIR / "results_partial.csv").exists():
        (OUT_DIR / "results_partial.csv").unlink()

    print(f"[{time.strftime('%H:%M:%S')}] Generating comparison figures and Chinese Markdown report...", flush=True)
    _generate_plots_and_report(df)

    total_s = time.time() - t0
    done_flag.write_text(
        f"DONE at {time.strftime('%Y-%m-%d %H:%M:%S')} | total_s={total_s:.1f} | tasks={len(tasks)} | errors={errors}\n",
        encoding="utf-8",
    )
    print(f"[{time.strftime('%H:%M:%S')}] ALL COMPLETE in {total_s:.1f}s (errors={errors}). DONE.flag written!", flush=True)


if __name__ == "__main__":
    main()
