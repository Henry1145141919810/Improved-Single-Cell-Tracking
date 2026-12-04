"""Run the baseline and the two isolated experiments on the same processed frames.

Variants (each changes exactly one thing relative to baseline):
  baseline          original tracker (byte-identical, see tests/test_regression.py)
  exp1a_no_rescue   rescue off                         (to show what removing rescue alone does)
  exp1_no_rescue_stitch   rescue off + offline stitching   <- experiment 1
  exp2_mutual       matcher = mutual-best vote, rescue on <- experiment 2

Outputs per variant in runs/<name>/: all_track_points.csv, track_statistics.csv,
plus stitch_links.csv (exp1) or mutual_frame_diagnostics.csv (exp2).
Summary: runs/comparison.csv
"""

from dataclasses import replace
from pathlib import Path
import json
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from detection_library import DetectorConfig  # noqa: E402
from metrics import summarize  # noqa: E402
from stitching import StitchConfig, WallModel, stitch  # noqa: E402
from backward_seed import BackwardConfig, backward_search  # noqa: E402
from ghost_trim import GhostConfig, trim_ghosts  # noqa: E402
from tracker_core import TrackerConfig, export_tables, run_tracking  # noqa: E402

frames_dir = ROOT / "data" / "frames" / "chunk_only"
roi_dir = frames_dir / "_roi_cropped"
n = len(list(frames_dir.glob("160_degrees_WithSC*.jpg")))
paths = [frames_dir / f"160_degrees_WithSC{i}.jpg" for i in range(n)]
roi = cv2.imread(str(roi_dir / "roi_mask.png"), cv2.IMREAD_GRAYSCALE)
wall = cv2.imread(str(roi_dir / "wall_mask.png"), cv2.IMREAD_GRAYSCALE)
det = DetectorConfig(**json.loads((ROOT / "data" / "detection_ui_config.json").read_text())["detector"])

wanted = sys.argv[1:] or ["baseline", "exp1a_no_rescue", "exp1_no_rescue_stitch", "exp2_mutual", "ref_baseline_plus_stitch"]
VARIANTS = {
    "baseline": dict(cfg=TrackerConfig(), stitch=False),
    "exp1a_no_rescue": dict(cfg=TrackerConfig(rescue_enabled=False), stitch=False),
    "exp1_no_rescue_stitch": dict(cfg=TrackerConfig(rescue_enabled=False), stitch=True),
    "exp2_mutual": dict(cfg=TrackerConfig(matcher="mutual"), stitch=False),
    "ref_baseline_plus_stitch": dict(cfg=TrackerConfig(), stitch=True),   # reference only
    "exp3_no_rescue_backseed": dict(cfg=TrackerConfig(rescue_enabled=False), stitch=False, backward=True),
    "exp3_no_rescue_backseed_stitch": dict(cfg=TrackerConfig(rescue_enabled=False), stitch=True, backward=True),
    # seed-area threshold sweep (online seeding gate; default 28 px^2)
    "exp3_seed20": dict(cfg=TrackerConfig(rescue_enabled=False, min_seed_area=20), stitch=True, backward=True),
    "exp3_seed15": dict(cfg=TrackerConfig(rescue_enabled=False, min_seed_area=15), stitch=True, backward=True),
}
# Round 4: one change at a time relative to exp3_seed20
_S20 = dict(cfg=TrackerConfig(rescue_enabled=False, min_seed_area=20), stitch=True, backward=True)
VARIANTS.update({
    "s20_perimeter": dict(_S20, stitch_cfg=StitchConfig(wall_mode="perimeter")),
    "s20_backgate070": dict(_S20, back_cfg=BackwardConfig(gate=0.70)),
    "s20_backgate080": dict(_S20, back_cfg=BackwardConfig(gate=0.80)),
    "s20_stitchgate085": dict(_S20, stitch_cfg=StitchConfig(gate=0.85)),
    "s20_stitchgate100": dict(_S20, stitch_cfg=StitchConfig(gate=1.00)),
    "s20_perimeter_backgate070_stitchgate085": dict(_S20, back_cfg=BackwardConfig(gate=0.70),
                                                    stitch_cfg=StitchConfig(wall_mode="perimeter", gate=0.85)),
})
# Round 5: continuation with the dynamic threshold (0.6 x previous brightness); seeds keep the fixed gate
_DYN = TrackerConfig(rescue_enabled=False, min_seed_area=20, dynamic_continuation=True)
VARIANTS.update({
    "s20_online_only": dict(cfg=TrackerConfig(rescue_enabled=False, min_seed_area=20), stitch=False),
    "s20_dyncont_online_only": dict(cfg=_DYN, stitch=False),
    "s20_dyncont_backseed_perimeter": dict(cfg=_DYN, stitch=True, backward=True,
                                           stitch_cfg=StitchConfig(wall_mode="perimeter")),
})
# Round 6: area gate for continuation also dynamic (0.6 x previous area)
_DYNA = TrackerConfig(rescue_enabled=False, min_seed_area=20, dynamic_continuation=True, cont_area_ratio=0.6)
VARIANTS.update({
    "s20_dynarea_online_only": dict(cfg=_DYNA, stitch=False),
    "s20_dynarea_backseed_perimeter": dict(cfg=_DYNA, stitch=True, backward=True,
                                           stitch_cfg=StitchConfig(wall_mode="perimeter")),
})

# Round 7: shape is a similarity term, not a filter, for continuation
_SHAPE_COST = TrackerConfig(rescue_enabled=False, min_seed_area=20, dynamic_continuation=True, cont_area_ratio=0.6,
                            matcher="legacy_shape")
_SHAPE_FULL = TrackerConfig(rescue_enabled=False, min_seed_area=20, dynamic_continuation=True, cont_area_ratio=0.6,
                            matcher="legacy_shape", cont_shape_filter=False)
VARIANTS.update({
    "s20_shapecost_online_only": dict(cfg=_SHAPE_COST, stitch=False),
    "s20_shapenofilter_online_only": dict(cfg=_SHAPE_FULL, stitch=False),
    "s20_shapenofilter_backseed_perimeter": dict(cfg=_SHAPE_FULL, stitch=True, backward=True,
                                                 stitch_cfg=StitchConfig(wall_mode="perimeter")),
})

# Round 8: merge check with Canny edges instead of the median/Otsu split (on top of the shape round)
_CANNY = TrackerConfig(rescue_enabled=False, min_seed_area=20, dynamic_continuation=True, cont_area_ratio=0.6,
                       matcher="legacy_shape", cont_shape_filter=False, merge_split="canny")
VARIANTS.update({
    "s20_canny_online_only": dict(cfg=_CANNY, stitch=False),
    "s20_canny_backseed_perimeter": dict(cfg=_CANNY, stitch=True, backward=True,
                                         stitch_cfg=StitchConfig(wall_mode="perimeter")),
    "s20_canny090_online_only": dict(cfg=replace(_CANNY, canny={"valley_ratio": 0.90}), stitch=False),
    "s20_canny090_backseed_perimeter": dict(cfg=replace(_CANNY, canny={"valley_ratio": 0.90}), stitch=True,
                                            backward=True, stitch_cfg=StitchConfig(wall_mode="perimeter")),
})
# Round 9: Canny only where the existing overlap-group mechanism says two tracks are touching
_CANNY_OG = replace(_CANNY, canny_trigger="overlap_group")
VARIANTS.update({
    "s20_cannyog_online_only": dict(cfg=_CANNY_OG, stitch=False),
    "s20_cannyog_backseed_perimeter": dict(cfg=_CANNY_OG, stitch=True, backward=True,
                                           stitch_cfg=StitchConfig(wall_mode="perimeter")),
    "s20_cannyog090_online_only": dict(cfg=replace(_CANNY_OG, canny={"valley_ratio": 0.90}), stitch=False),
    "s20_cannyog090_backseed_perimeter": dict(cfg=replace(_CANNY_OG, canny={"valley_ratio": 0.90}), stitch=True,
                                              backward=True, stitch_cfg=StitchConfig(wall_mode="perimeter")),
})
# Round 10: median split without fixed gates, children only inside the blob (replaces the original split)
_MEDDYN = replace(_CANNY, merge_split="median_dyn")
VARIANTS.update({
    "s20_meddyn_online_only": dict(cfg=_MEDDYN, stitch=False),
    "s20_meddyn_backseed_perimeter": dict(cfg=_MEDDYN, stitch=True, backward=True,
                                          stitch_cfg=StitchConfig(wall_mode="perimeter")),
})
# Round 11 / strategy 2: ghost trim + flexible stitching (on top of the shape round)
VARIANTS.update({
    "s20_ghost_backseed_perimeter_strict": dict(cfg=_SHAPE_FULL, ghost=True, flex=False, stitch=True, backward=True,
                                                stitch_cfg=StitchConfig(wall_mode="perimeter")),
    "s20_ghost_backseed_perimeter_flex": dict(cfg=_SHAPE_FULL, ghost=True, flex=True, stitch=True, backward=True,
                                              stitch_cfg=StitchConfig(wall_mode="perimeter")),
})
# Round 12 / strategy 1: merge branching (follow + coast), on the dynamic-median-split config
_BRANCH = replace(_MEDDYN, merge_branching=True, branch_confirm="first")   # first version: first match decides
VARIANTS.update({
    "s20_branch_online_only": dict(cfg=_BRANCH, stitch=False),
    "s20_branch_backseed_perimeter": dict(cfg=_BRANCH, stitch=True, backward=True,
                                          stitch_cfg=StitchConfig(wall_mode="perimeter")),
    "s20_branch_ghost_flex_full": dict(cfg=_BRANCH, ghost=True, flex=True, stitch=True, backward=True,
                                       stitch_cfg=StitchConfig(wall_mode="perimeter")),
})
# Round 13 / strategy 1 as specified: both branches run, a branch wins only after 5 stable non-ghost frames
_BRANCH_S = replace(_MEDDYN, merge_branching=True, branch_confirm="stable")
VARIANTS.update({
    "s20_branchstable_online_only": dict(cfg=_BRANCH_S, stitch=False),
    "s20_branchstable_control_backseed_perimeter": dict(cfg=replace(_BRANCH_S, branch_follow_can_win=False),
                                                        stitch=True, backward=True,
                                                        stitch_cfg=StitchConfig(wall_mode="perimeter")),
    "s20_branchstable_backseed_perimeter": dict(cfg=_BRANCH_S, stitch=True, backward=True,
                                                stitch_cfg=StitchConfig(wall_mode="perimeter")),
})
# Round 14: relaxed host following for the stable branches (radius 45 px + 2 px/frame up to 60, coast 3 frames)
_BRANCH_R = replace(_BRANCH_S, branch_host_radius=45.0, branch_host_grow=2.0, branch_host_miss=3)
VARIANTS.update({
    "s20_branchrelax_online_only": dict(cfg=_BRANCH_R, stitch=False),
    "s20_branchrelax_backseed_perimeter": dict(cfg=_BRANCH_R, stitch=True, backward=True,
                                               stitch_cfg=StitchConfig(wall_mode="perimeter")),
})
# Round 15: branch only for real merged clumps (bodies <= 10 px apart + area/ellipse/PCA rule)
_BRANCH_M = replace(_BRANCH_S, branch_trigger="merged_blob")
VARIANTS.update({
    "s20_branchmerged_online_only": dict(cfg=_BRANCH_M, stitch=False),
    "s20_branchmerged_backseed_perimeter": dict(cfg=_BRANCH_M, stitch=True, backward=True,
                                                stitch_cfg=StitchConfig(wall_mode="perimeter")),
    "s20_branchmerged_control_backseed_perimeter": dict(cfg=replace(_BRANCH_M, branch_follow_can_win=False),
                                                        stitch=True, backward=True,
                                                        stitch_cfg=StitchConfig(wall_mode="perimeter")),
})
_BRANCH_MR = replace(_BRANCH_M, branch_shape_on="region")
VARIANTS.update({
    "s20_branchregion_online_only": dict(cfg=_BRANCH_MR, stitch=False),
    "s20_branchregion_backseed_perimeter": dict(cfg=_BRANCH_MR, stitch=True, backward=True,
                                                stitch_cfg=StitchConfig(wall_mode="perimeter")),
})
# Round 16: stitching -- lenient in time, strict in space (on the dynamic-median-split config, no branching)
_ST_TIME = dict(max_gap=90, w_gap=0.05, overlap_frames=15)
_ST_SPACE = dict(max_radius=30.0, perim_flat_max=30.0)
VARIANTS.update({
    "st_time_lenient": dict(cfg=_MEDDYN, stitch=True, backward=True,
                            stitch_cfg=StitchConfig(wall_mode="perimeter", **_ST_TIME)),
    "st_space_strict": dict(cfg=_MEDDYN, stitch=True, backward=True,
                            stitch_cfg=StitchConfig(wall_mode="perimeter", **_ST_SPACE)),
    "st_time_lenient_space_strict": dict(cfg=_MEDDYN, stitch=True, backward=True,
                                         stitch_cfg=StitchConfig(wall_mode="perimeter", **_ST_TIME, **_ST_SPACE)),
    "st_time_lenient_space_strict_gap150": dict(cfg=_MEDDYN, stitch=True, backward=True,
                                                stitch_cfg=StitchConfig(wall_mode="perimeter", **{**_ST_TIME, "max_gap": 150},
                                                                        **_ST_SPACE)),
})
_ST_OCC = dict(occupancy_px=15.0, occupancy_min_gap=10)
VARIANTS.update({
    "st_time90_space_strict_occ": dict(cfg=_MEDDYN, stitch=True, backward=True,
                                       stitch_cfg=StitchConfig(wall_mode="perimeter", **_ST_TIME, **_ST_SPACE, **_ST_OCC)),
    "st_time150_space_strict_occ": dict(cfg=_MEDDYN, stitch=True, backward=True,
                                        stitch_cfg=StitchConfig(wall_mode="perimeter", **{**_ST_TIME, "max_gap": 150},
                                                                **_ST_SPACE, **_ST_OCC)),
})
# Round 17: continuation slightly looser (extrapolated frames of the longest tracks often have the worm next to them)
_ST_REC = StitchConfig(wall_mode="perimeter", **_ST_TIME, **_ST_SPACE)
VARIANTS.update({
    "cont_area04": dict(cfg=replace(_MEDDYN, cont_area_ratio=0.4, cont_area_floor=5), stitch=True, backward=True, stitch_cfg=_ST_REC),
    "cont_cand05": dict(cfg=replace(_MEDDYN, cont_cand_ratio=0.5), stitch=True, backward=True, stitch_cfg=_ST_REC),
    "cont_area04_cand05": dict(cfg=replace(_MEDDYN, cont_area_ratio=0.4, cont_area_floor=5, cont_cand_ratio=0.5),
                               stitch=True, backward=True, stitch_cfg=_ST_REC),
})
# Round 18: open water strict (30 px), wall region may go further along the wall (transverse guard unchanged)
_A04 = replace(_MEDDYN, cont_area_ratio=0.4, cont_area_floor=5)
VARIANTS.update({
    "a04_wall80_perim150": dict(cfg=_A04, stitch=True, backward=True,
                                stitch_cfg=StitchConfig(wall_mode="perimeter", **_ST_TIME, max_radius=30.0,
                                                        max_radius_wall=80.0, perim_flat_max=150.0)),
    "a04_wall60_perim90": dict(cfg=_A04, stitch=True, backward=True,
                               stitch_cfg=StitchConfig(wall_mode="perimeter", **_ST_TIME, max_radius=30.0,
                                                       max_radius_wall=60.0, perim_flat_max=90.0)),
})
# Round 19: the recommended configuration with the bidirectional (mutual-best) vote instead of Hungarian
_SAME = ("detector", "dynamic", "split", "split_dynamic", "canny_split", "canny_split_dynamic")
_ST_W6090 = StitchConfig(wall_mode="perimeter", **_ST_TIME, max_radius=30.0, max_radius_wall=60.0, perim_flat_max=90.0)
VARIANTS.update({
    "rec_hungarian": dict(cfg=_A04, stitch=True, backward=True, stitch_cfg=_ST_W6090),      # = a04_wall60_perim90
    "rec_mutual": dict(cfg=replace(_A04, matcher="mutual", mutual_velocity_fix=True,
                                   mutual={"same_scale_sources": _SAME}),
                       stitch=True, backward=True, stitch_cfg=_ST_W6090),
    "rec_mutual_online_only": dict(cfg=replace(_A04, matcher="mutual", mutual_velocity_fix=True,
                                               mutual={"same_scale_sources": _SAME}), stitch=False),
    "rec_hungarian_online_only": dict(cfg=_A04, stitch=False),
})
_A04_MS = replace(_A04, matcher="mutual_shape", mutual_velocity_fix=True)
VARIANTS.update({
    "rec_mutualshape_online_only": dict(cfg=_A04_MS, stitch=False),
    "rec_mutualshape": dict(cfg=_A04_MS, stitch=True, backward=True, stitch_cfg=_ST_W6090),
})
_A04_MSH = replace(_A04, matcher="mutual_shape", mutual_velocity_fix=True, mutual={"fallback_hungarian": True})
VARIANTS.update({
    "rec_mutualfirst_online_only": dict(cfg=_A04_MSH, stitch=False),
    "rec_mutualfirst": dict(cfg=_A04_MSH, stitch=True, backward=True, stitch_cfg=_ST_W6090),
})
_A04_MSR = replace(_A04, matcher="mutual_shape", mutual_velocity_fix=True, mutual={"ratio": 0.8})
VARIANTS.update({
    "rec_mutualratio_online_only": dict(cfg=_A04_MSR, stitch=False),
    "rec_mutualratio": dict(cfg=_A04_MSR, stitch=True, backward=True, stitch_cfg=_ST_W6090),
})

cache: dict[str, dict] = {}
rows = []
for name in wanted:
    spec = VARIANTS[name]
    out = ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    key = json.dumps(spec["cfg"].__dict__, sort_keys=True, default=str)
    if key not in cache:
        print(f"== tracking: {name}", flush=True)
        cache[key] = run_tracking(paths, roi, wall, det, spec["cfg"], log=lambda s: print(s, flush=True))
    res = cache[key]
    points = res["points"]
    extra = {}
    if res.get("branch_log") is not None and not res["branch_log"].empty:
        res["branch_log"].to_csv(out / "branch_log.csv", index=False)
        for k_, n_ in res["branch_log"]["result"].value_counts().items():
            extra[f"branch_{k_}"] = int(n_)
    if res.get("merge_log") is not None and not res["merge_log"].empty:
        res["merge_log"].to_csv(out / "canny_merge_log.csv", index=False)
        extra["canny_checked"] = len(res["merge_log"])
        extra["canny_split"] = int(res["merge_log"]["merged"].sum())
    wall_dt = cv2.distanceTransform(1 - (wall == 255).astype(np.uint8), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours((roi > 0).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    cpts = [c[:, 0, :].astype(np.float64) for c in contours if len(c) > 50]
    flex = None
    if spec.get("ghost"):
        points, ghosts = trim_ghosts(points, GhostConfig())
        ghosts.to_csv(out / "ghost_segments.csv", index=False)
        extra["ghost_segments"] = len(ghosts)
        extra["ghost_points_removed"] = int(ghosts.removed_points.sum()) if len(ghosts) else 0
        if spec.get("flex", True) and len(ghosts):
            flex = {int(r.segment_track_id): int(min(60, r.ghost_end - r.trim_start + 1))
                    for r in ghosts.itertuples(index=False) if r.trim_start > 0}
        key = key + "|ghost"
    if spec.get("backward"):
        bcfg = spec.get("back_cfg", BackwardConfig())
        bkey = key + "|backward|" + json.dumps(bcfg.__dict__, sort_keys=True)
        if bkey not in cache:
            print(f"== backward seed search: {name}", flush=True)
            cache[bkey] = backward_search(points, paths, roi, wall, det, bcfg, WallModel(wall_dt, cpts),
                                          log=lambda s: print(s, flush=True))
        points, binfo = cache[bkey]
        binfo["seeds"].to_csv(out / "backward_seeds.csv", index=False)
        binfo["met"].to_csv(out / "backward_met_tracks.csv", index=False)
        extra["backward_seeds"] = len(binfo["seeds"])
        extra["backward_found_points"] = int(binfo["seeds"]["found"].sum())
        extra["backward_seeds_extended"] = int((binfo["seeds"]["found"] > 0).sum())
    if spec["stitch"]:
        forced = binfo["joins"] if spec.get("backward") else None
        if forced is not None:
            forced.to_csv(out / "backward_endpoint_joins.csv", index=False)
            extra["backward_endpoint_joins"] = len(forced)
        points, info = stitch(points, spec.get("stitch_cfg", StitchConfig()), WallModel(wall_dt, cpts), forced=forced,
                              flex=flex)
        info["links"].to_csv(out / "stitch_links.csv", index=False)
        info["candidates"].to_csv(out / "stitch_candidates.csv", index=False)
        extra["stitch_links"] = len(info["links"])
        extra["stitch_candidates"] = len(info["candidates"])
        lk = info["links"]
        if "mode" in lk:
            for m, n_ in lk["mode"].fillna("backward_join").value_counts().items():
                extra[f"links_{m}"] = int(n_)
    if not res["diagnostics"].empty:
        res["diagnostics"].to_csv(out / "mutual_frame_diagnostics.csv", index=False)
        d = res["diagnostics"]
        extra["mutual_rejected_no_agreement"] = int(d["rejected_no_agreement"].sum())
        extra["mutual_matched"] = int(d["matched"].sum())
    cols = ["frame", "track_id", "x", "y", "local_detection_area", "local_detection_median_intensity",
            "match_stage", "match_cost", "point_type"] + (["original_track_id"] if "original_track_id" in points else [])
    pts, st = export_tables(points[cols], res["total_frames"])
    pts.to_csv(out / "all_track_points.csv", index=False)
    st.to_csv(out / "track_statistics.csv", index=False)
    row = {"variant": name, **summarize(pts, res["total_frames"]), **extra,
           "tracking_seconds": round(res["seconds"], 1)}
    rows.append(row)
    print(json.dumps(row, indent=1), flush=True)

table = pd.DataFrame(rows)
path = ROOT / "runs" / "comparison.csv"
if path.exists() and sys.argv[1:]:
    old = pd.read_csv(path)
    table = pd.concat([old[~old.variant.isin(table.variant)], table], ignore_index=True)
table.to_csv(path, index=False)
print(table.T.to_string())
