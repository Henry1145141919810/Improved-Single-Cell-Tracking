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

from dataclasses import asdict, is_dataclass, replace
from pathlib import Path
import hashlib
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from detection_library import DetectorConfig  # noqa: E402
from frame_index import frame_paths  # noqa: E402
from metrics import jump_attribution, own_speed_jumps, summarize  # noqa: E402
from scene_scale import estimate as estimate_scale  # noqa: E402
from stitching import StitchConfig, WallModel, stitch  # noqa: E402
from backward_seed import BackwardConfig, backward_search  # noqa: E402
from forward_search import forward_search, stationary_joins  # noqa: E402
from ghost_cluster import ClusterGhostConfig, GhostModel, cluster_trim  # noqa: E402
from ghost_trim import ContactEvidence, GHOST_LOOSE, GhostConfig, trim_ghosts  # noqa: E402
from reverse_extend import ReverseConfig, reverse_extend, reverse_to_forward  # noqa: E402
from seed_reverse import SeedReverseConfig, seed_reverse_tracks, tau_to_forward  # noqa: E402
from tracker_core import TrackerConfig, export_tables, run_tracking  # noqa: E402

PORT = os.environ.get("PORT_SPEC")   # new-modality benchmark: per-dataset JSON (variant "port"); unset = home mode
if PORT:
    for _v in ("TRACK_FRAMES", "TRACK_RAW_FRAMES", "DETECTOR_CONFIG", "RUNS_DIR"):
        if not os.environ.get(_v):
            raise SystemExit(f"port mode: {_v} must be set (unset falls back to the home video / detector / runs)")
    if os.environ.get("FRAME_CACHE_DIR"):
        raise SystemExit("port mode: FRAME_CACHE_DIR must not be set (its cache is keyed by frame name, not sequence)")
    if os.environ.get("LOAD_ONLINE"):
        raise SystemExit("port mode: LOAD_ONLINE is not supported")
frames_dir = Path(os.environ.get("TRACK_FRAMES", ROOT / "data" / "frames" / "chunk_only"))
if os.name == "nt" and frames_dir.drive == Path.cwd().drive and not str(frames_dir).isascii():
    # OpenCV on Windows accepts a relative ASCII path even under a non-ASCII cwd.
    relative_frames = os.path.relpath(frames_dir)
    if relative_frames.isascii():
        frames_dir = Path(relative_frames)
roi_dir = frames_dir / "_roi_cropped"
RUNS = ROOT / os.environ.get("RUNS_DIR", "runs")
if (ROOT / "baseline").resolve() in (RUNS.resolve(), *RUNS.resolve().parents):
    raise SystemExit(f"RUNS_DIR must not point inside baseline/: {RUNS}")
START = int(os.environ.get("START_FRAME") or 0)   # late evaluation window: frames START..START+n-1 (outputs use relative frame numbers)
TRACE = os.environ.get("TRACE") == "1"            # save replay data (per-frame blobs + track states + candidate pairs)
paths = frame_paths(frames_dir, START, int(os.environ["N_FRAMES"]) if os.environ.get("N_FRAMES") else None)
n = len(paths)
roi = cv2.imread(str(roi_dir / "roi_mask.png"), cv2.IMREAD_GRAYSCALE)
wall = cv2.imread(str(roi_dir / "wall_mask.png"), cv2.IMREAD_GRAYSCALE)
det = DetectorConfig(**json.loads(Path(os.environ.get("DETECTOR_CONFIG") or ROOT / "data" / "detection_ui_config.json")
                                  .read_text())["detector"])
if PORT:
    _shape0 = cv2.imread(str(paths[0]), cv2.IMREAD_GRAYSCALE).shape
    from duplicate_ride import raw_frame_reader as _rfr
    _raw0 = _rfr(Path(os.environ["TRACK_RAW_FRAMES"]), roi_dir, START)(0).shape
    if not (_shape0 == _raw0 == roi.shape == wall.shape):
        raise SystemExit(f"port mode: shape mismatch frames {_shape0} raw {_raw0} roi {roi.shape} wall {wall.shape}")
ONLINE_LOGS = ("overlap_split_log", "backtrack_owner_log", "backtrack_log")


def _diff_reader(frame_list):
    """11/30: background-removed frame by (run-relative) index, for module 7's brightness check"""
    from functools import lru_cache

    @lru_cache(maxsize=16)
    def read(f):
        return cv2.imdecode(np.fromfile(str(frame_list[int(f)]), np.uint8), cv2.IMREAD_GRAYSCALE)
    return read


def raw_frames_dir() -> Path:
    raw = os.environ.get("TRACK_RAW_FRAMES")
    if raw:
        return Path(raw)
    packaged = ROOT / "data" / "raw_frames" / "160_degrees_WithSC"
    if packaged.is_dir():
        return packaged
    raise SystemExit("TRACK_RAW_FRAMES is not set and data/raw_frames/160_degrees_WithSC does not exist")


def resolved_spec(spec: dict) -> dict:
    return {k: asdict(v) if is_dataclass(v) else v for k, v in spec.items()}


def src_digest() -> str:
    h = hashlib.sha256()
    for f in sorted((ROOT / "src").glob("*.py")) + [ROOT / "run_experiments.py"]:
        h.update(f.name.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()

wanted = sys.argv[1:] or ["rs56_mainline"]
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
_BK4 = BackwardConfig(max_misses=5, confirm_after_gap=True)
_ST4 = replace(_ST_W6090, max_gap=30, occupancy_px=12.0)
VARIANTS.update({
    "rec_mutualratio_online_only": dict(cfg=_A04_MSR, stitch=False),
    "rec_mutualratio": dict(cfg=_A04_MSR, stitch=True, backward=True, stitch_cfg=_ST_W6090),
    "rec_mutualratio_strongback": dict(cfg=_A04_MSR, stitch=True, backward=True, stitch_cfg=_ST_W6090,
                                       back_cfg=BackwardConfig(strong_only=True)),
    "rec_mutualratio_onlineghost_strongback": dict(cfg=replace(_A04_MSR, online_ghost=True), stitch=True,
                                                   backward=True, stitch_cfg=_ST_W6090,
                                                   back_cfg=BackwardConfig(strong_only=True)),
    "rec_mutualratio_onlineghost_strongback_flex": dict(cfg=replace(_A04_MSR, online_ghost=True), stitch=True,
                                                        backward=True, stitch_cfg=_ST_W6090,
                                                        back_cfg=BackwardConfig(strong_only=True),
                                                        online_ghost_flex=True),
    # Task 2: merge freeze (default + one-parameter-at-a-time variants)
    "t2_mf": dict(cfg=replace(_A04_MSR, merge_freeze=True), stitch=True, backward=True, stitch_cfg=_ST_W6090),
    "t2_mf_ratio15": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_ratio=1.5), stitch=True, backward=True, stitch_cfg=_ST_W6090),
    "t2_mf_ratio22": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_ratio=2.2), stitch=True, backward=True, stitch_cfg=_ST_W6090),
    "t2_mf_nosum": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_sum_check=False), stitch=True, backward=True, stitch_cfg=_ST_W6090),
    "t2_mf_growth2": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_r_growth=2.0), stitch=True, backward=True, stitch_cfg=_ST_W6090),
    "t2_mf_max40": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_max_frames=40), stitch=True, backward=True, stitch_cfg=_ST_W6090),
    "t2_mf_noorient": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_weights=(0.5, 0.25, 0.0)), stitch=True, backward=True, stitch_cfg=_ST_W6090),
    "t5_gmm": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_split_gmm=True), stitch=True, backward=True, stitch_cfg=_ST_W6090),
    "t5_gmm_shift4": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_split_gmm=True, merge_gmm_max_shift=4.0), stitch=True, backward=True, stitch_cfg=_ST_W6090),
    "t5_gmm_shift10": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_split_gmm=True, merge_gmm_max_shift=10.0), stitch=True, backward=True, stitch_cfg=_ST_W6090),
    "t5_gmm_noshare": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_split_gmm=True, merge_gmm_share_ratio=0.0), stitch=True, backward=True, stitch_cfg=_ST_W6090),
    "t5_gmm_rg2": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_split_gmm=True, merge_rider_max_gap=2), stitch=True, backward=True, stitch_cfg=_ST_W6090),
    "t5_gmm_rg4": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_split_gmm=True, merge_rider_max_gap=4), stitch=True, backward=True, stitch_cfg=_ST_W6090),
    "t2_mf_rg2": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_rider_max_gap=2), stitch=True, backward=True, stitch_cfg=_ST_W6090),
    "t5_gmm_rg2_g13": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_split_gmm=True, merge_rider_max_gap=2, merge_sum_min_growth=1.3), stitch=True, backward=True, stitch_cfg=_ST_W6090),
    "t2_mf_rg2_g13": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_rider_max_gap=2, merge_sum_min_growth=1.3), stitch=True, backward=True, stitch_cfg=_ST_W6090),
    # NOT accepted (11/16 isolation plan): experiment branch only, never a baseline. online ghost backtrack + strong-only backward search, then merge freeze with tightened entry
    "v5_ghost": dict(cfg=replace(_A04_MSR, online_ghost=True), stitch=True, backward=True, stitch_cfg=_ST_W6090,
                     back_cfg=BackwardConfig(strong_only=True)),
    "v5_ghost_mf": dict(cfg=replace(_A04_MSR, online_ghost=True, merge_freeze=True, merge_rider_max_gap=2, merge_sum_min_growth=1.3),
                        stitch=True, backward=True, stitch_cfg=_ST_W6090, back_cfg=BackwardConfig(strong_only=True)),
    "v5_ghost_mf_gmm": dict(cfg=replace(_A04_MSR, online_ghost=True, merge_freeze=True, merge_rider_max_gap=2, merge_sum_min_growth=1.3,
                                        merge_split_gmm=True),
                            stitch=True, backward=True, stitch_cfg=_ST_W6090, back_cfg=BackwardConfig(strong_only=True)),
    "t2_mf_norider": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_require_rider=False, merge_min_ref=0.0), stitch=True, backward=True, stitch_cfg=_ST_W6090),
    # Task 4: backward/forward search + stitch tightening (online tracking identical to rec_mutualratio)
    "t4_def": dict(cfg=_A04_MSR, stitch=True, backward=True, forward=True, stationary=True,
                   back_cfg=_BK4, stitch_cfg=_ST4),
    "t4_miss3": dict(cfg=_A04_MSR, stitch=True, backward=True, forward=True, stationary=True,
                     back_cfg=replace(_BK4, max_misses=3), stitch_cfg=_ST4),
    "t4_miss4": dict(cfg=_A04_MSR, stitch=True, backward=True, forward=True, stationary=True,
                     back_cfg=replace(_BK4, max_misses=4), stitch_cfg=_ST4),
    "t4_miss6": dict(cfg=_A04_MSR, stitch=True, backward=True, forward=True, stationary=True,
                     back_cfg=replace(_BK4, max_misses=6), stitch_cfg=_ST4),
    "t4_noconfirm": dict(cfg=_A04_MSR, stitch=True, backward=True, forward=True, stationary=True,
                         back_cfg=replace(_BK4, confirm_after_gap=False), stitch_cfg=_ST4),
    "t4_back60": dict(cfg=_A04_MSR, stitch=True, backward=True, forward=True, stationary=True,
                      back_cfg=replace(_BK4, max_back=60), stitch_cfg=_ST4),
    "t4_gblind15": dict(cfg=_A04_MSR, stitch=True, backward=True, forward=True, stationary=True,
                        back_cfg=_BK4, stitch_cfg=replace(_ST4, max_gap=15)),
    "t4_gblind45": dict(cfg=_A04_MSR, stitch=True, backward=True, forward=True, stationary=True,
                        back_cfg=_BK4, stitch_cfg=replace(_ST4, max_gap=45)),
    "t4_occ_off": dict(cfg=_A04_MSR, stitch=True, backward=True, forward=True, stationary=True,
                       back_cfg=_BK4, stitch_cfg=replace(_ST4, occupancy_px=0.0)),
    "t4_occ20": dict(cfg=_A04_MSR, stitch=True, backward=True, forward=True, stationary=True,
                     back_cfg=_BK4, stitch_cfg=replace(_ST4, occupancy_px=20.0)),
    "t4_nostationary": dict(cfg=_A04_MSR, stitch=True, backward=True, forward=True, stationary=False,
                            back_cfg=_BK4, stitch_cfg=_ST4),
    "t4_noforward": dict(cfg=_A04_MSR, stitch=True, backward=True, forward=False, stationary=True,
                         back_cfg=_BK4, stitch_cfg=_ST4),
    "rec_mutualratio_ghostflex": dict(cfg=_A04_MSR, ghost=True, flex=True, stitch=True, backward=True,
                                      stitch_cfg=_ST_W6090),
})

# 11/17: merge-freeze bug fixes F1-F5 (TrackerConfig defaults = fixed). "_1116" = the 11/16 behaviour, for comparison.
_MF_OLD = dict(merge_dyn_cands=False, merge_reanchor_clip=False, merge_r_cap=60.0, merge_fit_min_bright=0.0,
               merge_follow_min_area=0.0, merge_rider_min_ref=False)
_MF_TIGHT = dict(merge_rider_max_gap=2, merge_sum_min_growth=1.3)
_KW = dict(stitch=True, backward=True, stitch_cfg=_ST_W6090)
VARIANTS.update({
    "t2_mf_1116": dict(cfg=replace(_A04_MSR, merge_freeze=True, **_MF_OLD), **_KW),
    "t2_mf_rg2_g13_1116": dict(cfg=replace(_A04_MSR, merge_freeze=True, **_MF_TIGHT, **_MF_OLD), **_KW),
    "t5_gmm_rg2_g13_1116": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_split_gmm=True, **_MF_TIGHT, **_MF_OLD), **_KW),
    "t2_mf_fix": dict(cfg=replace(_A04_MSR, merge_freeze=True), **_KW),
    "t2_mf_rg2_g13_fix": dict(cfg=replace(_A04_MSR, merge_freeze=True, **_MF_TIGHT), **_KW),
    "t5_gmm_rg2_g13_fix": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_split_gmm=True, **_MF_TIGHT), **_KW),
    # one fix removed at a time (on top of t2_mf_fix)
    "t2_mf_fix_noF1": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_dyn_cands=False), **_KW),
    "t2_mf_fix_noF2": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_reanchor_clip=False), **_KW),
    "t2_mf_fix_noF3": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_r_cap=60.0, merge_fit_min_bright=0.0), **_KW),
    "t2_mf_fix_noF4": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_follow_min_area=0.0), **_KW),
    "t2_mf_fix_noF5": dict(cfg=replace(_A04_MSR, merge_freeze=True, merge_rider_min_ref=False), **_KW),
})

# 11/17 switch A (one change vs rec_mutualratio)
VARIANTS["rec_mutualratio_freshA"] = dict(cfg=replace(_A04_MSR, mutual_fresh_priority=True), stitch=True, backward=True,
                                          stitch_cfg=_ST_W6090)

# 11/17: blob wanted by two tracks -> the cheaper one (no column ratio test); row ratio test unchanged
VARIANTS["rec_mutualratio_nocolratio"] = dict(cfg=replace(_A04_MSR, mutual={"ratio": 0.8, "col_ratio": False}),
                                              stitch=True, backward=True, stitch_cfg=_ST_W6090)

# 11/18 detection-layer recursive split, log only (tracking identical to rec_mutualratio)
VARIANTS["rec_mutualratio_rslog"] = dict(cfg=replace(_A04_MSR, detector_recursive="log"), stitch=True, backward=True,
                                         stitch_cfg=_ST_W6090)
VARIANTS["rec_mutualratio_rslog_nomb"] = dict(cfg=replace(_A04_MSR, detector_recursive="log",
                                                          recursive_split={"merge_back": False}),
                                              stitch=False)

# 11/18 recursive split ON (detection layer)
VARIANTS["rec_mutualratio_rson"] = dict(cfg=replace(_A04_MSR, detector_recursive="on"), stitch=True, backward=True,
                                        stitch_cfg=_ST_W6090)
VARIANTS["rec_mutualratio_rson_g12"] = dict(cfg=replace(_A04_MSR, detector_recursive="on", rs_piece_gate=12.0, rs_piece_min_area=10),
                                            stitch=True, backward=True, stitch_cfg=_ST_W6090)
VARIANTS["rec_mutualratio_rson_g10"] = dict(cfg=replace(_A04_MSR, detector_recursive="on", rs_piece_gate=10.0, rs_piece_min_area=10),
                                            stitch=True, backward=True, stitch_cfg=_ST_W6090)
VARIANTS["rec_mutualratio_rson_g14"] = dict(cfg=replace(_A04_MSR, detector_recursive="on", rs_piece_gate=14.0, rs_piece_min_area=10),
                                            stitch=True, backward=True, stitch_cfg=_ST_W6090)
VARIANTS["rec_mutualratio_rson_g8"] = dict(cfg=replace(_A04_MSR, detector_recursive="on", rs_piece_gate=8.0, rs_piece_min_area=10),
                                           stitch=True, backward=True, stitch_cfg=_ST_W6090)

# ===== V4.5 main line (11/18) =====
# online : rec_mutualratio (V4) + detection-layer recursive split ON with merge-back, pieces that fail the strict
#          detector re-judged with brightness gate 12 / area 10 + the detector's shape filters (continuation-only)
# offline: backward search -> ghost trim (median window, area cap 60) -> flex stitching
# plus every 11/17 bug fix (trace costs, eval N, merge-freeze F1-F5 -- merge freeze itself stays OFF)
_V45 = replace(_A04_MSR, detector_recursive="on", rs_piece_gate=12.0, rs_piece_min_area=10)
VARIANTS["v4_5"] = dict(cfg=_V45, ghost=True, flex=True, stitch=True, backward=True, stitch_cfg=_ST_W6090,
                        ghost_cfg=GhostConfig(**GHOST_LOOSE, area_max=60.0), ghost_after_backward=True)
# 11/18: V4.5 with the backward seed search replaced by reverse-time tracking (same tracker on the reversed frames);
# ghost trim BEFORE the extension so remainder starts are extension seeds and ends are real ends
VARIANTS["v4_5_rev"] = dict(cfg=_V45, ghost=True, flex=True, stitch=True, backward=False, reverse=True,
                            stitch_cfg=_ST_W6090, ghost_cfg=GhostConfig(**GHOST_LOOSE, area_max=60.0))
# 11/18: reverse extension enters the main line.  + dual-hypothesis gate (turning worms)
VARIANTS["v4_5_rev_dual"] = dict(VARIANTS["v4_5_rev"], cfg=replace(_V45, dual_hypothesis=True))
VARIANTS["v4_5_rev_dual2"] = dict(VARIANTS["v4_5_rev"], cfg=replace(_V45, dual_hypothesis=True, dual_v2=True))
# r3: the slow center only takes worm-level blobs (half of the dual2 ghost starts were slow-hypothesis matches on
# brightness 8-9 blobs)
VARIANTS["v4_5_rev_dual2b"] = dict(VARIANTS["v4_5_rev"], cfg=replace(_V45, dual_hypothesis=True, dual_v2=True,
                                                                     dual_min_bright=12.0, dual_bright_ratio=0.8))
# 11/18: frozen memory (continuation gates + slow-center check) + ghost motion/speck rule, on dual v2
_GH_MOTION = GhostConfig(**GHOST_LOOSE, area_max=60.0, motion_rule=True)
VARIANTS["v4_5_rev_dual2_mem"] = dict(VARIANTS["v4_5_rev"], ghost_cfg=_GH_MOTION,
                                      cfg=replace(_V45, dual_hypothesis=True, dual_v2=True, memory_ref=True))
VARIANTS["v4_5_rev_dual2_memsim"] = dict(VARIANTS["v4_5_rev"], ghost_cfg=_GH_MOTION,
                                         cfg=replace(_V45, dual_hypothesis=True, dual_v2=True, memory_ref=True, memory_sim=True))
VARIANTS["v4_5_rev_dual2_memarea"] = dict(VARIANTS["v4_5_rev"], ghost_cfg=_GH_MOTION,
                                          cfg=replace(_V45, dual_hypothesis=True, dual_v2=True, memory_ref=True, memory_bright=False))
VARIANTS["v4_5_rev_dual2_memarea_seed"] = dict(VARIANTS["v4_5_rev_dual2_memarea"], min_frag_real=3, out_min_real=5,
                                               out_min_real_ratio=0.25,
                                               cfg=replace(VARIANTS["v4_5_rev_dual2_memarea"]["cfg"], newseed_radius=40.0))
VARIANTS["v4_5_rev_dual2_memarea_filt"] = dict(VARIANTS["v4_5_rev_dual2_memarea"], min_frag_real=3, out_min_real=5,
                                               out_min_real_ratio=0.25)          # A only
VARIANTS["v4_5_rev_dual2_memarea_r40"] = dict(VARIANTS["v4_5_rev_dual2_memarea"],
                                              cfg=replace(VARIANTS["v4_5_rev_dual2_memarea"]["cfg"], newseed_radius=40.0))  # B only
VARIANTS["v4_5_rev_dual2_memarea_out"] = dict(VARIANTS["v4_5_rev_dual2_memarea"], out_min_real=5,
                                              out_min_real_ratio=0.25)           # output filter only (after stitching)
VARIANTS["v4_5_rev_dual2_memarea_out_fib"] = dict(VARIANTS["v4_5_rev_dual2_memarea_out"],
    cfg=replace(VARIANTS["v4_5_rev_dual2_memarea_out"]["cfg"], fiber_reject=True, fiber_cv=0.95, fiber_thick=1.4))
VARIANTS["v4_5_rev_dual2_memarea_out_fib2"] = dict(VARIANTS["v4_5_rev_dual2_memarea_out"],
    cfg=replace(VARIANTS["v4_5_rev_dual2_memarea_out"]["cfg"], fiber_reject=True, fiber_cv=0.90, fiber_thick=1.5))
VARIANTS["v4_5_seedrev_fib2"] = dict(VARIANTS["v4_5_rev_dual2_memarea_out_fib2"], reverse_mode="seed")
VARIANTS["sr_claimfix"] = dict(VARIANTS["v4_5_seedrev_fib2"], rev_cfg=ReverseConfig(claim_pos=True))
# 11/20 new split flow (overlap_split.py) on top of the current best candidate
VARIANTS["sr_os_log"] = dict(VARIANTS["v4_5_seedrev_fib2"], cfg=replace(VARIANTS["v4_5_seedrev_fib2"]["cfg"], overlap_split="log"))
VARIANTS["sr_os_on"] = dict(VARIANTS["v4_5_seedrev_fib2"], cfg=replace(VARIANTS["v4_5_seedrev_fib2"]["cfg"], overlap_split="on"))
_SRC = VARIANTS["sr_claimfix"]
def _os(**kw):
    return dict(_SRC, cfg=replace(_SRC["cfg"], overlap_split="on", overlap_mem_skip=True, overlap_cfg=kw))
VARIANTS["os2_pix_match"] = _os(method="gmm_pix", assign="match")
VARIANTS["os2_mu_direct"] = _os(method="gmm_mu", assign="direct")
VARIANTS["os2_joint_match"] = _os(method="gmm_joint", assign="match")
VARIANTS["os2_joint_direct"] = _os(method="gmm_joint", assign="direct")
VARIANTS["os2_joint_direct_m2"] = _os(method="gmm_joint", assign="direct", member_max_missed=2)
VARIANTS["os2_jdm2_diag"] = _os(method="gmm_joint", assign="direct", member_max_missed=2, diag=True)
VARIANTS["os3_jdm2_members"] = _os(method="gmm_joint", assign="direct", member_max_missed=2, trigger="members", diag=True)
VARIANTS["os4_mismatch"] = _os(method="gmm_joint", assign="direct", member_max_missed=2, trigger="members", diag=True,
                               rs_override="mismatch", min_share=0.4, dup_px=4.0)
VARIANTS["os4_always"] = _os(method="gmm_joint", assign="direct", member_max_missed=2, trigger="members", diag=True,
                             rs_override="always", min_share=0.4, dup_px=4.0)
VARIANTS["os5_always_padfix"] = _os(method="gmm_joint", assign="direct", member_max_missed=2, trigger="members", diag=True,
                                   rs_override="always", min_share=0.4, dup_px=4.0, pad_fix=True)
VARIANTS["os5_mismatch_padfix"] = _os(method="gmm_joint", assign="direct", member_max_missed=2, trigger="members", diag=True,
                                     rs_override="mismatch", min_share=0.4, dup_px=4.0, pad_fix=True)
_OS5 = VARIANTS["os5_always_padfix"]
VARIANTS["rs1_rawfiber"] = dict(_OS5, cfg=replace(_OS5["cfg"], fiber_reject=False, det_raw={"raw_fiber_reject": True}))
VARIANTS["rs2_rawfiber_fb"] = dict(_OS5, cfg=replace(_OS5["cfg"], fiber_reject=False,
                                                    det_raw={"raw_fiber_reject": True, "cleanup_fallback": True}))
VARIANTS["rs3_rawshape_all"] = dict(_OS5, cfg=replace(_OS5["cfg"], fiber_reject=False,
                                                     det_raw={"raw_fiber_reject": True, "cleanup_fallback": True, "shape_on_raw": True}))
_RF = {"raw_fiber_reject": True, "raw_fiber_elong": 5.0, "cleanup_fallback": True}
VARIANTS["rs4_fiber_elong_fb"] = dict(_OS5, cfg=replace(_OS5["cfg"], fiber_reject=False, det_raw=dict(_RF)))
VARIANTS["rs5_fiber_elong_fb_shape"] = dict(_OS5, cfg=replace(_OS5["cfg"], fiber_reject=False, det_raw=dict(_RF, shape_on_raw=True)))
VARIANTS["rs6_fiber_det_only"] = dict(_OS5, cfg=replace(_OS5["cfg"], fiber_reject=False, raw_fiber_in_dyn=False, det_raw=dict(_RF)))
VARIANTS["rs7_fiber_det_only_wmax3"] = dict(_OS5, cfg=replace(_OS5["cfg"], fiber_reject=False, raw_fiber_in_dyn=False,
                                                             det_raw=dict(_RF, raw_fiber_wmax=3.0)))
VARIANTS["rs8_fiber_dyn_wmax3"] = dict(_OS5, cfg=replace(_OS5["cfg"], fiber_reject=False, raw_fiber_dyn_wmax=3.0, det_raw=dict(_RF)))
_R8 = VARIANTS["rs8_fiber_dyn_wmax3"]
VARIANTS["rs9_childsep"] = dict(_R8, cfg=replace(_R8["cfg"], overlap_cfg=dict(_R8["cfg"].overlap_cfg, child_min_sep=3.0, keep_far_px=10.0)))
_R9 = VARIANTS["rs9_childsep"]
VARIANTS["rs10_swap_skipps"] = dict(_R9, cfg=replace(_R9["cfg"], velocity_swap="skip_pos_split"))
VARIANTS["rs10_swap_off"] = dict(_R9, cfg=replace(_R9["cfg"], velocity_swap="off"))
VARIANTS["rs11_perm_skipswap"] = dict(_R9, cfg=replace(_R9["cfg"], velocity_swap="skip_pos_split",
                                                       overlap_cfg=dict(_R9["cfg"].overlap_cfg, joint_perm_check=True)))
VARIANTS["rs12_swapfix"] = dict(_R9, cfg=replace(_R9["cfg"], velocity_swap_fix=True))
VARIANTS["rs13_swapfix_perm"] = dict(_R9, cfg=replace(_R9["cfg"], velocity_swap_fix=True,
                                                      overlap_cfg=dict(_R9["cfg"].overlap_cfg, joint_perm_check=True)))
_R13 = VARIANTS["rs13_swapfix_perm"]
VARIANTS["rs14_single_s75_g35"] = dict(_R13, cfg=replace(_R13["cfg"], overlap_cfg=dict(_R13["cfg"].overlap_cfg, single_gain=0.35, single_share_max=0.75)))
VARIANTS["rs14_single_s80"] = dict(_R13, cfg=replace(_R13["cfg"], overlap_cfg=dict(_R13["cfg"].overlap_cfg, single_gain=99.0, single_share_max=0.8)))
_R14 = VARIANTS["rs14_single_s75_g35"]
VARIANTS["rs15_single_staystitch"] = dict(_R14, stitch_cfg=replace(_R14.get("stitch_cfg", StitchConfig()), stay_max_speed=4.0))
VARIANTS["rs15b_staystitch_g8v6"] = dict(_R14, stitch_cfg=replace(_R14.get("stitch_cfg", StitchConfig()), stay_max_speed=6.0, stay_min_gap=8))
VARIANTS["rs16_single_retire1"] = dict(_R14, cfg=replace(_R14["cfg"], single_retire=1))
VARIANTS["rs16_single_retire3"] = dict(_R14, cfg=replace(_R14["cfg"], single_retire=3))
VARIANTS["rs17_retire_shared4"] = dict(_R14, cfg=replace(_R14["cfg"], single_retire_shared=4))
VARIANTS["rs18_freeze"] = dict(_R14, cfg=replace(_R14["cfg"], split_freeze_velocity=True))
VARIANTS["rs18_freeze_ep"] = dict(VARIANTS["rs18_freeze"], episode_swap=True)
VARIANTS["rs19_swapoff"] = dict(_R14, cfg=replace(_R14["cfg"], velocity_swap="off"))
VARIANTS["rs19_swapoff_ep"] = dict(VARIANTS["rs19_swapoff"], episode_swap=True, episode_cfg=dict(mode="gap", ratio=1.0))
VARIANTS["rs20_mutual_ep"] = dict(VARIANTS["rs19_swapoff"], episode_swap=True, episode_cfg=dict(mode="mutual"))
_R20 = VARIANTS["rs20_mutual_ep"]
# 11/23 深夜：逆向不因变暗停（种子逆向 + 逆向延伸两处），其余同 rs20
VARIANTS["rs28_revnofade"] = dict(_R20, rev_no_fade=True, rev_cfg=ReverseConfig(claim_pos=True, no_fade=True))
# 11/23 深夜：28 号文档的 bug 修复，每条一个变体（其余同 rs20），rs29_allfix = 全部
_GH_RAW = GhostConfig(**GHOST_LOOSE, area_max=60.0, motion_rule=True, motion_raw_area=40.0)
VARIANTS["rs28_joinshared"] = dict(_R20, rev_cfg=ReverseConfig(claim_pos=True, join_shared=True))
VARIANTS["rs28_ghostraw"] = dict(_R20, ghost_cfg=_GH_RAW)
VARIANTS["rs28_flexcheck"] = dict(_R20, stitch_cfg=replace(_R20["stitch_cfg"], flex_same_worm_px=8.0))
VARIANTS["rs28_outratio"] = dict(_R20, out_ratio_no_interp=True)
VARIANTS["rs28_seediso"] = dict(_R20, cfg=replace(_R20["cfg"], seed_iso="same_worm"))
VARIANTS["rs28_newseed30"] = dict(_R20, cfg=replace(_R20["cfg"], newseed_radius=30.0))
VARIANTS["rs28_osloser"] = dict(_R20, cfg=replace(_R20["cfg"], os_loser_vote=True))
VARIANTS["rs28_osdirect"] = dict(_R20, cfg=replace(_R20["cfg"], os_direct_check=True))
VARIANTS["rs28_osnearest"] = dict(_R20, cfg=replace(_R20["cfg"], overlap_cfg=dict(_R20["cfg"].overlap_cfg, member_nearest=True)))
VARIANTS["rs28_osbright"] = dict(_R20, cfg=replace(_R20["cfg"], overlap_cfg=dict(_R20["cfg"].overlap_cfg, child_bright="det")))
_ALLCFG = replace(_R20["cfg"], seed_iso="same_worm", newseed_radius=30.0, os_loser_vote=True, os_direct_check=True,
                  overlap_cfg=dict(_R20["cfg"].overlap_cfg, member_nearest=True, child_bright="det"))
VARIANTS["rs29_allfix"] = dict(_R20, cfg=_ALLCFG, rev_no_fade=True,
                               rev_cfg=ReverseConfig(claim_pos=True, no_fade=True, join_shared=True), ghost_cfg=_GH_RAW,
                               stitch_cfg=replace(_R20["stitch_cfg"], flex_same_worm_px=8.0), out_ratio_no_interp=True)
# 11/23 深夜：全部修复 + 暗斑一次播种（目标：暗虫只要抓到一次就行）
VARIANTS["rs30_dimseed"] = dict(VARIANTS["rs29_allfix"], cfg=replace(_ALLCFG, dim_seed=True))
# 11/24 episode swap 也要"清理前同一个大亮斑"的接触证据（和重合切分的单虫判断一样）
VARIANTS["rs31_epblob"] = dict(VARIANTS["rs30_dimseed"], episode_cfg=dict(mode="mutual", same_blob=True))
VARIANTS["rs21_epblob"] = dict(VARIANTS["rs20_mutual_ep"], episode_cfg=dict(mode="mutual", same_blob=True))
# 11/24 切分检查：小单虫不递归切 / 逆向不抄别的轨道的点
VARIANTS["rs32_rsmin"] = dict(VARIANTS["rs31_epblob"], cfg=replace(VARIANTS["rs31_epblob"]["cfg"], rs_min_raw_area=120.0))
VARIANTS["rs32_revdedup"] = dict(VARIANTS["rs31_epblob"], rev_cfg=replace(VARIANTS["rs31_epblob"].get("rev_cfg", ReverseConfig()), drop_coincident=True))
VARIANTS["rs32_both"] = dict(VARIANTS["rs32_rsmin"], rev_cfg=VARIANTS["rs32_revdedup"]["rev_cfg"])
# 11/24 非墙边断点设为回溯条件
VARIANTS["rs33_bk"] = dict(VARIANTS["rs32_both"], cfg=replace(VARIANTS["rs32_both"]["cfg"], break_backtrack=True))
# 11/24 审核（34 号）：回溯修复（暗斑播种历史进快照）+ 等价提速（跳过不起作用的交换、交换从那一帧重跑、按帧缓存）
VARIANTS["rs34_bkfix"] = dict(VARIANTS["rs33_bk"], cfg=replace(VARIANTS["rs33_bk"]["cfg"], bk_fix=True))
# 11/24 审核（34 号）：逆向去重 v2（先记 claimed 再去重复点，间隔 > max_gap 截断；不改变别的种子的逆向走和接上关系）
# 11/24 晚（35 号）：断点处换候选（放宽 2R、按相似度取前 3 个，先试候选、不行再 flip/swap）+ 保留选中世界的快照
VARIANTS["rs35_bkcand"] = dict(VARIANTS["rs34_bkfix"], cfg=replace(VARIANTS["rs34_bkfix"]["cfg"], bk_cand=True, bk_keep_hist=True))
VARIANTS["rs35_bkcand_dup"] = dict(VARIANTS["rs34_bkfix"], cfg=replace(VARIANTS["rs34_bkfix"]["cfg"], bk_cand=True, bk_keep_hist=True, bk_dup_after_break=True))
# 11/24 夜（36 号）：幽灵轨窗口方差规则（乱跳：面积cv>0.35 且 速度cv>0.5 且 直线度<0.5；不动且弱：速度<1.5 且 亮度<15）
VARIANTS["rs36_var"] = dict(VARIANTS["rs35_bkcand_dup"], ghost_cfg=replace(VARIANTS["rs35_bkcand_dup"]["ghost_cfg"], var_rule=True))
# 11/24 深夜 纯 bug 修复（38/39 号）：骑的判定（逆向按绝对帧、出生按原轨道）+ 逆向不许走回被剪掉的点
VARIANTS["rs37_ridefix"] = dict(VARIANTS["rs36_var"], ghost_cfg=replace(VARIANTS["rs36_var"]["ghost_cfg"], var_ride_fix=True))
VARIANTS["rs37_revskip"] = dict(VARIANTS["rs36_var"], rev_skip_trimmed=True)
VARIANTS["rs37_bugfix"] = dict(VARIANTS["rs37_ridefix"], rev_skip_trimmed=True)
# 11/24 深夜：底层 bug——久丢的轨道（半径大、距离代价被压低）在互选列比率检验里否决真主人 -> 主人断开、原地重播。
# 用 11/22 已有的开关 mutual_stale_k=4（rs23_staleveto4，一直没进版本线）。rs38_all = 再叠 rs37 的三个幽灵剪纯 bug 修复
VARIANTS["rs38_stale"] = dict(VARIANTS["rs36_var"], cfg=replace(VARIANTS["rs36_var"]["cfg"], mutual_stale_k=4))
VARIANTS["rs38_all"] = dict(VARIANTS["rs38_stale"], ghost_cfg=VARIANTS["rs37_bugfix"]["ghost_cfg"], rev_skip_trimmed=True)
# 11/24 深夜 底层两个 bug（39 号）：① 久丢轨道否决真主人（mutual_stale_k，k=1：上一帧还在的轨道不会被外推中的轨道否决）
# ② 真主人被否决的那一帧，它的块上又播了新种子（seed_iso_wanted）。rs39_fix = 两个都修 + rs37 的幽灵剪三个纯 bug
VARIANTS["rs39_stale1"] = dict(VARIANTS["rs36_var"], cfg=replace(VARIANTS["rs36_var"]["cfg"], mutual_stale_k=1))
VARIANTS["rs39_wanted"] = dict(VARIANTS["rs36_var"], cfg=replace(VARIANTS["rs36_var"]["cfg"], seed_iso_wanted=True))
VARIANTS["rs39_fix"] = dict(VARIANTS["rs37_bugfix"], cfg=replace(VARIANTS["rs36_var"]["cfg"], mutual_stale_k=1, seed_iso_wanted=True))
# 11/25 A13 三组（41 号 M25）：对照 = k=1 + 挡播种只认丢失 <=3 帧的声明者；实验 = 对照 + 久丢后连续 2 帧才恢复两项权限；
# 字面 = M20 原意（两项权限都用"丢失 <=3 且不在恢复期"）。离线都用 rs37_bugfix 的离线
_C40 = replace(VARIANTS["rs36_var"]["cfg"], mutual_stale_k=1, seed_iso_wanted=True, seed_wanted_max_missed=3)
VARIANTS["rs40_ctrl"] = dict(VARIANTS["rs37_bugfix"], cfg=_C40)
VARIANTS["rs40_recov2"] = dict(VARIANTS["rs37_bugfix"], cfg=replace(_C40, trust_recover_k=2))
VARIANTS["rs40_literal"] = dict(VARIANTS["rs37_bugfix"], cfg=replace(_C40, mutual_stale_k=4, trust_recover_k=2))
# 11/25：正常搜索半径 16 -> 20；单独丢的断点也回溯（只换候选）；逆向跳变上限 16 -> 20；离线拼接先关掉（主要管墙，修别的功能时关）
VARIANTS["rs41_r20"] = dict(VARIANTS["rs40_ctrl"], cfg=replace(VARIANTS["rs40_ctrl"]["cfg"], search_base_radius=20.0))
VARIANTS["rs41_all"] = dict(VARIANTS["rs40_ctrl"], cfg=replace(VARIANTS["rs40_ctrl"]["cfg"], search_base_radius=20.0, bk_isolated=True),
                            rev_cfg=replace(VARIANTS["rs40_ctrl"]["rev_cfg"], jump_px=20.0), stitch=False)
VARIANTS["rs46_contact_guard"] = dict(VARIANTS["rs41_all"], ghost_cfg=replace(
    VARIANTS["rs41_all"]["ghost_cfg"], var_contact_guard=True))
_safe_base = dict(VARIANTS["rs46_contact_guard"], out_no_interp=True)
_safe_cfg = replace(_safe_base["cfg"], max_missed_frames=5, break_backtrack=False)
VARIANTS["rs49_control"] = dict(_safe_base, cfg=_safe_cfg)
VARIANTS["rs49_events"] = dict(_safe_base, cfg=replace(_safe_cfg, bk_safe_events=True, bk_by_event=True))
VARIANTS["rs49_seed"] = dict(_safe_base, cfg=replace(VARIANTS["rs49_events"]["cfg"],bk_attach_seed=True))
VARIANTS["rs50_retry5"] = dict(VARIANTS["rs49_seed"], cfg=replace(VARIANTS["rs49_seed"]["cfg"], bk_retry_limit=5))
VARIANTS["rs51_pair"] = dict(VARIANTS["rs50_retry5"], cfg=replace(VARIANTS["rs50_retry5"]["cfg"], bk_pair_compare=True))
VARIANTS["rs54_confirmed"] = dict(VARIANTS["rs51_pair"])
VARIANTS["rs56_mainline"] = dict(VARIANTS["rs54_confirmed"], stitch_confirmed=True)
VARIANTS["rs57_reacquire"] = dict(VARIANTS["rs54_confirmed"],
    cfg=replace(VARIANTS["rs54_confirmed"]["cfg"], missed_distance_decay=0.5, protect_continuous_claims=True))
VARIANTS["rs57_reacquire_ride"] = dict(VARIANTS["rs57_reacquire"], duplicate_ride=True)
# 原图后处理可分别在固定主线 / 断轨距离衰减实验上单独开关。
VARIANTS["rs58_raw"] = dict(VARIANTS["rs54_confirmed"], raw_output_review=True)
VARIANTS["rs58_raw_stitch"] = dict(VARIANTS["rs56_mainline"], raw_output_review=True)
VARIANTS["rs59_seed_events"] = dict(VARIANTS["rs57_reacquire"],cfg=replace(VARIANTS["rs57_reacquire"]["cfg"],
    seed_start_open=True,weak_trial_frames=3,bk_anomaly_events=True))
VARIANTS["rs60_fixed"] = dict(VARIANTS["rs59_seed_events"], raw_output_review=True, stitch_confirmed=True,
    rev_cfg=replace(VARIANTS["rs59_seed_events"]["rev_cfg"], max_gap=VARIANTS["rs59_seed_events"]["cfg"].max_missed_frames))
VARIANTS["rs61_fast"] = dict(VARIANTS["rs59_seed_events"], cfg=replace(VARIANTS["rs59_seed_events"]["cfg"], fast_reacquire=True))
VARIANTS["rs62_coast"] = dict(VARIANTS["rs61_fast"], cfg=replace(VARIANTS["rs61_fast"]["cfg"], contact_coast=True))
# 11/26 t 快照候选（默认关离线拼接、撤除 p 事后硬改表补丁；暗虫入 active 享受局部续接但未转正零抢夺权）
VARIANTS["rs63_cand"] = dict(
    VARIANTS["rs57_reacquire"],
    duplicate_ride=True,
    cfg=replace(
        VARIANTS["rs57_reacquire"]["cfg"],
        seed_start_open=True,
        bk_anomaly_events=True,
        dim_probation=4,
        fast_reacquire=True,
        contact_coast=True,
        no_split_claim_priority=True,
        weak_lost_cap=True,
    ),
    ghost_cfg=replace(VARIANTS["rs57_reacquire"]["ghost_cfg"], var_raw_spot_guard=True),
    rev_cfg=replace(VARIANTS["rs57_reacquire"]["rev_cfg"], max_gap=VARIANTS["rs57_reacquire"]["cfg"].max_missed_frames),
)
VARIANTS["rs64_cand"] = dict(
    VARIANTS["rs63_cand"],
    ghost_cfg=replace(VARIANTS["rs63_cand"]["ghost_cfg"], var_peak_motion_guard=True),
)
VARIANTS["rs64_coast_guard"] = dict(
    VARIANTS["rs64_cand"], cfg=replace(VARIANTS["rs64_cand"]["cfg"], coast_forward_gate=True),
)
# 11/26 x 快照：统一干净状态锚点 + 运动学自洽快续接 + 共骑超9帧复核修复 + 方差离群单点不断号
VARIANTS["rs67_unified"] = dict(
    VARIANTS["rs64_cand"],
    cfg=replace(
        VARIANTS["rs64_cand"]["cfg"],
        coast_forward_gate=True,
        clean_state_anchor=True,
        kinematic_fast_reacquire=True,
    ),
)
# 11/26 y 快照：三轨少虫判别与真实代价修复 + 绝对差分方差剪 + 自适应跨帧偶极子局部补检 + 防开放水域单帧180度倒跳
VARIANTS["rs68_cand"] = dict(
    VARIANTS["rs67_unified"],
    cfg=replace(
        VARIANTS["rs67_unified"]["cfg"],
        os_multi_member_fix=True,
        dipole_continuation=True,
        anti_backward_jump=True,
    ),
    ghost_cfg=replace(
        VARIANTS["rs67_unified"]["ghost_cfg"],
        var_abs_rule=True,
    ),
)
VARIANTS["rs68_cand_stitch"] = dict(
    VARIANTS["rs68_cand"],
    stitch_confirmed=True,
    stitch_cfg=replace(
        VARIANTS["rs56_mainline"]["stitch_cfg"],
        base_radius=20.0,
        stay_max_speed=3.5,
        stay_min_gap=4,
        stay_open_only=True,
        fair_radius_norm=False,
        stub_gap_scale=2.0,
        w_direction=0.08,
        flex_max_step_px=24.0,
    ),
)
# 11/27 六项自检漏洞修复：恢复逆向 max_gap=12 + 幽灵剪直游真虫保护 + 并排双虫防误删 + coast 不弹非切分实测点 + 无主冲突择优 + 拼接近距减速放行
VARIANTS["rs69_fix"] = dict(
    VARIANTS["rs68_cand"],
    parallel_worm_guard=True,
    cfg=replace(
        VARIANTS["rs68_cand"]["cfg"],
        coast_keep_real_obs=True,
        bk_resolve_free_conflict=True,
    ),
    ghost_cfg=replace(
        VARIANTS["rs68_cand"]["ghost_cfg"],
        orig_motion_guard=True,
    ),
    rev_cfg=VARIANTS["rs57_reacquire"]["rev_cfg"],
)
VARIANTS["rs69_fix_stitch"] = dict(
    VARIANTS["rs69_fix"],
    stitch_confirmed=True,
    stitch_cfg=replace(
        VARIANTS["rs56_mainline"]["stitch_cfg"],
        base_radius=20.0,
        stay_max_speed=3.5,
        stay_min_gap=15,
        stay_open_only=True,
        fair_radius_norm=False,
        stub_gap_scale=2.5,
        w_direction=0.05,
        flex_max_step_px=24.0,
    ),
)
# 11/27 T1a 拼接与墙几何：每项单独一个变体（都基于 rs69_fix_stitch），t1a_all 为五项合并
_T1A = {
    "t1a_wall": dict(wall_mode="mixture"),
    "t1a_perim": dict(perim_true_dist=True),
    "t1a_cross": dict(crossing_check=True),
    "t1a_stay": dict(stay_side_k=3.0),
    "t1a_revgate": dict(rev_gate="min"),
    "t1a_revgate_max": dict(rev_gate="max"),
    "t1a_all": dict(wall_mode="mixture", perim_true_dist=True, crossing_check=True, stay_side_k=3.0, rev_gate="min"),
    "t1a_core": dict(perim_true_dist=True, crossing_check=True, stay_side_k=3.0, rev_gate="min"),
    "t1_final": dict(perim_true_dist=True, crossing_check=True, stay_side_k=3.0, rev_gate="max"),
}
for _name, _kw in _T1A.items():
    VARIANTS[_name] = dict(VARIANTS["rs69_fix_stitch"],
                           stitch_cfg=replace(VARIANTS["rs69_fix_stitch"]["stitch_cfg"], **_kw))
# 11/27 T1b 幽灵：锚定一类密度 + 迟滞游程（ghost_cluster.py）替换 ghost_trim 两遍规则，其余同 rs69_fix_stitch
for _name, _kw in {"t1b_cluster": {}, "t1b_cluster_k8": dict(enter_k=8),
                   "t1b_cluster_est": dict(anchor="established"),
                   "t1b_cluster_gen": dict(norm="global", anchor="established", contact_guard=False)}.items():
    VARIANTS[_name] = dict(VARIANTS["rs69_fix_stitch"], ghost_mode="cluster",
                           cluster_cfg=ClusterGhostConfig(orient=os.environ.get("GHOST_ORIENT") == "1", **_kw))
# 11/28 T2a 逆向收口：逆向逐步行走用自身速度门替换 jump_px；joined_shared 尾部校验（都叠在 t1_final 上）
for _name, _kw in {"t2a_gate": dict(own_speed_gate="max"), "t2a_gate_min": dict(own_speed_gate="min"),
                   "t2a_tail": dict(shared_tail_check=True),
                   "t2a_both": dict(own_speed_gate="max", shared_tail_check=True)}.items():
    VARIANTS[_name] = dict(VARIANTS["t1_final"], rev_cfg=replace(VARIANTS["t1_final"]["rev_cfg"], **_kw))
VARIANTS["t2b_copy"] = dict(VARIANTS["t1_final"], reverse_copy=True)   # 11/28 T2b 轻量对照：20261125_A 逆向复制正向
# 11/28 T3 在线快测：基线 t2_final = t1_final + joined_shared 尾部校验（T2a 唯一通过的一项）
VARIANTS["t2_final"] = VARIANTS["t2a_tail"]
# 11/29 W2 P1：逆向复制叠在 t2_final 上；_local 只让与 walker 有交互的代理进帧循环（逐项同结果，只省时间）
VARIANTS["t2f_copy"] = dict(VARIANTS["t2_final"], reverse_copy=True)
VARIANTS["t2f_copy_local"] = dict(VARIANTS["t2f_copy"], reverse_copy_local=True)
# 11/28 复核：尾部校验在逆向轨无真实点的帧上改用插值行走比较（原来这些帧不检查）
VARIANTS["t2_tail_interp"] = dict(VARIANTS["t2_final"], rev_cfg=replace(VARIANTS["t2_final"]["rev_cfg"], shared_tail_interp=True))
# 11/28 复核：尾部校验拒绝时逆向行走停下，不再穿过 G 的跨度留下 G 的点
VARIANTS["t2_tail_stop"] = dict(VARIANTS["t2_tail_interp"], rev_cfg=replace(VARIANTS["t2_tail_interp"]["rev_cfg"], shared_tail_stop=True))
_T2F = VARIANTS["t2_final"]["cfg"]
_PCA_ON = dict(patch_sim="pca", patch_pca_max=True, patch_clean_template=True, patch_neutral=0.15)
VARIANTS["t3_coast"] = dict(VARIANTS["t2_final"], cfg=replace(_T2F, coast_keep_nonsplit=True))
VARIANTS["t3_defer"] = dict(VARIANTS["t2_final"], cfg=replace(_T2F, mutual=dict(_T2F.mutual, defer=True)))
for _w in (30, 45):
    VARIANTS[f"t3_po{_w}"] = dict(VARIANTS["t3_defer"], cfg=replace(VARIANTS["t3_defer"]["cfg"], orient_cost=_w / 100, **_PCA_ON))
# 11/28 第三轮 Step 4 定板主线：t1_final + 尾部校验（插值行走）。在线与 rs69_fix_stitch 相同（T3.1 删掉的开关在 rs69 上从未生效）。
# 拒绝即停（t2_tail_stop）、coast 修复、defer/PCA/朝向代价全长不胜出，保留为开关；v2_po30 是带朝向代价的备选（见 design/04 Step 4）。
VARIANTS["v2_clean_mainline"] = VARIANTS["t2_tail_interp"]
VARIANTS["v2_po30"] = dict(VARIANTS["t3_po30"], rev_cfg=VARIANTS["t2_tail_interp"]["rev_cfg"])
# 11/30 第五轮（按主线规则，把符合主线的开关都打开跑一遍全量）。t2_final 之上：
#   在线 2：拿不准先等（defer）、PCA 旋转对齐外观 + 指数朝向代价（=v2_po30 的在线部分）、连续主人优先（fresh priority）
#   在线 1：切分去重时干净连续轨优先、M>=3 成员同样做虫数判别
#   在线 4：回溯第二级不再整体保护相遇中的轨，只保护此前走稳且连续的老主人（bk_contact_pair，修 93/101 类抢夺）
#   离线 5：无监督幽灵聚类（t1b_cluster_gen 口径，四特征；第 5 特征有权重抵消缺陷，不开）
#   环境变量另开：RECORD_SHAPE=1（透传）、PATCH_SCALE_FREE=1 + SCENE_SCALE_JSON（外观窗口按体长、去开关门）
#   逆向（11/30：逆向必须与正向完全等价）：不用逐种子单轨倒走，改为整段倒序重跑同一追踪器，所有虫靠相似度竞争
VARIANTS["r5_mainline_on"] = dict(
    VARIANTS["t2_final"],
    cfg=replace(_T2F, mutual=dict(_T2F.mutual, defer=True), orient_cost=0.30, **_PCA_ON,
                mutual_fresh_priority=True, bk_contact_pair=True, bk_wall_px=-1.0,   # 回溯离墙也触发（11/30）
                overlap_cfg=dict(_T2F.overlap_cfg, clean_member_priority=True, multi_member_model_select=True,
                                 flux_count=True, flux_wait=10)),   # 先按总亮度数几只再切；块里没分到的等 10 帧（11/30 对照：10/15/20 无差别，均优于 0）
    ghost_mode="cluster",
    cluster_cfg=ClusterGhostConfig(orient=False, norm="global", anchor="established", contact_guard=False,
                                   contact_mode="interp"),   # 相遇帧特征插值（11/30：25/32）
    rev_cfg=replace(VARIANTS["t2_final"]["rev_cfg"], own_speed_gate="self"),   # 逆向倒走只用这只虫自己的速度（11/30）
    duplicate_ride=False,   # 11/30：共骑不用剪刀，在线等 + 回溯接回（flux_wait）
    reverse_mode=None)   # 逆向 = 同一追踪器、同一配置在倒序帧上整段重跑（与正向完全等价，含回溯、切分、互选）
# 11/30 目标：种子逆向，机制与正向等价（互选 / 切分 / 回溯 / 偶极），正向算好的轨迹在互选时按相似度参与竞争。
# = reverse_copy（正向观测从存档重建，逐帧作为竞争者）+ 打开回溯（正向观测在台账里记为有主）+ 只让有交互的正向轨入帧（P1）
VARIANTS["r5_seedcopy"] = dict(VARIANTS["r5_mainline_on"], reverse_mode="seed", reverse_copy=True,
                               reverse_copy_local=True, reverse_copy_bk=True)
# 12/01 回溯"合租" + 交汇三处修复：专属子块保护（os_protect_children）、合租原始连通域口径与去硬门槛、物理贴墙外推
VARIANTS["r5_share"] = dict(VARIANTS["r5_mainline_on"], cfg=replace(VARIANTS["r5_mainline_on"]["cfg"],
    bk_share=True, os_protect_children=True, wall_slide_physical=True))
# 12/01 第五轮综合候选（r5_v2）：在 r5_seedcopy 上合并交汇三修复 + 背景自标定视觉运动 EM+HMM 幽灵检测（端段剪除、中段连续不断号）
VARIANTS["r5_v2"] = dict(
    VARIANTS["r5_seedcopy"],
    cfg=replace(VARIANTS["r5_seedcopy"]["cfg"], bk_share=True, os_protect_children=True, wall_slide_physical=True),
    cluster_cfg=ClusterGhostConfig(
        mode="bg_visual_hmm",
        tail_only_cut=True,
        orient=False,
        contact_guard=False,
        contact_mode="interp",
    ),
)
# 12/01 Layer-1 最小通用修复（r5_v3）：2D 加性模板子集切分 + 持久化干净模板 + 切分局部保留不连坐
# + 合租算全大斑已有主人与真实落点代价 + 解锁合租回滚 + 等待期重试 + 逆向证据同步
VARIANTS["r5_v3"] = dict(
    VARIANTS["r5_v2"],
    cfg=replace(
        VARIANTS["r5_v2"]["cfg"],
        bk_share_v2=True,
        split_freeze_velocity=True,
        overlap_cfg=dict(
            VARIANTS["r5_v2"]["cfg"].overlap_cfg,
            persist_clean_tmpl=True,
            spatial_flux_subset=True,
            partial_child_keep=True,
        ),
    ),
)
# 12/02 Layer-2 通用交汇与离线收口（r5_v4）：
# 1) pos_split 无量纲惯性阻尼速度更新 (alpha=0.25) 取代硬冻结，避免单帧清零也避免多帧飞离
# 2) 合并块内等待外推指数衰减 (0.75)，避免等待 10 帧飞离合并块
# 3) 逆向挂点遇阻超 max_gap=6 帧即止，根除 103 条轨迹起点被拖远及跨百帧假接回
# 4) 近墙周长拼接不丢水域内直线路径（弯道弦长兜底）+ 同向首尾对称中点速度外推
VARIANTS["r5_v4"] = dict(
    VARIANTS["r5_v3"],
    cfg=replace(
        VARIANTS["r5_v3"]["cfg"],
        split_freeze_velocity=False,
        split_vel_alpha=0.25,
        flux_wait_damp=0.75,
    ),
    reverse_attach_max_gap=6,
    stitch_cfg=replace(
        VARIANTS["r5_v3"]["stitch_cfg"],
        fair_radius_norm=True,
        perim_chord_fallback=True,
        midpoint_velocity=True,
    ),
)
# 12/02 r5_v5：四项硬门槛无量纲化替换（均默认关）：
# 1) backward_soft_loss: 用按体长无量纲的连续倒退代价替换 _backward_jump_veto 五道硬门槛（跨 missed 生效）
# 2) wall_slide_physical (stitch): 离线拼接同步在线物理贴墙规则，远离墙时保留原速度
# 3) speed_scaled_radius (stitch): 同向前行纵向半径与周长宽容带按虫速自然缩放，保持横向严格约束
# 4) bk_share_v3: 合租倒退代价取瞬时速度与接触前稳态速度之强项 + 合租客体短期不反抢原主人
VARIANTS["r5_v5"] = dict(
    VARIANTS["r5_v4"],
    cfg=replace(
        VARIANTS["r5_v4"]["cfg"],
        backward_soft_loss=True,
        bk_share_v3=True,
    ),
    stitch_cfg=replace(
        VARIANTS["r5_v4"]["stitch_cfg"],
        wall_slide_physical=True,
        speed_scaled_radius=True,
    ),
)
# 12/02 r5_v6（在 r5_v5 上新增两项离线通用升级，均默认关）：
# 1) trim_end_burr + ghost_after_reverse: 幽灵端段切口稀疏毛边修齐 + 逆向挂点后的头部再过一遍已拟合的幽灵判别
# 2) soft_stitch: 无量纲连续横向代价 + 去中点/半径双端硬速度门 + 贴墙/直线统一方向惩罚 + 稀疏独苗平滑放宽
VARIANTS["r5_v6"] = dict(
    VARIANTS["r5_v5"],
    ghost_after_reverse=True,
    cluster_cfg=replace(
        VARIANTS["r5_v5"]["cluster_cfg"],
        trim_end_burr=True,
        cut_strong_mid_ghost=True,
    ),
    stitch_cfg=replace(
        VARIANTS["r5_v5"]["stitch_cfg"],
        soft_stitch=True,
        strong_stitch=False,
    ),
)
VARIANTS["r5_v6_strong"] = dict(
    VARIANTS["r5_v6"],
    stitch_cfg=replace(VARIANTS["r5_v6"]["stitch_cfg"], strong_stitch=True),
)
# 12/02 r5_v7（第五轮收口主线，所有新增开关均默认关）：
# 1) 在线交汇小修：保留 GMM + 1.0 加法 + 最小间距骨架，仅对轻度已拆斑块放行(keep_clean_rsplit) +
#    子集选择补齐无量纲运动与状态未观测代价(subset_map_loss)，根治 T46 第 1991 帧抢位与三虫十字换号；
# 2) 离线两阶段自标定暗虫恢复：在 Tier-1 幽灵清理+全局拼接完成后，基于续轨非可疑暗帧自标定暗虫模型，
#    先做双向暗虫桥接(Tier-2A)，再对空旷区域残余暗虫起轨并做对称逆向延伸(Tier-2B)。
from offline_dim_rescue import OfflineDimConfig
VARIANTS["r5_v7"] = dict(
    VARIANTS["r5_v6"],
    cfg=replace(
        VARIANTS["r5_v6"]["cfg"],
        overlap_cfg=dict(
            VARIANTS["r5_v6"]["cfg"].overlap_cfg,
            subset_map_loss=True,
            keep_clean_rsplit=True,
        ),
    ),
    offline_dim_cfg=OfflineDimConfig(enabled=True, bridge_gaps=True, track_residual=True, strong_mode=False),
)
VARIANTS["r5_v7_strong"] = dict(
    VARIANTS["r5_v7"],
    stitch_cfg=replace(VARIANTS["r5_v7"]["stitch_cfg"], strong_stitch=True),
    offline_dim_cfg=OfflineDimConfig(enabled=True, bridge_gaps=True, track_residual=True, strong_mode=True),
)
# 12/02 最终收口主线（r5_final / r5_final_strong）：
# 在线沿用经五轮磨合最稳的 r5_v4，离线叠加全套纯正增益收口（健康尾保护幽灵清洗 + 逆向后复核 +
# 无量纲连续软拼接 + 两阶段自标定暗虫桥接与空旷残余暗虫对称逆向）。
VARIANTS["r5_final"] = dict(
    VARIANTS["r5_v4"],
    ghost_after_reverse=True,
    cluster_cfg=replace(
        VARIANTS["r5_v4"]["cluster_cfg"],
        trim_end_burr=True,
        cut_strong_mid_ghost=True,
    ),
    stitch_cfg=replace(
        VARIANTS["r5_v4"]["stitch_cfg"],
        wall_slide_physical=True,
        speed_scaled_radius=True,
        soft_stitch=True,
        strong_stitch=False,
    ),
    offline_dim_cfg=OfflineDimConfig(enabled=True, bridge_gaps=True, track_residual=True, strong_mode=False),
)
VARIANTS["r5_final_strong"] = dict(
    VARIANTS["r5_final"],
    stitch_cfg=replace(VARIANTS["r5_final"]["stitch_cfg"], strong_stitch=True),
    offline_dim_cfg=OfflineDimConfig(enabled=True, bridge_gaps=True, track_residual=True, strong_mode=True),
)
VARIANTS["r5_v8"] = dict(
    VARIANTS["r5_v7_strong"],
    cfg=replace(VARIANTS["r5_v4"]["cfg"],
                overlap_cfg=dict(VARIANTS["r5_v4"]["cfg"].overlap_cfg, assign="continuity")),
)
# 11/30 等待长度对照：块里没分到观测的轨等 0（= 常规外推上限 5）/ 10 / 15 / 20 帧
for _w in (0, 10, 15, 20):
    VARIANTS[f"r5_wait{_w}"] = dict(VARIANTS["r5_mainline_on"], cfg=replace(VARIANTS["r5_mainline_on"]["cfg"],
        overlap_cfg=dict(VARIANTS["r5_mainline_on"]["cfg"].overlap_cfg, flux_wait=_w)))
# 11/30 第五轮单项对照（只叠一个开关在 t2_final 上，用于归因）
VARIANTS["r5_only_fresh"] = dict(VARIANTS["t2_final"], cfg=replace(_T2F, mutual_fresh_priority=True))
VARIANTS["r5_only_contact"] = dict(VARIANTS["t2_final"], cfg=replace(_T2F, bk_contact_pair=True))
VARIANTS["rs58_decay_raw"] = dict(VARIANTS["rs57_reacquire"], raw_output_review=True)

VARIANTS["rs49_observe"] = dict(_safe_base, cfg=replace(VARIANTS["rs49_events"]["cfg"], bk_observe_only=True))
VARIANTS["rs40_nostitch"] = dict(VARIANTS["rs40_ctrl"], stitch=False)
VARIANTS["rs35_cand_nohist"] = dict(VARIANTS["rs34_bkfix"], cfg=replace(VARIANTS["rs34_bkfix"]["cfg"], bk_cand=True))
VARIANTS["rs32_both_dv2"] = dict(VARIANTS["rs32_both"], rev_cfg=replace(VARIANTS["rs32_both"]["rev_cfg"], drop_v2=True))
VARIANTS["rs34_bkfix_dv2"] = dict(VARIANTS["rs34_bkfix"], rev_cfg=replace(VARIANTS["rs34_bkfix"]["rev_cfg"], drop_v2=True))
VARIANTS["rs21_timeline"] = dict(_R20, cfg=replace(_R20["cfg"], timeline=True,
                                 overlap_cfg=dict(_R20["cfg"].overlap_cfg, tl_share_max=0.9)))
VARIANTS["rs21_timeline_dup2"] = dict(VARIANTS["rs21_timeline"], cfg=replace(VARIANTS["rs21_timeline"]["cfg"], tl_dup_w=2.0))
VARIANTS["rs21_timeline_dup3"] = dict(VARIANTS["rs21_timeline"], cfg=replace(VARIANTS["rs21_timeline"]["cfg"], tl_dup_w=3.0))
VARIANTS["rs22_mhyp"] = dict(_R20, cfg=replace(_R20["cfg"], mhyp=True))
VARIANTS["rs22_mhyp_tl15"] = dict(VARIANTS["rs21_timeline_dup3"], cfg=replace(VARIANTS["rs21_timeline_dup3"]["cfg"], mhyp=True, tl_k=15))
VARIANTS["rs23_staleveto4"] = dict(_R20, cfg=replace(_R20["cfg"], mutual_stale_k=4))
VARIANTS["rs24_patch_shift"] = dict(_R20, cfg=replace(_R20["cfg"], patch_sim="shift"))
# 11/23 task A: mutual vote "拿不准就先等，其他的选完再选它" (defer stage after the ratio-tested rounds stall)
VARIANTS["rs25_defer"] = dict(_R20, cfg=replace(_R20["cfg"], mutual=dict(_R20["cfg"].mutual, defer=True)))
VARIANTS["rs25_defer_fresh4"] = dict(_R20, cfg=replace(_R20["cfg"], mutual=dict(_R20["cfg"].mutual, defer=True, defer_fresh_k=4)))
VARIANTS["rs25_defer_stale4"] = dict(_R20, cfg=replace(_R20["cfg"], mutual_stale_k=4,
                                     mutual=dict(_R20["cfg"].mutual, defer=True)))
VARIANTS["rs25_hungleft"] = dict(_R20, cfg=replace(_R20["cfg"], mutual=dict(_R20["cfg"].mutual, fallback_hungarian=True)))
# 11/23 检验：多时间线能不能解决断点 1（新规则下暗虫漏了、两条轨道抢一个光斑）——只是把已有开关叠在 rs25 上
_TLD = dict(tl_share_max=0.9)
VARIANTS["rs26_defer_tl"] = dict(VARIANTS["rs25_defer"], cfg=replace(VARIANTS["rs25_defer"]["cfg"], timeline=True, tl_dup_w=3.0,
                                 overlap_cfg=dict(VARIANTS["rs25_defer"]["cfg"].overlap_cfg, **_TLD)))
VARIANTS["rs26_defer_mhyp_tl15"] = dict(VARIANTS["rs26_defer_tl"], cfg=replace(VARIANTS["rs26_defer_tl"]["cfg"], mhyp=True, tl_k=15))
VARIANTS["rs26_fresh4_tl"] = dict(VARIANTS["rs25_defer_fresh4"], cfg=replace(VARIANTS["rs25_defer_fresh4"]["cfg"], timeline=True, tl_dup_w=3.0,
                                  overlap_cfg=dict(VARIANTS["rs25_defer_fresh4"]["cfg"].overlap_cfg, **_TLD)))
VARIANTS["os2_joint_match_m2"] = _os(method="gmm_joint", assign="match", member_max_missed=2)
VARIANTS["sr_os_on_shape"] = dict(VARIANTS["v4_5_seedrev_fib2"], cfg=replace(VARIANTS["v4_5_seedrev_fib2"]["cfg"],
                                  overlap_split="on", overlap_cfg={"use_shape": True}))
VARIANTS["ghostflex_loose_area60_late"] = dict(cfg=_A04_MSR, ghost=True, flex=True, stitch=True, backward=True,
                                               stitch_cfg=_ST_W6090, ghost_cfg=GhostConfig(**GHOST_LOOSE, area_max=60.0),
                                               ghost_after_backward=True)   # same offline order as v4_5, no split

# 11/18 ghost-trim switches (offline trim + flex stitching, online tracking = rec_mutualratio)
_GF = dict(cfg=_A04_MSR, ghost=True, flex=True, stitch=True, backward=True, stitch_cfg=_ST_W6090)
VARIANTS.update({
    "ghostflex_area20": dict(**_GF, ghost_cfg=GhostConfig(area_max=20.0)),
    "ghostflex_loose": dict(**_GF, ghost_cfg=GhostConfig(**GHOST_LOOSE)),
    "ghostflex_loose_area20": dict(**_GF, ghost_cfg=GhostConfig(**GHOST_LOOSE, area_max=20.0)),
    "ghostflex_loose_area60": dict(**_GF, ghost_cfg=GhostConfig(**GHOST_LOOSE, area_max=60.0)),
    "ghostflex_loose_area80": dict(**_GF, ghost_cfg=GhostConfig(**GHOST_LOOSE, area_max=80.0)),
})

cache: dict[str, dict] = {}
# 11/23 测试：多时间线只在交汇事件附近开（事件帧 -10 ~ +20）
_EVF = (116, 145, 172, 191, 351, 412, 455)
VARIANTS["rs26_defer_tlwin"] = dict(VARIANTS["rs26_defer_tl"], cfg=replace(VARIANTS["rs26_defer_tl"]["cfg"],
                                    tl_windows=tuple((f - 10, f + 20) for f in _EVF)))

# 11/23 锁定核验（两个锁到一块要有分开的证据，假就回溯按一条虫重跑），叠在新规则上
VARIANTS["rs27_defer_lv"] = dict(VARIANTS["rs25_defer"], cfg=replace(VARIANTS["rs25_defer"]["cfg"], lock_verify=True))
VARIANTS["rs27_fresh4_lv"] = dict(VARIANTS["rs25_defer_fresh4"], cfg=replace(VARIANTS["rs25_defer_fresh4"]["cfg"], lock_verify=True))
VARIANTS["rs27_defer_lv70"] = dict(VARIANTS["rs25_defer"], cfg=replace(VARIANTS["rs25_defer"]["cfg"], lock_verify=True, lv_fill=0.7))
VARIANTS["rs27_defer_lv70c"] = dict(VARIANTS["rs25_defer"], cfg=replace(VARIANTS["rs25_defer"]["cfg"], lock_verify=True, lv_fill=0.7,
                                     mutual=dict(VARIANTS["rs25_defer"]["cfg"].mutual, defer_max_cost=0.5)))

PORT_GHOST_COLS = ["track_id", "segment_track_id", "trim_start", "ghost_start", "ghost_end", "removed_points",
                   "remainder_track_id", "rule"]
PORT_SCALE = None
if PORT:
    def _port_replace(obj, over, what):
        fields = vars(obj)
        bad = [k for k in over if k not in fields]
        if bad:
            raise SystemExit(f"port spec: unknown {what} fields {bad}")
        over = {k: (tuple(v) if isinstance(fields[k], tuple) and isinstance(v, list) else v) for k, v in over.items()}
        return replace(obj, **over)
    _P = json.loads(Path(PORT).read_text(encoding="utf-8"))
    if wanted != ["port"]:
        raise SystemExit("port mode runs only the variant 'port'")
    _base = dict(VARIANTS[_P.get("base", "t2_final")])
    _port = dict(_base, ghost=bool(_P["ghost"]))
    _port["cfg"] = _port_replace(_base["cfg"], _P.get("cfg", {}), "TrackerConfig")
    for _k in ("ghost_cfg", "stitch_cfg", "rev_cfg", "cluster_cfg", "offline_dim_cfg"):   # V7 port: cluster ghost + dim rescue
        if _P.get(_k):
            _port[_k] = _port_replace(_base[_k], _P[_k], _k)
    for _k, _v in _P.get("spec", {}).items():
        if _k not in _base:
            raise SystemExit(f"port spec: unknown top-level key {_k}")
        _port[_k] = _v
    PORT_SCALE = _P["frozen_scale"]
    if not all(np.isfinite(float(PORT_SCALE[_k])) and float(PORT_SCALE[_k]) > 0 for _k in ("L", "v0")):
        raise SystemExit(f"port spec: frozen_scale must give finite positive L and v0: {PORT_SCALE}")
    VARIANTS["port"] = _port


_PORT_NUM = ("frame", "track_id", "x", "y", "local_detection_area", "local_detection_median_intensity", "match_cost",
             "original_track_id", "online_track_id", "aspect_ratio", "orientation")


def _port_numeric(df):
    """Port mode: pandas 3 upcasts columns to object when a stage concatenates with an empty frame (sequences with
    no reverse points or no ghost remainder); restore the numeric dtypes. Values are unchanged."""
    for c in _PORT_NUM:
        if c in df.columns and df[c].dtype == object:
            v = pd.to_numeric(df[c])
            df[c] = v.astype("int64") if c in ("frame", "track_id") and v.notna().all() else v
    return df


def _empty_port_outputs(out, name, res):
    """Port mode: a sequence with no confirmed observations writes empty outputs instead of crashing."""
    cols = ["frame", "track_id", "x", "y", "local_detection_area", "local_detection_median_intensity", "match_stage",
            "match_cost", "point_type", "original_track_id", "online_track_id"]
    pd.DataFrame(columns=cols).to_csv(out / "all_track_points.csv", index=False)
    pd.DataFrame(columns=["track_id", "points", "start_frame", "end_frame", "duration_frames", "coverage_pct"]).to_csv(
        out / "track_statistics.csv", index=False)
    (out / "scene_scale.json").write_text(json.dumps({"frozen": True, **PORT_SCALE}, indent=1), encoding="utf-8")
    rows.append({"variant": name, "tracks": 0, "real_points": 0, "empty_output": True,
                 "tracking_seconds": round(res.get("seconds", 0.0), 1)})
    print(f"port mode: {name} has no observations; empty outputs written", flush=True)

if wanted == ["--stitch-reviewed-full"]:
    from mainline_full import review_full
    review_full(ROOT, VARIANTS["rs56_mainline"]["stitch_cfg"], roi, wall)
    raise SystemExit(0)

rows = []
for name in wanted:
    _TRIMMED = {}  # 每个实验只读取自己的剪除记录
    spec = VARIANTS[name]
    if spec.get("out_no_interp"):
        spec = dict(spec)
        back = spec.get("back_cfg", BackwardConfig())
        for key_, config_ in (("back_cfg", back), ("fwd_cfg", spec.get("fwd_cfg", back)),
                              ("rev_cfg", spec.get("rev_cfg", ReverseConfig())),
                              ("stitch_cfg", spec.get("stitch_cfg", StitchConfig()))):
            spec[key_] = replace(config_, fill_gaps=False)
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    key = json.dumps(spec["cfg"].__dict__, sort_keys=True, default=str)
    online_cfg = {"cfg": key, "detector": json.dumps(det.__dict__, sort_keys=True, default=str), "start": START, "frames": n}
    (out / "config_resolved.json").write_text(json.dumps(
        {"variant": name, "src_sha256": src_digest(), "load_online": os.environ.get("LOAD_ONLINE"), **online_cfg,
         "spec": resolved_spec(spec)}, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    # a reverse_copy variant needs the online run's frame evidence; a same-cfg result cached without it is re-tracked
    if key not in cache or (spec.get("reverse_copy") and "frame_evidence" not in cache[key]):
        print(f"== tracking: {name}", flush=True)
        cfg_run = replace(spec["cfg"], trace=True) if TRACE else spec["cfg"]
        if os.environ.get("LOAD_ONLINE"):   # 11/24 夜：只重跑离线（读另一个 run 的 online_points），调幽灵规则用
            source = Path(os.environ["LOAD_ONLINE"])
            saved_cfg = source / "online_cfg.json"
            if saved_cfg.exists():
                if json.loads(saved_cfg.read_text(encoding="utf-8")) != online_cfg:
                    raise SystemExit(f"LOAD_ONLINE: {source} was tracked with a different online config than {name}")
            else:
                print(f"warning: {source} has no online_cfg.json; assuming its online config matches {name}", flush=True)
            cache[key] = {"points": pd.read_csv(source / "online_points.csv.gz"),
                          "diagnostics": pd.DataFrame(), "total_frames": n, "seconds": 0.0}
            for log_name in ONLINE_LOGS:
                if (source / f"{log_name}.csv").exists():
                    cache[key][log_name] = pd.read_csv(source / f"{log_name}.csv")
            if (source / "frame_evidence.pkl").exists():
                import pickle
                with open(source / "frame_evidence.pkl", "rb") as fh:
                    cache[key]["frame_evidence"] = pickle.load(fh)
        else:
            read_ride_raw = None
            if cfg_run.dipole_continuation:
                from duplicate_ride import raw_frame_reader
                read_ride_raw = raw_frame_reader(raw_frames_dir(), roi_dir, START)
            import copy_context
            capture = copy_context.capture.set(bool(spec.get("reverse_copy")))   # 11/28: forward evidence for reverse_copy
            try:
                cache[key] = run_tracking(paths, roi, wall, det, cfg_run, log=lambda s: print(s, flush=True),
                                          read_raw=read_ride_raw)
            finally:
                copy_context.capture.reset(capture)
    res = cache[key]
    if TRACE:
        rp = out / "replay"; rp.mkdir(exist_ok=True)
        for k_ in ("trace_tracks", "trace_cands", "trace_blobs"):
            if res.get(k_) is not None:
                res[k_].assign(abs_frame=lambda d: d.frame + START).to_csv(rp / f"{k_}.csv.gz", index=False)
        res["points"].assign(abs_frame=lambda d: d.frame + START).to_csv(rp / "online_points.csv.gz", index=False)
        (rp / "README.txt").write_text(f"replay of {name}; window START={START} n={n}; frame = relative, abs_frame = absolute\n")
    if os.environ.get("SAVE_ONLINE") == "1":   # 11/21: online points before ghost trim / reverse / stitch / filters
        res["points"].to_csv(out / "online_points.csv.gz", index=False)
        (out / "online_cfg.json").write_text(json.dumps(online_cfg, indent=1), encoding="utf-8")
        if "frame_evidence" in res:
            import pickle
            with open(out / "frame_evidence.pkl", "wb") as fh:
                pickle.dump(res["frame_evidence"], fh, protocol=pickle.HIGHEST_PROTOCOL)
    for name_log in ("seed_start_claims","weak_trials","backtrack_anomalies","fast_reacquire_log","coast_log","dipole_continuation_log"):
        if name_log in res:
            log=res[name_log].copy()
            for col_ in ("frame","start","last","last_consulted"):
                if col_ in log:log["abs_"+col_]=log[col_]+START
            log.to_csv(out / (name_log+".csv"),index=False)
    if "backtrack_seed_log" in res:
        res["backtrack_seed_log"].to_csv(out / "backtrack_seed_log.csv", index=False)
    if "backtrack_steal_log" in res:
        res["backtrack_steal_log"].to_csv(out / "backtrack_steal_log.csv", index=False)
    if "backtrack_share_log" in res:
        res["backtrack_share_log"].to_csv(out / "backtrack_share_log.csv", index=False)
    if "backtrack_retry_log" in res:
        res["backtrack_retry_log"].to_csv(out / "backtrack_retry_log.csv", index=False)
    if "backtrack_frame_log" in res:
        res["backtrack_owner_log"].to_csv(out / "backtrack_owner_log.csv", index=False)
        res["backtrack_frame_log"].to_csv(out / "backtrack_frame_log.csv", index=False)
    if PORT and (res["points"].empty or not (res["points"].point_type == "local_detection").any()):
        _empty_port_outputs(out, name, res)
        continue
    points = res["points"].copy()
    points["online_track_id"] = points["track_id"]   # 11/18: the online tracker's own id, kept through trim/stitch
    extra = {}
    if res.get("merge_freeze_log") is not None and not res["merge_freeze_log"].empty:
        res["merge_freeze_log"].to_csv(out / "merge_freeze_log.csv", index=False)
        ml = res["merge_freeze_log"]
        extra["merge_enters"] = int((ml.event == "enter").sum())
        extra["merge_splits"] = int((ml.event == "split").sum())
        extra["merge_timeouts"] = int(ml.event.isin(["timeout", "lost_blob", "no_merged_blob"]).sum())
    if res.get("swap_log") is not None and not res["swap_log"].empty:
        sw = res["swap_log"]; sw.to_csv(out / "velocity_swap_log.csv", index=False)
        extra["velocity_swaps"] = len(sw)
        extra["velocity_swaps_pos_split"] = int(((sw.stage_a == "pos_split") | (sw.stage_b == "pos_split")).sum())
    if res.get("lock_verify_log") is not None and not res["lock_verify_log"].empty:
        res["lock_verify_log"].to_csv(out / "lock_verify_log.csv", index=False)
    if res.get("backtrack_log") is not None and not res["backtrack_log"].empty:
        res["backtrack_log"].to_csv(out / "backtrack_log.csv", index=False)
    if res.get("timeline_log") is not None and not res["timeline_log"].empty:
        tl_ = res["timeline_log"]; tl_.to_csv(out / "timeline_log.csv", index=False)
        extra["timeline_forks"] = len(tl_); extra["timeline_flips"] = int(tl_.flipped.sum())
    if res.get("mhyp_log") is not None and not res["mhyp_log"].empty:
        mh_ = res["mhyp_log"]; mh_.to_csv(out / "mhyp_log.csv", index=False)
        for k_, v_ in mh_.hyp.value_counts().items():
            extra[f"mhyp_{k_}"] = int(v_)
    if res.get("overlap_split_log") is not None and not res["overlap_split_log"].empty:
        ol = res["overlap_split_log"]; ol.to_csv(out / "overlap_split_log.csv", index=False)
        for k_, v_ in ol.action.value_counts().items():
            extra[f"os_{k_}"] = int(v_)
    if res.get("split_log") is not None and not res["split_log"].empty:
        res["split_log"].to_csv(out / "split_log.csv", index=False)
        sl = res["split_log"]
        extra["rs_components_split"] = int((sl.n_split >= 2).sum())
        if "merged_back" in sl:
            extra["rs_merged_back"] = int(sl.merged_back.sum())
        if "replaced_detector_blobs" in sl:     # 'on' mode
            extra["rs_frames_skipped_flash"] = int((sl.pieces == "frame_skipped_flash").sum())
            sl = sl[sl.pieces != "frame_skipped_flash"]   # 11/18 r3: skip rows are not replaced components
            extra["rs_components_replaced"] = len(sl)
            extra["rs_pieces_added"] = int((sl.n_passed - sl.replaced_detector_blobs).sum())
    if res.get("ghost_log") is not None and not res["ghost_log"].empty:
        res["ghost_log"].to_csv(out / "online_ghost_log.csv", index=False)
        extra["online_ghost_backtracks"] = len(res["ghost_log"])
    if res.get("branch_log") is not None and not res["branch_log"].empty:
        res["branch_log"].to_csv(out / "branch_log.csv", index=False)
        for k_, n_ in res["branch_log"]["result"].value_counts().items():
            extra[f"branch_{k_}"] = int(n_)
    if res.get("merge_log") is not None and not res["merge_log"].empty:
        res["merge_log"].to_csv(out / "canny_merge_log.csv", index=False)
        extra["canny_checked"] = len(res["merge_log"])
        extra["canny_split"] = int(res["merge_log"]["merged"].sum())
    if os.environ.get("ONLINE_ONLY") == "1":   # 11/26 事件 quiz：只要在线点和各回溯日志，不做离线
        continue
    wall_dt = cv2.distanceTransform(1 - (wall == 255).astype(np.uint8), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours((roi > 0).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    cpts = [c[:, 0, :].astype(np.float64) for c in contours if len(c) > 50]
    roi_phi = (cv2.distanceTransform((roi > 0).astype(np.uint8), cv2.DIST_L2, 5)
               - cv2.distanceTransform((roi == 0).astype(np.uint8), cv2.DIST_L2, 5))
    scale = estimate_scale(res["points"])
    if PORT:
        scale = dict(scale, estimated_L=scale["L"], estimated_v0=scale["v0"], L=float(PORT_SCALE["L"]),
                     v0=float(PORT_SCALE["v0"]), frozen=True)
        if not spec.get("ghost"):
            pd.DataFrame(columns=PORT_GHOST_COLS).to_csv(out / "ghost_segments.csv", index=False)
    if "stitch_cfg" in spec:
        spec["stitch_cfg"] = replace(spec["stitch_cfg"], body_L=scale["L"], speed_v0=scale["v0"])
    if "rev_cfg" in spec:
        spec["rev_cfg"] = replace(spec["rev_cfg"], body_L=scale["L"], speed_v0=scale["v0"])
    flex = None
    _gcfg = spec.get("ghost_cfg", GhostConfig())
    contacts = None
    if _gcfg.var_contact_guard:
        events = res.get("overlap_split_log")
        if os.environ.get("LOAD_ONLINE"):
            replay = Path(os.environ["LOAD_ONLINE"])
            run_dir = replay.parent if replay.name == "replay" else replay
            events = pd.read_csv(run_dir / "overlap_split_log.csv")
        contacts = ContactEvidence(events)
    deferred_forward, deferred_reverse = [], []
    _raw_fn = None
    if getattr(_gcfg, "motion_raw_area", 0) > 0:
        # 11/23 深夜：ghost 规则看原始连通块面积（x2 后 >= candidate_intensity，8 连通），按帧缓存
        from functools import lru_cache as _lru
        @_lru(maxsize=48)
        def _lab(fi):
            e_ = cv2.multiply(cv2.imread(str(paths[fi]), cv2.IMREAD_GRAYSCALE), 2.0)
            _, l_, s_, _ = cv2.connectedComponentsWithStats((e_ >= det.candidate_intensity).astype(np.uint8), connectivity=8)
            return l_, s_
        def _raw_area_at(l_, s_, x, y):
            H_, W_ = l_.shape; xi, yi = int(round(x)), int(round(y))
            top, left = max(0, yi - 3), max(0, xi - 3)
            win = l_[top:min(H_, yi + 4), left:min(W_, xi + 4)]
            if not (0 <= xi < W_ and 0 <= yi < H_) or not win.any():
                return 0.0
            c = l_[yi, xi]
            if c == 0:
                ys_, xs_ = np.nonzero(win)
                j_ = np.argmin((ys_ + top - yi) ** 2 + (xs_ + left - xi) ** 2)
                c = win[ys_[j_], xs_[j_]]
            return float(s_[c, cv2.CC_STAT_AREA])
        def _raw_fn_direct(fi, x, y):
            if not (0 <= fi < len(paths)):
                return 0.0
            l_, s_ = _lab(fi)
            return _raw_area_at(l_, s_, x, y)
        _RAWQ = {}
        def _raw_prefetch(df):
            """FAST2 (11/24)：ghost 修剪要查的点按帧排好，每帧只做一次全帧连通域（原来 LRU 48 帧、轨迹间来回跳，
            同一帧平均重算约 10 次）。查询值和 _raw_fn_direct 完全相同；没预取到的点照旧现算。"""
            r_ = df[df.point_type == "local_detection"]
            fa_ = (r_.seed_frame - r_.frame).to_numpy(int) if "seed_frame" in r_ else r_.frame.to_numpy(int)
            xs_, ys_ = r_.x.to_numpy(float), r_.y.to_numpy(float)
            cur, l_, s_ = None, None, None
            for i_ in np.argsort(fa_, kind="stable"):
                f_ = int(fa_[i_]); k_ = (f_, xs_[i_], ys_[i_])
                if k_ in _RAWQ or not (0 <= f_ < len(paths)):
                    continue
                if f_ != cur:
                    e_ = cv2.multiply(cv2.imread(str(paths[f_]), cv2.IMREAD_GRAYSCALE), 2.0)
                    _, l_, s_, _ = cv2.connectedComponentsWithStats((e_ >= det.candidate_intensity).astype(np.uint8), connectivity=8)
                    cur = f_
                _RAWQ[k_] = _raw_area_at(l_, s_, xs_[i_], ys_[i_])
        def _raw_fn(fi, x, y):
            v_ = _RAWQ.get((fi, x, y))
            return v_ if v_ is not None else _raw_fn_direct(fi, x, y)
    ghost_model = [None]
    _ghost_img = _diff_reader(paths)

    def _ghost(points, key):
        ghosts = None
        flex_ = None
        if _raw_fn is not None and os.environ.get("FAST2") == "1":
            _raw_prefetch(points)
        _before = points[points.point_type == "local_detection"] if spec.get("rev_skip_trimmed") else None
        _raw_img_fn = None
        if getattr(spec.get("ghost_cfg", GhostConfig()), "var_raw_spot_guard", False):
            from duplicate_ride import raw_frame_reader
            _raw_img_fn = raw_frame_reader(raw_frames_dir(), roi_dir, START)
        if spec.get("ghost_mode") == "cluster":   # 11/27 T1b: anchored one-class density + hysteresis (ghost_cluster.py)
            try:
                ghost_model[0] = GhostModel(spec["cluster_cfg"], scale["L"], scale.get("v0")).fit(
                    points, contacts, read_frame=_ghost_img, roi=roi, total_frames=len(paths))
            except ValueError:
                if not PORT:
                    raise
                ghost_model[0] = None   # port mode: too few samples to fit the ghost model in this sequence; no ghost cut
            if ghost_model[0] is None:
                ghosts = pd.DataFrame(columns=PORT_GHOST_COLS)
            else:
                points, ghosts, windows_ = cluster_trim(
                    points, ghost_model[0], contacts, deferred_forward, read_frame=_ghost_img)
                windows_.to_csv(out / "ghost_windows.csv.gz", index=False)
                (out / "ghost_model.json").write_text(json.dumps(ghost_model[0].summary(), indent=1, default=str), encoding="utf-8")
        else:
            points, ghosts = trim_ghosts(points, spec.get("ghost_cfg", GhostConfig()), raw_fn=_raw_fn, contacts=contacts,
                                         deferred=deferred_forward, raw_img_fn=_raw_img_fn)
        if _before is not None:
            # 11/24 深夜 纯 bug 修复（rev_skip_trimmed，默认关）：记下被剪掉的真实点（online 轨道号, 帧, x, y），
            # 后面种子逆向从剩余段开头往回走时，不许走回同一条 online 轨道被剪掉的点（原来会把刚剪掉的检测原样找回来）
            _after = points[points.point_type == "local_detection"]
            _k = set(zip(_after.online_track_id.astype(int), _after.frame.astype(int)))
            _rm = _before[[(int(o), int(f)) not in _k for o, f in zip(_before.online_track_id, _before.frame)]]
            _TRIMMED.clear()
            _TRIMMED.update({(int(o), int(f)): (float(x), float(y)) for o, f, x, y in
                             _rm[["online_track_id", "frame", "x", "y"]].itertuples(index=False)})
            extra["trimmed_real_points"] = len(_TRIMMED)
        ghosts.to_csv(out / "ghost_segments.csv", index=False)
        extra["ghost_segments"] = len(ghosts)
        extra["ghost_points_removed"] = int(ghosts.removed_points.sum()) if len(ghosts) else 0
        if spec.get("flex", True) and len(ghosts):
            flex_ = {int(r.segment_track_id): int(min(60, r.ghost_end - r.trim_start + 1))
                     for r in ghosts.itertuples(index=False) if r.trim_start > 0}
        key = key + "|ghost|" + json.dumps(spec.get("ghost_cfg", GhostConfig()).__dict__, sort_keys=True)   # 11/18: ghost cfg in the cache key
        if spec.get("ghost_mode") == "cluster":
            key += "|cluster|" + json.dumps(spec["cluster_cfg"].__dict__, sort_keys=True, default=str)
        return points, flex_, key
    # 11/18 fix: "ghost_after_backward" -- trim AFTER the backward search.  In the 11/16 order (trim first) the backward
    # search started from every ghost remainder and refilled the trimmed window with even darker points.
    ghost_late = spec.get("ghost") and spec.get("ghost_after_backward", False)
    base_key = key
    if spec.get("ghost") and not ghost_late:
        points, flex, key = _ghost(points, key)
        if PORT and not (points.point_type == "local_detection").any():
            _empty_port_outputs(out, name, res)
            continue
    rinfo = None
    if spec.get("reverse"):
        # 11/18: reverse-time tracking -- the same tracker, same config, on the reversed frame list
        rkey = base_key + "|reverse"
        if spec.get("reverse_copy"):   # 11/28 T2b: seeded reverse pass through the normal loop, forward owners read-only
            import reverse_copy
            import time as _time
            if "frame_evidence" not in res:
                raise SystemExit("reverse_copy needs the online pass's frame evidence: run online, or LOAD_ONLINE a run "
                                 "saved with SAVE_ONLINE=1 and reverse_copy=True")
            _t0 = _time.time()
            print(f"== reverse copy tracking: {name}", flush=True)
            _rraw = None
            if spec.get("reverse_copy_bk") and spec["cfg"].dipole_continuation:   # 11/30: dipole search in reverse too
                from duplicate_ride import raw_frame_reader
                _fr, _n = raw_frame_reader(raw_frames_dir(), roi_dir, START), len(paths)
                _rraw = lambda fi, _fr=_fr, _n=_n: _fr(_n - 1 - int(fi))
            rp, copy_pass, _ = reverse_copy.run(points, paths, roi, wall, det, spec["cfg"], res["frame_evidence"],
                                                local=bool(spec.get("reverse_copy_local")),
                                                bk=bool(spec.get("reverse_copy_bk")), read_raw=_rraw)
            extra["reverse_copy_seconds"] = round(_time.time() - _t0, 1)
        elif spec.get("reverse_mode") == "seed":
            # 11/18 evening: reverse tracking only from the new seeds -- one backward pass per forward track
            # start, same prediction / candidates / dynamic continuation / similarity; stop & join rules unchanged
            import time as _time
            _t0 = _time.time()
            print(f"== seed reverse tracking: {name}", flush=True)
            tp, slog = seed_reverse_tracks(points, paths, roi, wall, det, spec["cfg"], log=lambda s_: print(s_, flush=True),
                                           scfg=SeedReverseConfig(max_gap=spec.get("rev_cfg", ReverseConfig()).max_gap,
                                                                  workers=int(os.environ.get("SR_WORKERS", "1")),
                                                                  no_fade=bool(spec.get("rev_no_fade", False))))
            if PORT and tp.empty:   # port mode: no reverse seeds (e.g. every track starts at frame 0)
                tp = pd.DataFrame(columns=list(res["points"].columns) + ["seed_frame", "forward_track_id"])
                slog = pd.DataFrame(columns=["track_id", "seed_frame", "walked", "stop", "real"])
            slog.to_csv(out / "seed_reverse_log.csv", index=False)
            extra["seed_reverse_seconds"] = round(_time.time() - _t0, 1)
            extra["seed_reverse_seeds"] = len(slog)
            extra["seed_reverse_frames_walked"] = int(slog.walked.sum()) if len(slog) else 0
            rp = tp
        elif rkey not in cache:
            print(f"== reverse tracking: {name}", flush=True)
            # 11/30 第五轮（逆向必须与正向完全等价）：原调用没传原始帧读取器，逆向里偶极补检（模块 1）整段失效。
            # 逆向帧序号 fi 对应正向帧 n-1-fi，读取器按此换算；只在 dipole_continuation 打开时生效。
            _rraw = None
            if spec["cfg"].dipole_continuation:
                from duplicate_ride import raw_frame_reader
                _fr, _n = raw_frame_reader(raw_frames_dir(), roi_dir, START), len(paths)
                _rraw = lambda fi, _fr=_fr, _n=_n: _fr(_n - 1 - int(fi))
            cache[rkey] = run_tracking(paths[::-1], roi, wall, det, spec["cfg"], log=lambda s: print(s, flush=True),
                                       read_raw=_rraw)
        if spec.get("reverse_mode") != "seed":
            rp = cache[rkey]["points"].copy()
        if spec.get("ghost") and not (spec.get("reverse_copy") and rp.empty) and not (PORT and rp.empty)                 and not (PORT and spec.get("ghost_mode") == "cluster" and ghost_model[0] is None):      # reverse tracks can ghost too: same rule, applied in reverse time (before mapping)
            if _raw_fn is not None and os.environ.get("FAST2") == "1":
                _raw_prefetch(rp)
            reverse_contacts = contacts
            if _gcfg.var_contact_guard and spec.get("reverse_mode") != "seed":
                reverse_contacts = ContactEvidence(cache[rkey]["overlap_split_log"])
            if spec.get("ghost_mode") == "cluster":
                _f2i = ((lambda df: (df["seed_frame"] - df["frame"]).to_numpy(int))
                        if spec.get("reverse_mode") == "seed"
                        else (lambda df, _n=len(paths): (_n - 1) - df["frame"].to_numpy(int)))
                rp, rg, _ = cluster_trim(rp, ghost_model[0], reverse_contacts, deferred_reverse,
                                         read_frame=_ghost_img, frame_to_img=_f2i)
            else:
                rp, rg = trim_ghosts(rp, spec.get("ghost_cfg", GhostConfig()), raw_fn=_raw_fn, contacts=reverse_contacts, deferred=deferred_reverse)
            extra["reverse_ghost_segments"] = len(rg)
            extra["reverse_ghost_points_removed"] = int(rg.removed_points.sum()) if len(rg) else 0
        rp = tau_to_forward(rp) if spec.get("reverse_mode") == "seed" else reverse_to_forward(rp, len(paths))
        if spec.get("rev_skip_trimmed") and _TRIMMED and "forward_track_id" in rp:
            # 逆向轨道属于哪条 online 轨道：看它的种子（正向轨道）现在的 online_track_id
            _on = points.drop_duplicates("track_id").set_index("track_id")["online_track_id"]
            _drop = np.zeros(len(rp), bool); _cut = 0
            rp = rp.reset_index(drop=True)
            for _tid, _g in rp.groupby("track_id", sort=False):
                _o = _on.get(int(_g.forward_track_id.iloc[0]))
                if _o is None or np.isnan(_o):
                    continue
                _o = int(_o); _hit = None
                for _r in _g.sort_values("frame", ascending=False).itertuples():   # 从种子往回走的顺序
                    _q = _TRIMMED.get((_o, int(_r.frame)))
                    if _q is not None and np.hypot(_r.x - _q[0], _r.y - _q[1]) <= 6.0:
                        _hit = int(_r.frame); break
                if _hit is not None:
                    _m = (rp.track_id == _tid).to_numpy() & (rp.frame <= _hit).to_numpy()
                    _drop |= _m; _cut += 1
            extra["rev_skip_trimmed_tracks"] = _cut
            extra["rev_skip_trimmed_points"] = int(_drop.sum())
            rp = rp[~_drop].reset_index(drop=True)
        rp.to_csv(out / "reverse_points.csv.gz", index=False)
        if spec.get("reverse_copy"):
            _fwd_dtypes = points.dtypes.to_dict()
            points, rinfo = reverse_copy.attach(
                points, rp, copy_pass, for_stitch=True,
                max_gap=int(spec.get("reverse_attach_max_gap", 0)),
            )
            if PORT and rp.empty:   # port mode: nothing attached; restore the forward dtypes (pandas 3 upcasts to object
                points = points.astype(_fwd_dtypes)   # when concatenating with an empty frame)
            rinfo["encounters"].to_csv(out / "reverse_copy_encounters.csv", index=False)
        else:
            points, rinfo = reverse_extend(points, rp, spec.get("rev_cfg", ReverseConfig()))
        if spec.get("ghost_after_reverse") and spec.get("ghost_mode") == "cluster" and ghost_model[0] is not None:
            _ext_tids = set(rinfo["seeds"].loc[rinfo["seeds"]["found"] > 0, "track_id"].astype(int))
            if _ext_tids:
                _sub_ext = points[points["track_id"].isin(_ext_tids)].copy()
                _sub_keep = points[~points["track_id"].isin(_ext_tids)].copy()
                _sub_clean, _post_g, _ = cluster_trim(
                    _sub_ext, ghost_model[0], contacts, read_frame=_ghost_img,
                    next_track_id=int(points["track_id"].max()) + 1,
                )
                points = pd.concat([_sub_keep, _sub_clean], ignore_index=True).sort_values(
                    ["track_id", "frame"], kind="stable"
                ).reset_index(drop=True)
                _post_g.to_csv(out / "post_reverse_ghost_segments.csv", index=False)
                extra["post_reverse_ghost_segments"] = len(_post_g)
                extra["post_reverse_ghost_points_removed"] = int(_post_g.removed_points.sum()) if len(_post_g) else 0
                if len(_post_g) and (out / "ghost_segments.csv").exists():
                    _prev_g = pd.read_csv(out / "ghost_segments.csv")
                    pd.concat([_prev_g, _post_g], ignore_index=True).to_csv(out / "ghost_segments.csv", index=False)
        if PORT:
            points = _port_numeric(points)
        rinfo["seeds"].to_csv(out / "reverse_seeds.csv", index=False)
        rinfo["met"].to_csv(out / "reverse_met_tracks.csv", index=False)
        extra["reverse_seeds"] = len(rinfo["seeds"])
        extra["reverse_found_points"] = int(rinfo["seeds"]["found"].sum())
        extra["reverse_joins"] = len(rinfo["joins"])
        for k_, n_ in rinfo["seeds"]["stop"].value_counts().items():
            extra[f"reverse_stop_{k_}"] = int(n_)
    if spec.get("online_ghost_flex") and res.get("ghost_log") is not None and not res["ghost_log"].empty:
        gl = res["ghost_log"]
        realp = points[points.point_type == "local_detection"]
        last_real = realp.groupby("track_id")["frame"].max()
        flex = {}
        for r_ in gl.itertuples(index=False):
            tid_ = int(r_.track_id)
            if last_real.get(tid_, -1) <= r_.trim_frame:   # never found again after the cut
                flex[tid_] = int(min(60, max(flex.get(tid_, 0), r_.frame - r_.trim_frame)))
        extra["online_ghost_unrecovered"] = len(flex)
        extra["online_ghost_recovered"] = int(gl.track_id.nunique() - len(flex))
        key = key + "|onlineflex"
    if spec.get("backward"):
        bcfg = spec.get("back_cfg", BackwardConfig())
        bkey = key + "|backward|" + json.dumps(bcfg.__dict__, sort_keys=True)
        if bkey not in cache:
            print(f"== backward seed search: {name}", flush=True)
            cache[bkey] = backward_search(points, paths, roi, wall, det, bcfg, WallModel(wall_dt, cpts),
                                          log=lambda s: print(s, flush=True))
        idmap = points.drop_duplicates("track_id").set_index("track_id")["online_track_id"]
        points, binfo = cache[bkey]
        points = points.copy()
        points["online_track_id"] = points["online_track_id"].fillna(points["track_id"].map(idmap)).fillna(points["track_id"])
        binfo["seeds"].to_csv(out / "backward_seeds.csv", index=False)
        binfo["met"].to_csv(out / "backward_met_tracks.csv", index=False)
        extra["backward_seeds"] = len(binfo["seeds"])
        extra["backward_found_points"] = int(binfo["seeds"]["found"].sum())
        extra["backward_seeds_extended"] = int((binfo["seeds"]["found"] > 0).sum())
    if ghost_late:
        points, flex, key = _ghost(points, key)
        if spec.get("backward") and len(binfo["joins"]):
            # drop backward joins whose end/start was cut away by the trim
            # 11/18 r2: the trim renumbers cut tracks, so first look up the (new) track that now holds the join's end /
            # start point (original_track_id + frame); keep the join, remapped, if that point is still the track's end /
            # start; drop it only when the endpoint itself was trimmed away
            rp = points[points.point_type == "local_detection"]
            last, first = rp.groupby("track_id").frame.max(), rp.groupby("track_id").frame.min()
            where = {(int(o), int(f)): int(t) for o, f, t in rp[["original_track_id", "frame", "track_id"]].itertuples(index=False)}
            j = binfo["joins"].copy()
            keep, src_new, tgt_new = [], [], []
            for r in j.itertuples(index=False):
                s_ = where.get((int(r.source_track_id), int(r.source_end_frame)))
                t_ = where.get((int(r.target_track_id), int(r.target_start_frame)))
                ok_ = s_ is not None and t_ is not None and s_ != t_ and last.get(s_) == r.source_end_frame \
                    and first.get(t_) == r.target_start_frame
                keep.append(ok_); src_new.append(s_ if ok_ else -1); tgt_new.append(t_ if ok_ else -1)
            j["source_track_id"], j["target_track_id"] = src_new, tgt_new
            extra["backward_joins_remapped"] = int(sum(k and (a != b or c != d) for k, a, b, c, d in
                                                        zip(keep, src_new, binfo["joins"].source_track_id,
                                                            tgt_new, binfo["joins"].target_track_id)))
            extra["backward_joins_dropped_by_trim"] = int(len(j) - sum(keep))
            binfo = dict(binfo, joins=j[keep])
    fjoins = None
    if spec.get("forward"):
        fcfg = spec.get("fwd_cfg", spec.get("back_cfg", BackwardConfig()))
        fkey = bkey + "|forward|" + json.dumps(fcfg.__dict__, sort_keys=True)
        if fkey not in cache:
            print(f"== forward end search: {name}", flush=True)
            cache[fkey] = forward_search(points, paths, roi, wall, det, fcfg, WallModel(wall_dt, cpts),
                                         log=lambda s: print(s, flush=True))
        points, finfo = cache[fkey]
        finfo["ends"].to_csv(out / "forward_ends.csv", index=False)
        fjoins = finfo["joins"]
        extra["forward_ends"] = len(finfo["ends"])
        extra["forward_found_points"] = int(finfo["ends"]["found"].sum())
        extra["forward_joins"] = len(fjoins)
    if spec.get("min_frag_real"):
        # 11/18: fragments with fewer than min_frag_real real points (a seed that never got confirmed) are dropped
        # before stitching, so they can neither be stitched nor bridge other fragments
        nreal = points[points.point_type == "local_detection"].groupby("track_id").size()
        weak = set(points.track_id.unique()) - set(nreal[nreal >= spec["min_frag_real"]].index)
        extra["frags_dropped_few_real"] = len(weak)
        points = points[~points.track_id.isin(weak)]
    if spec["stitch"]:
        forced = binfo["joins"] if spec.get("backward") else None
        if rinfo is not None and len(rinfo["joins"]):
            forced = rinfo["joins"] if forced is None or forced.empty else pd.concat([forced, rinfo["joins"]], ignore_index=True)
        if fjoins is not None and len(fjoins):
            forced = fjoins if forced is None or forced.empty else pd.concat([forced, fjoins], ignore_index=True)
        if spec.get("stationary"):
            taken_s = set(forced.source_track_id) if forced is not None else set()
            taken_t = set(forced.target_track_id) if forced is not None else set()
            sj = stationary_joins(points, taken_sources=taken_s, taken_targets=taken_t)
            extra["stationary_joins"] = len(sj)
            forced = sj if forced is None or forced.empty else pd.concat([forced, sj], ignore_index=True)
        if forced is not None and len(forced):
            forced = forced.drop_duplicates("source_track_id").drop_duplicates("target_track_id")
            alive = set(points.track_id.unique())   # min_frag_real may have dropped one end of a forced join
            forced = forced[forced.source_track_id.isin(alive) & forced.target_track_id.isin(alive)]
        if forced is not None:
            forced.to_csv(out / "backward_endpoint_joins.csv", index=False)
            extra["backward_endpoint_joins"] = len(forced)
        points, info = stitch(points, spec.get("stitch_cfg", StitchConfig()), WallModel(wall_dt, cpts), forced=forced,
                              flex=flex)
        info["links"].to_csv(out / "stitch_links.csv", index=False)
        info["candidates"].to_csv(out / "stitch_candidates.csv", index=False)
        extra["stitch_links"] = len(info["links"])
        extra["stitch_dup_resolved"] = info.get("dup_resolved", 0)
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
            "match_stage", "match_cost", "point_type"] + [c for c in ("original_track_id", "online_track_id") if c in points]
    cols += [c for c in ("aspect_ratio", "orientation", "blob_source") if c in points]   # RECORD_SHAPE=1 only
    # 11/18 fix: online_track_id was computed but not written, so eval/crossing_loss fell back to original_track_id
    if spec.get("episode_swap"):
        # 11/21: identity of contact episodes from clean centroid velocities before / after (src/episode_swap.py)
        from episode_swap import EpisodeConfig, resolve as _ep_resolve
        _epc = EpisodeConfig(**spec.get("episode_cfg", {}))
        _lfn = None
        if _epc.same_blob:
            # 11/24：接触要有"清理前同一个大亮斑"的证据（原始块 = x2 后 >= candidate_intensity，8 连通），按帧缓存
            from functools import lru_cache as _lru2
            @_lru2(maxsize=64)
            def _cc(fi):
                e_ = cv2.multiply(cv2.imread(str(paths[fi]), cv2.IMREAD_GRAYSCALE), spec["cfg"].contrast_factor)
                return cv2.connectedComponents((e_ >= det.candidate_intensity).astype(np.uint8), connectivity=8)[1]
            def _lfn(fi, x, y, r=4):
                if not (0 <= fi < len(paths)):
                    return 0
                l_ = _cc(fi); H_, W_ = l_.shape; xi, yi = int(round(x)), int(round(y))
                if 0 <= xi < W_ and 0 <= yi < H_ and l_[yi, xi]:
                    return int(l_[yi, xi])
                y0_, x0_ = max(0, yi - r), max(0, xi - r)
                win = l_[y0_:max(0, yi + r + 1), x0_:max(0, xi + r + 1)]
                ys_, xs_ = np.nonzero(win)
                if not len(ys_):
                    return 0
                j_ = np.argmin((ys_ + y0_ - yi) ** 2 + (xs_ + x0_ - xi) ** 2)
                return int(win[ys_[j_], xs_[j_]])
        if os.environ.get("SAVE_PRE_EP") == "1":   # 11/24: lets episode rules be replayed offline without a full rerun
            points[cols].to_csv(out / "pre_episode_points.csv.gz", index=False)
        _pp, _eplog = _ep_resolve(points[cols], _epc, label_fn=_lfn)
        _eplog.to_csv(out / "episode_log.csv", index=False)
        extra["episode_swaps"] = int(_eplog["swap"].sum()) if len(_eplog) else 0
        pts, st = export_tables(_pp, res["total_frames"])
    else:
        pts, st = export_tables(points[cols], res["total_frames"])
    if spec.get("out_min_real") or spec.get("out_min_real_ratio"):
        # 11/18: output filter on REAL points (export_tables' >= 3 points also counted extrapolated holds); checked by eye
        # on W2: 27 of 28 tracks with < 25% real points were false, the 28th had a single real point
        g = pts.groupby("track_id").point_type
        real = g.apply(lambda x: (x == "local_detection").sum()); tot = g.size()
        if spec.get("out_ratio_no_interp"):
            # 11/23 深夜 bug 修复：比例的分母不算拼接 / 逆向插值（拼接链不该因为中间的插值被整条删掉）
            tot = g.apply(lambda x: (~x.isin(["stitched_interp", "backward_interp"])).sum())
        keep = real[(real >= spec.get("out_min_real", 0)) & (real / tot >= spec.get("out_min_real_ratio", 0.0))].index
        extra["tracks_dropped_output_filter"] = int(pts.track_id.nunique() - len(keep))
        pts = pts[pts.track_id.isin(keep)]; st = st[st.track_id.isin(keep)]
    if _gcfg.var_contact_guard:
        for label, records in (("forward", deferred_forward), ("reverse", deferred_reverse)):
            pd.DataFrame(records, columns=["track_id", "original_track_id", "start", "end", "clock", "seed_frame", "evidence"]).to_csv(
                out / f"var_contact_{label}.csv", index=False)
    if spec.get("out_no_interp"):
        if pts.point_type.str.contains("interp", na=False).any():
            raise ValueError("Unexpected interpolated trajectory point")
        # Motion predictions remain internal. Only observed positions enter the deliverable.
        pts = pts.loc[pts.point_type == "local_detection"].copy()
        if PORT and pts.empty:
            _empty_port_outputs(out, name, res)
            continue
        if spec.get("duplicate_ride"):
            from duplicate_ride import raw_frame_reader, trim_duplicate_rides
            raw_dir = raw_frames_dir()
            cfg = spec["cfg"]
            pts, rides = trim_duplicate_rides(
                pts, res["overlap_split_log"], raw_frame_reader(raw_dir, roi_dir, START),
                cfg.contrast_factor, det.candidate_intensity, cfg.search_base_radius, cfg.max_missed_frames,
                parallel_worm_guard=bool(spec.get("parallel_worm_guard", False)),
                read_diff=_diff_reader(paths) if spec.get("ride_flux") else None)
            rides.to_csv(out / "duplicate_ride_log.csv", index=False)
            extra["duplicate_ride_points_removed"] = int(rides.points_removed.sum())
        if spec.get("stitch_confirmed"):
            from mainline_stitch import stitch_confirmed
            if os.environ.get("SAVE_PRESTITCH") == "1":   # exact input of the final stitch, for design/analysis/stitch_replay.py
                pts.to_csv(out / "prestitch_points.csv.gz", index=False)
            _rp_arg = rp if (spec.get("reverse") and getattr(spec["stitch_cfg"], "soft_stitch", False)) else None
            if PORT:
                pts = _port_numeric(pts)
            pts, stitching = stitch_confirmed(pts,rinfo["seeds"],rinfo["met"],pd.read_csv(out / "ghost_segments.csv"),
                                               spec["stitch_cfg"],WallModel(wall_dt,cpts,phi=roi_phi),out,
                                               reverse_points=_rp_arg)
            extra["stitch_links"] = len(stitching["links"])
        _odc = spec.get("offline_dim_cfg")
        if _odc is not None and _odc.enabled:
            from offline_dim_rescue import apply_offline_dim_rescue
            _gw_path = out / "ghost_windows.csv.gz"
            _gw_df = pd.read_csv(_gw_path) if _gw_path.exists() else None
            _odc_use = replace(_odc, contrast_factor=spec["cfg"].contrast_factor)
            pts, _dim_info = apply_offline_dim_rescue(
                pts, _gw_df, roi, WallModel(wall_dt, cpts, phi=roi_phi),
                _diff_reader(paths), scale["L"], scale["v0"], res["total_frames"],
                _odc_use, out_dir=out,
            )
            extra.update(_dim_info)
        if spec.get("raw_output_review"):
            from duplicate_ride import raw_frame_reader
            from candidate_output import apply_candidate
            pts = apply_candidate(pts, res["points"], pd.read_csv(out / "ghost_segments.csv"),
                                  raw_frame_reader(raw_frames_dir(), roi_dir, START), out)
        pts, st = export_tables(pts, res["total_frames"], min_points=1)
        st["coverage_pct"] = (100.0 * st.points / res["total_frames"]).round(1)
    pts.to_csv(out / "all_track_points.csv", index=False)
    st.to_csv(out / "track_statistics.csv", index=False)
    if PORT:
        pts = _port_numeric(pts)
    summary = summarize(pts, res["total_frames"])
    if spec.get("out_no_interp"):
        for pct in (60, 80, 90):
            summary[f"tracks_ge_{pct}pct_span"] = summary[f"tracks_ge_{pct}pct"]
            summary[f"tracks_ge_{pct}pct"] = int((100 * st.points >= pct * res["total_frames"]).sum())
    links_ = stitching["links"] if spec.get("out_no_interp") and spec.get("stitch_confirmed") else None
    summary.update(jump_attribution(pts, links_))
    summary.update(own_speed_jumps(pts, scale["v0"], scale["L"]))
    if links_ is not None:
        extra["reverse_join_rejected"] = stitching.get("reverse_join_rejected", 0)
    (out / "scene_scale.json").write_text(json.dumps(scale, indent=1), encoding="utf-8")
    row = {"variant": name, **summary, **extra,
           "scale_A0": scale["A0"], "scale_B0": scale["B0"], "scale_v0": round(scale["v0"], 2),
           "tracking_seconds": round(res["seconds"], 1)}
    rows.append(row)
    print(json.dumps(row, indent=1), flush=True)

if os.environ.get("ONLINE_ONLY") == "1":
    sys.exit(0)
table = pd.DataFrame(rows)
path = RUNS / "comparison.csv"
if path.exists() and sys.argv[1:]:
    old = pd.read_csv(path)
    table = pd.concat([old[~old.variant.isin(table.variant)], table], ignore_index=True)
table.to_csv(path, index=False)
print(table.T.to_string())

