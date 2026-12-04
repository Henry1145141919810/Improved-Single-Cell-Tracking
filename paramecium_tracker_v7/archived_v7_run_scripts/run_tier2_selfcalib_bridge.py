"""Layer 2 of the archived V7 run (step 3 of 3): self-calibrated dim-cell bridging on the layer-1 tracks.

Layer 1 runs first so that long tracks are fixed before short dim fragments are considered; putting the
fragments into the global stitch first let them take the ends of long tracks (tracks >= 90% fell 22 -> 14).
Each remaining gap is walked from both ends with a dim-cell model fitted on this video's own confirmed tracks,
and a bridge is kept when both walks lock onto the same cell. Writes the final point tables
<V7_OUT>/tier2_selfcalib_bridge/{F1_v6d_strict,F2_v6d_strong}_final.csv.gz and comparison_tier2a.csv.

Paths come from environment variables; see README.md in this folder.
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(os.environ.get("V7_CODE_DIR", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from frame_index import frame_paths  # noqa: E402
from metrics import summarize  # noqa: E402
from stitching import WallModel  # noqa: E402
from tracker_core import export_tables  # noqa: E402
from run_full_2067_offline_1plus2 import (  # noqa: E402
    BridgeState, SelfCalibDimModel, finalize_step3, make_diff_reader, step3_dim_bridge_sweeps,
)

R5V4 = Path(os.environ.get("V7_ONLINE_RUN", "runs/r5_v4"))
TIER1_DIR = Path(os.environ.get("V7_OUT", "runs/archived_v7")) / "dim_rescue_v4"
OUT_DIR = Path(os.environ.get("V7_OUT", "runs/archived_v7")) / "tier2_selfcalib_bridge"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FRAMES_DIR = Path(os.environ.get("TRACK_FRAMES", REPO / "data" / "frames" / "chunk_only"))
ROI_DIR = FRAMES_DIR / "_roi_cropped"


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

    final_v4 = pd.read_csv(R5V4 / "all_track_points.csv")
    gw_v4 = pd.read_csv(R5V4 / "ghost_windows.csv.gz")
    dim_model = SelfCalibDimModel(L).fit(final_v4, gw_v4, read_diff, roi)
    print(f"SelfCalibDimModel fitted in {time.time() - t0:.1f}s (AUC={dim_model.auc:.4f})")

    states, results = [], []
    for label, strong_mode in [("F1_v6d_strict", False), ("F2_v6d_strong", True)]:
        pts = pd.read_csv(TIER1_DIR / label / "all_track_points.csv.gz")
        pts_b, st_b = export_tables(pts, total_frames, min_points=1)
        sb = summarize(pts_b, total_frames)
        for pct in (60, 80, 90):
            sb[f"ge_{pct}pct_real"] = int((100 * st_b.points >= pct * total_frames).sum())
        sb["bridges"] = 0
        sb["bridge_pts"] = 0
        results.append({"variant": label, **sb})
        states.append(BridgeState(label, pts_b, strong_mode, total_frames))

    t_sw = time.time()
    step3_dim_bridge_sweeps(states, roi, wall_m, dim_model, read_diff, L, v0, total_frames)
    print(f"Shared Self-Calib Tier-2A sweeps done in {time.time() - t_sw:.1f}s")

    # Monkeypatch OUT_ROOT inside run_full_2067_offline_1plus2 so files write to OUT_DIR
    import run_full_2067_offline_1plus2 as M
    M.OUT_ROOT = OUT_DIR

    for st in states:
        sr, bmeta, pts_f = finalize_step3(st, wall_m, L, total_frames)
        results.append({"variant": f"{st.label}+selfcalib_bridge", **sr})
        print(f"\n=== {st.label}+selfcalib_bridge: {len(bmeta)} bridges ({sr['bridge_pts']} dim pts) ===")
        if len(bmeta):
            show = ["src", "tgt", "via", "gap", "n_hits", "lock_frames", "hit_ratio", "mean_dim_llr", "max_sp", "tort", "sum_n", "score"]
            print(bmeta.sort_values("sum_n", ascending=False)[show].head(30).to_string(index=False))
        for cname, oa, ob in [("V03(512-889)", 512, 889), ("X01(480-560)", 480, 560),
                              ("A01(57-669)", 57, 669), ("X02(112-646)", 112, 646),
                              ("V09(2-1010)", 2, 1010), ("V10(25-591)", 25, 591)]:
            ta = pts_f[pts_f.online_track_id == oa].track_id.unique().tolist()
            tb = pts_f[pts_f.online_track_id == ob].track_id.unique().tolist()
            mf = int(pts_f[pts_f.online_track_id == oa].frame.max()) if len(ta) else -1
            print(f"  Check {cname:14s}: A_tid={ta} (max_f={mf}) | B_tid={tb} | same={bool(set(ta) & set(tb))}")

    cols = ["variant", "tracks", "ge_90pct_real", "ge_80pct_real", "ge_60pct_real",
            "mean_real_span", "median_real_span", "interior_ends", "jumps_gt_25px_per_frame",
            "bridges", "bridge_pts"]
    print(f"\n=== TIER-1 + TIER-2A SELF-CALIBRATED DIM-BRIDGE SUMMARY ({time.time() - t0:.1f}s) ===")
    comp = pd.DataFrame(results)[cols]
    print(comp.to_string(index=False))
    comp.to_csv(OUT_DIR / "comparison_tier2a.csv", index=False)


if __name__ == "__main__":
    main()
