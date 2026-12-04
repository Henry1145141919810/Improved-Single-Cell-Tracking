"""Unit tests for Layer-2 minimal general intersection, reverse-attach, and stitching fixes."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import reverse_copy as RC  # noqa: E402
import run_accurate_tracking_160_withsc as legacy  # noqa: E402
import stitching as ST  # noqa: E402
from tracker_core import TrackerConfig  # noqa: E402


class TestLayer2GeneralFixes(unittest.TestCase):
    def test_defaults_off(self):
        tc = TrackerConfig()
        self.assertEqual(tc.split_vel_alpha, 0.0)
        self.assertEqual(tc.flux_wait_damp, 1.0)
        sc = ST.StitchConfig()
        self.assertFalse(sc.perim_chord_fallback)
        self.assertFalse(sc.midpoint_velocity)

    def test_flux_wait_damp_bounds_drift_only_when_waiting(self):
        prev = legacy.FLUX_WAIT_DAMP
        try:
            legacy.FLUX_WAIT_DAMP = 0.75
            wdt = np.full((100, 200), 50.0, dtype=np.float32)
            blob = SimpleNamespace(x=20.0, y=50.0, area=40, brightness=20.0)
            t_wait = legacy.AccurateTrack(1, 0, blob)
            t_wait.vx, t_wait.vy = 6.0, 0.0
            t_wait._flux_wait = True
            x1, _ = t_wait._extrapolate_pos(1, wdt, 50.0, 1.0, 0.0)
            x10, _ = t_wait._extrapolate_pos(10, wdt, 50.0, 1.0, 0.0)
            self.assertAlmostEqual(x1, 26.0, places=4)
            # Across 10 waiting frames, drift saturates below 4 * 6 = 24 px (instead of 60 px!)
            self.assertLess(x10 - 20.0, 24.0)
            self.assertGreater(x10 - 20.0, 20.0)

            t_norm = legacy.AccurateTrack(2, 0, blob)
            t_norm.vx, t_norm.vy = 6.0, 0.0
            t_norm._flux_wait = False
            xn10, _ = t_norm._extrapolate_pos(10, wdt, 50.0, 1.0, 0.0)
            self.assertAlmostEqual(xn10, 80.0, places=4)
        finally:
            legacy.FLUX_WAIT_DAMP = prev

    def test_reverse_attach_max_gap_blocks_hitchhiking_stray_points_and_false_join(self):
        pts = pd.DataFrame([
            dict(frame=100, track_id=1, x=10.0, y=10.0, point_type="local_detection",
                 match_stage="mutual_match", local_detection_area=30, local_detection_median_intensity=20,
                 match_cost=0.1, online_track_id=1, original_track_id=1),
            dict(frame=200, track_id=2, x=500.0, y=50.0, point_type="local_detection",
                 match_stage="new_free_seed", local_detection_area=30, local_detection_median_intensity=20,
                 match_cost=0.0, online_track_id=2, original_track_id=2),
        ])
        # Reverse track for seed 2 (seed_frame=200):
        # 199, 198 are genuine contiguous free points; then occupied 197..150;
        # then stray free point at 120 and unrelated endpoint of track 1 at 100!
        rp = pd.DataFrame([
            dict(frame=200, track_id=10000002, forward_track_id=2, seed_frame=200, x=500.0, y=50.0,
                 point_type="local_detection", local_detection_area=30, local_detection_median_intensity=20, match_cost=0.0),
            dict(frame=199, track_id=10000002, forward_track_id=2, seed_frame=200, x=495.0, y=50.0,
                 point_type="local_detection", local_detection_area=30, local_detection_median_intensity=20, match_cost=0.1),
            dict(frame=198, track_id=10000002, forward_track_id=2, seed_frame=200, x=490.0, y=50.0,
                 point_type="local_detection", local_detection_area=30, local_detection_median_intensity=20, match_cost=0.1),
            dict(frame=120, track_id=10000002, forward_track_id=2, seed_frame=200, x=80.0, y=15.0,
                 point_type="local_detection", local_detection_area=30, local_detection_median_intensity=20, match_cost=0.2),
            dict(frame=100, track_id=10000002, forward_track_id=2, seed_frame=200, x=10.0, y=10.0,
                 point_type="local_detection", local_detection_area=30, local_detection_median_intensity=20, match_cost=0.2),
        ])
        ctx = SimpleNamespace(
            first={1: 100, 2: 200},
            owners={},
            contact_frames={ (2, 1): set() },
            resolved=[
                (199, 2, 495.0, 50.0, "free", -1),
                (198, 2, 490.0, 50.0, "free", -1),
                (120, 2, 80.0, 15.0, "free", -1),
                (100, 2, 10.0, 10.0, "endpoint", 1),
            ],
        )
        # Old behavior (max_gap=0): attaches stray point 120 and joins unrelated endpoint 100
        _, info_old = RC.attach(pts, rp, ctx, for_stitch=True, max_gap=0)
        self.assertEqual(len(info_old["joins"]), 1)
        self.assertEqual(int(info_old["seeds"].loc[info_old["seeds"]["track_id"] == 2, "new_start"].iloc[0]), 120)

        # Fixed behavior (max_gap=6): keeps 199 & 198, stops before stray 120 and unrelated 100!
        out_new, info_new = RC.attach(pts, rp, ctx, for_stitch=True, max_gap=6)
        self.assertEqual(len(info_new["joins"]), 0)
        self.assertEqual(int(info_new["seeds"].loc[info_new["seeds"]["track_id"] == 2, "new_start"].iloc[0]), 198)
        self.assertEqual(int(info_new["seeds"].loc[info_new["seeds"]["track_id"] == 2, "found"].iloc[0]), 2)
        self.assertNotIn(120, set(out_new[out_new["track_id"] == 2]["frame"]))

    def test_stitch_midpoint_velocity_connects_accelerating_worm_and_rejects_opposite(self):
        # Accelerating open-water worm: v_end=(5.5, -2.1) -> v_start=(13.1, -1.2), gap=13, d_pred_end=32.7 > 30
        rows = []
        # Track 1: f=0..6 moving at (5.5, -2.1), ending at (100, 100)
        for i in range(7):
            rows.append(dict(frame=i, track_id=1, x=100.0 - (6 - i) * 5.5, y=100.0 - (6 - i) * (-2.1),
                             local_detection_area=40, local_detection_median_intensity=30,
                             match_stage="mutual_match", match_cost=0.1, point_type="local_detection"))
        # Track 2: f=19..24 (gap=13) starting at (204.2, 71.6), moving at (13.1, -1.2)
        for i in range(6):
            rows.append(dict(frame=19 + i, track_id=2, x=204.2 + i * 13.1, y=71.6 + i * (-1.2),
                             local_detection_area=35, local_detection_median_intensity=25,
                             match_stage="mutual_match", match_cost=0.1, point_type="local_detection"))
        # Track 3: f=19..24 at same start but moving OPPOSITE direction (-13.1, +1.2)
        for i in range(6):
            rows.append(dict(frame=19 + i, track_id=3, x=204.2 - i * 13.1, y=71.6 + i * 1.2,
                             local_detection_area=35, local_detection_median_intensity=25,
                             match_stage="mutual_match", match_cost=0.1, point_type="local_detection"))
        df = pd.DataFrame(rows)
        cfg_old = ST.StitchConfig(max_gap=30, base_radius=20.0, max_radius=30.0, w_direction=0.05, midpoint_velocity=False)
        cfg_new = ST.StitchConfig(max_gap=30, base_radius=20.0, max_radius=30.0, w_direction=0.05, midpoint_velocity=True)
        frags = ST._fragments(df, cfg_old)
        c_old = ST.candidate_links(frags, cfg_old)
        c_new = ST.candidate_links(frags, cfg_new)
        self.assertEqual(len(c_old), 0, "old single-sided prediction misses 30px cap")
        self.assertEqual(list(c_new["target_track_id"]), [2], "midpoint velocity connects only same-direction T2, rejects opposite T3")

    def test_stitch_perim_chord_fallback_connects_uturn_corner(self):
        # Construct a U-turn corner contour: points inside corner are 23..32px from wall, chord=26px, outer arc > 75px
        roi = np.zeros((200, 200), dtype=np.uint8)
        roi[20:180, 20:180] = 255
        import cv2
        wdt = cv2.distanceTransform((roi > 0).astype(np.uint8), cv2.DIST_L2, 5)
        cnts, _ = cv2.findContours((roi > 0).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cpts = [c[:, 0, :].astype(np.float64) for c in cnts if len(c) > 50]
        phi = wdt.astype(np.float64) - cv2.distanceTransform((roi == 0).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float64)
        wm = ST.WallModel(wdt, cpts, phi=phi)

        # Track 1 ends near right-top corner (158, 55) (w=22); Track 2 starts at (138, 42) (w=22) 5 frames later!
        # Straight chord = 23.8 px (inside water, crossing_depth=0), while perimeter arc around corner (180,20) ~ 77 px!
        rows = []
        for i in range(5):
            rows.append(dict(frame=i, track_id=1, x=158.0, y=75.0 - i * 5.0,
                             local_detection_area=25, local_detection_median_intensity=18,
                             match_stage="mutual_match", match_cost=0.1, point_type="local_detection"))
        for i in range(5):
            rows.append(dict(frame=9 + i, track_id=2, x=138.0 - i * 3.0, y=42.0,
                             local_detection_area=25, local_detection_median_intensity=20,
                             match_stage="mutual_match", match_cost=0.1, point_type="local_detection"))
        df = pd.DataFrame(rows)
        base_kw = dict(max_gap=90, base_radius=20.0, max_radius=30.0, max_radius_wall=60.0,
                       wall_buffer=38.0, wall_mode="perimeter", perim_flat_growth=12.0,
                       perim_flat_max=90.0, perim_exp_scale=25.0, perim_true_dist=True, crossing_check=True,
                       body_L=6.2, speed_v0=6.5)
        c_old = ST.candidate_links(ST._fragments(df, ST.StitchConfig(**base_kw)), ST.StitchConfig(**base_kw), wm)
        c_new = ST.candidate_links(ST._fragments(df, ST.StitchConfig(**base_kw, perim_chord_fallback=True)),
                                   ST.StitchConfig(**base_kw, perim_chord_fallback=True), wm)
        self.assertEqual(len(c_old), 0, "pure perimeter rejects U-turn chord because outer arc is ~77px")
        self.assertEqual(len(c_new), 1, "perim_chord_fallback connects U-turn via in-water chord")
        self.assertEqual(c_new.iloc[0]["mode"], "wall_tangent")


if __name__ == "__main__":
    unittest.main()
