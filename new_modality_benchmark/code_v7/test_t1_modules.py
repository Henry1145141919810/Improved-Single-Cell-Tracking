import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ghost_cluster import SEGMENT_COLUMNS, ClusterGhostConfig, GhostModel, _ghost_runs, cluster_trim  # noqa: E402
from kinematics import end_speed, own_speed_anomalies, plausible  # noqa: E402
from stitching import StitchConfig, WallModel, _path_len  # noqa: E402


def steady_track(tid, n, rng, y0):
    f = np.arange(n)
    return pd.DataFrame({"frame": f, "track_id": tid, "x": 100 + 5.0 * f + rng.normal(0, 0.3, n),
                         "y": y0 + rng.normal(0, 0.3, n), "local_detection_area": 40 + rng.normal(0, 1, n),
                         "local_detection_median_intensity": 26 + rng.normal(0, 1, n),
                         "match_stage": "mutual_match", "match_cost": 0.1, "point_type": "local_detection"})


class GhostRunsTest(unittest.TestCase):
    def test_needs_k_consecutive_then_extends_with_hysteresis(self):
        s = np.array([0, 5, 9, 9, 9, 9, 6, 6, 0, 9, 9, 0], float)
        runs = _ghost_runs(s, np.zeros(len(s), bool), hi=8, lo=5, k=3)
        self.assertEqual(runs, [(1, 7)])

    def test_contact_windows_break_a_run(self):
        s = np.full(8, 9.0)
        excluded = np.zeros(8, bool)
        excluded[3] = True
        self.assertEqual(_ghost_runs(s, excluded, hi=8, lo=5, k=3), [(0, 2), (4, 7)])


class ClusterTrimTest(unittest.TestCase):
    def test_noisy_dim_stretch_is_cut_and_renumbered(self):
        rng = np.random.default_rng(0)
        tracks = [steady_track(t, 80, rng, 50 + 30 * t) for t in range(20)]
        bad = steady_track(99, 80, rng, 900)
        sl = bad.frame.between(30, 50)
        bad.loc[sl, "x"] = 300 + rng.normal(0, 15, sl.sum())
        bad.loc[sl, "local_detection_area"] = rng.uniform(5, 60, sl.sum())
        bad.loc[sl, "local_detection_median_intensity"] = rng.uniform(4, 10, sl.sum())
        pts = pd.concat(tracks + [bad], ignore_index=True)
        model = GhostModel(ClusterGhostConfig(components=1), L=6.0).fit(pts)
        out, seg, win = cluster_trim(pts, model)
        self.assertEqual(list(seg.columns[:7]), SEGMENT_COLUMNS)
        self.assertEqual(seg.track_id.unique().tolist(), [99])
        cut = set(pts.frame[pts.track_id == 99]) - set(out.frame[out.original_track_id == 99])
        self.assertTrue(set(range(34, 47)) <= cut <= set(range(25, 56)))
        self.assertGreater(out.track_id.max(), 99)
        self.assertEqual(len(out[out.original_track_id != 99]), 20 * 80)


class GeometryTest(unittest.TestCase):
    def setUp(self):
        roi = np.ones((200, 400), np.uint8)
        roi[60:140, 150:250] = 0
        import cv2
        phi = cv2.distanceTransform(roi, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - roi, cv2.DIST_L2, 5)
        self.wall = WallModel(None, None, phi=phi)
        self.cfg = StitchConfig(crossing_check=True, body_L=6.0)

    def test_segment_through_obstacle_uses_geodesic(self):
        self.assertGreater(self.wall.crossing_depth(100, 100, 300, 100), 20)
        self.assertGreater(_path_len(self.wall, self.cfg, 100, 100, 300, 100), 230)

    def test_segment_in_open_space_is_straight(self):
        self.assertEqual(self.wall.crossing_depth(100, 20, 300, 20), 0.0)
        self.assertAlmostEqual(_path_len(self.wall, self.cfg, 100, 20, 300, 20), 200.0)


class KinematicsTest(unittest.TestCase):
    def test_end_speed_leaves_out_outermost_step(self):
        f = np.arange(8)
        x = np.array([0, 2, 4, 6, 8, 10, 12, 60.0])
        self.assertAlmostEqual(end_speed(f, x, np.zeros(8), v0=6.0), 2.0)

    def test_gate_and_anomalies(self):
        self.assertTrue(plausible(16.0, 1, 6.0, 6.0))
        self.assertFalse(plausible(30.0, 1, 6.0, 6.0))
        pts = pd.DataFrame({"frame": range(10), "track_id": 1, "x": [0, 3, 6, 9, 12, 15, 18, 21, 60, 63.0], "y": 0.0})
        bad = own_speed_anomalies(pts, v0=3.0, L=6.0)
        self.assertEqual(bad.tolist(), [False] * 8 + [True, False])


if __name__ == "__main__":
    unittest.main()
