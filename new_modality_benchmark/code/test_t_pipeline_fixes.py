import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import run_accurate_tracking_160_withsc as legacy
from duplicate_ride import trim_duplicate_rides
from ghost_trim import GhostConfig, _temporal_spot_distance, trim_ghosts
from overlap_mask_match_v70 import MaskBlob
import overlap_split as OS
from test_event_recovery import blob as ev_blob, engine as ev_engine, hold as ev_hold, tracker as ev_tracker


def _gauss_img(h, w, peaks, fiber_y=None):
    yy, xx = np.ogrid[:h, :w]
    img = np.full((h, w), 2.0, dtype=np.float32)
    if fiber_y is not None:
        img += 14.0 * np.exp(-((yy - fiber_y) ** 2) / 3.0)
    for x, y, amp, sig2 in peaks:
        img += amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / sig2)
    return np.clip(img, 0, 255).astype(np.uint8)


class PipelineFixesTests(unittest.TestCase):
    def test_duplicate_ride_eight_vs_nine_and_third_worm_principle(self):
        # 8 consecutive frames on one worm -> NOT trimmed
        imgs8 = {f: _gauss_img(100, 120, [(50, 50, 24.0, 28.0)]) for f in range(-5, 25)}
        rows8 = [(-2, 1, 1, 46.0, 50.0, "mutual_match"), (-1, 1, 1, 48.0, 50.0, "mutual_match")]
        for f in range(8):
            rows8.append((f, 1, 1, 50.0, 50.0, "mutual_match"))
            rows8.append((f, 2, 2, 52.0, 50.0, "pos_split"))
        rows8.append((8, 1, 1, 53.0, 50.0, "mutual_match"))
        df8 = pd.DataFrame(rows8, columns=["frame", "track_id", "online_track_id", "x", "y", "match_stage"])
        out8, log8 = trim_duplicate_rides(df8, pd.DataFrame(), imgs8.__getitem__, 2.0, 8, 20.0, 5)
        self.assertTrue(log8.empty)
        self.assertEqual(len(out8), len(df8))

        # 10 consecutive frames on one worm without genuine separation -> loser trimmed, pre-contact prefix kept
        imgs10 = {f: _gauss_img(100, 140, [(60, 50, 24.0, 28.0)]) for f in range(-5, 30)}
        rows10 = [(-3, 2, 2, 20.0, 20.0, "mutual_match"), (-2, 2, 2, 25.0, 25.0, "mutual_match")]
        for f in range(-2, 12):
            rows10.append((f, 1, 1, 60.0, 50.0, "mutual_match"))
        for f in range(10):
            rows10.append((f, 2, 2, 62.0, 50.0, "pos_split"))
        df10 = pd.DataFrame(rows10, columns=["frame", "track_id", "online_track_id", "x", "y", "match_stage"])
        out10, log10 = trim_duplicate_rides(df10, pd.DataFrame(), imgs10.__getitem__, 2.0, 8, 20.0, 5)
        self.assertEqual(len(log10), 1)
        self.assertEqual(int(log10.iloc[0]["kept_online"]), 1)
        self.assertEqual(int(log10.iloc[0]["removed_online"]), 2)
        # Pre-contact prefix of track 2 at (-3, -2) far away is preserved
        self.assertEqual(sorted(out10[out10.track_id == 2].frame.tolist()), [-3, -2])

        # Genuine merge + gradual separation -> kept UNLESS a third worm is within 26 px at separation
        def _build_merge_split(with_third_worm: bool):
            imgs = {}
            rows = []
            # Pre-contact approach: f=-4..-1 (two worms approaching from 22 px apart)
            for k, f in enumerate(range(-4, 0)):
                xa, xb = 50.0 + k * 2.0, 74.0 - k * 2.0
                imgs[f] = _gauss_img(120, 160, [(xa, 60, 26.0, 30.0), (xb, 60, 26.0, 30.0)])
                rows.append((f, 1, 1, xa, 60.0, "mutual_match"))
                rows.append((f, 2, 2, xb, 60.0, "mutual_match"))
            # Merged large clump for 9 consecutive frames: f=0..8 (area >= 135)
            for f in range(9):
                imgs[f] = _gauss_img(120, 160, [(62.0, 60.0, 32.0, 95.0)])
                rows.append((f, 1, 1, 60.0, 60.0, "pos_split"))
                rows.append((f, 2, 2, 64.0, 60.0, "pos_split"))
            # Gradual separation: f=9..12 (widening from 12 px to 24 px)
            for k, f in enumerate(range(9, 13)):
                xa, xb = 56.0 - k * 2.0, 68.0 + k * 2.5
                pks = [(xa, 60, 26.0, 30.0), (xb, 60, 26.0, 30.0)]
                imgs[f] = _gauss_img(120, 160, pks)
                rows.append((f, 1, 1, xa, 60.0, "mutual_match"))
                rows.append((f, 2, 2, xb, 60.0, "mutual_match"))
                if with_third_worm and f in (8, 9, 10):
                    rows.append((f, 3, 3, 66.0, 65.0, "mutual_match"))
            for f in range(-8, 20):
                imgs.setdefault(f, _gauss_img(120, 160, []))
            split_log = pd.DataFrame([{"frame": 2, "action": "split", "tracks": "1;2"}])
            df = pd.DataFrame(rows, columns=["frame", "track_id", "online_track_id", "x", "y", "match_stage"])
            return trim_duplicate_rides(df, split_log, imgs.__getitem__, 2.0, 8, 20.0, 5)

        out_clean, log_clean = _build_merge_split(with_third_worm=False)
        self.assertTrue(log_clean.empty)  # Genuine merge-split kept!
        out_third, log_third = _build_merge_split(with_third_worm=True)
        self.assertEqual(len(log_third), 1)  # Third worm near separation -> not trusted as genuine separation!

    def test_duplicate_ride_does_not_delete_nearby_unconfirmed_or_separated_frames(self):
        from unittest.mock import patch

        # 共骑 9 帧，前一帧有独立虫体，后一帧无法确认。
        df = pd.DataFrame(
            [(f, tid, tid, 40.0 + 4 * tid, 50.0, "mutual_match")
             for f in range(12) for tid in (1, 2)],
            columns=["frame", "track_id", "online_track_id", "x", "y", "match_stage"],
        )
        states = {0: -1, **{f: 1 for f in range(1, 10)}}
        with patch("duplicate_ride._frame_pair_state", side_effect=lambda f, *_: (states.get(f, 0), 0, 1.0)):
            out, log = trim_duplicate_rides(df, pd.DataFrame(), lambda f: f, 2.0, 8, 20.0, 5)
        self.assertEqual(out[out.track_id.eq(2)].frame.tolist(), [0, 10, 11])
        self.assertEqual(log[["start_frame", "end_frame", "shared_raw_frames", "points_removed"]]
                         .iloc[0].tolist(), [1, 9, 9, 9])

    def test_temporal_spot_erases_static_fiber_and_keeps_moving_dim_worm(self):
        # Static fiber at y=40 across all frames 0..60 + moving dim worm at y=75 moving x=20 + 2.2*f
        imgs = {
            f: _gauss_img(110, 180, [(20.0 + 2.2 * f, 75.0, 6.5, 26.0)], fiber_y=40.0)
            for f in range(60)
        }
        # Static fiber has no temporal moving spot
        d_fiber = _temporal_spot_distance(imgs.__getitem__, 25, 60.0, 40.0)
        self.assertGreater(d_fiber, 20.0)
        # Moving dim worm has strong temporal peak right at its center
        d_worm = _temporal_spot_distance(imgs.__getitem__, 25, 20.0 + 2.2 * 25, 75.0)
        self.assertLessEqual(d_worm, 2.5)

    def test_raw_supported_points_survive_overlapping_variance_windows(self):
        from unittest.mock import patch
        from ghost_trim import GhostConfig, find_ghost_runs

        real = pd.DataFrame(dict(frame=np.arange(8), x=3.0 * np.arange(8), y=10.0,
                                 local_detection_area=12.0, local_detection_median_intensity=8.0))
        cfg = GhostConfig(min_run=4, var_only=True, var_raw_spot_guard=True, var_peak_motion_guard=True)
        with patch("ghost_trim._var_ghost", return_value=True), patch(
            "ghost_trim._temporal_spot_peak", side_effect=lambda _, f, x, y: (x, y) if f < 5 else None
        ):
            self.assertEqual(find_ghost_runs(real, cfg, raw_img_fn=lambda f: None), [(5, 7)])

    def test_open_start_rejects_high_cost_or_backward_jump(self):
        eng = ev_engine()
        eng.cfg.bk_event_cost = 0.40
        eng.predict = lambda t: (t.last_real_x, 0.0, 36.0)
        eng.cost = lambda t, b, pred: 0.55 if abs(b.x - 50) < 1 else 0.25

        seed_high = ev_tracker(10, 50)
        seed_back = ev_tracker(11, 65)
        eng.finish_observations(2, [seed_high, seed_back], [ev_blob(50), ev_blob(65)], {0, 1})
        eng.register_start(seed_high, 2, seed_high.last_blob)
        eng.register_start(seed_back, 2, seed_back.last_blob)

        # Track moving LEFT (vx = -5.0) with missed=3 at x=55:
        # blob(50) has cost 0.55 > 0.40 -> rejected; blob(65) is +10 px opposite to vx=-5 -> along=-10 < -6 -> rejected!
        old_t = ev_tracker(1, 55)
        old_t.vx, old_t.vy = -5.0, 0.0
        old_t.missed = 3
        ranked = eng._rank(old_t, 2)
        self.assertEqual(ranked, [])

    def test_long_coride_trimmed_in_full(self):
        # Regression for u/v/w bug: co-ride continues 0..17 (18 frames)
        imgs = {f: _gauss_img(100, 140, [(60, 50, 24.0, 28.0)]) for f in range(-5, 30)}
        rows = [(-2, 1, 1, 58.0, 50.0, "mutual_match"), (-1, 1, 1, 59.0, 50.0, "mutual_match")]
        for f in range(18):
            rows.append((f, 1, 1, 60.0, 50.0, "mutual_match"))
            rows.append((f, 2, 2, 62.0, 50.0, "pos_split"))
        rows.append((18, 1, 1, 61.0, 50.0, "mutual_match"))
        df = pd.DataFrame(rows, columns=["frame", "track_id", "online_track_id", "x", "y", "match_stage"])
        out, log = trim_duplicate_rides(df, pd.DataFrame(), imgs.__getitem__, 2.0, 8, 20.0, 5)
        self.assertEqual(int(log.iloc[0]["points_removed"]), 18)
        self.assertNotIn(2, set(out.track_id))

    def test_variance_outlier_cut_preserves_single_track_identity(self):
        from unittest.mock import patch
        pts = pd.DataFrame([
            dict(frame=f, track_id=426, original_track_id=426, x=100.0 + 2.0 * f, y=200.0,
                 local_detection_area=30.0, local_detection_median_intensity=6.0,
                 match_stage="dynamic_continuation", match_cost=0.1, point_type="local_detection")
            for f in range(14)
        ])
        gcfg = GhostConfig(min_run=4, var_rule=True, var_raw_spot_guard=True, var_peak_motion_guard=True)
        with patch("ghost_trim.find_ghost_runs", side_effect=[[], [(3, 4), (7, 7)]]), patch(
            "ghost_trim._temporal_spot_distance", return_value=1.0
        ):
            out, glog = trim_ghosts(pts, gcfg, raw_img_fn=lambda f: np.zeros((300, 300), np.uint8))
        self.assertEqual(set(out.track_id), {426})
        self.assertEqual(len(out), 11)


if __name__ == "__main__":
    unittest.main()
