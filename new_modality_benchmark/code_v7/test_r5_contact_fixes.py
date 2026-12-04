"""12/01 round 5: unit tests for bk_share (raw flux consistency, no bk_margin cliff, multi-sharer),
os_protect_children default-off, and physical wall-slide extrapolation."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import overlap_split as OS
from event_recovery import EventRecovery
from overlap_mask_match_v70 import MaskBlob
import run_accurate_tracking_160_withsc as legacy
from tracker_core import TrackerConfig


def _make_blob(x, y, area, bright, mask=None, x0=0, y0=0):
    return MaskBlob(
        x=float(x), y=float(y), area=int(area), brightness=float(bright),
        orientation_x=1.0, orientation_y=0.0, aspect_ratio=2.0,
        needs_split=False, x0=int(x0), y0=int(y0),
        mask=mask if mask is not None else np.ones((3, 3), np.uint8),
    )


def _make_track(tid, f0, x0, y0, blob):
    t = legacy.AccurateTrack(tid, f0, blob, stage="mutual_match")
    return t


class ShareAndContactFixesTests(unittest.TestCase):
    def tearDown(self):
        OS._ENH.clear()
        legacy.WALL_SLIDE_PHYSICAL = False
        legacy.WALL_BODY_L = 0.0

    def test_defaults_off(self):
        cfg = TrackerConfig()
        self.assertFalse(cfg.bk_share)
        self.assertFalse(cfg.os_protect_children)
        self.assertFalse(cfg.wall_slide_physical)

    def test_share_eval_uses_raw_component_not_cleaned_core(self):
        """When cleaned b.mask is tiny (bright core only), _share_eval must measure raw component flux (enh >= gate)
        on the same footing as overlap_split._template."""
        # Build synthetic frames 0 (isolated templates) and 1 (merged blob of two worms)
        img0 = np.zeros((80, 120), np.uint8)
        img0[20:26, 20:30] = 20   # owner worm: 60 px * 20 = 1200 flux
        img0[50:56, 20:30] = 20   # lost worm:  60 px * 20 = 1200 flux
        img1 = np.zeros((80, 120), np.uint8)
        img1[35:45, 50:62] = 20   # merged raw blob: 120 px * 20 = 2400 flux (= owner + lost)
        OS._ENH[0] = img0
        OS._ENH[1] = img1

        os_cfg = OS.OverlapSplitConfig(typ_area=60.0, tmpl_max_ratio=1.5, tmpl_half=20)
        cfg = TrackerConfig(bk_share=True, bk_pair_compare=True, bk_retry_limit=5, bk_margin=0.5)
        er = EventRecovery(
            cfg,
            predict=lambda s: (s.last_real_x, s.last_real_y, 20.0),
            cost=lambda s, b, p: 0.52,
            update=lambda s, f, b, c: s.add_point(f, b.x, b.y, b.area, b.brightness, "backtrack_free", c, blob=b),
            hold=lambda s, f: None,
        )
        er.share_ctx = (os_cfg, 8)

        # Tiny cleaned core mask (3x3 = 9 px, core flux = 180 << 1200), sitting inside raw 120-px component
        tiny_mask = np.ones((3, 3), np.uint8)
        b_merged = _make_blob(56.0, 40.0, area=9, bright=20.0, mask=tiny_mask, x0=55, y0=39)
        owner = _make_track(1, 0, 25.0, 23.0, _make_blob(25.0, 23.0, 60, 20.0))
        lost = _make_track(2, 0, 25.0, 53.0, _make_blob(25.0, 53.0, 60, 20.0))

        sh = er._share_eval(1, b_merged, lost, owner.points, (58.0, 40.0, 20.0))
        self.assertIsNotNone(sh)
        self.assertTrue(sh["two"], f"Expected two=True on raw flux 2400 vs 1200+1200, got {sh}")
        self.assertAlmostEqual(sh["F"], 2400.0, delta=1.0)
        self.assertLessEqual(sh["dist"], 1.0)

        # Single-worm raw blob (1200 flux) should be judged one worm (two=False)
        img2 = np.zeros((80, 120), np.uint8)
        img2[35:41, 50:60] = 20   # 60 px * 20 = 1200 flux
        OS._ENH[2] = img2
        b_single = _make_blob(55.0, 38.0, area=9, bright=20.0, mask=tiny_mask, x0=54, y0=37)
        sh1 = er._share_eval(2, b_single, lost, owner.points, (55.0, 38.0, 20.0))
        self.assertIsNotNone(sh1)
        self.assertFalse(sh1["two"], f"Expected two=False on single-worm flux 1200, got {sh1}")

        # Opposite-direction track should incur a huge reversal loss (no hard protection) and lose to H1
        lost_rev = _make_track(3, 0, 25.0, 53.0, _make_blob(25.0, 53.0, 60, 20.0))
        lost_rev.last_real_x, lost_rev.last_real_y = 66.0, 40.0
        lost_rev.vx, lost_rev.vy = 8.0, 0.0   # moving RIGHT, while merged blob is at x=56 (10 px behind)
        sh_rev = er._share_eval(1, b_merged, lost_rev, owner.points, (60.0, 40.0, 20.0))
        self.assertIsNotNone(sh_rev)
        self.assertFalse(sh_rev["two"], f"Expected reversal loss to outweigh flux gain, got {sh_rev}")
        self.assertGreater(sh_rev["kin_loss"], sh_rev["e_one"])

    def test_share_no_margin_cliff_and_multi_sharer(self):
        """Two lost tracks sharing a 3-worm blob should both succeed even if cost=0.52 (> 1 - bk_margin),
        without cancelling each other out as exclusive conflicts."""
        img0 = np.zeros((80, 120), np.uint8)
        img0[10:16, 10:20] = 20   # owner: 1200
        img0[30:36, 10:20] = 20   # lost A: 1200
        img0[50:56, 10:20] = 20   # lost B: 1200
        img1 = np.zeros((80, 120), np.uint8)
        img1[30:48, 50:60] = 20   # merged 3-worm raw blob: 180 px * 20 = 3600 flux
        OS._ENH[0] = img0
        OS._ENH[1] = img1

        os_cfg = OS.OverlapSplitConfig(typ_area=60.0, tmpl_max_ratio=1.5, tmpl_half=20)
        cfg = TrackerConfig(bk_share=True, bk_pair_compare=True, bk_retry_limit=5, bk_margin=0.5, bk_min_real=1)
        er = EventRecovery(
            cfg,
            predict=lambda s: (55.0, 39.0, 20.0),
            cost=lambda s, b, p: 0.52,   # score = 0.48 < bk_margin (0.50)
            update=lambda s, f, b, c: s.add_point(f, b.x, b.y, b.area, b.brightness, "backtrack_free", c, blob=b),
            hold=lambda s, f: None,
        )
        er.share_ctx = (os_cfg, 8)

        b_merged = _make_blob(55.0, 39.0, area=9, bright=20.0, mask=np.ones((3, 3), np.uint8), x0=54, y0=38)
        owner = _make_track(1, 0, 15.0, 13.0, _make_blob(15.0, 13.0, 60, 20.0))
        lost_a = _make_track(2, 0, 15.0, 33.0, _make_blob(15.0, 33.0, 60, 20.0))
        lost_b = _make_track(3, 0, 15.0, 53.0, _make_blob(15.0, 53.0, 60, 20.0))

        er.remember_now(1, owner)
        er.remember(1, lost_a)
        er.remember(1, lost_b)
        owner.add_point(1, b_merged.x, b_merged.y, b_merged.area, b_merged.brightness, "mutual_match", 0.2, blob=b_merged)
        er.finish_observations(1, [owner, lost_a, lost_b], [b_merged], {0})

        active = {1: owner, 2: lost_a, 3: lost_b}
        er.handle(1, active, [(2, 1, {}), (3, 1, {})], lambda tid, f: [], commit=True)

        # Owner keeps the blob AND both lost_a and lost_b share it
        self.assertEqual(er.owners[1][(55.0, 39.0)], {1, 2, 3})
        self.assertEqual(active[2].last_real_frame, 1)
        self.assertEqual(active[3].last_real_frame, 1)

    def test_wall_slide_physical_vs_legacy(self):
        """Physical wall slide only removes wall-penetrating normal velocity within 1 body length of the wall."""
        # Horizontal wall along y=0 (wall_dt[y, x] = y)
        wall_dt = np.tile(np.arange(100, dtype=np.float32)[:, None], (1, 100))
        contour = [np.array([[x, 0] for x in range(100)], dtype=np.float64)]
        blob = _make_blob(50.0, 36.0, area=36, bright=20.0)   # L_body = 6 px

        # Case 1: 36 px from wall, swimming downward (away from wall y=0) with vy=+3.1
        t = _make_track(1, 0, 50.0, 36.0, blob)
        t.vx, t.vy = -0.4, 3.1

        legacy.WALL_SLIDE_PHYSICAL = False
        px_leg, py_leg, _ = t.get_predicted_center_and_range(wall_dt, contour)
        self.assertAlmostEqual(py_leg, 36.0, places=3)  # legacy zeroes vy at 36 <= 38

        legacy.WALL_SLIDE_PHYSICAL = True
        px_ph, py_ph, _ = t.get_predicted_center_and_range(wall_dt, contour)
        self.assertAlmostEqual(py_ph, 39.1, places=3)   # physical preserves vy=+3.1

        # Case 2: 3 px from wall, swimming INTO wall (vy=-3.0) -> projected to tangent
        t2 = _make_track(2, 0, 50.0, 3.0, _make_blob(50.0, 3.0, area=36, bright=20.0))
        t2.vx, t2.vy = 4.0, -3.0
        px2, py2, _ = t2.get_predicted_center_and_range(wall_dt, contour)
        self.assertAlmostEqual(px2, 54.0, places=3)
        self.assertAlmostEqual(py2, 3.0, places=3)

        # Case 3: 3 px from wall, swimming AWAY from wall (vy=+3.0) -> free
        t3 = _make_track(3, 0, 50.0, 3.0, _make_blob(50.0, 3.0, area=36, bright=20.0))
        t3.vx, t3.vy = 4.0, 3.0
        px3, py3, _ = t3.get_predicted_center_and_range(wall_dt, contour)
        self.assertAlmostEqual(px3, 54.0, places=3)
        self.assertAlmostEqual(py3, 6.0, places=3)


if __name__ == "__main__":
    unittest.main()
