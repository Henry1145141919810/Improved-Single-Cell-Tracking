"""Unit tests for Layer-1 minimal general intersection & backtracking fixes."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import overlap_split as OS  # noqa: E402
from event_recovery import EventRecovery  # noqa: E402
from tracker_core import TrackerConfig  # noqa: E402


def _gauss_img(h, w, blobs):
    im = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.ogrid[:h, :w]
    for cx, cy, amp, sx, sy in blobs:
        im += amp * np.exp(-(((xx - cx) ** 2) / (2 * sx * sx) + ((yy - cy) ** 2) / (2 * sy * sy)))
    return im


class TestLayer1GeneralFixes(unittest.TestCase):
    def tearDown(self):
        OS._ENH.clear()

    def test_default_flags_off(self):
        oc = OS.OverlapSplitConfig()
        self.assertFalse(oc.persist_clean_tmpl)
        self.assertFalse(oc.spatial_flux_subset)
        self.assertFalse(oc.partial_child_keep)
        tc = TrackerConfig()
        self.assertFalse(tc.bk_share_v2)

    def test_partial_observation_preserves_sites_when_owner_changes(self):
        # The second site's template has a different centroid offset from its new owner.
        pos = [np.array([0., 0.]), np.array([20., 0.]), np.array([4., 0.])]
        offsets = np.array([[2., 0.], [0., 0.], [-1., 0.]])
        owners = OS._assign_subset_sites((1, 2), pos, offsets, [(3., 0.), (19., 0.), (10., 0.)], 12.)
        self.assertEqual(owners, (1, 0))
        np.testing.assert_array_equal([pos[j] + offsets[j] for j in owners], [[20., 0.], [3., 0.]])

    def test_persist_clean_tmpl_survives_long_contact(self):
        OS._ENH.clear()
        im0 = _gauss_img(80, 80, [(40, 40, 60.0, 3.0, 3.0)])
        OS.remember(0, im0, keep=5)
        cfg = OS.OverlapSplitConfig(persist_clean_tmpl=True, tmpl_max_ratio=3.0)
        t = SimpleNamespace(
            track_id=1,
            points=[{"frame": 0, "x": 40.0, "y": 40.0, "point_type": "local_detection",
                     "match_stage": "mutual_match", "local_detection_area": 30.0,
                     "local_detection_median_intensity": 40.0}],
        )
        T0 = OS._template(t, cfg, gate=10.0)
        self.assertIsNotNone(T0)
        # Advance 20 frames so frame 0 is evicted from _ENH and only pos_split points exist
        for f in range(1, 22):
            OS.remember(f, np.zeros((80, 80), dtype=np.float32), keep=5)
            t.points.append({"frame": f, "x": 40.0, "y": 40.0, "point_type": "local_detection",
                             "match_stage": "pos_split", "local_detection_area": 30.0,
                             "local_detection_median_intensity": 40.0})
        T_later = OS._template(t, cfg, gate=10.0)
        self.assertIsNotNone(T_later)
        self.assertAlmostEqual(float(T_later["patch"].sum()), float(T0["patch"].sum()), places=3)

    def test_spatial_flux_subset_splits_asymmetric_pair_and_rejects_duplicate(self):
        OS._ENH.clear()
        # Clean templates at f=0 (bright worm amp=90) and f=1 (dim worm amp=26, ~3.5x dimmer!)
        im0 = _gauss_img(100, 100, [(30, 50, 90.0, 3.5, 3.5)])
        im1 = _gauss_img(100, 100, [(70, 50, 26.0, 3.0, 3.0)])
        # Frame 2: both worms touch side-by-side (separated by 9px)
        im2_two = _gauss_img(100, 100, [(46, 50, 85.0, 3.5, 3.5), (55, 50, 26.0, 3.0, 3.0)])
        # Frame 3: ONLY the bright worm is present (duplicate track sitting on top of it)
        im3_one = _gauss_img(100, 100, [(46, 50, 88.0, 3.5, 3.5)])
        OS.remember(0, im0, keep=10)
        OS.remember(1, im1, keep=10)
        OS.remember(2, im2_two, keep=10)
        OS.remember(3, im3_one, keep=10)

        def mk_track(tid, f0, x0, y0, px, py):
            return SimpleNamespace(
                track_id=tid, missed=0, last_real_frame=f0, last_real_x=x0, last_real_y=y0,
                last_blob=None,
                points=[{"frame": f0, "x": x0, "y": y0, "point_type": "local_detection",
                         "match_stage": "mutual_match", "local_detection_area": 35.0,
                         "local_detection_median_intensity": 50.0}],
                get_predicted_center_and_range=lambda wdt, cp, _px=px, _py=py: (_px, _py, 20.0),
            )

        det = SimpleNamespace(candidate_intensity=10.0, candidate_min_area=10)
        cfg = OS.OverlapSplitConfig(
            method="gmm_joint", assign="direct", trigger="members", pad_fix=True,
            persist_clean_tmpl=True, spatial_flux_subset=True, partial_child_keep=True,
            flux_count=True, flux_wait=10, tmpl_max_ratio=3.0,
        )
        # Case 1: Asymmetric pair touching -> 2D additive subset MUST keep BOTH worms (2 children!)
        t1 = mk_track(1, 0, 30.0, 50.0, 46.0, 50.0)
        t2 = mk_track(2, 1, 70.0, 50.0, 55.0, 50.0)
        rows = []
        _, forced = OS.apply(im2_two, [t1, t2], [], [], None, None, det, cfg, 2, rows, True, lambda b, s: b)
        got_kids = [b for _, b in forced if b is not None]
        self.assertEqual(len(got_kids), 2, f"asymmetric touching pair must split into 2, rows={rows}")

        # Case 2: Only 1 worm present -> 2D additive subset MUST leave original blob unsplit (flux_single) for vote
        t1b = mk_track(1, 0, 30.0, 50.0, 46.0, 50.0)
        t2b = mk_track(2, 1, 70.0, 50.0, 48.0, 50.0)
        rows2 = []
        _, forced2 = OS.apply(im3_one, [t1b, t2b], [], [], None, None, det, cfg, 3, rows2, True, lambda b, s: b)
        self.assertEqual(forced2, [], f"single worm must leave blob unsplit for vote, rows={rows2}")
        self.assertTrue(any(r.get("action") == "flux_single" for r in rows2))

    def test_share_v2_counts_all_owners_in_raw_blob_and_rejects_far_teleport(self):
        OS._ENH.clear()
        # Two worms at (40,50) and (54,50) form ONE raw connected component (total flux ~ 2 worms)
        im0 = _gauss_img(120, 120, [(40, 20, 40.0, 3.5, 3.5)])
        im1 = _gauss_img(120, 120, [(80, 20, 55.0, 3.5, 3.5)])
        im2 = _gauss_img(120, 120, [(40, 90, 40.0, 3.5, 3.5)])
        im5 = _gauss_img(120, 120, [(40, 50, 42.0, 4.0, 4.0), (54, 50, 55.0, 4.0, 4.0)])
        for f, im in [(0, im0), (1, im1), (2, im2), (5, im5)]:
            OS.remember(f, im, keep=10)

        t_own1 = SimpleNamespace(track_id=1, points=[{"frame": 0, "x": 40.0, "y": 20.0, "point_type": "local_detection",
                                                      "match_stage": "mutual_match", "local_detection_area": 40.0,
                                                      "local_detection_median_intensity": 30.0},
                                                     {"frame": 5, "x": 40.0, "y": 50.0, "point_type": "local_detection",
                                                      "match_stage": "pos_split"}])
        t_own2 = SimpleNamespace(track_id=2, points=[{"frame": 1, "x": 80.0, "y": 20.0, "point_type": "local_detection",
                                                      "match_stage": "mutual_match", "local_detection_area": 45.0,
                                                      "local_detection_median_intensity": 40.0},
                                                     {"frame": 5, "x": 54.0, "y": 50.0, "point_type": "local_detection",
                                                      "match_stage": "pos_split"}])
        t_lost = SimpleNamespace(track_id=3, vx=0.5, vy=0.0, last_real_x=72.0, last_real_y=50.0,
                                 points=[{"frame": 2, "x": 40.0, "y": 90.0, "point_type": "local_detection",
                                          "match_stage": "mutual_match", "local_detection_area": 40.0,
                                          "local_detection_median_intensity": 30.0}])
        cfg = TrackerConfig(bk_share=True, bk_share_v2=True, bk_retry_limit=5, bk_pair_compare=True)
        er = EventRecovery(cfg, lambda s: (72.5, 50.0, 20.0), lambda s, b, p: None, lambda *a: None)
        er.share_ctx = (OS.OverlapSplitConfig(persist_clean_tmpl=True, tmpl_max_ratio=3.0), 10.0)
        er.owners[5] = {(40.0, 50.0): {1}, (54.0, 50.0): {2}}
        b1 = SimpleNamespace(x=40.0, y=50.0, x0=35, y0=45, mask=np.ones((10, 10), dtype=np.uint8))
        sh = er._share_eval(5, b1, t_lost, t_own1.points[:-1], (72.5, 50.0, 20.0),
                            owner_id=1, owner_track=t_own1, active={1: t_own1, 2: t_own2, 3: t_lost})
        self.assertIsNotNone(sh)
        # Must count BOTH owner 1 + owner 2 inside the raw component, and measure 32.5px real target distance!
        self.assertGreater(sh["dist"], 30.0)
        self.assertFalse(sh["two"])
        b1.exclusive_observation = True
        self.assertIsNone(er._share_eval(5, b1, t_lost, t_own1.points[:-1], (40., 50., 20.),
                                         owner_id=1, owner_track=t_own1, active={1: t_own1, 2: t_own2, 3: t_lost}))

    def test_install_trial_rollback_reusing_shared_point_preserves_coowner(self):
        from event_recovery import Recovery
        cfg = TrackerConfig(bk_share=True, bk_share_v2=True, bk_retry_limit=5, bk_pair_compare=True)
        er = EventRecovery(cfg, lambda s: (0.0, 0.0, 20.0), lambda s, b, p: 0.1, lambda *a: None)
        b_shared = SimpleNamespace(x=10.0, y=20.0)
        b_new = SimpleNamespace(x=15.0, y=20.0)
        er.owners = {5: {(10.0, 20.0): {1, 2}}, 6: {}}
        er.observed_blobs = {5: {(10.0, 20.0): b_shared}, 6: {}}
        er.free = {5: [], 6: [b_new]}
        t1_old = SimpleNamespace(track_id=1, points=[
            {"frame": 5, "x": 10.0, "y": 20.0, "point_type": "local_detection"},
        ])
        t1_new = SimpleNamespace(track_id=1, points=[
            {"frame": 5, "x": 10.0, "y": 20.0, "point_type": "local_detection"},
            {"frame": 6, "x": 15.0, "y": 20.0, "point_type": "local_detection"},
        ])
        trial = Recovery(start=5, state=t1_new, claims={(5, 10.0, 20.0), (6, 15.0, 20.0)},
                         score=1.5, baseline=0.8, donor=None, pair="free")
        active = {1: t1_old}
        er._install_trial(1, trial, active, frame=6)
        self.assertEqual(er.owners[5][(10.0, 20.0)], {1, 2})
        self.assertEqual(er.owners[6][(15.0, 20.0)], {1})
        self.assertEqual(er.free[6], [])

    def test_spatial_flux_subset_rejects_phantom_hiding_outside_tight_box(self):
        OS._ENH.clear()
        rng = np.random.default_rng(7)
        im0 = _gauss_img(100, 100, [(30, 50, 55.0, 3.5, 3.5)])
        im1 = _gauss_img(100, 100, [(70, 50, 55.0, 3.5, 3.5)])
        # Single worm + low-level positive background noise (0..3) around the component
        im2 = _gauss_img(100, 100, [(50, 50, 62.0, 3.6, 3.6)]) + rng.uniform(0.0, 3.0, (100, 100)).astype(np.float32)
        OS.remember(0, im0, keep=10)
        OS.remember(1, im1, keep=10)
        OS.remember(2, im2, keep=10)

        def mk_track(tid, f0, x0, y0, px, py):
            return SimpleNamespace(
                track_id=tid, missed=0, last_real_frame=f0, last_real_x=x0, last_real_y=y0,
                last_blob=None,
                points=[{"frame": f0, "x": x0, "y": y0, "point_type": "local_detection",
                         "match_stage": "mutual_match", "local_detection_area": 35.0,
                         "local_detection_median_intensity": 45.0}],
                get_predicted_center_and_range=lambda wdt, cp, _px=px, _py=py: (_px, _py, 20.0),
            )

        det = SimpleNamespace(candidate_intensity=10.0, candidate_min_area=10)
        cfg = OS.OverlapSplitConfig(
            method="gmm_joint", assign="direct", trigger="members", pad_fix=True,
            persist_clean_tmpl=True, spatial_flux_subset=True, partial_child_keep=True,
            flux_count=True, flux_wait=10, tmpl_max_ratio=3.0,
        )
        t1 = mk_track(1, 0, 30.0, 50.0, 48.0, 50.0)
        t2 = mk_track(2, 1, 70.0, 50.0, 52.0, 50.0)
        rows = []
        _, forced = OS.apply(im2, [t1, t2], [], [], None, None, det, cfg, 2, rows, True, lambda b, s: b)
        self.assertEqual(forced, [], f"1 worm + noise must not split by hiding phantom outside box, rows={rows}")
        self.assertTrue(any(r.get("action") == "flux_single" for r in rows))

    def test_share_v2_blocks_rollback_across_readonly_external_owner(self):
        from copy import deepcopy
        cfg = TrackerConfig(bk_share=True, bk_share_v2=True, bk_retry_limit=5, bk_pair_compare=True, bk_margin=0.1)
        b_alt5 = SimpleNamespace(x=12.0, y=20.0, area=30, brightness=40)
        b_alt6 = SimpleNamespace(x=14.0, y=20.0, area=30, brightness=40)

        def upd(st, f, b, c):
            st.points.append({"frame": f, "x": b.x, "y": b.y, "point_type": "local_detection", "match_cost": c})
            st.last_real_frame = f

        er = EventRecovery(cfg, lambda s: (12.0, 20.0, 20.0), lambda s, b, p: 0.05, upd)
        t_before = SimpleNamespace(
            track_id=1, last_real_frame=4, missed=0,
            points=[{"frame": 4, "x": 10.0, "y": 20.0, "point_type": "local_detection", "match_cost": 0.1}],
        )
        t_cur = SimpleNamespace(
            track_id=1, last_real_frame=5, missed=1,
            points=[
                {"frame": 4, "x": 10.0, "y": 20.0, "point_type": "local_detection", "match_cost": 0.1},
                {"frame": 5, "x": 10.0, "y": 20.0, "point_type": "local_detection", "match_cost": 0.5},
                {"frame": 6, "x": 10.0, "y": 20.0, "point_type": "extrapolated"},
            ],
        )
        er.checkpoints[1] = {5: deepcopy(t_before)}
        er.free = {5: [b_alt5], 6: [b_alt6]}
        er.observed_blobs = {5: {(10.0, 20.0): SimpleNamespace(x=10.0, y=20.0)}, 6: {}}
        # External read-only owner 99999 is NOT in active -> rollback past frame 5 MUST be blocked!
        er.owners = {5: {(10.0, 20.0): {1, 99999}}, 6: {}}
        res_ro = er.propose(t_cur, frame=6, events=[{"frame": 5}], active={1: t_cur})
        self.assertIsNone(res_ro, "must not roll back across read-only external owner")
        # Live co-owner 2 IS in active -> rollback past frame 5 IS allowed!
        er.owners = {5: {(10.0, 20.0): {1, 2}}, 6: {}}
        res_live = er.propose(t_cur, frame=6, events=[{"frame": 5}], active={1: t_cur, 2: SimpleNamespace(track_id=2)})
        self.assertIsNotNone(res_live, "should allow rollback across live co-owner in active")


if __name__ == "__main__":
    unittest.main()
