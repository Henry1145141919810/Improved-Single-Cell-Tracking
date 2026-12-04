"""Unit tests for r5_v5 dimensionless hard-gate replacements (all default-off)."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import event_recovery as ER  # noqa: E402
import overlap_split as OS  # noqa: E402
import run_accurate_tracking_160_withsc as legacy  # noqa: E402
import stitching as ST  # noqa: E402
from overlap_mask_match_v70 import MaskBlob  # noqa: E402
from tracker_core import (  # noqa: E402
    TrackerConfig,
    _backward_soft_loss,
    _dual2_row,
    protect_continuous_claims,
)


def _blob(x, y, area=36.0, brightness=24.0):
    m = np.ones((6, 6), dtype=np.uint8)
    return MaskBlob(
        x=float(x), y=float(y), area=float(area), brightness=float(brightness),
        orientation_x=1.0, orientation_y=0.0, aspect_ratio=2.0,
        needs_split=False, x0=int(round(x)) - 3, y0=int(round(y)) - 3, mask=m,
    )


class TestR5HardGatesV5(unittest.TestCase):
    def test_defaults_off(self):
        tc = TrackerConfig()
        self.assertFalse(tc.backward_soft_loss)
        self.assertFalse(tc.bk_share_v3)
        sc = ST.StitchConfig()
        self.assertFalse(sc.wall_slide_physical)
        self.assertFalse(sc.speed_scaled_radius)

    def test_backward_soft_loss_blocks_missed2_reversal_and_sub14_speck_allows_wall_and_stop(self):
        prev_L = legacy.WALL_BODY_L
        try:
            legacy.WALL_BODY_L = 6.2
            w_open = np.full((200, 300), 50.0, dtype=np.float32)
            w_wall = np.full((200, 300), 5.0, dtype=np.float32)
            cfg = TrackerConfig(
                dual_hypothesis=True, dual_v2=True, anti_backward_jump=True,
                backward_soft_loss=True, hungarian_gate=0.70,
            )

            # B03 pattern: fast rightward worm (vx=15), missed=2, tries slow-hyp 14.6 px backwards
            b0 = _blob(100.0, 100.0, area=40.0, brightness=25.0)
            t99 = legacy.AccurateTrack(99, 0, b0)
            t99.add_point(1, 115.0, 100.0, 40.0, 25.0, "hungarian_match", 0.1, blob=_blob(115.0, 100.0, 40.0, 25.0))
            t99.vx, t99.vy = 15.0, 0.0
            t99.missed = 2
            b_behind = _blob(100.4, 100.0, area=40.0, brightness=25.0)
            row_soft, _ = _dual2_row(t99, [b_behind], 160.0, 100.0, 25.0, True, cfg, wall_dt=w_open)
            self.assertFalse(np.isfinite(row_soft[0]))

            # With backward_soft_loss=False (legacy hard gate), missed=2 turns veto OFF
            cfg_old = TrackerConfig(
                dual_hypothesis=True, dual_v2=True, anti_backward_jump=True,
                backward_soft_loss=False, hungarian_gate=0.70,
            )
            row_old, _ = _dual2_row(t99, [b_behind], 160.0, 100.0, 25.0, True, cfg_old, wall_dt=w_open)
            self.assertTrue(np.isfinite(row_old[0]))

            # B05 pattern: upward worm (vy=-3.5), 11.3 px backward speck (area=6, bright=6)
            b_u = _blob(100.0, 100.0, area=32.0, brightness=26.0)
            t697 = legacy.AccurateTrack(697, 0, b_u)
            t697.vx, t697.vy = 0.0, -3.5
            speck_back = _blob(100.0, 111.3, area=6.0, brightness=6.0)
            loss_speck = _backward_soft_loss(t697, speck_back, w_open, cfg)
            self.assertGreater(loss_speck, 0.30)

            # Real slight stop/retreat (3 px) & wall-touching reversal (w=5 <= L=6.2) pass smoothly
            b_stop = _blob(112.0, 100.0, area=40.0, brightness=25.0)
            self.assertLess(_backward_soft_loss(t99, b_stop, w_open, cfg), 0.08)
            self.assertEqual(_backward_soft_loss(t99, b_behind, w_wall, cfg), 0.0)
        finally:
            legacy.WALL_BODY_L = prev_L

    def test_stitch_wall_slide_physical_keeps_raw_velocity_when_leaving_wall(self):
        # Horizontal wall along y=0 (wall_dt[y, x] = y). Worm at y=37.5 (< wall_buffer=38) swimming AWAY (vy=+2.5).
        h, w = 120, 260
        wall_dt = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
        contour = np.array([[float(x), 0.0] for x in range(w)], dtype=np.float64)
        wall = ST.WallModel(wall_dt, [contour])

        rows = []
        # Source track ends at f=10, (40, 37.5) with velocity (+8.0, +4.0) moving AWAY from wall
        for f in range(5, 11):
            rows.append(dict(
                frame=f, track_id=48,
                x=40.0 - 8.0 * (10 - f), y=37.5 - 4.0 * (10 - f),
                local_detection_area=42.0, local_detection_median_intensity=22.0,
                match_stage="mutual_match", match_cost=0.1, point_type="local_detection",
            ))
        # Target track starts at f=22 (g=12) at (136, 85.5), right on raw extrapolation!
        for f in range(22, 28):
            rows.append(dict(
                frame=f, track_id=418,
                x=136.0 + 8.0 * (f - 22), y=85.5 + 4.0 * (f - 22),
                local_detection_area=42.0, local_detection_median_intensity=22.0,
                match_stage="mutual_match", match_cost=0.1, point_type="local_detection",
            ))
        pts = pd.DataFrame(rows)
        base_cfg = ST.StitchConfig(
            max_gap=30, base_radius=20.0, max_radius=30.0, max_radius_wall=60.0,
            wall_buffer=38.0, transverse_max=16.0, body_L=6.2, speed_v0=6.5,
            fair_radius_norm=True, perim_chord_fallback=True, midpoint_velocity=True,
            fill_gaps=False,
        )
        # Old unconditional projection wipes vy -> perp=30 > 16 -> fails!
        _, info_old = ST.stitch(pts, base_cfg, wall=wall)
        self.assertEqual(len(info_old["links"]), 0)

        # Physical wall-slide keeps raw vy because worm is moving AWAY from wall -> connects!
        phys_cfg = ST.StitchConfig(**{**base_cfg.__dict__, "wall_slide_physical": True, "w_direction": 0.05, "stay_open_only": True})
        _, info_new = ST.stitch(pts, phys_cfg, wall=wall)
        self.assertEqual(len(info_new["links"]), 1)
        self.assertEqual(int(info_new["links"].iloc[0].source_track_id), 48)
        self.assertEqual(int(info_new["links"].iloc[0].target_track_id), 418)

        # Opposite-direction target when leaving the wall (not wall-sliding) MUST be rejected!
        pts_opp = pts.copy()
        for idx in pts_opp.index[pts_opp.track_id == 418]:
            f = int(pts_opp.loc[idx, "frame"])
            pts_opp.loc[idx, "x"] = 136.0 - 8.0 * (f - 22)
            pts_opp.loc[idx, "y"] = 85.5 - 4.0 * (f - 22)
        _, info_opp = ST.stitch(pts_opp, phys_cfg, wall=wall)
        self.assertEqual(len(info_opp["links"]), 0)

    def test_stitch_speed_scaled_radius_connects_fast_straight_blocks_crooked(self):
        rows = []
        # B04 pattern: straight rightward worm accelerating across g=4 gap (dx=+66.6, dy=+3.2, d_mid=34.2)
        for f in range(10, 16):
            rows.append(dict(
                frame=f, track_id=619,
                x=100.0 - 6.36 * (15 - f), y=100.0 + 0.37 * (15 - f),
                local_detection_area=45.0, local_detection_median_intensity=24.0,
                match_stage="mutual_match", match_cost=0.1, point_type="local_detection",
            ))
        for f in range(19, 25):
            rows.append(dict(
                frame=f, track_id=740,
                x=166.6 + 10.05 * (f - 19), y=103.2 - 0.68 * (f - 19),
                local_detection_area=45.0, local_detection_median_intensity=24.0,
                match_stage="mutual_match", match_cost=0.1, point_type="local_detection",
            ))
        pts = pd.DataFrame(rows)
        base_cfg = ST.StitchConfig(
            max_gap=30, base_radius=20.0, max_radius=30.0, max_radius_wall=60.0,
            transverse_max=16.0, body_L=6.2, speed_v0=6.56,
            fair_radius_norm=True, perim_chord_fallback=True, midpoint_velocity=True,
            fill_gaps=False,
        )
        _, info_old = ST.stitch(pts, base_cfg)
        self.assertEqual(len(info_old["links"]), 0)

        new_cfg = ST.StitchConfig(**{**base_cfg.__dict__, "speed_scaled_radius": True})
        _, info_new = ST.stitch(pts, new_cfg)
        self.assertEqual(len(info_new["links"]), 1)

        # Crooked target (perp = 25 > 16) MUST still be rejected!
        pts_crooked = pts.copy()
        pts_crooked.loc[pts_crooked.track_id == 740, "y"] += 25.0
        _, info_crook = ST.stitch(pts_crooked, new_cfg)
        self.assertEqual(len(info_crook["links"]), 0)

    def test_bk_share_v3_uses_stable_velocity_and_protects_owner_from_guest(self):
        # 1) _share_eval uses pre-contact stable velocity so pos_split damping cannot allow 180-deg backward share
        img = np.zeros((120, 160), dtype=np.float32)
        img[56:64, 80:90] = 25.0   # F = 8*10*25 = 2000 at (84.5, 59.5)
        OS._ENH[10] = img
        try:
            b_owner = _blob(84.5, 59.5, area=80.0, brightness=25.0)
            b_owner.mask = np.ones((8, 10), dtype=np.uint8)
            b_owner.x0, b_owner.y0 = 80, 56

            # Dim owner template (m_owner ~ 300) so e1 is artificially large (~1.9)
            t_owner = legacy.AccurateTrack(293, 0, _blob(80.0, 60.0, area=30.0, brightness=10.0))
            t_owner._clean_tmpl = {
                "patch": np.full((6, 5), 10.0, dtype=np.float32),
                "mask": np.ones((6, 5), dtype=bool),
            }
            # Lost track was moving LEFT at vx=-6.0 before overlap, damped to vx=-1.2 during pos_split
            t_lost = legacy.AccurateTrack(381, 0, _blob(72.0, 60.0, area=40.0, brightness=20.0))
            t_lost.vx, t_lost.vy = -1.2, 0.0
            t_lost.velocity_history = [(-6.0, 0.0)] * 5
            t_lost._clean_tmpl = {
                "patch": np.full((6, 6), 15.0, dtype=np.float32),
                "mask": np.ones((6, 6), dtype=bool),
            }

            os_cfg = OS.OverlapSplitConfig(persist_clean_tmpl=True)
            ev_v2 = ER.EventRecovery(
                TrackerConfig(bk_share=True, bk_share_v2=True, bk_share_v3=False),
                lambda t: (t.last_real_x + t.vx, t.last_real_y + t.vy, 20.0),
                lambda t, b, p: 0.3, lambda t, f, b, c: None,
            )
            ev_v2.share_ctx = (os_cfg, 8.0)
            ev_v2.owners[10] = {(b_owner.x, b_owner.y): {293}}
            res_v2 = ev_v2._share_eval(
                10, b_owner, t_lost, t_owner.points, (70.8, 60.0, 20.0),
                owner_id=293, owner_track=t_owner, active={293: t_owner, 381: t_lost},
            )
            self.assertIsNotNone(res_v2)

            ev_v3 = ER.EventRecovery(
                TrackerConfig(bk_share=True, bk_share_v2=True, bk_share_v3=True),
                lambda t: (t.last_real_x + t.vx, t.last_real_y + t.vy, 20.0),
                lambda t, b, p: 0.3, lambda t, f, b, c: None,
            )
            ev_v3.share_ctx = (os_cfg, 8.0)
            ev_v3.owners[10] = {(b_owner.x, b_owner.y): {293}}
            res_v3 = ev_v3._share_eval(
                10, b_owner, t_lost, t_owner.points, (70.8, 60.0, 20.0),
                owner_id=293, owner_track=t_owner, active={293: t_owner, 381: t_lost},
            )
            self.assertIsNotNone(res_v3)
            self.assertGreater(res_v3["kin_loss"], res_v2["kin_loss"] + 2.0)
            self.assertFalse(res_v3["two"])
        finally:
            OS._ENH.pop(10, None)

        # 2) Shared guest cannot steal continuous owner's blob in protect_continuous_claims
        t_own = legacy.AccurateTrack(293, 9, _blob(80.0, 60.0))
        t_gst = legacy.AccurateTrack(381, 9, _blob(80.0, 60.0))
        t_gst._share_guest_f = 9
        costs = np.array([[0.25], [0.15]], dtype=float)  # guest appears slightly cheaper on owner's blob
        protect_continuous_claims(costs, [t_own, t_gst], frame=10, max_cost=0.40, clean_only=True, check_share_guest=True)
        self.assertTrue(np.isfinite(costs[0, 0]))
        self.assertFalse(np.isfinite(costs[1, 0]))


if __name__ == "__main__":
    unittest.main()
