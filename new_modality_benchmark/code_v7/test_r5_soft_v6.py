"""Unit tests for r5_v6 offline upgrades: ghost burr trimming & soft dimensionless stitching (all default-off)."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import ghost_cluster as GC  # noqa: E402
import stitching as ST  # noqa: E402


def _track_rows(tid, frames, xs, ys, area=36.0, inten=24.0, stage="mutual_match"):
    out = []
    for f, x, y in zip(frames, xs, ys):
        out.append(dict(
            frame=int(f), track_id=int(tid), x=float(x), y=float(y),
            local_detection_area=float(area), local_detection_median_intensity=float(inten),
            match_stage=stage, match_cost=0.1, point_type="local_detection",
        ))
    return out


class _StubModel:
    """Minimal GhostModel stub for deterministic burr-trim unit testing."""

    def __init__(self, cfg, scores_by_idx, L=6.2, v0=6.5):
        self.cfg = cfg
        self.L = L
        self.v0 = v0
        self.A_tr = np.array([[0.99, 0.01], [0.05, 0.95]], dtype=float)
        self.pi0 = np.array([0.5, 0.5], dtype=float)
        self._scores = np.asarray(scores_by_idx, dtype=float)

        class _G:
            def __init__(self, arr):
                self._arr = arr

            def score_samples(self, V):
                return self._arr[:len(V)]

        self.gmm_real = _G(np.where(self._scores > 0, -5.0, 2.0))
        self.gmm_bg = _G(np.where(self._scores > 0, 5.0, -5.0))

    def get_visual_cues(self, real, read_frame, img_frames=None):
        n = len(real)
        return np.ones(n, dtype=np.float32), np.full(n, 0.5, dtype=np.float32)


class TestR5SoftV6(unittest.TestCase):
    def test_defaults_off(self):
        self.assertFalse(GC.ClusterGhostConfig().trim_end_burr)
        self.assertFalse(GC.ClusterGhostConfig().cut_strong_mid_ghost)
        self.assertFalse(ST.StitchConfig().soft_stitch)
        self.assertFalse(ST.StitchConfig().strong_stitch)

    def test_trim_end_burr_cleans_sparse_head_burr_and_stops_at_real(self):
        # Head ghost for first 12 frames (0..11), then sparse non-mutual burr (14, 18, 22),
        # then clean continuous real worm starting at 23 (23=dyn, 24..34=mutual_match).
        frames = list(range(0, 12)) + [14, 18, 22, 23] + list(range(24, 35))
        rows = []
        for i, f in enumerate(frames):
            st = "mutual_match" if f >= 24 else "dynamic_continuation"
            rows.append(dict(
                frame=f, track_id=798, x=100.0 + 3.0 * f, y=50.0,
                local_detection_area=40.0 if f >= 23 else 8.0,
                local_detection_median_intensity=25.0 if f >= 23 else 12.0,
                match_stage=st, match_cost=0.1, point_type="local_detection",
            ))
        pts = pd.DataFrame(rows)
        W = 8
        nwin = len(frames) - W + 1
        # Windows 0..6 are ghost (covering up to index 13 = frame 18), windows 7+ are real
        scores = [1.0 if i <= 6 else -1.0 for i in range(nwin)]
        dummy_read = lambda fi: np.zeros((100, 300), dtype=np.uint8)

        cfg_old = GC.ClusterGhostConfig(mode="bg_visual_hmm", window=W, tail_only_cut=True, trim_end_burr=False)
        out_old, _, _ = GC.cluster_trim(pts, _StubModel(cfg_old, scores), read_frame=dummy_read)
        # Legacy cuts at e0 + half = 6 + 4 = 10 -> leaves frames 11, 14, 18, 22 (sparse burr!)
        self.assertEqual(int(out_old["frame"].min()), 11)

        cfg_new = GC.ClusterGhostConfig(mode="bg_visual_hmm", window=W, tail_only_cut=True, trim_end_burr=True)
        out_new, _, _ = GC.cluster_trim(pts, _StubModel(cfg_new, scores), read_frame=dummy_read)
        # Burr trim removes sparse non-mutual burr through frame 22 and stops cleanly at continuous frame 23!
        self.assertEqual(int(out_new["frame"].min()), 23)

    def test_soft_stitch_transverse_and_single_end_midpoint_and_reversal_guard(self):
        base = ST.StitchConfig(
            max_gap=90, base_radius=20.0, max_radius=30.0, max_radius_wall=60.0,
            wall_buffer=38.0, transverse_max=16.0, body_L=6.2, speed_v0=6.56,
            fair_radius_norm=True, perim_chord_fallback=True, midpoint_velocity=True,
            wall_slide_physical=True, speed_scaled_radius=True, w_direction=0.05,
            fill_gaps=False,
        )
        soft = ST.StitchConfig(**{**base.__dict__, "soft_stitch": True})

        # 1) Mild open-water lateral drift (perp=18.5 px > 16 px hard wall), same direction, sparse
        r1 = _track_rows(1, range(0, 8), [10.0 * f for f in range(8)], [100.0] * 8)
        r2 = _track_rows(2, range(13, 20), [70.0 + 10.0 * (f - 7) for f in range(13, 20)], [118.5] * 7)
        pts_lat = pd.DataFrame(r1 + r2)
        _, info_old = ST.stitch(pts_lat, base)
        _, info_soft = ST.stitch(pts_lat, soft)
        self.assertEqual(len(info_old["links"]), 0)
        self.assertEqual(len(info_soft["links"]), 1)

        # 2) One-end decelerated midpoint (R05 pattern: end speed 13 px/f, start speed 1.2 px/f < 2.0 hard cutoff)
        r3 = _track_rows(3, range(0, 8), [13.0 * f for f in range(8)], [100.0] * 8)
        # End at f=7, x=91; gap=6 -> d_end = |135 - 169| = 34 > 30 (old fails), midpoint v=7.1 -> pred=133.6 (d_mid=2.4)
        r4 = _track_rows(4, range(13, 20), [135.0 + 1.2 * (f - 13) for f in range(13, 20)], [102.0] * 7)
        pts_dec = pd.DataFrame(r3 + r4)
        _, info_dec_old = ST.stitch(pts_dec, base)
        _, info_dec_soft = ST.stitch(pts_dec, soft)
        self.assertEqual(len(info_dec_old["links"]), 0)
        self.assertEqual(len(info_dec_soft["links"]), 1)

        # 3) Opposite-direction cruising worm even when isolated MUST NOT stitch (continuous reversal penalty)
        r5 = _track_rows(5, range(0, 8), [10.0 * f for f in range(8)], [100.0] * 8)
        r6 = _track_rows(6, range(12, 19), [95.0 - 9.0 * (f - 12) for f in range(12, 19)], [102.0] * 7)
        pts_rev = pd.DataFrame(r5 + r6)
        _, info_rev = ST.stitch(pts_rev, soft)
        self.assertEqual(len(info_rev["links"]), 0)

        # 4) Stationary near-wall resting re-emergence (3.5 px away after 25 frames, opposite exit) MUST STILL STITCH
        h, w = 120, 300
        wall_dt = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
        contour = np.array([[float(x), 0.0] for x in range(w)], dtype=np.float64)
        wall = ST.WallModel(wall_dt, [contour])
        r7 = _track_rows(7, range(0, 8), [100.0 + 4.0 * f for f in range(8)], [10.0] * 8)
        r8 = _track_rows(8, range(32, 40), [125.0 - 4.0 * (f - 32) for f in range(32, 40)], [10.5] * 8)
        pts_rest = pd.DataFrame(r7 + r8)
        soft_wall = ST.StitchConfig(**{**soft.__dict__, "wall_mode": "perimeter", "stay_open_only": True, "stay_max_speed": 3.5, "stay_min_gap": 15})
        _, info_rest = ST.stitch(pts_rest, soft_wall, wall=wall)
        self.assertEqual(len(info_rest["links"]), 1)

    def test_soft_stitch_perimeter_stops_wrong_way_long_gap_theft(self):
        # Horizontal wall along y=0 (N06 pattern):
        # T396 moving fast RIGHT (+11 px/f) ends at f=10 near (100, 15).
        # T426 moving slow LEFT (-1.5 px/f) ends at f=44 near (150, 15).
        # T447 moving LEFT (-2.0 px/f) starts at f=51 near (130, 32) -> should link to T426, NOT T396!
        h, w = 120, 400
        wall_dt = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
        contour = np.array([[float(x), 0.0] for x in range(w)], dtype=np.float64)
        wall = ST.WallModel(wall_dt, [contour])
        r396 = _track_rows(396, range(4, 11), [34.0 + 11.0 * (f - 4) for f in range(4, 11)], [15.0] * 7)
        r426 = _track_rows(426, range(38, 45), [159.0 - 1.5 * (f - 38) for f in range(38, 45)], [15.0] * 7)
        r447 = _track_rows(447, range(51, 58), [130.0 - 2.0 * (f - 51) for f in range(51, 58)], [32.0] * 7)
        pts = pd.DataFrame(r396 + r426 + r447)
        cfg = ST.StitchConfig(
            max_gap=90, base_radius=20.0, max_radius=30.0, max_radius_wall=60.0,
            wall_buffer=38.0, wall_mode="perimeter", perim_flat_max=90.0,
            body_L=6.2, speed_v0=6.56, fair_radius_norm=True,
            perim_chord_fallback=True, midpoint_velocity=True,
            wall_slide_physical=True, speed_scaled_radius=True,
            soft_stitch=True, fill_gaps=False,
        )
        _, info = ST.stitch(pts, cfg, wall=wall)
        links = info["links"]
        self.assertEqual(len(links), 1)
        self.assertEqual(int(links.iloc[0]["source_track_id"]), 426)
        self.assertEqual(int(links.iloc[0]["target_track_id"]), 447)

    def test_particle_conservation_and_strict_vs_strong_joint_disambiguation(self):
        base_kw = dict(
            max_gap=90, base_radius=20.0, max_radius=30.0, max_radius_wall=60.0,
            body_L=6.2, speed_v0=6.56, fair_radius_norm=True,
            perim_chord_fallback=True, midpoint_velocity=True,
            wall_slide_physical=True, speed_scaled_radius=True,
            soft_stitch=True, fill_gaps=False,
        )
        cfg_strict = ST.StitchConfig(**base_kw, strong_stitch=False)
        cfg_strong = ST.StitchConfig(**base_kw, strong_stitch=True)

        # 1) Particle conservation: 1 broken + 1 new start surrounded by 6 UNBROKEN passing tracks MUST stitch
        #    in BOTH strict and strong modes (the 6 unbroken tracks are accounted for and add zero ambiguity).
        r_src = _track_rows(1, range(0, 8), [10.0 * f for f in range(8)], [100.0] * 8)
        r_tgt = _track_rows(2, range(13, 20), [132.0 + 10.0 * (f - 13) for f in range(13, 20)], [141.0] * 7)
        crowd = list(r_src) + list(r_tgt)
        for k in range(6):
            crowd += _track_rows(100 + k, range(0, 25), [100.0 + k * 2.0] * 25, [120.0 + k * 1.5] * 25)
        _, info_cons = ST.stitch(pd.DataFrame(crowd), cfg_strict)
        links_1_2 = info_cons["links"][
            (info_cons["links"]["source_track_id"] == 1) & (info_cons["links"]["target_track_id"] == 2)
        ]
        self.assertEqual(len(links_1_2), 1)
        self.assertFalse(bool(links_1_2.iloc[0]["is_ambiguous_swap"]))

        # 2) True 2-in-2-out near-tie swap (two slow worms vanish side-by-side and two emerge side-by-side
        #    with virtually identical cost): REJECTED in strict mode, ACCEPTED + tagged in strong mode!
        s1 = _track_rows(10, range(0, 6), [100.0] * 6, [100.0] * 6)
        s2 = _track_rows(11, range(0, 6), [100.0] * 6, [102.0] * 6)
        t1 = _track_rows(20, range(20, 26), [101.0] * 6, [100.4] * 6)
        t2 = _track_rows(21, range(20, 26), [101.0] * 6, [101.6] * 6)
        pts_tie = pd.DataFrame(s1 + s2 + t1 + t2)
        _, info_tie_strict = ST.stitch(pts_tie, cfg_strict)
        _, info_tie_strong = ST.stitch(pts_tie, cfg_strong)
        self.assertEqual(len(info_tie_strict["links"]), 0)
        self.assertEqual(len(info_tie_strong["links"]), 2)
        self.assertTrue(info_tie_strong["links"]["is_ambiguous_swap"].all())

        # 3) Own-speed continuous penalty: slow worm (0.4 px/f) must NOT jump 32 px in 1 frame
        r_slow = _track_rows(30, range(0, 8), [100.0 + 0.4 * f for f in range(8)], [100.0] * 8)
        r_jump = _track_rows(31, range(8, 15), [135.0 + 0.4 * (f - 8) for f in range(8, 15)], [100.0] * 7)
        _, info_slow = ST.stitch(pd.DataFrame(r_slow + r_jump), cfg_strict)
        self.assertEqual(len(info_slow["links"]), 0)

    def test_cut_strong_mid_ghost_bridge_splits_for_reassignment(self):
        # Real frames 0..14, then strong 10-window middle ghost bridge (frames 15..29), then real frames 30..44
        frames = list(range(45))
        rows = _track_rows(494, frames, [100.0 + 1.0 * f for f in frames], [50.0] * len(frames))
        pts = pd.DataFrame(rows)
        W = 8
        nwin = len(frames) - W + 1
        scores = [1.0 if 12 <= i <= 24 else -1.0 for i in range(nwin)]
        dummy_read = lambda fi: np.zeros((100, 300), dtype=np.uint8)

        cfg_old = GC.ClusterGhostConfig(mode="bg_visual_hmm", window=W, tail_only_cut=True, cut_strong_mid_ghost=False)
        out_old, g_old, _ = GC.cluster_trim(pts, _StubModel(cfg_old, scores), read_frame=dummy_read)
        self.assertEqual(len(g_old), 0)
        self.assertEqual(out_old["track_id"].nunique(), 1)

        cfg_new = GC.ClusterGhostConfig(mode="bg_visual_hmm", window=W, tail_only_cut=True, cut_strong_mid_ghost=True)
        out_new, g_new, _ = GC.cluster_trim(pts, _StubModel(cfg_new, scores), read_frame=dummy_read)
        self.assertEqual(len(g_new), 1)
        self.assertEqual(out_new["track_id"].nunique(), 2)

        # V03 guard: tail ghost window must NOT delete trailing >=2 consecutive mutual_match frames when trim_end_burr=True
        frames_t = list(range(20))
        rows_t = _track_rows(512, frames_t[:12], [100.0 + f for f in range(12)], [50.0] * 12, stage="mutual_match")
        rows_t += _track_rows(512, frames_t[12:17], [112.0 + f for f in range(5)], [50.0] * 5, stage="dynamic_continuation")
        rows_t += _track_rows(512, frames_t[17:20], [117.0 + f for f in range(3)], [50.0] * 3, stage="mutual_match")
        pts_t = pd.DataFrame(rows_t)
        scores_t = [-1.0] * 8 + [1.0] * (len(frames_t) - W + 1 - 8)
        cfg_burr = GC.ClusterGhostConfig(mode="bg_visual_hmm", window=W, tail_only_cut=True, trim_end_burr=True)
        out_t, _, _ = GC.cluster_trim(pts_t, _StubModel(cfg_burr, scores_t), read_frame=dummy_read)
        self.assertEqual(int(out_t["frame"].max()), 19)
        self.assertTrue({17, 18, 19}.issubset(set(out_t["frame"].tolist())))

    def test_local_velocity_prevents_uturn_flip_and_open_slow_drift(self):
        cfg = ST.StitchConfig(
            max_gap=90, base_radius=20.0, max_radius=30.0, max_radius_wall=60.0,
            body_L=6.2, speed_v0=6.56, fair_radius_norm=True,
            perim_chord_fallback=True, midpoint_velocity=True,
            wall_slide_physical=True, speed_scaled_radius=True,
            stay_max_speed=3.5, stay_min_gap=15, stay_open_only=True, stay_side_k=3.0,
            soft_stitch=True, fill_gaps=False,
        )
        # X03 pattern: T58 moves LEFT (-8 px/f) to f=10 (x=200). T471 starts at f=21 (x=115) moving LEFT
        # for 3 frames (115 -> 110 -> 105) then U-turns RIGHT (105 -> 109 -> 114 -> 121 -> 128)!
        r_s = _track_rows(58, range(3, 11), [200.0 + 8.0 * (10 - f) for f in range(3, 11)], [100.0] * 8)
        xs_t = [115.0, 110.0, 105.0, 109.0, 114.0, 121.0, 128.0]
        r_t = _track_rows(471, range(21, 28), xs_t, [100.0] * 7)
        _, info_x03 = ST.stitch(pd.DataFrame(r_s + r_t), cfg)
        self.assertEqual(len(info_x03["links"]), 1)

        # X01 pattern: slow open-water worm (1.8 px/f) fades for 48 frames, drifts 55 px forward
        r_s2 = _track_rows(1, range(0, 8), [200.0 - 1.8 * f for f in range(8)], [100.0] * 8)
        r_t2 = _track_rows(560, range(55, 63), [132.0 - 1.8 * (f - 55) for f in range(55, 63)], [106.0] * 8)
        _, info_x01 = ST.stitch(pd.DataFrame(r_s2 + r_t2), cfg)
        self.assertEqual(len(info_x01["links"]), 1)

    def test_soft_overlap_dying_tail_rollback_and_reverse_handoff(self):
        import mainline_stitch as MS
        cfg = ST.StitchConfig(
            max_gap=90, base_radius=20.0, max_radius=30.0, max_radius_wall=60.0,
            overlap_frames=15, body_L=6.2, speed_v0=6.56, fair_radius_norm=True,
            perim_chord_fallback=True, midpoint_velocity=True,
            wall_slide_physical=True, speed_scaled_radius=True,
            soft_stitch=True, fill_gaps=False,
        )
        # B01 pattern: T17 clean mutual_match f=0..10 moving LEFT (-10 px/f), then 5-frame gap + 3 noise points
        # at f=16..18 jumped 45 px past; T747 starts f=16 (reverse_track) and f=17..25 (mutual_match) right on path!
        r17 = _track_rows(17, range(0, 11), [300.0 - 10.0 * f for f in range(11)], [100.0] * 11, stage="mutual_match")
        r17 += _track_rows(17, [16, 17, 18], [100.0, 96.0, 92.0], [105.0, 105.0, 105.0], area=10.0, inten=8.0, stage="dynamic_continuation")
        r747 = _track_rows(747, [16], [148.0], [100.0], stage="reverse_track")
        r747 += _track_rows(747, range(17, 26), [138.0 - 9.5 * (f - 17) for f in range(17, 26)], [100.0] * 9, stage="mutual_match")
        pts = pd.DataFrame(r17 + r747)
        merged, info = ST.stitch(pts, cfg)
        self.assertEqual(len(info["links"]), 1)
        self.assertEqual(merged["track_id"].nunique(), 1)
        # Dying noise tail frames 16..18 of T17 must be cleanly trimmed (no duplicate frames!)
        self.assertEqual(int(merged.duplicated(["track_id", "frame"]).sum()), 0)

        # Reverse near-tail handoff test: reverse walker hits T17 at f=10,9,8,7 (tail_left=8 <= 15) -> candidate!
        # Opposite-direction overlap MUST be rejected!
        r_opp = _track_rows(999, range(16, 25), [160.0 + 10.0 * (f - 16) for f in range(16, 25)], [102.0] * 9, stage="mutual_match")
        _, info_opp = ST.stitch(pd.DataFrame(r17 + r_opp), cfg)
        self.assertEqual(len(info_opp["links"]), 0)

        pts_on = pts.copy()
        pts_on["online_track_id"] = pts_on["track_id"]
        by_f_on = {}
        for r in pts_on.itertuples():
            by_f_on.setdefault((int(r.online_track_id), int(r.frame)), []).append(r)
        rp = pd.DataFrame([
            dict(frame=f, track_id=10000747, forward_track_id=747, seed_frame=17,
                 x=300.0 - 10.0 * f, y=100.0, point_type="local_detection")
            for f in [17, 15, 13, 10, 9, 8, 7]
        ])
        rc = MS.reverse_near_tail_candidates(pts_on, rp, by_f_on, lambda t: t, cfg, ST.WallModel(None, None))
        self.assertEqual(len(rc), 1)
        self.assertEqual(int(rc.iloc[0]["source_track_id"]), 17)
        self.assertEqual(int(rc.iloc[0]["target_track_id"]), 747)
        self.assertEqual(int(rc.iloc[0]["source_end_frame"]), 10)


class TestOverlapSurgicalMapLoss(unittest.TestCase):
    def _make_blob_img(self, centers_vals, shape=(80, 120)):
        img = np.zeros(shape, np.float32)
        yy, xx = np.mgrid[:shape[0], :shape[1]]
        for cx, cy, amp in centers_vals:
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            img += amp * np.exp(-d2 / (2.0 * 3.0 ** 2))
        return np.clip(img, 0, 255).astype(np.float32)

    def _dummy_track(self, tid, pred_xy, missed, hist_pts, vx=2.0, vy=0.0):
        class _T:
            pass
        t = _T()
        t.track_id = tid
        t.missed = missed
        t.vx = vx
        t.vy = vy
        t.points = hist_pts
        t.last_real_x = hist_pts[-1]["x"]
        t.last_real_y = hist_pts[-1]["y"]
        t.last_real_frame = hist_pts[-1]["frame"]
        t.last_blob = None
        t.get_predicted_center_and_range = lambda wall_dt, contour_pts: (pred_xy[0], pred_xy[1], 16.0)
        return t

    def test_subset_map_loss_blocks_distant_missed_track_steal(self):
        import overlap_split as OS
        from overlap_mask_match_v70 import MaskBlob
        from tracker_core import DetectorConfig

        OS._ENH.clear()
        # Clean template frames: T1 (amp=24) & T2 (amp=22) active at f=9; T3 (amp=30, slightly brighter) last seen at f=7
        img7 = self._make_blob_img([(40.0, 50.0, 30.0)])
        img9 = self._make_blob_img([(40.0, 38.0, 24.0), (58.0, 44.0, 22.0)])
        # Current frame f=10: two worms at (40,38) and (58,44) linked by a faint bridge (>=8)
        img10 = self._make_blob_img([(40.0, 38.0, 28.0), (58.0, 44.0, 22.0)])
        img10[40:44, 42:56] = np.maximum(img10[40:44, 42:56], 9.0)
        OS.remember(7, img7, 20)
        OS.remember(9, img9, 20)
        OS.remember(10, img10, 20)

        t1 = self._dummy_track(512, (41.0, 39.0), missed=0,
                               hist_pts=[dict(frame=8, x=39.0, y=37.0, point_type="local_detection", local_detection_area=26, local_detection_median_intensity=24.0),
                                         dict(frame=9, x=40.0, y=38.0, point_type="local_detection", local_detection_area=26, local_detection_median_intensity=24.0)])
        t2 = self._dummy_track(793, (57.5, 44.0), missed=0,
                               hist_pts=[dict(frame=8, x=56.0, y=44.0, point_type="local_detection", local_detection_area=26, local_detection_median_intensity=22.0),
                                         dict(frame=9, x=58.0, y=44.0, point_type="local_detection", local_detection_area=26, local_detection_median_intensity=22.0)])
        # T3 is missed=2, predicted 10 px south of T1 (inside padded bridge), brighter template
        t3 = self._dummy_track(835, (42.0, 49.0), missed=2,
                               hist_pts=[dict(frame=6, x=38.0, y=50.0, point_type="local_detection", local_detection_area=26, local_detection_median_intensity=30.0),
                                         dict(frame=7, x=40.0, y=50.0, point_type="local_detection", local_detection_area=26, local_detection_median_intensity=30.0)])
        det_cfg = DetectorConfig(candidate_intensity=8, candidate_min_area=15)
        cfg = OS.OverlapSplitConfig(
            method="gmm_joint", assign="direct", trigger="members", pad=6, pad_fix=True,
            member_max_missed=2, min_share=0.4, spatial_flux_subset=True,
            persist_clean_tmpl=True, partial_child_keep=True, joint_perm_check=True,
            subset_map_loss=True,
        )
        rows = []
        _, forced = OS.apply(img10, [t1, t2, t3], [], None, None, None, det_cfg, cfg, 10, rows, True, lambda b, s: b)
        assigned = {t.track_id: b for t, b in forced}
        self.assertIsNotNone(assigned.get(512))
        self.assertIsNotNone(assigned.get(793))
        self.assertIsNone(assigned.get(835))

    def test_keep_clean_rsplit_preserves_separated_candidates(self):
        import overlap_split as OS
        from overlap_mask_match_v70 import MaskBlob
        from tracker_core import DetectorConfig

        OS._ENH.clear()
        img10 = self._make_blob_img([(35.0, 40.0, 26.0), (55.0, 40.0, 26.0)])
        img10[39:42, 37:53] = np.maximum(img10[39:42, 37:53], 9.0)
        det_cfg = DetectorConfig(candidate_intensity=8, candidate_min_area=15)
        comps = list(OS.frame_components(img10, 8, 15))
        self.assertEqual(len(comps), 1)
        x0, y0, raw, _ = comps[0]
        rs_rep = [(x0, y0, raw)]

        c1 = MaskBlob(x=35.0, y=40.0, area=25, brightness=26.0, orientation_x=1.0, orientation_y=0.0, aspect_ratio=2.0,
                      needs_split=False, x0=30, y0=35, mask=np.ones((5, 5), np.uint8))
        c2 = MaskBlob(x=55.0, y=40.0, area=25, brightness=26.0, orientation_x=1.0, orientation_y=0.0, aspect_ratio=2.0,
                      needs_split=False, x0=50, y0=35, mask=np.ones((5, 5), np.uint8))
        c1.rsplit = True
        c2.rsplit = True
        t1 = self._dummy_track(1, (36.0, 40.0), missed=0, hist_pts=[dict(frame=9, x=34.0, y=40.0, point_type="local_detection")])
        t2 = self._dummy_track(2, (54.0, 40.0), missed=0, hist_pts=[dict(frame=9, x=56.0, y=40.0, point_type="local_detection")])

        cfg = OS.OverlapSplitConfig(
            method="gmm_joint", assign="direct", trigger="members", pad=3, pad_fix=True,
            rs_override="always", min_share=0.4, keep_clean_rsplit=True,
        )
        rows = []
        out_cands, forced = OS.apply(img10, [t1, t2], [c1, c2], rs_rep, None, None, det_cfg, cfg, 10, rows, True, lambda b, s: b)
        self.assertEqual(forced, [])
        self.assertEqual(len(out_cands), 2)
        self.assertTrue(any(r.get("action") == "keep_clean_rsplit" for r in rows))


class TestOfflineDimRescue(unittest.TestCase):
    def test_residual_dim_tracking_and_symmetric_backward_extension(self):
        import offline_dim_rescue as ODR
        from stitching import WallModel

        H, W, T = 100, 220, 32
        roi = np.full((H, W), 255, np.uint8)
        wall = WallModel(None, None, phi=None)
        rng = np.random.default_rng(7)
        frames = {}
        yy, xx = np.mgrid[:H, :W]
        # Worm A (confirmed online): top row y=25, x=20+4*f, bright enough for online
        # Worm B (dim worm): bottom row y=72, x=20+4*f; starts fainter f=2..11 (still visible at smooth>=3.5),
        # brighter f=12..28 so forward seeding triggers and backward extension recovers f=2..11!
        for f in range(T):
            img = rng.integers(0, 2, size=(H, W), dtype=np.uint8).astype(np.float32)
            # Scattered small background specks so neg_X reflects background noise rather than Worm B
            for _ in range(35):
                nx, ny = int(rng.integers(12, W - 12)), int(rng.integers(12, H - 12))
                if abs(ny - 25) < 10 or abs(ny - 72) < 10:
                    continue
                img[ny - 1:ny + 2, nx - 1:nx + 2] = np.maximum(img[ny - 1:ny + 2, nx - 1:nx + 2], 3.0)
            ax = 20.0 + 4.0 * f
            img += 8.0 * np.exp(-((xx - ax) ** 2 / 14.0 + (yy - 25.0) ** 2 / 4.5))
            if 2 <= f <= 28:
                bx = 20.0 + 4.0 * f
                amp_b = 6.5 if f < 10 else 8.0
                img += amp_b * np.exp(-((xx - bx) ** 2 / 14.0 + (yy - 72.0) ** 2 / 4.5))
            frames[f] = np.clip(img, 0, 255).astype(np.uint8)

        # Confirmed online track = Worm A only
        pts = pd.DataFrame([
            dict(frame=f, track_id=1, x=20.0 + 4.0 * f, y=25.0,
                 local_detection_area=28.0, local_detection_median_intensity=14.0,
                 match_stage="dynamic_continuation", match_cost=0.1,
                 point_type="local_detection", original_track_id=1, online_track_id=1)
            for f in range(T)
        ])
        cfg = ODR.OfflineDimConfig(enabled=True, bridge_gaps=False, track_residual=True,
                                   res_min_points=6, res_min_span_L=2.0, res_min_mean_llr=0.0,
                                   res_backward_max_walk=20)
        out_pts, info = ODR.apply_offline_dim_rescue(pts, None, roi, wall, frames.get, L=6.0, v0=6.0, total_frames=T, cfg=cfg)
        self.assertGreater(info["dim_model_auc"], 0.85)
        self.assertGreaterEqual(info["dim_residual_tracks"], 1)
        # Worm B should be recovered across most of f=2..28 without touching Worm A
        res_pts = out_pts[out_pts["track_id"] != 1]
        self.assertGreaterEqual(len(res_pts), 15)
        self.assertTrue((res_pts["y"] - 72.0).abs().median() < 2.5)
        # Worm A untouched
        self.assertEqual(len(out_pts[out_pts["track_id"] == 1]), T)


if __name__ == "__main__":
    unittest.main()
