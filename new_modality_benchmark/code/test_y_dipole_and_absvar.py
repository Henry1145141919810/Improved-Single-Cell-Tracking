"""20261126y 跨边界合成单测：
1. 三成员 overlap_split 少虫子集判别（1虫 / 2虫 / 3虫）及非零真实代价
2. 绝对差分方差剪（慢真虫免剪、乱跳与不动弱斑必剪、±15% 参数微扰不变量）
3. 自适应跨帧偶极子局部补检（穿过静止亮纤维 100% 抵消补检、无离开极拒绝、邻轨隔离防抢夺）
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dipole_continuation import find_dipole_continuation  # noqa: E402
from ghost_trim import GhostConfig, _var_ghost  # noqa: E402
import overlap_split as OS  # noqa: E402
from overlap_mask_match_v70 import MaskBlob  # noqa: E402
from run_accurate_tracking_160_withsc import AccurateTrack  # noqa: E402
from stitching import StitchConfig, stitch  # noqa: E402
from tracker_core import TrackerConfig, _backward_jump_veto  # noqa: E402


def _make_worm_patch(h: int, w: int, cx: float, cy: float, rx: float = 5.5, ry: float = 2.8, val: float = 36.0) -> np.ndarray:
    img = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(img, (int(round(cx)), int(round(cy))), (int(round(rx)), int(round(ry))), 0, 0, 360, float(val), -1)
    img = cv2.GaussianBlur(img, (5, 5), 1.0)
    return np.clip(img, 0, 255).astype(np.uint8)


def _blob_from_patch(img: np.ndarray, thr: int = 8) -> MaskBlob:
    m = (img >= thr).astype(np.uint8)
    ys, xs = np.nonzero(m)
    x0, y0 = int(xs.min()), int(ys.min())
    x1, y1 = int(xs.max()) + 1, int(ys.max()) + 1
    sub = m[y0:y1, x0:x1]
    return MaskBlob(
        x=float(xs.mean()),
        y=float(ys.mean()),
        area=int(m.sum()),
        brightness=float(np.median(img[m > 0])),
        orientation_x=1.0,
        orientation_y=0.0,
        aspect_ratio=2.0,
        needs_split=False,
        x0=x0,
        y0=y0,
        mask=sub,
    )


class TestYPipelineFixes(unittest.TestCase):
    def test_abs_var_ghost_separates_slow_worms_and_hoppers_under_perturbation(self):
        base_cfg = GhostConfig(var_rule=True, var_composite=True, var_abs_rule=True)
        f = np.arange(8, dtype=float)
        # 1) 慢真虫（如 #17 / #23）：每步 1.5 px，偶尔面积波动 4 px，相对 CV 很高但绝对加速度很低 -> 必须保留
        x_slow = np.array([100.0, 101.4, 102.9, 104.2, 105.8, 107.1, 108.5, 110.0])
        y_slow = np.array([50.0, 50.3, 50.1, 50.5, 50.2, 50.6, 50.4, 50.7])
        a_slow = np.array([16.0, 20.0, 15.0, 19.0, 16.0, 21.0, 17.0, 18.0])
        b_slow = np.full(8, 18.0)
        ra_slow = np.full(8, 39.0)

        # 2) 乱跳噪点（如 #16 / #19）：步长 ~4.5 px，来回折返，像素绝对加速度大 -> 必须剪除
        x_hop = np.array([100.0, 104.8, 101.0, 106.2, 100.5, 105.4, 101.2, 105.9])
        y_hop = np.array([50.0, 52.1, 48.5, 51.8, 49.0, 52.5, 48.2, 51.0])
        a_hop = np.array([22.0, 35.0, 18.0, 31.0, 19.0, 33.0, 20.0, 30.0])
        b_hop = np.full(8, 11.0)
        ra_hop = np.full(8, 32.0)

        # 3) 不动微弱碎斑：净位移 < 2 px，亮度 9，面积 12 -> 必须剪除
        x_still = np.array([100.0, 100.4, 99.8, 100.3, 100.1, 99.9, 100.5, 100.2])
        y_still = np.array([50.0, 50.2, 49.9, 50.1, 50.0, 50.3, 49.8, 50.1])
        a_still = np.full(8, 12.0)
        b_still = np.full(8, 9.0)
        ra_still = np.full(8, 18.0)

        for scale in (0.85, 1.0, 1.15):
            cfg = replace(
                base_cfg,
                var_abs_hop_step=base_cfg.var_abs_hop_step * scale,
                var_abs_acc=base_cfg.var_abs_acc * scale,
                var_abs_darea=base_cfg.var_abs_darea * scale,
            )
            self.assertFalse(_var_ghost(a_slow, b_slow, x_slow, y_slow, f, cfg, ra=ra_slow))
            self.assertTrue(_var_ghost(a_hop, b_hop, x_hop, y_hop, f, cfg, ra=ra_hop))
            self.assertTrue(_var_ghost(a_still, b_still, x_still, y_still, f, cfg, ra=ra_still))

    def test_three_member_overlap_selects_two_worm_subset_instead_of_three_way_split(self):
        from detection_library import DetectorConfig
        OS._ENH.clear()
        h, w = 120, 160
        # 帧 0：三条轨道各自有独立单虫模板
        f0 = (_make_worm_patch(h, w, 40, 50) + _make_worm_patch(h, w, 80, 50) + _make_worm_patch(h, w, 120, 80)).clip(0, 255).astype(np.uint8)
        OS.remember(0, f0, 10)
        b1 = _blob_from_patch(_make_worm_patch(h, w, 40, 50))
        b2 = _blob_from_patch(_make_worm_patch(h, w, 80, 50))
        b3 = _blob_from_patch(_make_worm_patch(h, w, 120, 80))
        t1 = AccurateTrack(1, 0, b1, stage="mutual_match")
        t2 = AccurateTrack(2, 0, b2, stage="mutual_match")
        t3 = AccurateTrack(3, 0, b3, stage="mutual_match")
        # 帧 1：实际上只有 2 只虫在 (60, 50) 和 (69, 50) 接触成团，但 t3 的预测也漂到了 (64, 50)
        f1 = np.maximum(_make_worm_patch(h, w, 60, 50), _make_worm_patch(h, w, 69, 50))
        t1.last_real_x, t1.last_real_y = 60.0, 50.0
        t2.last_real_x, t2.last_real_y = 69.0, 50.0
        t3.last_real_x, t3.last_real_y = 64.5, 50.0
        clump = _blob_from_patch(f1)
        wall_dt = np.full((h, w), 50.0, dtype=np.float32)
        det_cfg = DetectorConfig(candidate_intensity=8, candidate_min_area=12)
        os_cfg = OS.OverlapSplitConfig(
            method="gmm_joint",
            assign="direct",
            trigger="members",
            min_share=0.35,
            single_gain=0.30,
            single_share_max=0.90,
            pad_fix=True,
            multi_member_model_select=True,
        )
        rows = []
        _, forced = OS.apply(f1, [t1, t2, t3], [clump], None, wall_dt, [], det_cfg, os_cfg, 1, rows, True, lambda b, s: setattr(b, "source", s) or b)
        winners = [t.track_id for t, b in forced if b is not None]
        losers = [t.track_id for t, b in forced if b is None]
        self.assertEqual(len(winners), 2)
        self.assertEqual(len(losers), 1)

    def test_adaptive_stride_dipole_rescues_over_bright_static_fiber_and_respects_isolation(self):
        h, w = 120, 220
        roi = np.full((h, w), 255, dtype=np.uint8)
        wall_dt = np.full((h, w), 40.0, dtype=np.float32)
        # 静止高亮水平纤维横贯 y=60（chunk_only 背景删除会把穿过此处的虫一起抹掉，但原图跨帧差 100% 抵消静止纤维）
        fiber = np.zeros((h, w), dtype=np.uint8)
        cv2.line(fiber, (20, 60), (200, 60), 95, 3)

        frames = {}
        # 虫以 +5 px/帧 向右游过静止亮纤维：f=0..5 -> x=70, 75, 80, 85, 90, 95
        for f in range(7):
            worm = _make_worm_patch(h, w, 70 + 5 * f, 60, rx=7.0, ry=3.5, val=26.0)
            frames[f] = np.clip(fiber.astype(np.int16) + worm.astype(np.int16), 0, 255).astype(np.uint8)

        b0 = _blob_from_patch(_make_worm_patch(h, w, 70, 60))
        tr = AccurateTrack(10, 0, b0, stage="mutual_match")
        for f in range(1, 6):
            bf = _blob_from_patch(_make_worm_patch(h, w, 70 + 5 * f, 60))
            tr.add_point(f, bf.x, bf.y, bf.area, bf.brightness, "hungarian_match", 0.1, blob=bf)

        # f=6 时 chunk_only 漏检，调用自适应跨帧偶极子在原图补检（期望位置 x=100, y=60）
        hit = find_dipole_continuation(tr, 6, 100.0, 60.0, 20.0, lambda k: frames[k], roi, wall_dt, taken_xy=[], iso_px=15.0)
        self.assertIsNotNone(hit)
        blob, stride_k, _ = hit
        self.assertGreaterEqual(stride_k, 3)
        self.assertLess(np.hypot(blob.x - 100.0, blob.y - 60.0), 3.0)

        # 若 (104, 60) 已有另一条正式轨占点（<15 px），偶极子必须严格拒绝，绝不制造共骑
        blocked = find_dipole_continuation(tr, 6, 100.0, 60.0, 20.0, lambda k: frames[k], roi, wall_dt, taken_xy=[(104.0, 60.0)], iso_px=15.0)
        self.assertIsNone(blocked)

        # 若历史参考帧并没有虫离开（纯单帧闪烁），负极核验必须拒绝
        fake_frames = dict(frames)
        fake_frames[2] = fiber.copy()
        fake_frames[3] = fiber.copy()
        fake_frames[4] = fiber.copy()
        no_dep = find_dipole_continuation(tr, 6, 100.0, 60.0, 20.0, lambda k: fake_frames[k], roi, wall_dt, taken_xy=[], iso_px=15.0)
        self.assertIsNone(no_dep)

    def test_anti_backward_jump_vetoes_open_water_180_reversal_but_allows_stop_and_wall(self):
        b0 = _blob_from_patch(_make_worm_patch(100, 200, 80, 50))
        tr = AccurateTrack(1, 0, b0, stage="mutual_match")
        b1 = _blob_from_patch(_make_worm_patch(100, 200, 88, 50))
        tr.add_point(1, b1.x, b1.y, b1.area, b1.brightness, "hungarian_match", 0.1, blob=b1)
        tr.vx, tr.vy = 8.0, 0.0
        wall_open = np.full((100, 200), 40.0, dtype=np.float32)
        wall_near = np.full((100, 200), 5.0, dtype=np.float32)
        cfg = TrackerConfig(anti_backward_jump=True)

        back_far = _blob_from_patch(_make_worm_patch(100, 200, 68, 50))   # 20 px 180度倒跳
        stop_near = _blob_from_patch(_make_worm_patch(100, 200, 84, 50))  # 4 px 减速微退
        fwd_fast = _blob_from_patch(_make_worm_patch(100, 200, 112, 50))  # 24 px 顺向快游
        self.assertTrue(_backward_jump_veto(tr, back_far, wall_open, cfg))
        self.assertFalse(_backward_jump_veto(tr, stop_near, wall_open, cfg))
        self.assertFalse(_backward_jump_veto(tr, fwd_fast, wall_open, cfg))
        self.assertFalse(_backward_jump_veto(tr, back_far, wall_near, cfg))

    def test_stitch_fair_norm_and_stub_cap_prefers_long_true_track_over_stale_stub(self):
        import pandas as pd
        # 复现 42号文档 392(长真轨, gap=13) vs 516(6帧小碎段, gap=24) vs 989(gap=37 原地假接) 争抢 528
        rows = []
        # 392: 30帧稳定向右 (+3.8, +0.9)/帧，结束于 f=59 (361.5, 491.1)
        for f in range(30, 60):
            rows.append(dict(frame=f, track_id=392, x=361.5 - 3.8 * (59 - f), y=491.1 - 0.9 * (59 - f),
                             local_detection_area=55.0, local_detection_median_intensity=22.0,
                             match_stage="mutual_match", match_cost=0.1, point_type="local_detection"))
        # 516: 仅 6 帧小碎段 f=43..48
        for f in range(43, 49):
            rows.append(dict(frame=f, track_id=516, x=312.5 + 3.3 * (f - 43), y=462.8 + 0.4 * (f - 43),
                             local_detection_area=52.0, local_detection_median_intensity=21.0,
                             match_stage="mutual_match", match_cost=0.1, point_type="local_detection"))
        # 989: 高速经过 (405, 500) 后在 f=35 断开（原本 d_stay 会隔 37 帧低价吸走 528）
        for f in range(20, 36):
            rows.append(dict(frame=f, track_id=989, x=405.0 - 8.0 * (35 - f), y=500.0 + 4.0 * (35 - f),
                             local_detection_area=55.0, local_detection_median_intensity=22.0,
                             match_stage="mutual_match", match_cost=0.1, point_type="local_detection"))
        # 528: f=72 在 (409.9, 502.9) 继续以 (+3.7, +0.9)/帧 往右游
        for f in range(72, 100):
            rows.append(dict(frame=f, track_id=528, x=409.9 + 3.7 * (f - 72), y=502.9 + 0.9 * (f - 72),
                             local_detection_area=54.0, local_detection_median_intensity=22.0,
                             match_stage="mutual_match", match_cost=0.1, point_type="local_detection"))
        pts = pd.DataFrame(rows)
        scfg = StitchConfig(
            max_gap=90, base_radius=20.0, max_radius=60.0,
            stay_max_speed=3.5, stay_min_gap=4,
            fair_radius_norm=True, stub_gap_scale=2.0, w_direction=0.12, fill_gaps=False,
        )
        _, info = stitch(pts, scfg)
        links = info["links"]
        hit = links[links.target_track_id == 528]
        self.assertEqual(len(hit), 1)
        self.assertEqual(int(hit.iloc[0].source_track_id), 392)

    def test_six_bug_self_audit_fixes(self):
        import pandas as pd
        from duplicate_ride import trim_duplicate_rides
        from ghost_trim import GHOST_LOOSE, trim_ghosts
        from test_event_recovery import blob as ev_blob, engine as ev_engine, hold as ev_hold, tracker as ev_tracker, update as ev_update
        from test_t_pipeline_fixes import _gauss_img

        # 1) Bug 2 fix: var_abs_rule MUST NOT cut a fast straight-swimming real worm (like 1100@#1527..#1557 or 29@#638..#656)
        f = np.arange(8, dtype=float)
        x_fast = 100.0 + 10.5 * f + np.array([0.0, 0.5, -0.4, 0.6, -0.5, 0.4, -0.5, 0.3])
        y_fast = 50.0 + 1.2 * f + np.array([0.0, -0.4, 0.5, -0.6, 0.4, -0.5, 0.5, -0.2])
        a_fast = np.array([22.0, 34.0, 20.0, 31.0, 19.0, 33.0, 21.0, 30.0])
        b_fast = np.full(8, 16.0)
        ra_fast = np.full(8, 35.0)
        cfg_abs = GhostConfig(var_rule=True, var_composite=True, var_abs_rule=True)
        self.assertFalse(_var_ghost(a_fast, b_fast, x_fast, y_fast, f, cfg_abs, ra=ra_fast))

        # 2) Bug 3 fix: orig_motion_guard MUST keep a straight-swimming dim worm (like 195@#469..#486, area=56, bri=8..10, net=110px)
        pts_195 = pd.DataFrame([
            dict(frame=465 + k, track_id=195, original_track_id=195, x=1064.0 - 6.2 * k, y=576.0 + 0.8 * k,
                 local_detection_area=56.0, local_detection_median_intensity=10.0 if k % 3 == 1 else 8.0,
                 match_stage="dynamic_continuation", match_cost=0.12, point_type="local_detection")
            for k in range(22)
        ])
        gcfg_orig_off = GhostConfig(**GHOST_LOOSE, area_max=60.0, orig_motion_guard=False)
        gcfg_orig_on = GhostConfig(**GHOST_LOOSE, area_max=60.0, orig_motion_guard=True)
        out_off, _ = trim_ghosts(pts_195, gcfg_orig_off)
        out_on, glog_on = trim_ghosts(pts_195, gcfg_orig_on)
        self.assertEqual(len(out_off), 0)
        self.assertEqual(len(out_on), 22)
        self.assertTrue(glog_on.empty)

        # 3) Bug 4 fix: parallel_worm_guard spares two side-by-side bright worms in a 3-worm crowd (like 628 & 717)
        imgs = {}
        rows = []
        for k in range(-12, 24):
            ya, yb = 54.0, 66.0
            xa = 40.0 + 2.0 * k - (6.0 if k < 0 else (6.0 if k > 10 else 0.0))
            xb = 42.0 + 2.0 * k + (6.0 if k < 0 else (6.0 if k > 10 else 0.0))
            imgs[k] = _gauss_img(120, 180, [(xa, ya, 28.0, 48.0), (xb, yb, 28.0, 48.0)])
            rows.append((k, 1, 1, xa, ya, 45.0, 38.0, "pos_split" if 0 <= k <= 10 else "mutual_match"))
            rows.append((k, 2, 2, xb, yb, 42.0, 40.0, "pos_split" if 0 <= k <= 10 else "mutual_match"))
            if 9 <= k <= 13:
                rows.append((k, 3, 3, xb + 10.0, yb + 8.0, 40.0, 30.0, "mutual_match"))
        df_par = pd.DataFrame(rows, columns=["frame", "track_id", "online_track_id", "x", "y", "local_detection_area", "local_detection_median_intensity", "match_stage"])
        _, log_par = trim_duplicate_rides(df_par, pd.DataFrame(), imgs.__getitem__, 2.0, 8, 20.0, 5, parallel_worm_guard=True)
        self.assertTrue(log_par.empty)

        # 4) Bug 5b fix: bk_resolve_free_conflict awards contested free blob to established clean track over weak fragment
        eng = ev_engine()
        eng.cfg.bk_resolve_free_conflict = True
        eng.established = 5
        t_clean = ev_tracker(195, 100)
        for k in range(1, 7):
            ev_update(t_clean, k, ev_blob(100 + k), 0.12)
        t_weak = ev_tracker(193, 105)
        ev_update(t_weak, 6, ev_blob(106.5), 0.39)
        active = {195: t_clean, 193: t_weak}
        for t in active.values():
            eng.remember(7, t)
            ev_hold(t, 7)
        eng.finish_observations(7, active.values(), [ev_blob(107.0)], set())
        eng.handle(7, active, [(193, 7, {}), (195, 7, {})], lambda *_: [])
        decisions = {r["track_id"]: r["chosen"] for r in eng.audit}
        self.assertEqual(decisions[195], "event_free")
        self.assertEqual(decisions[193], "conflict")


if __name__ == "__main__":
    unittest.main()
