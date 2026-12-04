"""Unit tests for self-calibrated Background-vs-Real Visual+Motion EM+HMM ghost detector (mode='bg_visual_hmm')."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ghost_cluster import ClusterGhostConfig, GhostModel, SEGMENT_COLUMNS, cluster_trim  # noqa: E402


def _add_blob(img: np.ndarray, cx: float, cy: float, amp: float, sigma: float) -> None:
    h, w = img.shape
    r = int(np.ceil(3.5 * sigma))
    x0, x1 = max(0, int(round(cx)) - r), min(w, int(round(cx)) + r + 1)
    y0, y1 = max(0, int(round(cy)) - r), min(h, int(round(cy)) + r + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    img[y0:y1, x0:x1] += amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))


def _make_row(tid: int, frame: int, x: float, y: float, area: float = 35.0, bright: float = 40.0):
    return {
        "track_id": tid,
        "frame": frame,
        "x": float(x),
        "y": float(y),
        "point_type": "local_detection",
        "match_stage": "mutual_match",
        "local_detection_area": float(area),
        "local_detection_median_intensity": float(bright),
    }


def _build_synthetic_scene(n_frames: int = 60, seed: int = 42):
    rng = np.random.default_rng(seed)
    H, W_IMG = 240, 240
    frames = []
    # Base noisy background frames (no real worm yet)
    for _ in range(n_frames):
        bg = np.clip(rng.normal(4.0, 2.5, size=(H, W_IMG)), 0.0, 255.0).astype(np.float32)
        frames.append(bg)

    rows = []
    # Track 1: bright moving worm (frames 0..59)
    for f in range(n_frames):
        x, y = 30.0 + 1.5 * f, 40.0 + 0.4 * f
        _add_blob(frames[f], x, y, amp=65.0, sigma=3.5)
        rows.append(_make_row(1, f, x, y, area=36.0, bright=55.0))

    # Track 2: dim defocused moving worm (frames 0..59) — larger sigma, dimmer peak
    for f in range(n_frames):
        x, y = 35.0 + 1.2 * f, 120.0 - 0.3 * f
        _add_blob(frames[f], x, y, amp=22.0, sigma=5.0)
        rows.append(_make_row(2, f, x, y, area=80.0, bright=18.0))

    # Track 3: stationary worm (frames 0..59)
    for f in range(n_frames):
        x, y = 180.0, 55.0
        _add_blob(frames[f], x, y, amp=45.0, sigma=3.5)
        rows.append(_make_row(3, f, x, y, area=35.0, bright=40.0))

    # Track 4: real worm for frames 0..31, then vanishes and chases random noise peaks for frames 32..59
    wx, wy = 40.0, 185.0
    for f in range(n_frames):
        if f <= 31:
            x, y = 40.0 + 1.1 * f, 185.0 + 0.2 * f
            _add_blob(frames[f], x, y, amp=55.0, sigma=3.5)
            wx, wy = x, y
            rows.append(_make_row(4, f, x, y, area=35.0, bright=48.0))
        else:
            # Random noise-chasing jitter around (wx, wy) with no real blob drawn
            wx = float(np.clip(wx + rng.uniform(-7.0, 7.0), 30.0, 210.0))
            wy = float(np.clip(wy + rng.uniform(-7.0, 7.0), 150.0, 210.0))
            rows.append(_make_row(4, f, wx, wy, area=15.0, bright=9.0))

    imgs = [np.clip(im, 0.0, 255.0).astype(np.uint8) for im in frames]
    roi = np.full((H, W_IMG), 255, dtype=np.uint8)
    pts = pd.DataFrame(rows)
    return imgs, roi, pts


class TestBgVisualHmmGhost(unittest.TestCase):
    def test_default_mode_is_oneclass(self):
        cfg = ClusterGhostConfig()
        self.assertEqual(cfg.mode, "oneclass")
        self.assertTrue(cfg.tail_only_cut)

    def test_preserves_bright_dim_stationary_and_cuts_noise_tail(self):
        imgs, roi, pts = _build_synthetic_scene(n_frames=60, seed=7)
        cfg = ClusterGhostConfig(mode="bg_visual_hmm", tail_only_cut=True, bg_samples=120,
                                 components=2, bg_components=1, random_state=0)
        read_f = lambda fi: imgs[int(fi)]
        model = GhostModel(cfg, L=6.0, v0=3.0).fit(pts, read_frame=read_f, roi=roi, total_frames=len(imgs))
        out, segs, wins = cluster_trim(pts, model, read_frame=read_f)

        self.assertTrue(set(SEGMENT_COLUMNS).issubset(segs.columns))
        self.assertEqual(model.summary()["mode"], "bg_visual_hmm")

        # Tracks 1 (bright), 2 (dim defocused), 3 (stationary) must remain completely uncut
        for tid in (1, 2, 3):
            sub = out[out["original_track_id"] == tid]
            self.assertEqual(len(sub), 60, f"real track {tid} should not be trimmed")
            self.assertEqual(sub["track_id"].nunique(), 1)

        # Track 4 must keep its real early portion and cut its noise-chasing tail
        t4_out = out[out["original_track_id"] == 4]
        self.assertGreaterEqual(len(t4_out[t4_out["frame"] <= 28]), 25)
        self.assertLessEqual(len(t4_out[t4_out["frame"] >= 40]), 4)
        self.assertTrue((segs["track_id"] == 4).any())

    def test_mid_ghost_continuous_preserved_vs_implausible_jump_split(self):
        imgs, roi, pts = _build_synthetic_scene(n_frames=60, seed=11)
        rng = np.random.default_rng(123)
        # Add Track 5 (mid-fade along consistent velocity -> plausible -> do NOT split)
        # and Track 6 (mid-noise then teleport across frame -> implausible -> MUST split)
        extra_rows = []
        frames_f = [im.astype(np.float32) for im in imgs]
        for f in range(60):
            # Track 5: moves steadily along y=95 from x=40..130, vanishes on frames 20..36
            x_true, y_true = 40.0 + 1.5 * f, 95.0
            if f < 20 or f > 36:
                _add_blob(frames_f[f], x_true, y_true, amp=55.0, sigma=3.5)
                extra_rows.append(_make_row(5, f, x_true, y_true))
            else:
                jx = x_true + float(rng.uniform(-8.0, 8.0))
                jy = y_true + float(rng.uniform(-8.0, 8.0))
                extra_rows.append(_make_row(5, f, jx, jy, area=14.0, bright=8.0))

            # Track 6: frames 0..19 at (40, 210), frames 20..36 noise jitter, frames 37..59 at (200, 140) (huge jump!)
            if f < 20:
                x6, y6 = 40.0 + 0.5 * f, 210.0
                _add_blob(frames_f[f], x6, y6, amp=55.0, sigma=3.5)
                extra_rows.append(_make_row(6, f, x6, y6))
            elif f <= 36:
                jx = 55.0 + float(rng.uniform(-9.0, 9.0))
                jy = 210.0 + float(rng.uniform(-9.0, 9.0))
                extra_rows.append(_make_row(6, f, jx, jy, area=14.0, bright=8.0))
            else:
                x6, y6 = 185.0 + 0.5 * (f - 37), 145.0
                _add_blob(frames_f[f], x6, y6, amp=55.0, sigma=3.5)
                extra_rows.append(_make_row(6, f, x6, y6))

        imgs2 = [np.clip(im, 0.0, 255.0).astype(np.uint8) for im in frames_f]
        pts2 = pd.concat([pts, pd.DataFrame(extra_rows)], ignore_index=True)
        cfg = ClusterGhostConfig(mode="bg_visual_hmm", tail_only_cut=True, bg_samples=120,
                                 components=2, bg_components=1, random_state=0)
        read_f = lambda fi: imgs2[int(fi)]
        model = GhostModel(cfg, L=6.0, v0=2.0).fit(pts2, read_frame=read_f, roi=roi, total_frames=len(imgs2))
        out, segs, wins = cluster_trim(pts2, model, read_frame=read_f)

        # Track 5: mid-ghost flagged in windows, but pre/post are kinematically continuous -> NOT split!
        t5 = out[out["original_track_id"] == 5]
        self.assertEqual(t5["track_id"].nunique(), 1, "continuous mid-fade track must not be split")
        self.assertEqual(len(t5), 60)
        t5_wins = wins[wins["track_id"] == 5]
        self.assertTrue(t5_wins["ghost_flag"].any(), "mid-fade should still be flagged")

        # Track 6: implausible jump across mid-ghost -> MUST be split into two track_ids!
        t6 = out[out["original_track_id"] == 6]
        self.assertGreaterEqual(t6["track_id"].nunique(), 2, "implausible mid-ghost steal must be split")
        self.assertTrue((segs["track_id"] == 6).any())

    def test_reverse_frame_map(self):
        imgs, roi, pts = _build_synthetic_scene(n_frames=60, seed=19)
        cfg = ClusterGhostConfig(mode="bg_visual_hmm", tail_only_cut=True, bg_samples=120,
                                 components=2, bg_components=1, random_state=0)
        read_f = lambda fi: imgs[int(fi)]
        model = GhostModel(cfg, L=6.0, v0=3.0).fit(pts, read_frame=read_f, roi=roi, total_frames=len(imgs))

        # Construct a seed-reverse representation of Track 1 (real) and Track 4 (real+noise reversed)
        # In seed_reverse tau = seed_frame - forward_frame
        rp_rows = []
        for tid in (1, 4):
            sub = pts[pts["track_id"] == tid].sort_values("frame", ascending=False).copy()
            seed_f = int(sub["frame"].max())
            sub["seed_frame"] = seed_f
            sub["frame"] = seed_f - sub["frame"]
            rp_rows.append(sub)
        rp = pd.concat(rp_rows, ignore_index=True)
        out_r, segs_r, _ = cluster_trim(
            rp, model, read_frame=read_f,
            frame_to_img=lambda df: (df["seed_frame"] - df["frame"]).to_numpy(int),
        )
        # Track 1 stays intact; Track 4's head in reverse time (which is forward frames 32..59 = noise!) is trimmed
        self.assertEqual(len(out_r[out_r["original_track_id"] == 1]), 60)
        self.assertTrue((segs_r["track_id"] == 4).any())
        t4_kept_fwd = out_r[out_r["original_track_id"] == 4]
        kept_fwd_frames = t4_kept_fwd["seed_frame"] - t4_kept_fwd["frame"]
        self.assertGreaterEqual(int((kept_fwd_frames <= 28).sum()), 25)
        self.assertLessEqual(int((kept_fwd_frames >= 40).sum()), 4)


if __name__ == "__main__":
    unittest.main()
