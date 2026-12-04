import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from frame_index import frame_index, frame_paths  # noqa: E402
from metrics import jump_attribution  # noqa: E402
from scene_scale import estimate  # noqa: E402


def touch(folder, names):
    for name in names:
        (folder / name).write_bytes(b"")


class FrameIndexTest(unittest.TestCase):
    def test_integer_order_not_text_order(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            touch(d, [f"clip{i}.jpg" for i in (0, 1, 2, 10, 11, 100)])
            (d / "_roi_cropped").mkdir()
            self.assertEqual(sorted(frame_index(d)), [0, 1, 2, 10, 11, 100])
            self.assertEqual([p.name for p in frame_paths(d, 0, 3)], ["clip0.jpg", "clip1.jpg", "clip2.jpg"])

    def test_missing_frame_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            touch(d, ["a0.jpg", "a1.jpg", "a3.jpg"])
            with self.assertRaises(FileNotFoundError):
                frame_paths(d, 0, 4)

    def test_count_defaults_to_frames_from_start(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            touch(d, [f"a{i}.png" for i in range(6)])
            self.assertEqual(len(frame_paths(d)), 6)
            self.assertEqual([p.name for p in frame_paths(d, 4)], ["a4.png", "a5.png"])

    def test_mixed_prefixes_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            touch(d, ["a0.jpg", "b1.jpg"])
            with self.assertRaises(ValueError):
                frame_index(d)


class JumpAttributionTest(unittest.TestCase):
    def test_inner_and_link_jumps(self):
        rows = [(0, 1, 0, 0, 10), (1, 1, 30, 0, 10), (2, 1, 32, 0, 11), (3, 1, 70, 0, 11), (4, 1, 72, 0, 11)]
        pts = pd.DataFrame(rows, columns=["frame", "track_id", "x", "y", "original_track_id"])
        pts["point_type"] = "local_detection"
        links = pd.DataFrame({"source_track_id": [10], "target_track_id": [11], "mode": ["reverse_join"]})
        out = jump_attribution(pts, links)
        self.assertEqual(out["jumps_inner"], 2)
        self.assertEqual(out["jumps_at_link"], 0)
        pts["original_track_id"] = [10, 10, 10, 11, 11]
        out = jump_attribution(pts, links)
        self.assertEqual((out["jumps_inner"], out["jumps_at_link"], out["jumps_at_link_reverse_join"]), (1, 1, 1))


class SceneScaleTest(unittest.TestCase):
    def test_uses_confident_mutual_matches_only(self):
        pts = pd.DataFrame({
            "frame": [0, 1, 2, 0], "track_id": [1, 1, 1, 2], "x": [0.0, 3.0, 6.0, 50.0], "y": [0.0, 4.0, 8.0, 0.0],
            "local_detection_area": [36, 36, 36, 400], "local_detection_median_intensity": [20, 20, 20, 90],
            "match_stage": ["mutual_match"] * 3 + ["dynamic_continuation"], "match_cost": [0.1, 0.1, 0.1, 0.1],
            "point_type": ["local_detection"] * 4,
        })
        s = estimate(pts)
        self.assertEqual((s["A0"], s["L"], s["B0"], s["v0"]), (36.0, 6.0, 20.0, 5.0))
        self.assertEqual(estimate(pts[pts.match_stage != "mutual_match"])["n_points"], 0)


if __name__ == "__main__":
    unittest.main()
