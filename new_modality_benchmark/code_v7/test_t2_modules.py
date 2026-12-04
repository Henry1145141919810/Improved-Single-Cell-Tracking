import sys
import unittest
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import reverse_copy as rc  # noqa: E402
from reverse_extend import ReverseConfig, reverse_extend  # noqa: E402
from tracker_core import same_value  # noqa: E402

REAL = "local_detection"


class SameValueTest(unittest.TestCase):
    def test_shared_references_and_copies_are_equal(self):
        a = SimpleNamespace(x=1.0, mask=np.ones((2, 2)), tag=float("nan"))
        shared = ([a, a], [a])
        copied = ([SimpleNamespace(**vars(a)), SimpleNamespace(**vars(a))], [SimpleNamespace(**vars(a))])
        self.assertTrue(same_value(shared, copied))

    def test_real_difference_is_caught(self):
        a = SimpleNamespace(x=1.0, mask=np.ones((2, 2)))
        b = SimpleNamespace(x=1.0, mask=np.zeros((2, 2)))
        self.assertFalse(same_value([a], [b]))


def walk_tables(hop):
    fwd = pd.DataFrame({"frame": range(10, 16), "track_id": 1, "x": [100.0 + 2 * i for i in range(6)], "y": 50.0,
                        "local_detection_area": 40.0, "local_detection_median_intensity": 26.0,
                        "match_stage": "mutual_match", "match_cost": 0.1, "point_type": REAL})
    xs = {f: 100.0 - 2 * (10 - f) for f in range(0, 11)}
    for f in range(0, 6):
        xs[f] -= hop
    rev = pd.DataFrame({"frame": list(xs), "track_id": 100, "x": list(xs.values()), "y": 50.0,
                        "local_detection_area": 40.0, "local_detection_median_intensity": 26.0,
                        "match_stage": "reverse_seed", "match_cost": 0.1, "point_type": REAL})
    return fwd, rev


class ReverseGateTest(unittest.TestCase):
    def test_own_speed_gate_stops_a_hop_the_old_rule_lets_through(self):
        fwd, rev = walk_tables(hop=12.0)
        base = ReverseConfig(fill_gaps=False, min_seed_points=3)
        _, old = reverse_extend(fwd, rev, base)
        _, new = reverse_extend(fwd, rev, replace(base, own_speed_gate="max", body_L=6.0, speed_v0=6.0))
        self.assertEqual(old["seeds"].stop.iloc[0], "reverse_track_end")
        self.assertEqual(old["seeds"].found.iloc[0], 10)
        self.assertEqual(new["seeds"].stop.iloc[0], "speed_jump")
        self.assertEqual(new["seeds"].found.iloc[0], 4)

    def test_gate_needs_scales(self):
        fwd, rev = walk_tables(hop=0.0)
        with self.assertRaises(ValueError):
            reverse_extend(fwd, rev, ReverseConfig(own_speed_gate="max"))


def attach_case():
    points = pd.DataFrame([dict(frame=f, track_id=t, x=float(x), y=0.0, point_type=REAL, match_stage="match")
                           for f, t, x in [(1, 1, 1), (5, 2, 5), (6, 2, 6)]])
    rp = pd.DataFrame([dict(frame=f, seed_frame=5, track_id=10000002, forward_track_id=2, x=float(f), y=0.0,
                            point_type=REAL, match_cost=0.0, local_detection_area=40, local_detection_median_intensity=26)
                       for f in (5, 3, 1)])
    ctx = SimpleNamespace(resolved=[(3, 2, 3.0, 0.0, "free", None), (1, 2, 1.0, 0.0, "endpoint", 1)],
                          first={1: 1, 2: 5}, contact_frames=defaultdict(set), owners={})
    return points, rp, ctx


class AttachForStitchTest(unittest.TestCase):
    def test_tables_for_stitch_confirmed(self):
        points, rp, ctx = attach_case()
        out, info = rc.attach(points, rp, ctx, for_stitch=True)
        self.assertEqual(sorted(out.track_id.unique()), [1, 2])
        self.assertEqual(sorted(out[out.track_id == 2].frame), [3, 5, 6])
        seeds = info["seeds"].set_index("track_id")
        self.assertEqual((seeds.loc[2, "stop"], seeds.loc[2, "new_start"]), ("joined", 3))
        self.assertEqual(info["met"].values.tolist(), [[2, 1, 1]])

    def test_default_attach_still_merges(self):
        points, rp, ctx = attach_case()
        out, info = rc.attach(points, rp, ctx)
        self.assertEqual(out.track_id.nunique(), 1)
        self.assertEqual(len(info["joins"]), 1)

    def test_free_point_on_a_forward_observation_is_not_copied(self):
        points, rp, ctx = attach_case()
        points = pd.concat([points, pd.DataFrame([dict(frame=3, track_id=1, x=3.0, y=0.0, point_type=REAL,
                                                       match_stage="backtrack_free")])], ignore_index=True)
        out, _ = rc.attach(points, rp, ctx, for_stitch=True)
        self.assertEqual(sorted(out[out.track_id == 2].frame), [5, 6])
        self.assertEqual(len(out[out.frame == 3]), 1)


class WalkAtTest(unittest.TestCase):
    def test_interpolates_between_real_frames_only(self):
        from reverse_extend import _walk_at
        rpos = {10: (0.0, 0.0), 20: (10.0, 4.0)}
        rfr = np.sort(np.fromiter(rpos, dtype=int))
        self.assertEqual(_walk_at(rpos, rfr, 10), (0.0, 0.0))
        self.assertEqual(_walk_at(rpos, rfr, 15), (5.0, 2.0))
        self.assertIsNone(_walk_at(rpos, rfr, 9))
        self.assertIsNone(_walk_at(rpos, rfr, 21))


class OrientationTermTest(unittest.TestCase):
    def blob(self, deg, ar):
        import math
        return SimpleNamespace(orientation_x=math.cos(math.radians(deg)), orientation_y=math.sin(math.radians(deg)),
                               aspect_ratio=ar, source="detector")

    def test_free_zone_full_weight_round_and_slow(self):
        import tracker_core as TC
        TC.set_orient(SimpleNamespace(orient_cost=0.4, orient_kappa_deg=40.0, orient_alpha=3.0, orient_slow_mult=2.0))
        try:
            a = self.blob(0, 5.0)
            self.assertEqual(TC._orient_term(a, self.blob(5, 5.0), 1, False), 0.0)
            w = (25 - 1) / (25 + 1)
            self.assertAlmostEqual(TC._orient_term(a, self.blob(90, 5.0), 1, False), 0.4 * w, places=9)
            self.assertEqual(TC._orient_term(self.blob(0, 1.0), self.blob(90, 1.0), 1, False), 0.0)
            fast = TC._orient_term(a, self.blob(30, 5.0), 1, False)
            slow = TC._orient_term(a, self.blob(30, 5.0), 1, True)
            self.assertGreater(fast, 0.0)
            self.assertLess(slow, fast)
        finally:
            TC.set_orient(SimpleNamespace())


if __name__ == "__main__":
    unittest.main()
