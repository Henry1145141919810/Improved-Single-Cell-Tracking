import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from stitching import StitchConfig, WallModel, reversal_mask, stitch  # noqa: E402


def track(tid, frames, x0, vx, y=50.0, area=40.0):
    f = np.asarray(list(frames))
    return pd.DataFrame({"frame": f, "track_id": tid, "x": x0 + vx * (f - f[0]), "y": y,
                         "local_detection_area": area, "local_detection_median_intensity": 20.0,
                         "match_stage": "mutual_match", "match_cost": 0.1, "point_type": "local_detection"})


class AlongWall(WallModel):
    """Every point is next to a straight wall running along x."""

    def __init__(self):
        super().__init__(None, None)

    def near_wall_tangent(self, x, y, buffer):
        return (1.0, 0.0)


def frag_rows(rows):
    return pd.DataFrame(rows, columns=["track_id", "n_real", "end_x", "end_y", "end_vx", "end_vy",
                                       "start_x", "start_y", "start_vx", "start_vy"])


class ReversalMaskTest(unittest.TestCase):
    def setUp(self):
        self.cfg = StitchConfig(reversal_min_speed=2.0)
        self.frags = frag_rows([
            (1, 10, 100.0, 50.0, 5.0, 0.0, 50.0, 50.0, 5.0, 0.0),
            (2, 10, 0.0, 0.0, 0.0, 0.0, 115.0, 50.0, -5.0, 0.0),    # head-on, 15 px away
            (3, 10, 0.0, 0.0, 0.0, 0.0, 104.0, 50.0, -5.0, 0.0),    # turns on the spot, 4 px away
            (4, 10, 0.0, 0.0, 0.0, 0.0, 115.0, 50.0, -1.0, 0.0),    # slow start
            (5, 2, 0.0, 0.0, 0.0, 0.0, 115.0, 50.0, -5.0, 0.0),     # too few points
            (6, 10, 0.0, 0.0, 0.0, 0.0, 130.0, 50.0, 5.0, 0.0),     # same direction
        ])

    def links(self, targets, mode="wall_tangent"):
        return pd.DataFrame({"source_track_id": 1, "target_track_id": targets, "mode": mode})

    def test_flags_only_fast_opposite_and_displaced(self):
        got = reversal_mask(self.links([2, 3, 4, 5, 6]), self.frags, self.cfg)
        self.assertEqual(got.tolist(), [True, False, False, False, False])

    def test_perimeter_counts_open_water_and_reverse_joins_do_not(self):
        for mode, want in (("perimeter", True), ("open", False), ("reverse_join", False), ("flex_overlap", False)):
            self.assertEqual(reversal_mask(self.links([2], mode), self.frags, self.cfg).tolist(), [want], mode)

    def test_off_by_default(self):
        self.assertFalse(reversal_mask(self.links([2]), self.frags, StitchConfig()).any())


class ReversalRepairTest(unittest.TestCase):
    def setUp(self):
        a = track(1, range(0, 10), 100.0, 5.0)                 # ends at frame 9, x = 145, moving +x
        b = track(2, range(13, 30), 162.0, -5.0)                # head-on: starts where A was heading, moving -x
        c = track(3, range(16, 30), 180.0, 5.0, area=12.0)      # A's real continuation, looks different
        d = track(4, range(0, 12), 400.0, 5.0)                  # an unrelated pair that must stay linked
        e = track(5, range(15, 30), 470.0, 5.0)
        self.points = pd.concat([a, b, c, d, e], ignore_index=True)

    def pairs(self, cfg, points=None):
        _, info = stitch(self.points if points is None else points, cfg, AlongWall())
        return sorted(zip(info["links"].source_track_id, info["links"].target_track_id)), info

    def test_without_the_check_the_head_on_link_wins(self):
        got, _ = self.pairs(StitchConfig(fill_gaps=False))
        self.assertEqual(got, [(1, 2), (4, 5)])

    def test_repair_drops_it_and_relinks_the_free_end(self):
        got, info = self.pairs(StitchConfig(fill_gaps=False, reversal_min_speed=2.0, reversal_repair=True))
        self.assertEqual(got, [(1, 3), (4, 5)])
        self.assertEqual(info["reversal_dropped"], 1)
        self.assertEqual(list(zip(info["reversal_links"].source_track_id, info["reversal_links"].target_track_id)), [(1, 2)])

    def test_repair_without_relink_only_drops(self):
        got, info = self.pairs(StitchConfig(fill_gaps=False, reversal_min_speed=2.0, reversal_repair=True,
                                            reversal_relink=False))
        self.assertEqual(got, [(4, 5)])
        self.assertEqual(info["reversal_dropped"], 1)

    def test_repair_never_takes_a_kept_link_but_candidate_mode_may(self):
        # K -> M is chosen next to the head-on A -> B. Without A -> B, a fresh solve hands M to A and K moves on to Q;
        # repair keeps K -> M and leaves A unlinked (A cannot reach Q).
        pts = pd.concat([track(1, range(0, 10), 100.0, 5.0), track(2, range(13, 30), 162.0, -5.0),
                         track(3, range(14, 30), 171.0, 5.0, y=58.0), track(4, range(0, 10), 100.0, 5.0, y=62.0),
                         track(5, range(18, 30), 200.0, 5.0, y=68.0)], ignore_index=True)
        self.assertEqual(self.pairs(StitchConfig(fill_gaps=False), pts)[0], [(1, 2), (4, 3)])
        got, info = self.pairs(StitchConfig(fill_gaps=False, reversal_min_speed=2.0, reversal_repair=True), pts)
        self.assertEqual(got, [(4, 3)])
        self.assertEqual(len(info["links"]), 1)
        got, _ = self.pairs(StitchConfig(fill_gaps=False, reversal_min_speed=2.0), pts)
        self.assertEqual(got, [(1, 3), (4, 5)])


class RingFrameTest(unittest.TestCase):
    """A worm that follows the wall round an island tip flips its image direction but not its direction along the ring."""

    class Tip(WallModel):
        def __init__(self, same_ring):
            super().__init__(None, [np.zeros((3, 2))])
            self.same_ring = same_ring

        def ring_frame(self, x, y, w=5):
            below = y < 50
            ring = 0 if (self.same_ring or below) else 1
            return (ring, 1.0, 0.0, 2.0) if below else (ring, -1.0, 0.0, 2.0)

    def test_round_the_tip_is_not_a_reversal_on_the_same_ring(self):
        frags = frag_rows([(1, 10, 100.0, 40.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                           (2, 10, 0.0, 0.0, 0.0, 0.0, 100.0, 60.0, -5.0, 0.0)])
        links = pd.DataFrame({"source_track_id": [1], "target_track_id": [2], "mode": ["perimeter"]})
        cfg = StitchConfig(reversal_min_speed=2.0)
        self.assertFalse(reversal_mask(links, frags, cfg, self.Tip(same_ring=True))[0])
        self.assertTrue(reversal_mask(links, frags, cfg, self.Tip(same_ring=False))[0])
        self.assertTrue(reversal_mask(links, frags, cfg)[0])


class StayWallTest(unittest.TestCase):
    def setUp(self):
        self.a = track(1, range(0, 10), 100.0, 5.0)            # ends at frame 9, x = 145, moving +x

    def links(self, b, wall, **kw):
        _, info = stitch(pd.concat([self.a, b], ignore_index=True),
                         StitchConfig(fill_gaps=False, max_radius=80.0, **kw), wall)
        return info["links"]

    def test_fast_worm_cannot_stay_put_next_to_a_wall(self):
        b = track(2, range(30, 45), 120.0, 5.0)    # 21 frames later, 25 px back from A's end, 130 px short of the prediction
        self.assertTrue(bool(self.links(b, AlongWall()).used_stationary.iloc[0]))
        self.assertTrue(self.links(b, AlongWall(), stay_wall_min_speed=2.0).empty)

    def test_one_slow_end_keeps_the_stay(self):
        b = track(2, range(30, 45), 120.0, 0.5)
        self.assertEqual(len(self.links(b, AlongWall(), stay_wall_min_speed=2.0)), 1)

    def test_small_offset_keeps_the_stay(self):
        b = track(2, range(30, 45), 140.0, 5.0)    # 5 px from A's end
        self.assertEqual(len(self.links(b, AlongWall(), stay_wall_min_speed=2.0, stay_wall_px=10.0)), 1)

    def test_open_water_is_left_to_stay_max_speed(self):
        b = track(2, range(30, 45), 120.0, 5.0)
        self.assertEqual(len(self.links(b, WallModel(None, None), stay_wall_min_speed=2.0)), 1)


if __name__ == "__main__":
    unittest.main()
