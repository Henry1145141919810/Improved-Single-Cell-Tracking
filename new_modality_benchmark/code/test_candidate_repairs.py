import unittest
from unittest.mock import patch
from pathlib import Path
import pandas as pd
import numpy as np

from test_event_recovery import blob, engine, hold, tracker, update
import test_event_recovery as recovery_cases
from tracker_core import order_recovery_events
from mainline_stitch import unambiguous_joins, stitch_confirmed
from stitching import StitchConfig
from tempfile import TemporaryDirectory
from weak_event import recover_split


class CandidateRepairs(unittest.TestCase):
    def test_adjacent_suspicious_events_keep_arrival_order(self):
        flags = [False, False, False, True, True, False]
        events = [dict(frame=i, suspicious=flag) for i, flag in enumerate(flags)]
        result = order_recovery_events(events, 2)
        self.assertEqual([r["frame"] for r in result], [0, 3, 4, 1, 2, 5])
        self.assertEqual(order_recovery_events(events, 0), events)

    def test_seed_registration_preserves_all_previous_owners(self):
        for order in ((1, 2), (2, 1)):
            e = engine()
            tracks = [tracker(i, 10) for i in order]
            e.finish_observations(0, tracks, [blob(10)], {0})
            for t in tracks:
                e.register_start(t, 0, t.last_blob)
            self.assertEqual(e.owners[0][(10, 10)], {1, 2})
            self.assertFalse(e.open_starts)
            self.assertFalse(e.free[0])

    def test_earlier_free_path_before_current_displacement(self):
        e = recovery_cases.PairCompare().make_engine()
        e.predict = lambda t: t.last_real_x
        e.cost = lambda t, b, x: abs(b.x - x)/40 if abs(b.x - x) <= 16 else None
        a, b = tracker(1, 10), tracker(2, 23)
        active = {1: a, 2: b}
        e.remember(1, a)
        hold(a, 1)
        update(b, 1, blob(23), .1)
        e.finish_observations(1, active.values(), [blob(18), blob(23)], {1})
        for t in active.values():
            e.remember(2, t)
        hold(a, 2)
        update(b, 2, blob(10), .4)
        e.finish_observations(2, active.values(), [blob(10), blob(32)], {0})
        e.handle(2, active, [(1, 2, {})], lambda *_: [dict(frame=1)])
        self.assertEqual(e.audit[-1]["pair"], "free")
        self.assertEqual([p["x"] for p in active[1].points], [10, 18, 32])
        self.assertEqual(active[2].last_real_x, 10)

    def test_one_failed_frame_does_not_reset_five_commits(self):
        e = recovery_cases.PairCompare().make_engine()
        a = tracker(1, 10)
        active = {1: a}
        ep = e.episodes[1] = e._new_episode(0)
        ep.update(commits=5, committed_at=0)
        for f in (1, 2):
            e.remember(f, a)
            hold(a, f)
            e.finish_observations(f, [a], [blob(10)], set())
            e.handle(f, active, [(1, f, {})], lambda *_: [])
            self.assertEqual(e.episodes[1]["commits"], 5)
            self.assertEqual(e.audit[-1]["chosen"], "base")

    def test_failed_gate_differs_from_missing_incumbent_evidence(self):
        e = engine()
        e.cfg.protect_continuous_claims = True
        e.cfg.bk_event_cost = .4
        a = tracker(1, 10)
        for cost, protected in [(None, True), (.1, True), (.9, False), (float("inf"), False)]:
            e.incumbent_cost = lambda *_, result=cost: result
            self.assertEqual(e.owner_protected(a, a, blob(40), 1)[0], protected)

    def test_disputed_edges_never_forced_by_row_order(self):
        edges = pd.DataFrame([(1, 2), (1, 3), (4, 3), (8, 9), (8, 9)],
                             columns=["source_track_id", "target_track_id"])
        for seq in [edges, edges.iloc[::-1]]:
            self.assertEqual(list(unambiguous_joins(seq).itertuples(index=False, name=None)), [(8, 9)])

    def test_empty_reverse_evidence_still_uses_regular_stitching(self):
        pts = pd.DataFrame([dict(frame=1, track_id=3, online_track_id=3, point_type="local_detection")])
        empty = pd.DataFrame()
        with TemporaryDirectory() as d, patch("mainline_stitch.stitch", return_value=(pts, dict(links=empty, candidates=empty))) as stitch:
            stitch_confirmed(pts, empty, empty, empty, StitchConfig(), None, Path(d))
            self.assertIsNone(stitch.call_args.kwargs["forced"])

    def test_empty_split_table(self):
        pts = pd.DataFrame(columns=["track_id", "frame", "x", "y"])
        repaired, logs = recover_split(pts, None)
        self.assertTrue(repaired.empty and logs.empty)
        self.assertIn("split_start", logs)


if __name__ == "__main__":
    unittest.main()

