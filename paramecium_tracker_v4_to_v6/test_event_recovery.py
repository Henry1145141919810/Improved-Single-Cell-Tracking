from pathlib import Path
from types import SimpleNamespace
import sys, unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from event_recovery import EventRecovery
from run_accurate_tracking_160_withsc import AccurateTrack
import numpy as np


def blob(x):
    return SimpleNamespace(
        x=float(x),
        y=10.0,
        area=12.0,
        brightness=20.0,
        x0=int(x),
        y0=10,
        mask=np.ones((2, 2), np.uint8),
    )


def tracker(tid, x):
    return AccurateTrack(tid, 0, blob(x))


def hold(t, f):
    t.missed += 1
    t.points.append(
        dict(
            frame=f,
            track_id=t.track_id,
            x=t.last_real_x,
            y=10.0,
            point_type="extrapolated",
        )
    )


def update(t, f, b, c):
    t.add_point(f, b.x, b.y, b.area, b.brightness, "backtrack_free", c, blob=b)


def engine():
    return EventRecovery(
        SimpleNamespace(
            bk_unused_min_area=8, bk_unused_min_bright=8, bk_cand_max=3, bk_margin=0.5
        ),
        lambda t: t.last_real_x + t.vx,
        lambda t, b, p: abs(b.x - p) / 20 if abs(b.x - p) <= 20 else None,
        update,
    )


class Events(unittest.TestCase):
    def test_conflict_then_next_frame(self):
        e = engine()
        a, b = tracker(3, 9), tracker(4, 11)
        active = {3: a, 4: b}
        for t in (a, b):
            e.remember(1, t)
            hold(t, 1)
        e.finish_observations(1, active.values(), [blob(10)], set())
        e.handle(1, active, [(3, 1, {}), (4, 1, {})], lambda *args: [])
        self.assertEqual([r["chosen"] for r in e.audit], ["conflict", "conflict"])
        c = tracker(5, 80)
        active[5] = c
        e.remember(2, c)
        hold(c, 2)
        e.finish_observations(2, active.values(), [blob(81)], set())
        e.handle(2, active, [(5, 2, {})], lambda *args: [])
        self.assertEqual(active[5].last_real_x, 81)
        self.assertEqual([r["handled"] for r in e.clock], [2, 1])

    def test_refused_history_preserves_live_state(self):
        e = engine()
        t = tracker(4, 10)
        active = {4: t}
        e.remember(1, t)
        hold(t, 1)
        e.finish_observations(1, active.values(), [blob(11)], set())
        e.handle(1, active, [(4, 1, {})], lambda *args: [], False)
        self.assertIs(active[4], t)
        self.assertEqual(t.missed, 1)
        self.assertEqual(e.owners[1], {})

    def test_alternate_history_updates_velocity_and_ownership(self):
        e = engine()
        t = tracker(4, 10)
        active = {4: t}
        e.remember(1, t)
        update(t, 1, blob(24), 0.7)
        e.finish_observations(1, active.values(), [blob(11), blob(24)], {1})
        hold(t, 2)
        e.finish_observations(2, active.values(), [blob(12)], set())
        e.handle(2, active, [(4, 2, {})], lambda *args: [{"frame": 1}])
        v = active[4]
        self.assertEqual([p["x"] for p in v.points], [10, 11, 12])
        self.assertEqual((v.last_real_frame, v.vx, v.missed), (2, 1.0, 0))
        self.assertNotIn((24.0, 10.0), e.owners[1])
        self.assertEqual(e.owners[2][(12.0, 10.0)], {4})

    def test_other_owner_keeps_point(self):
        e = engine()
        t = tracker(1, 10)
        u = tracker(2, 11)
        active = {1: t, 2: u}
        e.remember(1, t)
        hold(t, 1)
        update(u, 1, blob(12), 0.1)
        e.finish_observations(1, active.values(), [blob(12)], set())
        e.handle(1, active, [(1, 1, {})], lambda *args: [])
        self.assertEqual(e.audit[0]["chosen"], "base")
        self.assertEqual(e.owners[1][(12.0, 10.0)], {2})

    def make_seed_case(self, competitors=1, contact=False, observe=False):
        e = engine()
        active = {i: tracker(i, 10) for i in range(1, competitors + 1)}
        breaks = [(i, 1, {}) for i in active]
        for t in active.values():
            e.remember(1, t)
            hold(t, 1)
        seed = AccurateTrack(20, 1, blob(11), stage="new_free_seed")
        active[20] = seed
        e.finish_observations(1, active.values(), [blob(11)], {0})
        e.handle(1, active, breaks, lambda *args: [])
        e.check_seed_tails(1, active, breaks, set(), not observe)
        update(seed, 2, blob(12), 0.05)
        for i, _, _ in breaks:
            hold(active[i], 2)
        e.finish_observations(2, active.values(), [blob(12)], {0})
        e.handle(2, active, [], lambda *args: [])
        e.check_seed_tails(2, active, [], {20} if contact else set(), not observe)
        return e, active

    def test_two_frame_seed_rejoins_real_observations(self):
        e, active = self.make_seed_case()
        self.assertEqual(set(active), {1})
        self.assertEqual([p["frame"] for p in active[1].points], [0, 1, 2])
        self.assertEqual([p["track_id"] for p in active[1].points], [1, 1, 1])
        self.assertEqual(active[1].vx, 1.0)
        self.assertEqual(e.owners[1][(11.0, 10.0)], {1})
        self.assertEqual(e.seed_audit[0]["source_owner"], 20)

    def test_seed_ambiguous_group_and_observe(self):
        e, active = self.make_seed_case(competitors=2)
        self.assertIn(20, active)
        self.assertTrue(all(r["decision"] == "conflict" for r in e.seed_audit))
        self.assertIn(20, self.make_seed_case(contact=True)[1])
        self.assertIn(20, self.make_seed_case(observe=True)[1])

    def test_historical_trial_reuses_own_detection_and_spans_one_empty_frame(self):
        e = engine()
        e.cfg.max_missed_frames = 5
        e.hold = hold
        t = tracker(4, 10)
        active = {4: t}
        e.remember(1, t)
        update(t, 1, blob(20), 0.8)
        e.finish_observations(1, active.values(), [blob(11), blob(20)], {1})
        hold(t, 2)
        e.finish_observations(2, active.values(), [], set())
        update(t, 3, blob(13), 0.8)
        e.finish_observations(3, active.values(), [blob(13)], {0})
        hold(t, 4)
        e.finish_observations(4, active.values(), [blob(14)], set())
        e.handle(4, active, [(4, 4, {})], lambda *args: [{"frame": 1}])
        self.assertEqual(e.audit[-1]["contact_start"], 1)
        self.assertEqual(e.owners[3][(13.0, 10.0)], {4})
        self.assertEqual(active[4].points[2]["point_type"], "extrapolated")
        self.assertEqual(active[4].points[-1]["x"], 14.0)

    def test_older_than_80_points_trial_rejects_without_side_effect(self):
        e = engine()
        t = tracker(4, 10)
        active = {4: t}
        e.remember(1, t)
        for f in range(1, 90):
            b = blob(10 + f)
            update(t, f, b, 0.4)
            e.finish_observations(f, active.values(), [b], {0})
        hold(t, 90)
        e.finish_observations(90, active.values(), [], set())
        saved = [dict(p) for p in t.points]
        e.handle(90, active, [(4, 90, {})], lambda *args: [{"frame": 1}])
        self.assertEqual(saved, t.points)
        self.assertEqual(e.audit[-1]["chosen"], "base")


class RetryRecovery(unittest.TestCase):
    def make_engine(self):
        e = engine()
        e.retry_limit = 5
        e.cfg.bk_event_cost = .4
        e.cfg.max_missed_frames = 5
        e.hold = hold
        return e

    def test_donor_repairs_own_break(self):
        e = self.make_engine()
        active = {1: tracker(1, 11), 2: tracker(2, 20)}
        for t in active.values():
            e.remember(1, t)
        hold(active[1], 1)
        update(active[2], 1, blob(11), .6)
        e.finish_observations(1, active.values(), [blob(11), blob(20)], {0})
        e.handle_cascade(1, active, [(1,1,{})], lambda *args: [], set(), lambda _: True)
        self.assertEqual([(r["track_id"],r["chosen"]) for r in e.audit],
                         [(1,"event_owned"),(2,"event_free")])
        self.assertEqual((active[1].last_real_x,active[2].last_real_x),(11,20))
        self.assertEqual([r["attempt"] for r in e.retry_audit],[1,1])

    def test_protect_good_incumbent_and_continuous_history(self):
        e = self.make_engine()
        b = tracker(2, 20)
        for f in range(1,5):
            update(b, f, blob(20), .1)
            b.points[-1]["match_stage"] = "mutual_match"
        self.assertFalse(e.owner_uncertain(b))
        b.points[-1]["match_cost"] = .49
        self.assertFalse(e.owner_uncertain(b))
        b.points[-2]["match_cost"] = .52
        self.assertTrue(e.owner_uncertain(b))

    def test_own_rebreak_tries_unused_fork(self):
        e = self.make_engine()
        active = {1: tracker(1, 10)}
        e.remember(1, active[1])
        hold(active[1], 1)
        e.finish_observations(1, active.values(), [blob(10), blob(13)], set())
        e.handle_cascade(1,active,[(1,1,{})],lambda *args: [],set(),lambda _:True)
        self.assertEqual(active[1].last_real_x, 10)
        e.remember(2, active[1])
        hold(active[1], 2)
        e.finish_observations(2,active.values(),[blob(15)],set())
        e.handle_cascade(2,active,[(1,2,{})],lambda *args: [],set(),lambda _:True)
        self.assertEqual([r["start"] for r in e.retry_audit],[1,1])
        self.assertEqual([r["attempt"] for r in e.retry_audit],[1,2])
        self.assertEqual([p["x"] for p in active[1].points], [10,13,15])

    def test_five_attempts_include_first(self):
        e = self.make_engine()
        active = {1: tracker(1, 10)}
        e.remember(1,active[1])
        hold(active[1],1)
        e.finish_observations(1,active.values(),[blob(21+i) for i in range(7)],set())
        e.handle_cascade(1,active,[(1,1,{})],lambda *args: [],set(),lambda _:True)
        self.assertEqual([r["attempt"] for r in e.retry_audit], [1,2,3,4,5])
        self.assertEqual(active[1].missed,1)


class PairCompare(unittest.TestCase):
    """bk_pair_compare：前身 + 跨越保护、0.0 强制匹配、先无主块、按提交计数。"""

    def make_engine(self):
        e = engine()
        e.retry_limit = 5
        e.pair = True
        e.established = 10
        e.cfg.bk_event_cost = .4
        e.cfg.max_missed_frames = 5
        e.hold = hold
        return e

    def grown(self, tid, x, n):
        t = tracker(tid, x)
        for f in range(1, n):
            update(t, f, blob(x), .1)
            t.points[-1]["match_stage"] = "mutual_match"
        return t

    def dispute(self, e, a, b, f, b_takes, cost, stage, cands):
        """frame f: a misses, b takes blob at b_takes with the given recorded cost / stage"""
        active = {a.track_id: a, b.track_id: b}
        for t in (a, b):
            e.remember(f, t)
        hold(a, f)
        update(b, f, blob(b_takes), cost)
        b.points[-1]["match_stage"] = stage
        e.finish_observations(f, active.values(), [blob(x) for x in cands], {0})
        e.handle_cascade(f, active, [(a.track_id, f, {})], lambda *args: [], set(), lambda _: True)
        return active

    def test_established_incumbent_with_good_crossing_is_protected(self):
        e = self.make_engine()
        a, b = self.grown(1, 12, 12), self.grown(2, 16, 12)
        active = self.dispute(e, a, b, 12, 14, .1, "mutual_match", [14])
        # a is nearer in cost to 14 than b? equal distance 2 -> b keeps it either way; b is established and fits
        self.assertEqual(e.audit[0]["chosen"], "base")
        self.assertEqual(active[2].last_real_x, 14)

    def test_forced_split_zero_cost_is_not_protection(self):
        e = self.make_engine()
        # b's own state says x=30; the split forced it onto 12 (a's worm) with cost written 0.0
        a, b = self.grown(1, 11, 12), self.grown(2, 30, 12)
        active = self.dispute(e, a, b, 12, 12, 0.0, "pos_split", [12, 30])
        self.assertEqual([(r["track_id"], r["chosen"], r["pair"]) for r in e.audit],
                         [(1, "event_owned", "both"), (2, "event_free", "free")])
        self.assertEqual((active[1].last_real_x, active[2].last_real_x), (12, 30))

    def test_young_ghost_is_displaced_even_with_low_cost(self):
        e = self.make_engine()
        a, g = self.grown(1, 11, 12), tracker(2, 14)      # ghost: one point before the dispute
        g.points[0]["frame"] = 11; g.last_real_frame = 11
        active = self.dispute(e, a, g, 12, 12, .1, "mutual_match", [12])
        self.assertEqual((e.audit[0]["chosen"], e.audit[0]["pair"]), ("event_owned", "displace"))
        self.assertEqual(active[1].last_real_x, 12)
        self.assertEqual(active[2].missed, 1)              # its break is its own; a is not undone
        self.assertEqual([(r["track_id"], r["chosen"]) for r in e.audit], [(1, "event_owned"), (2, "base")])

    def test_free_blob_before_taking_from_owner(self):
        e = self.make_engine()
        a, g = self.grown(1, 11, 12), tracker(2, 14)
        g.points[0]["frame"] = 11; g.last_real_frame = 11
        active = self.dispute(e, a, g, 12, 12, .1, "mutual_match", [12, 8])   # 8: unused, costlier for a
        self.assertEqual((e.audit[0]["chosen"], e.audit[0]["pair"]), ("event_free", "free"))
        self.assertEqual((active[1].last_real_x, active[2].last_real_x), (8, 12))

    def test_attempts_count_commits_not_rejected_options(self):
        e = self.make_engine()
        active = {1: tracker(1, 10)}
        e.remember(1, active[1])
        hold(active[1], 1)
        # seven far blobs fail the score test; under the old count they used up all five tries
        e.finish_observations(1, active.values(), [blob(21 + i) for i in range(7)] + [blob(10)], set())
        e.handle_cascade(1, active, [(1, 1, {})], lambda *args: [], set(), lambda _: True)
        self.assertEqual(active[1].last_real_x, 10)
        self.assertEqual(e.episodes[1]["commits"], 1)

    def test_episode_closes_once_recovered_track_is_established(self):
        e = self.make_engine()
        active = {1: tracker(1, 10)}
        e.remember(1, active[1])
        hold(active[1], 1)
        e.finish_observations(1, active.values(), [blob(10)], set())
        e.handle_cascade(1, active, [(1, 1, {})], lambda *args: [], set(), lambda _: True)
        t = active[1]
        for f in range(2, 13):
            update(t, f, blob(10), .1)
            e.finish_observations(f, active.values(), [blob(10)], {0})
        e.remember(13, t)
        hold(t, 13)
        e.finish_observations(13, active.values(), [blob(10)], set())
        e.handle_cascade(13, active, [(1, 13, {})], lambda *args: [], set(), lambda _: True)
        self.assertEqual(e.episodes[1]["origin"], 13)
        self.assertEqual(e.episodes[1]["commits"], 1)


if __name__ == "__main__":
    unittest.main()
