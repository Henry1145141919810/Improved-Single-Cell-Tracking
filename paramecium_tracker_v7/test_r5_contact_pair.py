"""11/30 round 5: bk_contact_pair -- the owner of an occupied blob is protected only when it was already established
(bk_min_real real points before the disputed frame) and matched continuously; off = original behaviour."""
from pathlib import Path
from types import SimpleNamespace
import sys, unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from event_recovery import EventRecovery


def cfg(pair_flag):
    return SimpleNamespace(protect_continuous_claims=True, no_split_claim_priority=False, bk_event_cost=0.4,
                           bk_min_real=10, bk_contact_pair=pair_flag)


def owner(n_real, frame):
    pts = [dict(frame=frame - n_real + i, x=float(i), y=0.0, point_type="local_detection",
                match_stage="mutual_match") for i in range(n_real)]
    pts.append(dict(frame=frame, x=99.0, y=0.0, point_type="local_detection", match_stage="mutual_match"))
    return SimpleNamespace(track_id=7, points=pts, _probation=False)


def engine(pair_flag):
    return EventRecovery(cfg(pair_flag), predict=lambda t: 0.0, cost=lambda t, b, p: 0.1, update=None)


class ContactPair(unittest.TestCase):
    stamp = SimpleNamespace(missed=0, last_real_frame=67)

    def test_newcomer_owner_protected_only_when_off(self):
        other = owner(3, 68)                 # 3 real points before frame 68: a newcomer
        self.assertTrue(engine(False).owner_protected(other, self.stamp, None, 68)[0])
        self.assertFalse(engine(True).owner_protected(other, self.stamp, None, 68)[0])

    def test_established_continuous_owner_stays_protected(self):
        other = owner(12, 68)
        self.assertTrue(engine(False).owner_protected(other, self.stamp, None, 68)[0])
        self.assertTrue(engine(True).owner_protected(other, self.stamp, None, 68)[0])

    def test_coasting_owner_never_protected(self):
        other = owner(12, 68)
        st = SimpleNamespace(missed=2, last_real_frame=65)
        self.assertFalse(engine(True).owner_protected(other, st, None, 68)[0])


if __name__ == "__main__":
    unittest.main()
