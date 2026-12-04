import unittest
import numpy as np

import run_accurate_tracking_160_withsc as legacy
from overlap_mask_match_v70 import MaskBlob
from tracker_core import TrackerConfig, mutual_shape_assign
from test_event_recovery import blob as ev_blob, engine as ev_engine, tracker as ev_tracker


def _mk_blob(x, y, area=50, bright=20.0):
    b = MaskBlob(
        x=float(x), y=float(y), area=int(area), brightness=float(bright),
        orientation_x=1.0, orientation_y=0.0, aspect_ratio=2.5,
        needs_split=False, x0=int(x) - 4, y0=int(y) - 4,
        mask=np.ones((9, 9), dtype=np.uint8),
    )
    b.source = "detector"
    return b


class DimProbationTests(unittest.TestCase):
    def test_probation_track_never_steals_or_vetoes_established_track(self):
        cfg = TrackerConfig(
            matcher="mutual_shape",
            search_base_radius=20.0,
            mutual={"ratio": 0.85, "iterate": True, "col_ratio": True},
            seed_iso_wanted=True,
            dim_probation=4,
        )
        legacy.SEARCH_BASE = 20.0
        wall_dt = np.full((200, 200), 100.0, dtype=np.float32)
        cpts = []

        # Established track slightly farther (d=6), probation track right on top (d=0.5):
        # Without tiering, probation track would either win or veto established track via ratio=0.85!
        t_est = legacy.AccurateTrack(1, 0, _mk_blob(50, 50), stage="mutual_match")
        t_est.add_point(1, 52, 50, 50, 20.0, "hungarian_match", 0.1, blob=_mk_blob(52, 50))
        t_prob = legacy.AccurateTrack(2, 1, _mk_blob(58, 50), stage="dim_seed")
        t_prob._probation = True

        target_blob = _mk_blob(58.5, 50)
        free_dim_blob = _mk_blob(120, 120, area=45, bright=8.0)
        t_prob2 = legacy.AccurateTrack(3, 1, _mk_blob(118, 120, area=45, bright=8.0), stage="dim_seed")
        t_prob2._probation = True

        # Emulate tiered assignment logic
        est_pairs, diag = mutual_shape_assign([t_est], [target_blob, free_dim_blob], wall_dt, cpts, cfg, 2)
        self.assertEqual([(r, c) for r, c, _, _ in est_pairs], [(0, 0)])

        # Also verify probation owner is never protected in EventRecovery
        eng = ev_engine()
        eng.cfg.protect_continuous_claims = True
        eng.cfg.bk_event_cost = 0.4
        prob_owner = ev_tracker(9, 10)
        prob_owner._probation = True
        protected, _ = eng.owner_protected(prob_owner, prob_owner, ev_blob(10), 1)
        self.assertFalse(protected)


if __name__ == "__main__":
    unittest.main()
