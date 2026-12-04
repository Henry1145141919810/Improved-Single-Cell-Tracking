"""A missing frame between observed positions stays absent in candidate mode."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import backward_seed
import forward_search
from reverse_extend import ReverseConfig, reverse_extend
from stitching import apply_links


def observed(frames, tid=1):
    return pd.DataFrame([
        dict(frame=f, track_id=tid, x=25., y=25., point_type="local_detection",
             match_stage="new_free_seed", match_cost=0., local_detection_area=40,
             local_detection_median_intensity=120.) for f in frames
    ])


class MissingObservations(unittest.TestCase):
    def test_forward_and_backward_local_search(self):
        blob = SimpleNamespace(x=25., y=25., area=40, brightness=120.)
        for module, search, initial in [
            (forward_search, forward_search.forward_search, [0, 1]),
            (backward_seed, backward_seed.backward_search, [2, 3]),
        ]:
            with self.subTest(search=search.__name__), ExitStack() as stack:
                def stub(name, **kwargs):
                    return stack.enter_context(patch.object(module, name, **kwargs))
                frames = stub("FrameCache").return_value
                frames.get.side_effect = lambda f: np.full((50, 50), f, dtype=np.uint8)
                stub("_template", return_value=dict(intensity=120, area=40))
                stub("dynamic_config", return_value=None)
                stub("detect_frame", side_effect=lambda crop, cfg: SimpleNamespace(
                    detections=[blob] if crop[0, 0] in (0, 3) else []))
                stub("detection_to_blob", side_effect=lambda d, **kw: d)
                stub("filter_blobs_in_roi", side_effect=lambda blobs, *args: blobs)
                stub("similarity_cost", return_value=0.)
                pts, _ = search(observed(initial), range(4), None, None, None,
                                backward_seed.BackwardConfig(fill_gaps=False), log=None)
                extra = 3 if module is forward_search else 0
                self.assertEqual(sorted(pts.frame), sorted(initial + [extra]))
                self.assertTrue(pts.point_type.eq("local_detection").all())

    def test_reverse_extension(self):
        pts, _ = reverse_extend(observed([3, 4, 5]), observed([0, 3], 2),
                                ReverseConfig(fill_gaps=False))
        self.assertEqual(sorted(pts.frame), [0, 3, 4, 5])

    def test_join_keeps_id_and_gap(self):
        links = pd.DataFrame([dict(source_track_id=1, target_track_id=2,
                                   source_end_frame=1, target_start_frame=4, cost=.2)])
        pts = apply_links(pd.concat([observed([0, 1]), observed([4, 5], 2)]),
                          links, fill_gaps=False)
        self.assertEqual(pts.frame.tolist(), [0, 1, 4, 5])
        self.assertEqual(set(pts.track_id), {1})
