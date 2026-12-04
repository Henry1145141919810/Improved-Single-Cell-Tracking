"""11/30 round 5: ghost contact interpolation, module 7 brightness helper, reverse walk 'self' gate default."""
from pathlib import Path
from types import SimpleNamespace
import sys, unittest
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ghost_cluster import _interp_contacts, ClusterGhostConfig
from duplicate_ride import _diff_flux
from reverse_extend import ReverseConfig


class Others(unittest.TestCase):
    def test_interp_replaces_only_contact_frames(self):
        g = pd.DataFrame(dict(frame=[0, 1, 2, 3], x=[0., 10., 50., 30.], y=[0.] * 4, local_detection_area=[40, 40, 90, 40],
                              local_detection_median_intensity=[20, 20, 35, 20], online_track_id=[7] * 4))
        C = SimpleNamespace(evidence=lambda real: {2: {"split[7/8]"}})
        out = _interp_contacts(g, C)
        self.assertEqual(out.x.tolist(), [0., 10., 20., 30.])
        self.assertEqual(out.local_detection_area.tolist()[2], 40)
        self.assertEqual(g.x.tolist()[2], 50.)                      # input untouched

    def test_interp_off_by_default(self):
        self.assertEqual(ClusterGhostConfig().contact_mode, "")

    def test_diff_flux_union_of_components(self):
        img = np.zeros((60, 60), np.uint8); img[10:14, 10:20] = 10; img[30:34, 30:40] = 20
        one = _diff_flux(img, [(15, 12)], 2.0, 8)
        both = _diff_flux(img, [(15, 12), (35, 32)], 2.0, 8)
        self.assertEqual(one, 400.0); self.assertEqual(both, 1200.0)

    def test_reverse_gate_default_unchanged(self):
        self.assertEqual(ReverseConfig().own_speed_gate, "")


if __name__ == "__main__":
    unittest.main()
