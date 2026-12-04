"""11/30 round 5: flux_count -- pick the member subset whose summed brightness explains the blob (log error)."""
from pathlib import Path
import sys, unittest
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from overlap_split import _flux_subset, OverlapSplitConfig


class FluxCount(unittest.TestCase):
    def test_one_worm_carrying_two_tracks(self):
        self.assertEqual(len(_flux_subset(1000.0, [1050.0, 980.0])), 1)      # blob ~ one body

    def test_two_overlapping_worms(self):
        self.assertEqual(_flux_subset(1950.0, [1050.0, 980.0]), (0, 1))      # blob ~ both bodies

    def test_noise_member_dropped_from_three(self):
        S = _flux_subset(2000.0, [1000.0, 1010.0, 60.0])
        self.assertEqual(sorted(S), [0, 1])

    def test_default_off(self):
        self.assertFalse(OverlapSplitConfig().flux_count)


if __name__ == "__main__":
    unittest.main()
