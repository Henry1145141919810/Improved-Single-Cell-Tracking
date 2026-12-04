"""Synthetic checks for mutual_matcher.py.

1. Where global Hungarian lets one track "steal" another's best candidate to lower
   the total cost, the mutual vote keeps each track with the candidate that also
   prefers it.
2. A track whose best candidate prefers another track gets no match in that
   round (rejected for lack of agreement); with iterate=True it may still agree
   with a remaining candidate.
3. Ratio test rejects ambiguous pairs in either direction.
4. End-to-end cue check: two tracks crossing; a blob that is nearer to track A's
   prediction but looks like track B (area, intensity, orientation) is given to B.
"""

from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mutual_matcher import MutualConfig, build_cost_matrix, mutual_best_pairs  # noqa: E402

INF = np.inf

# 1. Hungarian vs mutual
cost = np.array([[0.20, 0.30],
                 [0.25, 0.60]])
r, c = linear_sum_assignment(cost)
assert set(zip(r, c)) == {(0, 1), (1, 0)}, "Hungarian minimises the sum (0.30 + 0.25)"
pairs, rounds = mutual_best_pairs(cost)
assert set(pairs) == {(0, 0), (1, 1)}, pairs
pairs_once, _ = mutual_best_pairs(cost, iterate=False)
assert pairs_once == [(0, 0)], "without iteration only the first agreement is kept"

# 2. no agreement -> unmatched
cost = np.array([[0.20, INF],
                 [0.10, INF]])
pairs, _ = mutual_best_pairs(cost)
assert pairs == [(1, 0)], "track 0's best blob prefers track 1; track 0 stays unmatched"

# 3. ratio test
cost = np.array([[0.30, 0.32],
                 [INF, 0.20]])
# Track 0 is ambiguous (0.30 vs 0.32) -> rejected in round 1; track 1 agrees with blob 1.
assert mutual_best_pairs(cost, ratio=0.8, iterate=False)[0] == [(1, 1)]
# Once blob 1 is taken, track 0 has a single candidate left -> no longer ambiguous.
assert set(mutual_best_pairs(cost, ratio=0.8)[0]) == {(1, 1), (0, 0)}
assert set(mutual_best_pairs(cost, ratio=0.0)[0]) == {(0, 0), (1, 1)}


# 4. cue-level check with minimal track / blob stand-ins
class T:
    def __init__(self, x, y, vx, vy, area, inten, ox, oy, ar):
        self.last_real_x, self.last_real_y, self.vx, self.vy = x, y, vx, vy
        self.last_blob = B(x, y, area, inten, ox, oy, ar)
        self._det_history = [self.last_blob] * 5


class B:
    def __init__(self, x, y, area, inten, ox, oy, ar):
        self.x, self.y, self.area, self.brightness = x, y, area, inten
        self.orientation_x, self.orientation_y, self.aspect_ratio = ox, oy, ar
        self.source = "detector"


A = T(100, 100, 5, 0, 30, 40, 1, 0, 3.0)        # small, dim, horizontal
Bt = T(100, 112, 5, 0, 70, 90, 0, 1, 3.0)       # large, bright, vertical
blob_like_B = B(105, 104, 70, 90, 0, 1, 3.0)     # 4 px from A's prediction, 8 px from B's
blob_like_A = B(106, 110, 30, 40, 1, 0, 3.0)     # 10 px from A's prediction, 2.2 px from B's
preds = [(105, 100, 16.0), (105, 112, 16.0)]
cm = build_cost_matrix([A, Bt], [blob_like_B, blob_like_A], preds, MutualConfig())
pairs, _ = mutual_best_pairs(cm)
assert set(pairs) == {(0, 1), (1, 0)}, (cm, pairs)
print(np.round(cm, 3))
print("PASS: mutual vote vs Hungarian, no-agreement, ratio test, appearance cues")
