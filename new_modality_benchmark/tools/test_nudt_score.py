import re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import nudt_score as ns

root = Path(__file__).resolve().parents[1]
data = root / "data" / "nudt"
roc = (root / "data" / "dtum_ref" / "roc.txt").read_text()
pub = {}
for blk in re.finditer(r"Seq(\d+)results:\n(Th_Seg = 0\.000000e\+00:\tPD:\[(\d+)/(\d+), [^\]]+\]\tFA:\[(\d+), ([^\]]+)\])", roc):
    pub[int(blk.group(1))] = (int(blk.group(3)), int(blk.group(4)), int(blk.group(5)))
assert len(pub) == 20, len(pub)
bad = 0
for s in ns.TEST_ALL:
    f_ = t_ = g_ = 0
    for i in range(1, 101):
        gt = ns.load_gt(data, s, i)
        a, b, c = ns.shooting_rules(np.ones(gt.shape, np.float32), gt, 0.0)
        f_ += a; t_ += b; g_ += c
    ok = (t_, g_, f_) == pub[s]
    bad += not ok
    print(s, (t_, g_, f_), pub[s], "OK" if ok else "MISMATCH")
for kind in ("masks_centroid", "masks"):
    f_ = t_ = g_ = 0
    for s in ns.TEST_ALL:
        for i in range(1, 101):
            gt = ns.load_gt(data, s, i)
            pr = (np.array(ns.Image.open(data / f"Sequence{s}" / kind / f"{i:05d}.png")) > 0).astype(np.float32)
            a, b, c = ns.shooting_rules(pr, gt, 0.5)
            f_ += a; t_ += b; g_ += c
    print("GT as output:", kind, "Pd", 100 * t_ / g_, "false px", f_, "Fa x1e5", 1e5 * f_ / 132309100)
print("threshold-0 mismatches:", bad)
