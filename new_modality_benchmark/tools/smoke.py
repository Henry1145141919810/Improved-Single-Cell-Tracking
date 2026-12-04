"""A7 smoke tests: blank sequence and one synthetic moving spot, through the port runner."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import adapter as A
import run_batch as RB
ROOT = Path(__file__).resolve().parents[1]
cfg = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs" / "nudt" / "calib"
c = json.loads((ROOT / "results" / "prepare_data.json").read_text())["nudt"]["c"]
rng = np.random.default_rng(0)
H, W, n = 128, 160, 100
blank = np.full((n, H, W), 50, np.uint8)
yy, xx = np.mgrid[:H, :W]
spot = np.empty((n, H, W), np.uint8)
truth = []
for t in range(n):
    x, y = 30 + 0.9 * t, 30 + 0.6 * t
    truth.append((t, x, y))
    im = 50 + rng.normal(0, 1.0, (H, W)) + 30 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.2 ** 2))
    spot[t] = np.clip(np.rint(im), 0, 255).astype(np.uint8)
d = ROOT / "data" / "adapted" / "smoke"
A.adapt(blank, d / "blank", "blank", "temporal", c)
A.adapt(spot, d / "spot", "spot", "temporal", c)
s = RB.run_batch([d / "blank", d / "spot"], cfg, ROOT / "runs" / "smoke", workers=2, timeout_s=600)
print(json.dumps({k: v for k, v in s.items() if k != "runs"}), [(r["seq"], r["exit"], r["ok"], r["seconds"]) for r in s["runs"]])
for r in s["runs"]:
    if not r["ok"]:
        print(r["log_tail"])
b = pd.read_csv(ROOT / "runs/smoke/blank/port/all_track_points.csv")
p = pd.read_csv(ROOT / "runs/smoke/spot/port/all_track_points.csv")
p = p[p.point_type == "local_detection"] if len(p) else p
tr = pd.DataFrame(truth, columns=["frame", "tx", "ty"])
m = p.merge(tr, on="frame")
err = np.hypot(m.x - m.tx, m.y - m.ty)
print("blank points:", len(b), "| spot: tracks", p.track_id.nunique() if len(p) else 0, "frames covered", m.frame.nunique(),
      "max err %.2f" % (err.max() if len(err) else float("nan")))
ok = len(b) == 0 and (p.track_id.nunique() if len(p) else 0) == 1 and m.frame.nunique() >= 90 and err.max() < 1.0
print("SMOKE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
