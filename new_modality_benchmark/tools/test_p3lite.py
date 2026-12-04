"""A3 round-trip: home scales reproduce the home detector JSON and the t2_final config fields exactly."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import p3lite as P
ref = json.loads((P.ROOT / "runs/home/W1_ref/t2_final/config_resolved.json").read_text(encoding="utf-8"))["spec"]
bad = 0
for d, key in ((P.HOME_TRK, "cfg"), (P.HOME_GHOST, "ghost_cfg"), (P.HOME_STITCH, "stitch_cfg"), (P.HOME_REV, "rev_cfg")):
    for f, v in d.items():
        if ref[key][f] != v:
            bad += 1; print("home value differs", key, f, ref[key][f], v)
if ref.get("out_min_real") != P.HOME_OUT_MIN_REAL:
    bad += 1; print("out_min_real differs")
det, spec = P.build(P.HOME, 1.0, True)
home_det = json.loads(P.HOME_DETECTOR.read_text())
for f, v in home_det["detector"].items():
    if det["detector"][f] != v or type(det["detector"][f]) is not type(v):
        bad += 1; print("detector differs", f, v, det["detector"][f])
extra = set(det["detector"]) - set(home_det["detector"])
print("extra detector keys (dataclass defaults):", {k: det["detector"][k] for k in extra})
for key, d in (("cfg", P.HOME_TRK), ("ghost_cfg", P.HOME_GHOST), ("stitch_cfg", P.HOME_STITCH), ("rev_cfg", P.HOME_REV)):
    for f, v in d.items():
        if spec[key][f] != v or type(spec[key][f]) is not type(v):
            bad += 1; print("spec differs", key, f, v, spec[key][f])
print("factors at home:", P.factors(P.HOME, 1.0))
print("ROUND TRIP", "PASS" if bad == 0 else f"FAIL ({bad})")
