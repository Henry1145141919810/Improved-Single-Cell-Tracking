"""Write P3-lite config folders. Usage: make_configs.py <dataset> <label> <scales.json|first_guess> <k> <ghost 0/1> [max_gap]"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import p3lite as P
ROOT = Path(__file__).resolve().parents[1]
DS_RULES = {
    # tiny-ellipse filter off for both datasets: the ellipse fit needs >= 5 contour points, so with it on, blobs of
    # 1-4 px are always rejected (the plan's NUDT minimum blob area of 1-2 px is only reachable with it off)
    "nudt": dict(det_overrides={"enable_tiny_boundary_ellipse_filter": False}, min_area=2),
    "isbi": dict(det_overrides={"enable_tiny_boundary_ellipse_filter": False}, min_area=None),
}
def make(ds, label, scales, k, ghost, max_gap=None):
    kw = dict(DS_RULES[ds])
    if max_gap is not None:
        kw["stitch_extra"] = {"max_gap": int(max_gap)}
    d = ROOT / "configs" / ds / label
    P.write(d, scales, k, ghost, **kw)
    return d
if __name__ == "__main__":
    ds, label, src, k, ghost = sys.argv[1:6]
    mg = int(sys.argv[6]) if len(sys.argv) > 6 else None
    if src == "first_guess":
        scales = json.loads((ROOT / "results" / "prepare_data.json").read_text())[ds]["first_guess"]
    else:
        scales = json.loads(Path(src).read_text())
    scales = {k_: scales[k_] for k_ in ("A0", "L", "B0", "v0", "v0_p95")}
    d = make(ds, label, scales, float(k), ghost == "1", mg)
    sp = json.loads((d / "port_spec.json").read_text())
    det = json.loads((d / "detector.json").read_text())["detector"]
    print(d, json.dumps(sp["provenance"]), {f: det[f] for f in P.DET_AREA + P.DET_INT if f in det})
