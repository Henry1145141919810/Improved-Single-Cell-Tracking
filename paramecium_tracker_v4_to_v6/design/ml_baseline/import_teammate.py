"""Import a teammate's per-point table (Fiji/TrackMate spots export or V1 output) and run gate M (plan section 5).

python import_teammate.py <name> <file.csv> [--frame-col FRAME --x-col POSITION_X --y-col POSITION_Y --track-id-col TRACK_ID]
Writes design/local_runs/ml/<name>/all_track_points.csv.gz and gate_M.json; scoring is then
  python design/analysis/score_arms.py <name>=design/local_runs/ml/<name>@<tol> --match
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from common import REC, T, write_record  # noqa: E402
from score_arms import REF, load, match_to_ref, structure  # noqa: E402

CANDIDATES = {"frame": ["FRAME", "frame", "Frame", "t", "T"], "x": ["POSITION_X", "x", "X"],
              "y": ["POSITION_Y", "y", "Y"], "track_id": ["TRACK_ID", "track_id", "Track ID", "track"]}


def pick(cols, key, override):
    if override:
        return override
    for c in CANDIDATES[key]:
        if c in cols:
            return c
    raise SystemExit(f"no column for {key} among {list(cols)}; pass --{key.replace('_', '-')}-col")


def main():
    name, path = sys.argv[1], Path(sys.argv[2])
    opt = lambda f: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else None  # noqa: E731
    raw = pd.read_csv(path, low_memory=False)
    cols = {k: pick(raw.columns, k, opt(f"--{k.replace('_', '-')}-col")) for k in CANDIDATES}
    d = raw[[cols["frame"], cols["x"], cols["y"], cols["track_id"]]].copy()
    d.columns = ["frame", "x", "y", "track_id"]
    for c in ("frame", "x", "y"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["track_id"] = pd.to_numeric(d.track_id, errors="coerce")
    unit_rows = int(d[["frame", "x", "y"]].isna().any(axis=1).sum())
    d = d.dropna(subset=["frame", "x", "y"])
    d["frame"] = d.frame.round().astype(int)
    d["point_type"] = "local_detection"
    out = REC / name
    write_record(name, d[["frame", "track_id", "x", "y", "point_type"]], {"source": str(path), "columns": cols}, {},
                 [f"rows {len(d)} (dropped {unit_rows} header/unit rows); frames {d.frame.min()}..{d.frame.max()}; "
                  f"blank track ids {int(d.track_id.isna().sum())}"])
    pts = load(out)
    ref = load(REF)
    st = structure(pts)
    m = match_to_ref(pts, ref)
    r0, rm, rp = m["shift+0"]["recall4"], m["shift-1"]["recall4"], m["shift+1"]["recall4"]
    checks = {
        "frame_range_ok": bool(d.frame.min() >= 0 and d.frame.max() <= T - 1),
        "x_range": [float(d.x.min()), float(d.x.max())], "y_range": [float(d.y.min()), float(d.y.max())],
        "recall4_shift_-1_0_+1": [rm, r0, rp],
        "shift0_peak_by_0.15": bool(r0 - max(rm, rp) >= 0.15),
        "median_dx": m["median_dx"], "median_dy": m["median_dy"],
        "median_offset_ok": bool(abs(m["median_dx"]) < 2 and abs(m["median_dy"]) < 2),
        "headline_tolerance_px": 4.0 if m["median_offset"] <= 2 else 6.0,
        "structure_ge6": st,
        "note": "compare structure_ge6 with the teammate's own summary (must agree to rounding)",
    }
    checks["PASS"] = checks["frame_range_ok"] and checks["shift0_peak_by_0.15"] and checks["median_offset_ok"]
    if not checks["PASS"]:
        checks["hint"] = "check 0/1-based frames, alphabetical frame order, crop origin, um calibration, x/y swap"
    (out / "gate_M.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
