"""A3 P3-lite config writer: rescale only settings that are config fields, from the home scales to a dataset's scales.

Scale factors (home = t2_final full run: A0 38.0, L 6.1644, B0 26.0, v0 6.4848, v0_p95 14.3714):
  r_A = A0 / A0_home                                  area fields
  r_D = max(L / L_home, v0_p95 / v0_p95_home)         distance fields (body size or 95th-percentile step, larger)
  r_I = k * B0 / B0_home                              intensity fields (tracker's doubled grey units), k = grid knob
Everything else (frame counts, ratios, weights, function-local constants) keeps its home value.
"""
import copy
import json
import math
from pathlib import Path

HOME = {"A0": 38.0, "L": 6.164414002968976, "B0": 26.0, "v0": 6.484758532867163, "v0_p95": 14.371449570406561}
ROOT = Path(__file__).resolve().parents[1]
HOME_DETECTOR = ROOT / "code" / "data" / "detection_ui_config.json"

DET_AREA = ["candidate_min_area", "post_median_min_area", "tiny_max_area", "large_min_area", "split_min_area",
            "strict_min_area", "relaxed_min_area", "fallback_min_raw_area"]
DET_INT = ["candidate_intensity", "post_median_min_median_intensity", "tiny_min_median_intensity",
           "large_min_median_intensity", "strict_intensity", "relaxed_min_top10_median"]
DET_INT_FIELDS = {"candidate_intensity"}   # stored as int
TRK_AREA = ["min_seed_area", "split_area", "rs_piece_min_area", "bk_unused_min_area", "bk_dup_area"]
TRK_DIST = ["max_step_dist", "seed_iso_px", "newseed_radius", "search_base_radius", "dual_contact_px", "merge_r_cap"]
GHOST_AREA = ["area_max", "mr_small_area"]
GHOST_INT = ["dark_level", "near_level", "mr_dim_bright"]
STITCH_DIST = ["base_radius", "max_radius", "max_radius_wall", "flex_max_step_px", "flex_same_worm_px"]
REV_DIST = ["start_px", "claim_px", "jump_px"]
REV_INT = ["fade_floor"]

# home values of t2_final (resolved config of the 11/28 full run); asserted against the live code in test_p3lite.py
HOME_TRK = {"min_seed_area": 20, "split_area": 95.0, "rs_piece_min_area": 10, "bk_unused_min_area": 8.0, "bk_dup_area": 120.0,
            "max_step_dist": 35.0, "seed_iso_px": 12.0, "newseed_radius": 30.0, "search_base_radius": 20.0,
            "dual_contact_px": 30.0, "merge_r_cap": 30.0}
HOME_GHOST = {"area_max": 60.0, "mr_small_area": 15.0, "dark_level": 8.0, "near_level": 10.0, "mr_dim_bright": 12.0}
HOME_STITCH = {"base_radius": 20.0, "max_radius": 30.0, "max_radius_wall": 60.0, "flex_max_step_px": 24.0,
               "flex_same_worm_px": 8.0}
HOME_REV = {"start_px": 5.0, "claim_px": 5.0, "jump_px": 20.0, "fade_floor": 6.0}
HOME_OUT_MIN_REAL = 5
DET_DEFAULT_EXTRA = {"fallback_min_raw_area": 40}


def factors(scales, k):
    r_A = scales["A0"] / HOME["A0"]
    r_D = max(scales["L"] / HOME["L"], scales["v0_p95"] / HOME["v0_p95"])
    r_I = k * scales["B0"] / HOME["B0"]
    return r_A, r_D, r_I


def _num(home, f, as_int):
    v = home * f
    return max(1, int(round(v))) if as_int else float(v)


def build(scales, k, ghost, det_overrides=None, stitch_extra=None, min_area=None):
    """Return (detector_json_dict, port_spec_dict)."""
    r_A, r_D, r_I = factors(scales, k)
    det_json = json.loads(HOME_DETECTOR.read_text())
    det = det_json["detector"]
    for f in DET_AREA:
        home = det.get(f, DET_DEFAULT_EXTRA.get(f))
        det[f] = _num(home, r_A, True)
    for f in DET_INT:
        det[f] = _num(det[f], r_I, True) if isinstance(det[f], int) else round(det[f] * r_I, 4)
    if min_area is not None:
        det["candidate_min_area"] = det["post_median_min_area"] = int(min_area)
    for kk, vv in (det_overrides or {}).items():
        if kk not in det and kk not in DET_DEFAULT_EXTRA:
            raise KeyError(kk)
        det[kk] = vv
    cfg = {}
    for f in TRK_AREA:
        cfg[f] = _num(HOME_TRK[f], r_A, isinstance(HOME_TRK[f], int))
    for f in TRK_DIST:
        cfg[f] = _num(HOME_TRK[f], r_D, False)
    gh = {f: _num(HOME_GHOST[f], r_A, False) for f in GHOST_AREA}
    gh.update({f: round(HOME_GHOST[f] * r_I, 4) for f in GHOST_INT})
    st = {f: _num(HOME_STITCH[f], r_D, False) for f in STITCH_DIST}
    st.update(stitch_extra or {})
    rv = {f: _num(HOME_REV[f], r_D, False) for f in REV_DIST}
    rv.update({f: round(HOME_REV[f] * r_I, 4) for f in REV_INT})
    spec = {"base": "t2_final", "ghost": bool(ghost), "cfg": cfg, "ghost_cfg": gh, "stitch_cfg": st, "rev_cfg": rv,
            "spec": {"out_min_real": HOME_OUT_MIN_REAL},
            "frozen_scale": {"L": float(scales["L"]), "v0": float(scales["v0"])},
            "provenance": {"scales": scales, "k": k, "r_A": r_A, "r_D": r_D, "r_I": r_I}}
    return det_json, spec


def write(out_dir, scales, k, ghost, **kw):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    det_json, spec = build(scales, k, ghost, **kw)
    (out_dir / "detector.json").write_text(json.dumps(det_json, indent=1), encoding="utf-8")
    (out_dir / "port_spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    return out_dir / "detector.json", out_dir / "port_spec.json"
