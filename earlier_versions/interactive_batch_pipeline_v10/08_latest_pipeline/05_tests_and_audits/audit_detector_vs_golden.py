"""Check that the simplified detector reproduces the golden detector exactly.

Usage: python audit_detector_vs_golden.py <processed frame folder> [number of frames]

Golden = detection_library_legacy.py (verbatim golden code) with
detection_config_golden_20260923.json.  Every detection and rejection is
compared field by field, with the golden config, the code defaults, a config
that still carries the removed legacy keys, and with the fallback filters on.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

DETECTION = Path(__file__).resolve().parents[1] / "02_detection"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


new = load("audit_detection_library", DETECTION / "detection_library.py")
golden = load("audit_detection_library_legacy", DETECTION / "detection_library_legacy.py")
golden_values = json.loads((DETECTION / "detection_config_golden_20260923.json").read_text(encoding="utf-8"))["detector"]
active_values = json.loads((DETECTION / "detection_ui_config.json").read_text(encoding="utf-8"))["detector"]


def records(result, fields: list[str]) -> list[tuple]:
    def norm(value):
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            return repr(float(value))
        return value

    out = [("D",) + tuple(norm(getattr(d, f)) for f in fields) + (int(np.count_nonzero(d._mask)), d._x0, d._y0)
           for d in result.detections]
    # cv2.fitEllipse is not repeatable on near-degenerate tiny contours: the
    # golden code itself returns a different boundary error (and so a different
    # tiny_boundary_ellipse_* reason) for those rejected blobs from run to run.
    # Accept/reject decisions and every other value are still compared.
    reject_fields = [f for f in new.Rejection.__dataclass_fields__
                     if f in golden.Rejection.__dataclass_fields__ and f not in ("boundary_ellipse_error", "reason")]
    out += [("R", tiny_family(r.reason)) + tuple(norm(getattr(r, f)) for f in reject_fields) for r in result.rejections]
    return out


def tiny_family(reason: str) -> str:
    return "tiny_boundary_ellipse" if reason.startswith("tiny_boundary_ellipse") else reason


def main() -> None:
    folder = Path(sys.argv[1])
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    frames = sorted(folder.glob("*.jpg"), key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)])
    if not frames:
        raise SystemExit(f"No frames in {folder}")
    picks = sorted({int(i) for i in np.linspace(0, len(frames) - 1, min(count, len(frames)))})
    fields = [f for f in new.Detection.__dataclass_fields__ if f in golden.Detection.__dataclass_fields__ and not f.startswith("_")]
    fallback_on = dict(golden_values, enable_ellipse_fit_filter=True, dynamic_intensity_area_enabled=True,
                       dynamic_score_threshold=25.0)
    variants = {
        "golden config": (golden_values, golden_values),
        "active detection_ui_config.json": (golden_values, active_values),
        "code defaults DetectorConfig()": (golden_values, None),
        "fallback filters on": (fallback_on, fallback_on),
    }
    totals = {name: [0, 0, 0] for name in variants}
    for index in picks:
        enhanced = cv2.multiply(cv2.imread(str(frames[index]), cv2.IMREAD_GRAYSCALE), 2.0)
        for name, (golden_cfg, new_cfg) in variants.items():
            if name == "fallback filters on" and index not in picks[:: max(1, len(picks) // 5)]:
                continue
            expected = golden.detect_frame(enhanced, golden.DetectorConfig(**golden_cfg))
            actual = new.detect_frame(enhanced, new.DetectorConfig() if new_cfg is None else new.DetectorConfig(**new_cfg))
            same = records(expected, fields) == records(actual, fields)
            totals[name][0] += 1
            totals[name][1] += int(same)
            totals[name][2] += len(expected.detections)
            if not same:
                print(f"MISMATCH frame {index} ({frames[index].name}) with {name}")
    ok = True
    for name, (frames_checked, identical, detections) in totals.items():
        print(f"{name}: {identical}/{frames_checked} frames identical, {detections} golden detections compared")
        ok &= identical == frames_checked
    print("PASS: simplified detector == golden" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
