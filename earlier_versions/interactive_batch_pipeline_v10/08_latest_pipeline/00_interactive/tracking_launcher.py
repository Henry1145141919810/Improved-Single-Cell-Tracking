"""Run the current tracker with UI-selected paths without editing its source file."""

from __future__ import annotations

import argparse
import csv
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys


IMAGE_SUFFIXES = {".jpg", ".jpeg"}
TRACKER_PREFIX = "160_degrees_WithSC"


def natural_key(path: Path) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def list_jpegs(folder: Path) -> list[Path]:
    return sorted(
        (path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=natural_key,
    )


def prepare_compatible_source(source: Path, output_dir: Path) -> Path:
    """Make a hard-linked view with the prefix expected by the current tracker."""
    frames = list_jpegs(source)
    if not frames:
        raise RuntimeError(f"No JPEG frames found in {source}")

    expected = re.compile(rf"^{re.escape(TRACKER_PREFIX)}\d+$")
    if all(expected.fullmatch(path.stem) and path.suffix.lower() == ".jpg" for path in frames):
        return source

    staging = output_dir / "_tracker_input"
    staging.mkdir(parents=True, exist_ok=False)
    for index, source_path in enumerate(frames):
        target = staging / f"{TRACKER_PREFIX}{index}.jpg"
        try:
            os.link(source_path, target)
        except OSError:
            shutil.copy2(source_path, target)
    print(
        f"Prepared {len(frames)} tracker-compatible frame names in {staging}",
        flush=True,
    )
    return staging


def load_tracker(path: Path):
    pipeline_root = path.resolve().parents[1]
    for dependency_dir in (
        pipeline_root / "02_detection",
        pipeline_root / "03_linking",
    ):
        dependency_text = str(dependency_dir)
        if dependency_text not in sys.path:
            sys.path.insert(0, dependency_text)
    # Preload the packaged copies before the legacy tracker inserts its original
    # workstation paths. This guarantees that an extracted code bundle is
    # self-contained and does not accidentally import a different local release.
    for module_name in (
        "detection_library",
        "overlap_mask_match_v70",
        "unified_local_detection_plan_v59",
        "roi_wall_acceptance_v59",
        "seed_local_detection_v70",
    ):
        sys.modules.pop(module_name, None)
        importlib.import_module(module_name)
    spec = importlib.util.spec_from_file_location("interactive_current_tracker", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load tracker: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracker", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--roi-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--detector-config", type=Path, required=True)
    parser.add_argument("--seed-min-area", type=float, required=True)
    parser.add_argument("--contrast-factor", type=float, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for required in (args.tracker, args.detector_config):
        if not required.is_file():
            raise FileNotFoundError(required)
    for required in (args.source, args.roi_dir):
        if not required.is_dir():
            raise NotADirectoryError(required)
    for name in ("roi_mask.png", "wall_mask.png"):
        if not (args.roi_dir / name).is_file():
            raise FileNotFoundError(args.roi_dir / name)

    payload = json.loads(args.detector_config.read_text(encoding="utf-8"))
    if "detector" not in payload or not isinstance(payload["detector"], dict):
        raise ValueError("Detector configuration must contain a 'detector' object")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    config_target = (
        args.runtime_root
        / "08_latest_pipeline"
        / "02_detection"
        / "detection_ui_config.json"
    )
    config_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.detector_config, config_target)

    compatible_source = prepare_compatible_source(args.source, args.output_dir)
    tracker = load_tracker(args.tracker)
    tracker.ROOT = args.runtime_root
    tracker.SOURCE = compatible_source
    tracker.ROI_DIR = args.roi_dir
    tracker.OUTPUT_DIR = args.output_dir
    tracker.MIN_SEED_AREA = float(args.seed_min_area)
    tracker.CONTRAST_FACTOR = float(args.contrast_factor)

    print("Interactive tracking launch", flush=True)
    print(f"tracker_code={args.tracker.resolve()}", flush=True)
    print(
        f"detector_code={Path(sys.modules['detection_library'].__file__).resolve()}",
        flush=True,
    )
    print(f"source={compatible_source}", flush=True)
    print(f"roi_dir={args.roi_dir}", flush=True)
    print(f"output_dir={args.output_dir}", flush=True)
    print(f"seed_min_area={tracker.MIN_SEED_AREA}", flush=True)
    print(f"contrast_factor={tracker.CONTRAST_FACTOR}", flush=True)
    try:
        tracker.run_accurate_tracking()
    except KeyError as error:
        # The current tracker sorts an empty DataFrame by "frame" when a very
        # short run produces no track with at least three points. Keep the
        # production source untouched and export explicit empty tables here.
        if error.args != ("frame",) or (args.output_dir / "all_track_points.csv").exists():
            raise
        point_columns = [
            "frame",
            "track_id",
            "x",
            "y",
            "local_detection_area",
            "local_detection_median_intensity",
            "match_stage",
            "match_cost",
            "point_type",
        ]
        stats_columns = [
            "track_id",
            "points",
            "start_frame",
            "end_frame",
            "duration_frames",
            "coverage_pct",
        ]
        for name, columns in (
            ("all_track_points.csv", point_columns),
            ("track_statistics.csv", stats_columns),
        ):
            with (args.output_dir / name).open("w", newline="", encoding="utf-8-sig") as handle:
                csv.writer(handle).writerow(columns)
        print("No track reached three points; wrote empty result tables.", flush=True)
    print("Tracking completed successfully.", flush=True)


if __name__ == "__main__":
    main()
