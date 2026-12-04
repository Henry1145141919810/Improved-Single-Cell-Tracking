"""Jupyter widget interface for chunk-only preprocessing, ROI, preview, and tracking."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, fields
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback
from typing import Any, Callable
import uuid

import cv2
import ipywidgets as widgets
import numpy as np
import pandas as pd
from IPython.display import clear_output, display


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_ROOT = PROJECT_ROOT / "08_latest_pipeline"
CORE_PATH = PROJECT_ROOT / "02_dependencies" / "preprocessing_core" / "chunk_plus_diff_latest.py"
DETECTOR_PATH = PIPELINE_ROOT / "02_detection" / "detection_library.py"
ACTIVE_CONFIG_PATH = PIPELINE_ROOT / "02_detection" / "detection_ui_config.json"
GOLDEN_CONFIG_PATH = PIPELINE_ROOT / "02_detection" / "detection_config_golden_20260923.json"
ROI_TOOL_PATH = PIPELINE_ROOT / "01_roi" / "draw_roi_mask_v55.py"
TRACKER_PATH = PIPELINE_ROOT / "03_linking" / "run_accurate_tracking_160_withsc.py"
LAUNCHER_PATH = Path(__file__).resolve().parent / "tracking_launcher.py"
BATCH_RUNNER_PATH = Path(__file__).resolve().parent / "batch_runner.py"
STATE_ANALYSIS_PATH = Path(__file__).resolve().parent / "state_analysis.py"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Portable starting locations are derived from the extracted package. These are
# only defaults: Browse keeps any absolute input or output folder selected by the user.
PRESET_15FPS_RAW_DIR = PROJECT_ROOT / "03_source_data" / "raw_frames"
PRESET_15FPS_PROCESSED_DIR = PROJECT_ROOT / "03_source_data" / "processed_frames"
PRESET_15FPS_RUN_PARENT = PROJECT_ROOT / "06_new_runs"
PRESET_15FPS_ROI_DIR = (
    PROJECT_ROOT / "03_source_data" / "manual_roi_15fps_160_with_shortcut"
)
DEFAULT_RAW_DIR = PROJECT_ROOT / "03_source_data" / "raw_frames"
DEFAULT_RUN_PARENT = PROJECT_ROOT / "06_new_runs" / "interactive_pipeline"

MAIN_INTENSITY_FIELDS = {
    "candidate_intensity": "Detection intensity ≥ (0-255)",
    "post_median_min_median_intensity": "Min blob median intensity",
    "tiny_min_median_intensity": "Tiny blob min median intensity",
    "large_min_median_intensity": "Large blob min median intensity",
}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


CORE = _load_module("interactive_chunk_core", CORE_PATH)
DETECTOR = _load_module("interactive_detection_library", DETECTOR_PATH)
BATCH = _load_module("interactive_batch_runner", BATCH_RUNNER_PATH)
STATES = _load_module("interactive_state_analysis", STATE_ANALYSIS_PATH)


def natural_key(path: Path) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def list_images(folder: str | Path) -> list[Path]:
    path = Path(folder).expanduser()
    if not path.is_dir():
        return []
    return sorted(
        (item for item in path.iterdir() if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES),
        key=natural_key,
    )


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def safe_folder_name(value: str) -> str:
    """Return a short Windows-safe folder component for a dataset name."""
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", value.strip()).strip("._-")
    return cleaned[:80] or "dataset"


def new_task_run_dir(parent: str | Path, dataset_name: str) -> Path:
    """Allocate a unique, empty run folder without reusing earlier outputs."""
    root = Path(parent).expanduser().resolve()
    stem = f"{safe_folder_name(dataset_name)}_{timestamp()}"
    candidate = root / stem
    suffix = 2
    while candidate.exists():
        candidate = root / f"{stem}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def load_detector_payload(path: str | Path = ACTIVE_CONFIG_PATH) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    detector_values = payload.get("detector", payload)
    if not isinstance(detector_values, dict):
        raise ValueError("Detector config is not a JSON object")
    valid_names = {field.name for field in fields(DETECTOR.DetectorConfig)}
    defaults = DETECTOR.config_record()
    defaults.update({key: value for key, value in detector_values.items() if key in valid_names})
    clean = deepcopy(payload) if "detector" in payload else {"detector": {}}
    clean["detector"] = defaults
    return clean


def transform_gray_frame(
    frame_path: str | Path,
    *,
    vert_padding: int = 0,
    horiz_padding: int = 0,
    rotation_angle: float = 0.0,
    crop_ymin: int = 0,
    crop_ymax: int = 0,
    crop_xmin: int = 0,
    crop_xmax: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply the preprocessing notebook's grayscale -> pad -> rotate -> crop transform."""
    frame_path = Path(frame_path).expanduser().resolve()
    gray = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(frame_path)

    vert_padding = int(vert_padding)
    horiz_padding = int(horiz_padding)
    if vert_padding < 0 or horiz_padding < 0:
        raise ValueError("Padding must be zero or positive")

    padded = cv2.copyMakeBorder(
        gray,
        vert_padding,
        vert_padding,
        horiz_padding,
        horiz_padding,
        cv2.BORDER_CONSTANT,
        value=0,
    )
    height, width = padded.shape[:2]
    center = (width / 2.0, height / 2.0)
    rotate_matrix = cv2.getRotationMatrix2D(
        center=center, angle=float(rotation_angle), scale=1.0
    )
    rotated = cv2.warpAffine(
        src=padded, M=rotate_matrix, dsize=(width, height)
    )

    resolved_xmax = width if int(crop_xmax) <= 0 else int(crop_xmax)
    resolved_ymax = height if int(crop_ymax) <= 0 else int(crop_ymax)
    resolved_xmin = int(crop_xmin)
    resolved_ymin = int(crop_ymin)
    if not (0 <= resolved_xmin < resolved_xmax <= width):
        raise ValueError(
            f"Crop X must satisfy 0 <= xmin < xmax <= {width}; "
            f"received {resolved_xmin}, {resolved_xmax}"
        )
    if not (0 <= resolved_ymin < resolved_ymax <= height):
        raise ValueError(
            f"Crop Y must satisfy 0 <= ymin < ymax <= {height}; "
            f"received {resolved_ymin}, {resolved_ymax}"
        )

    cropped = rotated[resolved_ymin:resolved_ymax, resolved_xmin:resolved_xmax]
    geometry = {
        "source_test_image": str(frame_path),
        "vert_padding": vert_padding,
        "horiz_padding": horiz_padding,
        "width": width,
        "height": height,
        "rotation_angle": float(rotation_angle),
        "rotate_matrix": rotate_matrix.tolist(),
        "crop_ymin": resolved_ymin,
        "crop_ymax": resolved_ymax,
        "crop_xmin": resolved_xmin,
        "crop_xmax": resolved_xmax,
        "output_height": int(cropped.shape[0]),
        "output_width": int(cropped.shape[1]),
        "color_mode": "grayscale",
        "operation_order": "grayscale->pad->rotate->crop",
    }
    return cropped, geometry


def render_geometry_preview(
    frame_path: str | Path,
    *,
    preview_max_width: int = 1600,
    **geometry_values: Any,
) -> tuple[bytes, dict[str, Any]]:
    transformed, geometry = transform_gray_frame(frame_path, **geometry_values)
    shown = transformed
    if preview_max_width > 0 and shown.shape[1] > preview_max_width:
        scale = preview_max_width / shown.shape[1]
        shown = cv2.resize(
            shown,
            (preview_max_width, max(1, int(round(shown.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, encoded = cv2.imencode(".png", shown)
    if not ok:
        raise RuntimeError("Could not encode rotation/crop preview")
    return encoded.tobytes(), geometry


def prepare_geometry_frames(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    frame_count: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    **geometry_values: Any,
) -> dict[str, Any]:
    """Convert every selected frame to grayscale, then pad, rotate, and crop it."""
    input_path = Path(input_dir).expanduser().resolve()
    output_path = Path(output_dir).expanduser().resolve()
    paths = list_images(input_path)
    if frame_count is not None and int(frame_count) > 0:
        paths = paths[: int(frame_count)]
    if len(paths) < 2:
        raise RuntimeError(f"Need at least two input frames in {input_path}")
    if output_path.exists() and any(output_path.iterdir()):
        raise FileExistsError(f"Transform output folder is not empty: {output_path}")
    output_path.mkdir(parents=True, exist_ok=True)

    first_geometry: dict[str, Any] | None = None
    expected_shape: tuple[int, int] | None = None
    for index, frame_path in enumerate(paths):
        transformed, geometry = transform_gray_frame(frame_path, **geometry_values)
        if expected_shape is None:
            expected_shape = transformed.shape
            first_geometry = geometry
        elif transformed.shape != expected_shape:
            raise ValueError(
                f"Frame {frame_path.name} produced shape {transformed.shape}; "
                f"expected {expected_shape}"
            )
        target = output_path / frame_path.name
        if not cv2.imwrite(str(target), transformed):
            raise RuntimeError(f"Could not save transformed frame: {target}")
        if progress is not None:
            progress(index + 1, len(paths))

    assert first_geometry is not None
    first_geometry["input_dir"] = str(input_path)
    first_geometry["output_dir"] = str(output_path)
    first_geometry["frame_count"] = len(paths)
    (output_path / "geom.json").write_text(
        json.dumps(first_geometry, indent=2), encoding="utf-8"
    )
    return first_geometry


def process_chunk_only(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    filename_base: str = "160_degrees_WithSC",
    frame_count: int | None = None,
    chunk_size: int = 50,
    sample_size: int = 12,
    intensity_threshold: float = 2,
    max_avg_bad_count: float = 0.1,
    max_p95_bad_count: float = 1,
    min_chunk_size: int = 10,
    random_seed: int = 0,
    roi_dir: str | Path | None = None,
    roi_only: bool = False,
    crop_to_roi_bounds: bool = True,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run plain chunk subtraction, optionally computing only inside the ROI."""
    input_path = Path(input_dir).expanduser().resolve()
    output_path = Path(output_dir).expanduser().resolve()
    paths = list_images(input_path)
    if frame_count is not None and int(frame_count) > 0:
        paths = paths[: int(frame_count)]
    if len(paths) < 2:
        raise RuntimeError(f"Need at least two input frames in {input_path}")
    if not filename_base or any(char in filename_base for char in '<>:"/\\|?*'):
        raise ValueError("Filename base is empty or contains a Windows-invalid character")
    if output_path.exists() and any(output_path.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {output_path}")
    output_path.mkdir(parents=True, exist_ok=True)

    first = CORE.read_gray(paths[0])
    roi_mask: np.ndarray | None = None
    roi_bounds: tuple[int, int, int, int] | None = None
    processed_roi_dir: Path | None = None
    if roi_only:
        if roi_dir is None:
            raise ValueError("roi_dir is required when roi_only=True")
        roi_path = Path(roi_dir).expanduser().resolve() / "roi_mask.png"
        roi_mask = _read_mask(roi_path, first.shape)
        if roi_mask is None:
            raise FileNotFoundError(roi_path)
        ys, xs = np.nonzero(roi_mask)
        if len(xs) == 0:
            raise ValueError(f"ROI mask is empty: {roi_path}")
        roi_bounds = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
        if crop_to_roi_bounds:
            processed_roi_dir = output_path / "_roi_cropped"
            write_cropped_roi_bundle(Path(roi_dir), processed_roi_dir, roi_bounds)

    values = {
        "CHUNK_SIZE": max(2, int(chunk_size)),
        "SAMPLE_SIZE": max(1, int(sample_size)),
        "INTENSITY_THRESHOLD": float(intensity_threshold),
        "MAX_AVG_BAD_COUNT": float(max_avg_bad_count),
        "MAX_P95_BAD_COUNT": float(max_p95_bad_count),
        "MIN_CHUNK_SIZE": max(2, int(min_chunk_size)),
        "RANDOM_SEED": int(random_seed),
    }
    old_values = {name: getattr(CORE, name) for name in values}
    for name, value in values.items():
        setattr(CORE, name, value)

    saved = 0
    subchunks = 0
    try:
        rng = np.random.default_rng(values["RANDOM_SEED"])

        def read_working(frame_path: Path) -> np.ndarray:
            image = CORE.read_gray(frame_path)
            if roi_bounds is None:
                return image
            y0, y1, x0, x1 = roi_bounds
            return image[y0:y1, x0:x1]

        def iter_backgrounds(start: int, end: int):
            sample_indices = CORE.stratified_random_indices(
                start, end, values["SAMPLE_SIZE"], rng
            )
            sample_frames = np.stack(
                [read_working(paths[int(index)]) for index in sample_indices], axis=0
            )
            background = np.median(sample_frames, axis=0).astype(np.uint8)
            diff = np.abs(sample_frames.astype(np.float32) - background.astype(np.float32))
            if roi_mask is not None and roi_bounds is not None:
                y0, y1, x0, x1 = roi_bounds
                active = roi_mask[y0:y1, x0:x1] > 0
                bad_counts = np.sum(diff[:, active] > values["INTENSITY_THRESHOLD"], axis=0)
            else:
                bad_counts = np.sum(diff > values["INTENSITY_THRESHOLD"], axis=0)
            avg_bad_count = float(np.mean(bad_counts))
            p95_bad_count = float(np.percentile(bad_counts, 95))
            stable = (
                avg_bad_count <= values["MAX_AVG_BAD_COUNT"]
                and p95_bad_count <= values["MAX_P95_BAD_COUNT"]
            )
            if stable or (end - start) <= values["MIN_CHUNK_SIZE"]:
                yield start, end, background
            else:
                middle = start + (end - start) // 2
                yield from iter_backgrounds(start, middle)
                yield from iter_backgrounds(middle, end)

        for chunk_start in range(0, len(paths), values["CHUNK_SIZE"]):
            chunk_end = min(chunk_start + values["CHUNK_SIZE"], len(paths))
            for start, end, background in iter_backgrounds(chunk_start, chunk_end):
                subchunks += 1
                for frame_index in range(start, end):
                    current = read_working(paths[frame_index])
                    working_output = CORE.chunk_subtraction(current, background)
                    if roi_mask is None or roi_bounds is None:
                        output = working_output
                    else:
                        y0, y1, x0, x1 = roi_bounds
                        active = roi_mask[y0:y1, x0:x1] > 0
                        if crop_to_roi_bounds:
                            output = np.zeros(working_output.shape, dtype=np.uint8)
                            output[active] = working_output[active]
                        else:
                            output = np.zeros(first.shape, dtype=np.uint8)
                            output_crop = output[y0:y1, x0:x1]
                            output_crop[active] = working_output[active]
                    CORE.save_gray(output, output_path / f"{filename_base}{frame_index}.jpg")
                    saved += 1
                    if progress is not None:
                        progress(saved, len(paths))
    finally:
        for name, value in old_values.items():
            setattr(CORE, name, value)

    summary = {
        "input_dir": str(input_path),
        "output_dir": str(output_path),
        "frame_count": len(paths),
        "filename_base": filename_base,
        "final_subchunks": subchunks,
        **{name.lower(): value for name, value in values.items()},
        "operation": "max(chunk_median_background-current_frame,0)",
        "contrast_enhancement": "disabled",
        "fixed_gain": "disabled",
        "median_filter": "disabled",
        "frame_diff": "disabled_in_preprocessing",
        "roi_only": bool(roi_only),
        "crop_to_roi_bounds": bool(crop_to_roi_bounds and roi_bounds is not None),
        "roi_dir": str(Path(roi_dir).expanduser().resolve()) if roi_dir else None,
        "processed_roi_dir": str(processed_roi_dir) if processed_roi_dir else None,
        "roi_bounds_yx": list(roi_bounds) if roi_bounds else None,
    }
    (output_path / "chunk_only_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


@dataclass
class PreprocessingContext:
    """Mutable state passed between standardized preprocessing stages."""

    input_dir: Path
    geometry_output_dir: Path
    background_output_dir: Path
    roi_dir: Path | None
    frame_count: int | None
    enable_geometry: bool
    roi_only: bool
    crop_to_roi_bounds: bool
    geometry_values: dict[str, Any]
    background_values: dict[str, Any]
    progress: Callable[[str, int, int], None] | None = None
    source_dir: Path | None = None
    geometry_summary: dict[str, Any] | None = None
    background_summary: dict[str, Any] | None = None


def run_geometry_stage(context: PreprocessingContext) -> None:
    """Optional grayscale/rotate/crop stage; disabled means raw-frame passthrough."""
    if not context.enable_geometry:
        context.source_dir = context.input_dir
        context.geometry_summary = {
            "enabled": False,
            "operation": "passthrough_raw_frames",
            "input_dir": str(context.input_dir),
        }
        return
    context.geometry_summary = prepare_geometry_frames(
        context.input_dir,
        context.geometry_output_dir,
        frame_count=context.frame_count,
        progress=(
            (lambda done, total: context.progress("geometry", done, total))
            if context.progress else None
        ),
        **context.geometry_values,
    )
    context.source_dir = context.geometry_output_dir


def run_background_stage(context: PreprocessingContext) -> None:
    """Background subtraction stage using the current source and ROI settings."""
    if context.source_dir is None:
        raise RuntimeError("A source stage must run before background subtraction")
    context.background_summary = process_chunk_only(
        context.source_dir,
        context.background_output_dir,
        frame_count=context.frame_count,
        roi_dir=context.roi_dir,
        roi_only=context.roi_only,
        crop_to_roi_bounds=context.crop_to_roi_bounds,
        progress=(
            (lambda done, total: context.progress("background", done, total))
            if context.progress else None
        ),
        **context.background_values,
    )


DEFAULT_PREPROCESSING_STAGES = ("geometry", "background")
PREPROCESSING_STAGE_FUNCTIONS: dict[str, Callable[[PreprocessingContext], None]] = {
    "geometry": run_geometry_stage,
    "background": run_background_stage,
}


def run_preprocessing_pipeline(
    input_dir: str | Path,
    geometry_output_dir: str | Path,
    background_output_dir: str | Path,
    *,
    roi_dir: str | Path | None,
    frame_count: int | None,
    enable_geometry: bool,
    roi_only: bool,
    crop_to_roi_bounds: bool = True,
    geometry_values: dict[str, Any],
    background_values: dict[str, Any],
    stages: tuple[str, ...] = DEFAULT_PREPROCESSING_STAGES,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict[str, Any]:
    """Run named stages in order so stages can be inserted, removed, or reordered."""
    context = PreprocessingContext(
        input_dir=Path(input_dir).expanduser().resolve(),
        geometry_output_dir=Path(geometry_output_dir).expanduser().resolve(),
        background_output_dir=Path(background_output_dir).expanduser().resolve(),
        roi_dir=Path(roi_dir).expanduser().resolve() if roi_dir else None,
        frame_count=frame_count,
        enable_geometry=bool(enable_geometry),
        roi_only=bool(roi_only),
        crop_to_roi_bounds=bool(crop_to_roi_bounds),
        geometry_values=dict(geometry_values),
        background_values=dict(background_values),
        progress=progress,
    )
    for stage_name in stages:
        try:
            stage_function = PREPROCESSING_STAGE_FUNCTIONS[stage_name]
        except KeyError as error:
            raise ValueError(f"Unknown preprocessing stage: {stage_name}") from error
        stage_function(context)
    return {
        "stages": list(stages),
        "geometry": context.geometry_summary,
        "chunk_only": context.background_summary,
        "source_dir": str(context.source_dir) if context.source_dir else None,
    }


def _read_mask(path: Path, shape: tuple[int, int]) -> np.ndarray | None:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    if mask.shape != shape:
        raise ValueError(f"Mask shape {mask.shape} does not match frame shape {shape}: {path}")
    return mask


def write_cropped_roi_bundle(
    source_roi_dir: str | Path,
    output_roi_dir: str | Path,
    bounds: tuple[int, int, int, int],
) -> Path:
    """Crop ROI assets to bounds and translate every stored point to crop coordinates."""
    source = Path(source_roi_dir).expanduser().resolve()
    output = Path(output_roi_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Cropped ROI folder is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    y0, y1, x0, x1 = (int(value) for value in bounds)

    for name in ("roi_mask.png", "wall_mask.png", "roi_wall_overlay.png", "roi_nodes_overlay.png"):
        source_path = source / name
        if not source_path.is_file():
            continue
        image = cv2.imread(str(source_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise RuntimeError(f"Could not decode ROI asset: {source_path}")
        cropped = image[y0:y1, x0:x1]
        if not cv2.imwrite(str(output / name), cropped):
            raise RuntimeError(f"Could not save cropped ROI asset: {output / name}")

    regions_path = source / "roi_regions.json"
    if regions_path.is_file():
        regions = json.loads(regions_path.read_text(encoding="utf-8"))
        for operation in regions if isinstance(regions, list) else []:
            operation["points"] = [
                [float(point[0]) - x0, float(point[1]) - y0]
                for point in operation.get("points", [])
            ]
        (output / "roi_regions.json").write_text(
            json.dumps(regions, indent=2), encoding="utf-8"
        )

    nodes_path = source / "roi_nodes.json"
    if nodes_path.is_file():
        payload = json.loads(nodes_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            for node in payload.get("nodes", []):
                node["x"] = float(node["x"]) - x0
                node["y"] = float(node["y"]) - y0
            payload["image_shape"] = [y1 - y0, x1 - x0]
            payload["source_coordinate_offset_xy"] = [x0, y0]
        (output / "roi_nodes.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    crop_payload = {
        "source_roi_dir": str(source),
        "source_coordinate_offset_xy": [x0, y0],
        "source_bounds_yx": [y0, y1, x0, x1],
        "output_shape": [y1 - y0, x1 - x0],
    }
    (output / "roi_crop.json").write_text(
        json.dumps(crop_payload, indent=2), encoding="utf-8"
    )
    return output


def render_seed_preview(
    frame_path: str | Path,
    detector_values: dict[str, Any],
    *,
    seed_min_area: float,
    contrast_factor: float,
    roi_dir: str | Path | None = None,
) -> tuple[bytes, pd.DataFrame, dict[str, int]]:
    """Run exactly one detector frame and draw one-pixel component outlines."""
    frame_path = Path(frame_path)
    gray = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(frame_path)
    enhanced = cv2.multiply(gray, float(contrast_factor))
    config = DETECTOR.DetectorConfig(**detector_values)
    result = DETECTOR.detect_frame(enhanced, config)

    roi = wall = None
    if roi_dir:
        roi_path = Path(roi_dir)
        cropped_roi_path = frame_path.parent / "_roi_cropped"
        if (cropped_roi_path / "roi_mask.png").is_file():
            roi_path = cropped_roi_path
        if (roi_path / "roi_mask.png").is_file() and (roi_path / "wall_mask.png").is_file():
            roi = _read_mask(roi_path / "roi_mask.png", gray.shape)
            wall = _read_mask(roi_path / "wall_mask.png", gray.shape)

    kept = []
    for detection in result.detections:
        xi, yi = int(round(detection.x)), int(round(detection.y))
        inside = 0 <= yi < gray.shape[0] and 0 <= xi < gray.shape[1]
        if roi is not None and wall is not None:
            inside = inside and bool(roi[yi, xi] or wall[yi, xi])
        if inside:
            kept.append(detection)

    view = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    if roi is not None:
        contours, _ = cv2.findContours((roi > 0).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(view, contours, -1, (255, 255, 0), 1, cv2.LINE_8)

    rows: list[dict[str, Any]] = []
    for detection in kept:
        is_seed = float(detection.area) >= float(seed_min_area)
        if detection.needs_split:
            color = (0, 0, 255)  # red
            state = "needs_split"
        elif is_seed:
            color = (0, 255, 0)  # green
            state = "seed"
        else:
            color = (0, 191, 255)  # amber
            state = "detection_below_seed_area"

        local_mask = getattr(detection, "_mask", None)
        x0, y0 = int(getattr(detection, "_x0", 0)), int(getattr(detection, "_y0", 0))
        if isinstance(local_mask, np.ndarray) and local_mask.size:
            contours, _ = cv2.findContours(
                local_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            shifted = [contour + np.array([[[x0, y0]]], dtype=np.int32) for contour in contours]
            cv2.drawContours(view, shifted, -1, color, 1, cv2.LINE_8)
        else:
            cv2.circle(view, (round(detection.x), round(detection.y)), 5, color, 1, cv2.LINE_8)
        rows.append(
            {
                "state": state,
                "x": round(float(detection.x), 2),
                "y": round(float(detection.y), 2),
                "area": int(detection.area),
                "median_intensity": round(float(detection.median_intensity), 2),
                "size_class": detection.size_class,
                "route": detection.candidate_route,
            }
        )

    ok, encoded = cv2.imencode(".png", view)
    if not ok:
        raise RuntimeError("Could not encode preview")
    table = pd.DataFrame(rows)
    counts = {
        "accepted_in_roi": len(kept),
        "seed_count": sum(row["state"] == "seed" for row in rows),
        "below_seed_area": sum(row["state"] == "detection_below_seed_area" for row in rows),
        "needs_split": sum(row["state"] == "needs_split" for row in rows),
        "rejected_by_detector": len(result.rejections),
    }
    return encoded.tobytes(), table, counts


def build_selected_config(
    base_payload: dict[str, Any],
    *,
    processed_dir: str | Path,
    detector_values: dict[str, Any],
    seed_min_area: float,
    contrast_factor: float,
    roi_dir: str | Path,
    workers: int | None = None,
) -> dict[str, Any]:
    payload = deepcopy(base_payload)
    payload["input_path"] = str(processed_dir)
    payload["detector"] = dict(detector_values)
    preview = payload.setdefault("preview", {})
    preview["contrast_factor"] = contrast_factor
    if workers is not None:
        preview["workers"] = int(workers)
    payload["interactive_tracking"] = {
        "seed_min_area": seed_min_area,
        "contrast_factor": contrast_factor,
        "roi_dir": str(roi_dir),
    }
    return payload


def write_selected_config(target: Path, payload: dict[str, Any]) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        backup = target.with_name(f"{target.stem}_backup_{timestamp()}{target.suffix}")
        target.replace(backup)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def processing_roi_dir(processed_dir: str | Path, roi_dir: str | Path) -> Path:
    cropped = Path(processed_dir).expanduser().resolve() / "_roi_cropped"
    if (cropped / "roi_mask.png").is_file() and (cropped / "wall_mask.png").is_file():
        return cropped
    return Path(roi_dir).expanduser().resolve()


def load_roi_nodes(roi_dir: str | Path) -> list[dict[str, Any]]:
    """Load and validate passage nodes saved by the ROI drawing tool."""
    path = Path(roi_dir) / "roi_nodes.json"
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_nodes = payload.get("nodes", []) if isinstance(payload, dict) else []
    nodes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_nodes, start=1):
        if not isinstance(raw, dict):
            continue
        node_id = str(raw.get("id") or f"N{index}")
        if node_id in seen:
            raise ValueError(f"Duplicate passage node id: {node_id}")
        radius = float(raw.get("radius", 40.0))
        if radius <= 0:
            raise ValueError(f"Passage node {node_id} has a non-positive radius")
        nodes.append(
            {
                "id": node_id,
                "x": float(raw["x"]),
                "y": float(raw["y"]),
                "radius": radius,
            }
        )
        seen.add(node_id)
    return nodes


def compute_passage_events(
    track_points: pd.DataFrame,
    nodes: list[dict[str, Any]],
    *,
    fps: float,
    real_detections_only: bool = True,
) -> pd.DataFrame:
    """Return the first directed node-to-node passage for every track and pair."""
    if fps <= 0:
        raise ValueError("FPS must be greater than zero")
    required = {"track_id", "frame", "x", "y"}
    missing = required - set(track_points.columns)
    if missing:
        raise ValueError(f"Track points are missing columns: {sorted(missing)}")
    if len(nodes) < 2:
        raise ValueError("At least two passage nodes are required")

    points = track_points.copy()
    if real_detections_only and "point_type" in points:
        points = points[points["point_type"] == "local_detection"].copy()
    for column in ("track_id", "frame", "x", "y"):
        points[column] = pd.to_numeric(points[column], errors="coerce")
    points = points.dropna(subset=["track_id", "frame", "x", "y"])
    points = points.sort_values(["track_id", "frame"])

    events: list[dict[str, Any]] = []
    for track_id, track in points.groupby("track_id", sort=True):
        frames = track["frame"].to_numpy(dtype=float)
        xs = track["x"].to_numpy(dtype=float)
        ys = track["y"].to_numpy(dtype=float)
        entries: dict[str, np.ndarray] = {}
        for node in nodes:
            inside = (
                (xs - float(node["x"])) ** 2 + (ys - float(node["y"])) ** 2
                <= float(node["radius"]) ** 2
            )
            previous_inside = np.r_[False, inside[:-1]]
            entries[str(node["id"])] = frames[inside & ~previous_inside]

        for start_node in nodes:
            start_id = str(start_node["id"])
            if entries[start_id].size == 0:
                continue
            start_frame = float(entries[start_id][0])
            for end_node in nodes:
                end_id = str(end_node["id"])
                if end_id == start_id:
                    continue
                later = entries[end_id][entries[end_id] > start_frame]
                if later.size == 0:
                    continue
                end_frame = float(later[0])
                passage_frames = end_frame - start_frame
                events.append(
                    {
                        "start_node": start_id,
                        "end_node": end_id,
                        "track_id": int(track_id),
                        "start_frame": start_frame,
                        "end_frame": end_frame,
                        "passage_frames": passage_frames,
                        "passage_seconds": passage_frames / float(fps),
                    }
                )
    return pd.DataFrame(
        events,
        columns=[
            "start_node",
            "end_node",
            "track_id",
            "start_frame",
            "end_frame",
            "passage_frames",
            "passage_seconds",
        ],
    )


def summarize_passage_events(events: pd.DataFrame) -> pd.DataFrame:
    """Summarize directed passage events, including mean passage time."""
    columns = [
        "start_node",
        "end_node",
        "passage_count",
        "track_count",
        "mean_passage_frames",
        "median_passage_frames",
        "mean_passage_seconds",
        "median_passage_seconds",
        "std_passage_seconds",
        "min_passage_seconds",
        "max_passage_seconds",
    ]
    if events.empty:
        return pd.DataFrame(columns=columns)
    summary = (
        events.groupby(["start_node", "end_node"], as_index=False)
        .agg(
            passage_count=("track_id", "size"),
            track_count=("track_id", "nunique"),
            mean_passage_frames=("passage_frames", "mean"),
            median_passage_frames=("passage_frames", "median"),
            mean_passage_seconds=("passage_seconds", "mean"),
            median_passage_seconds=("passage_seconds", "median"),
            std_passage_seconds=("passage_seconds", "std"),
            min_passage_seconds=("passage_seconds", "min"),
            max_passage_seconds=("passage_seconds", "max"),
        )
        .sort_values(["start_node", "end_node"])
        .reset_index(drop=True)
    )
    numeric = [column for column in summary.columns if column not in {"start_node", "end_node"}]
    summary[numeric] = summary[numeric].round(4)
    return summary[columns]


def _directory_picker(initial: str) -> str | None:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen = filedialog.askdirectory(initialdir=initial or str(PROJECT_ROOT))
        root.destroy()
        return chosen or None
    except Exception:
        return None


def _browse_row(text_widget: widgets.Text, description: str) -> widgets.HBox:
    button = widgets.Button(description="Browse…", layout=widgets.Layout(width="90px"))

    def choose(_: widgets.Button) -> None:
        chosen = _directory_picker(text_widget.value)
        if chosen:
            text_widget.value = chosen

    button.on_click(choose)
    text_widget.description = description
    text_widget.style = {"description_width": "150px"}
    text_widget.layout = widgets.Layout(width="85%")
    return widgets.HBox([text_widget, button])


def _number_widget(name: str, value: Any, description: str | None = None) -> widgets.Widget:
    label = description or name
    common = {
        "description": label,
        "style": {"description_width": "220px"},
        "layout": widgets.Layout(width="470px"),
    }
    if isinstance(value, bool):
        return widgets.Checkbox(value=value, **common)
    if isinstance(value, int):
        return widgets.IntText(value=value, **common)
    if isinstance(value, float):
        return widgets.FloatText(value=value, **common)
    return widgets.Text(value=str(value), **common)


class PipelineInterface:
    def __init__(self) -> None:
        run_stamp = timestamp()
        self.run_process: subprocess.Popen | None = None
        self.track_process: subprocess.Popen | None = None
        self.batch_process: subprocess.Popen | None = None
        self.loaded_batch_id: str | None = None
        self.last_preview_signature: str | None = None
        self.frames: list[Path] = []
        self.roi_frames: list[Path] = []
        self.base_payload = load_detector_payload()

        self.raw_dir = widgets.Text(value=str(DEFAULT_RAW_DIR))
        self.roi_source_dir = widgets.Text(value=self.raw_dir.value, disabled=True)
        self.raw_dir.observe(
            lambda change: setattr(self.roi_source_dir, "value", change["new"]),
            names="value",
        )
        self.run_dir = widgets.Text(
            value=str(DEFAULT_RUN_PARENT / f"interactive_15fps_withsc_{run_stamp}")
        )
        self.geometry_dir = widgets.Text(disabled=True)
        self.processed_dir = widgets.Text()
        self.roi_dir = widgets.Text(disabled=True)
        self.tracking_dir = widgets.Text()
        self._refresh_derived_paths()
        self._initialize_preset_roi()
        self.run_dir.observe(lambda change: self._refresh_derived_paths(), names="value")

        preset_status = (
            "15 FPS WithSC preset loaded (2067 raw frames)"
            if PRESET_15FPS_RAW_DIR.is_dir()
            else "ready"
        )
        self.status = widgets.HTML(f"<b>Status:</b> {preset_status}")
        self.tabs = widgets.Tab()
        self.tabs.children = [
            self._build_chunk_tab(),
            self._build_roi_tab(),
            self._build_detection_tab(),
            self._build_tracking_tab(),
            self._build_batch_tab(),
        ]
        for index, title in enumerate(("1 · Transform + chunk", "2 · ROI", "3 · Detection seed", "4 · Tracking", "5 · Batch queue")):
            self.tabs.set_title(index, title)

        self.widget = widgets.VBox(
            [
                widgets.HTML(
                    "<h2>Paramecium Tracking Pipeline</h2>"
                    "<p><b>Default order:</b> raw frame → ROI → ROI-only background subtraction → detection preview → tracking.</p>"
                    "<p>Rotation/crop is an optional stage. Preview frame count and stage order are configurable.</p>"
                    "<p><b>15 FPS WithSC preset:</b> chunk 50, samples 12, seed area 28, "
                    "contrast 2.0, passage-time FPS 15.</p>"
                    "<p>No frame-diff, fixed gain, or preprocessing median filter is used.</p>"
                ),
                self.status,
                self.tabs,
            ]
        )
        if PRESET_15FPS_PROCESSED_DIR.is_dir():
            self.processed_dir.value = str(PRESET_15FPS_PROCESSED_DIR)
            self._refresh_frames()
            self._refresh_roi_frames()
            self._refresh_roi()
            self.tabs.selected_index = 2
            self._set_status(
                f"prepared 15 FPS WithSC data loaded: {len(self.frames)} frames; "
                "preview detection or open ROI to add nodes"
            )

    def _refresh_derived_paths(self) -> None:
        run = Path(self.run_dir.value) if self.run_dir.value else Path()
        self.geometry_dir.value = str(run / "aligned_gray")
        self.processed_dir.value = str(run / "chunk_only")
        self.roi_dir.value = str(run / "roi")
        self.tracking_dir.value = str(run / "tracking")

    def _initialize_preset_roi(self) -> None:
        """Seed a new 15 FPS run with the validated ROI without touching the reference."""
        if DEFAULT_RAW_DIR != PRESET_15FPS_RAW_DIR or not PRESET_15FPS_ROI_DIR.is_dir():
            return
        target = Path(self.roi_dir.value)
        names = ("roi_mask.png", "wall_mask.png", "roi_wall_overlay.png", "roi_regions.json")
        if not all((PRESET_15FPS_ROI_DIR / name).is_file() for name in names):
            return
        target.mkdir(parents=True, exist_ok=True)
        for name in names:
            destination = target / name
            if not destination.exists():
                shutil.copy2(PRESET_15FPS_ROI_DIR / name, destination)

    def _set_status(self, text: str, color: str = "#155724") -> None:
        self.status.value = f'<b>Status:</b> <span style="color:{color}">{text}</span>'

    def _build_chunk_tab(self) -> widgets.Widget:
        self.enable_geometry = widgets.Checkbox(
            value=False, description="Enable rotation / crop stage"
        )
        self.roi_only = widgets.Checkbox(
            value=True, description="Background subtraction inside ROI only"
        )
        self.crop_to_roi_bounds = widgets.Checkbox(
            value=True, description="Crop output to ROI bounding rectangle"
        )
        self.preview_frame_count = widgets.IntText(
            value=50, description="Preview frame count"
        )
        self.vert_padding = widgets.IntText(value=0, description="Vertical padding")
        self.horiz_padding = widgets.IntText(value=0, description="Horizontal padding")
        self.rotation_angle = widgets.FloatText(value=0.0, description="Rotation angle (degrees)")
        self.crop_ymin = widgets.IntText(value=0, description="Crop Y min")
        self.crop_ymax = widgets.IntText(value=0, description="Crop Y max (0 = full)")
        self.crop_xmin = widgets.IntText(value=0, description="Crop X min")
        self.crop_xmax = widgets.IntText(value=0, description="Crop X max (0 = full)")
        self.geometry_preview_width = widgets.IntText(value=1600, description="Preview max width")
        self.filename_base = widgets.Text(value="160_degrees_WithSC", description="Output filename base")
        self.frame_count = widgets.IntText(value=0, description="Frame limit (0 = all)")
        self.chunk_size = widgets.IntText(value=50, description="Chunk size")
        self.sample_size = widgets.IntText(value=12, description="Samples per chunk")
        self.intensity_threshold = widgets.FloatText(value=2.0, description="Stability intensity threshold")
        self.max_avg_bad_count = widgets.FloatText(value=0.1, description="Max average bad count")
        self.max_p95_bad_count = widgets.FloatText(value=1.0, description="Max P95 bad count")
        self.min_chunk_size = widgets.IntText(value=10, description="Minimum split chunk")
        self.random_seed = widgets.IntText(value=0, description="Random seed")
        for item in (
            self.enable_geometry,
            self.roi_only,
            self.crop_to_roi_bounds,
            self.preview_frame_count,
            self.vert_padding,
            self.horiz_padding,
            self.rotation_angle,
            self.crop_ymin,
            self.crop_ymax,
            self.crop_xmin,
            self.crop_xmax,
            self.geometry_preview_width,
            self.filename_base,
            self.frame_count,
            self.chunk_size,
            self.sample_size,
            self.intensity_threshold,
            self.max_avg_bad_count,
            self.max_p95_bad_count,
            self.min_chunk_size,
            self.random_seed,
        ):
            item.style = {"description_width": "220px"}
            item.layout = widgets.Layout(width="480px")

        self.chunk_progress = widgets.IntProgress(value=0, min=0, max=1, description="Frames")
        self.chunk_output = widgets.Output(layout=widgets.Layout(border="1px solid #ddd"))
        self.geometry_preview_image = widgets.Image(
            format="png", layout=widgets.Layout(max_width="100%")
        )
        preview_button = widgets.Button(
            description="Preview rotation / crop", icon="eye"
        )
        preview_button.on_click(self._preview_geometry)
        button = widgets.Button(description="Run transform + chunk", button_style="primary", icon="play")
        button.on_click(self._run_chunk)
        return widgets.VBox(
            [
                widgets.HTML("<h3>Input and run location</h3>"),
                _browse_row(self.raw_dir, "Raw frame folder"),
                _browse_row(self.run_dir, "New run folder"),
                widgets.HTML(
                    "<h3>Standardized preprocessing stages</h3>"
                    "<p>Default: raw frames → ROI-limited background subtraction. "
                    "Rotation/crop is an optional stage and is disabled.</p>"
                ),
                widgets.HBox([self.enable_geometry, self.roi_only]),
                widgets.HBox([self.crop_to_roi_bounds, self.preview_frame_count]),
                widgets.HTML(
                    "<h4>Optional grayscale, rotation, and crop</h4>"
                    "<p>Order: grayscale → padding → rotation → crop. "
                    "Crop coordinates use the rotated image; X/Y max = 0 keeps the full dimension.</p>"
                ),
                widgets.HBox(
                    [
                        widgets.VBox([self.vert_padding, self.horiz_padding, self.rotation_angle]),
                        widgets.VBox([self.crop_xmin, self.crop_xmax, self.crop_ymin, self.crop_ymax]),
                    ]
                ),
                widgets.HBox([self.geometry_preview_width, preview_button]),
                widgets.HTML(f"<small>Transformed grayscale output: <code>{self.geometry_dir.value}</code></small>"),
                self.geometry_preview_image,
                widgets.HTML("<h3>Chunk-only parameters</h3>"),
                widgets.HBox(
                    [
                        widgets.VBox([self.filename_base, self.frame_count, self.chunk_size, self.sample_size, self.random_seed]),
                        widgets.VBox([self.intensity_threshold, self.max_avg_bad_count, self.max_p95_bad_count, self.min_chunk_size]),
                    ]
                ),
                widgets.HTML(f"<small>Chunk output: <code>{self.processed_dir.value}</code></small>"),
                button,
                self.chunk_progress,
                self.chunk_output,
            ]
        )

    def _geometry_values(self) -> dict[str, Any]:
        return {
            "vert_padding": self.vert_padding.value,
            "horiz_padding": self.horiz_padding.value,
            "rotation_angle": self.rotation_angle.value,
            "crop_ymin": self.crop_ymin.value,
            "crop_ymax": self.crop_ymax.value,
            "crop_xmin": self.crop_xmin.value,
            "crop_xmax": self.crop_xmax.value,
        }

    def _preprocessing_values(self) -> dict[str, Any]:
        return {
            "filename_base": self.filename_base.value,
            "chunk_size": self.chunk_size.value,
            "sample_size": self.sample_size.value,
            "intensity_threshold": self.intensity_threshold.value,
            "max_avg_bad_count": self.max_avg_bad_count.value,
            "max_p95_bad_count": self.max_p95_bad_count.value,
            "min_chunk_size": self.min_chunk_size.value,
            "random_seed": self.random_seed.value,
        }

    def _pipeline_values(self) -> dict[str, Any]:
        return {
            "stages": list(DEFAULT_PREPROCESSING_STAGES),
            "enable_geometry": bool(self.enable_geometry.value),
            "roi_only": bool(self.roi_only.value),
            "crop_to_roi_bounds": bool(self.crop_to_roi_bounds.value),
            "preview_frame_count": max(2, int(self.preview_frame_count.value)),
        }

    def _preview_geometry(self, _: widgets.Button) -> None:
        self.chunk_output.clear_output()
        try:
            input_frames = list_images(self.raw_dir.value)
            if not input_frames:
                raise RuntimeError("No raw frames found")
            image_bytes, geometry = render_geometry_preview(
                input_frames[0],
                preview_max_width=self.geometry_preview_width.value,
                **self._geometry_values(),
            )
            self.geometry_preview_image.value = image_bytes
            with self.chunk_output:
                print(f"Preview frame: {input_frames[0].name}")
                print(
                    f"Rotated canvas: {geometry['width']} x {geometry['height']} px; "
                    f"cropped output: {geometry['output_width']} x {geometry['output_height']} px"
                )
                print(
                    f"Crop: x={geometry['crop_xmin']}:{geometry['crop_xmax']}, "
                    f"y={geometry['crop_ymin']}:{geometry['crop_ymax']}"
                )
            self._set_status("rotation/crop preview ready")
        except Exception as error:
            with self.chunk_output:
                traceback.print_exc()
            self._set_status(str(error), "#b21f2d")

    def _run_chunk(self, _: widgets.Button) -> None:
        self.chunk_output.clear_output()
        try:
            if Path(self.processed_dir.value).resolve() == PRESET_15FPS_PROCESSED_DIR.resolve():
                self.processed_dir.value = str(Path(self.run_dir.value) / "chunk_only")
            current_run = Path(self.run_dir.value).expanduser().resolve()
            current_geometry = Path(self.geometry_dir.value).expanduser().resolve()
            current_processed = Path(self.processed_dir.value).expanduser().resolve()
            output_folders = [current_processed]
            if self.enable_geometry.value:
                output_folders.append(current_geometry)
            output_is_used = any(
                folder.is_dir() and any(folder.iterdir()) for folder in output_folders
            )
            if output_is_used:
                fresh_run = new_task_run_dir(
                    current_run.parent,
                    current_run.name,
                )
                self.run_dir.value = str(fresh_run)
                with self.chunk_output:
                    print(f"Existing output kept. New task folder: {fresh_run}")
            input_frames = list_images(self.raw_dir.value)
            target_count = min(len(input_frames), self.frame_count.value) if self.frame_count.value > 0 else len(input_frames)
            stage_count = 2 if self.enable_geometry.value else 1
            self.chunk_progress.max = max(1, target_count * stage_count)
            self.chunk_progress.value = 0

            def update_stage(stage: str, done: int, total: int) -> None:
                self.chunk_progress.max = total * stage_count
                offset = 0 if stage == "geometry" else total * (stage_count - 1)
                self.chunk_progress.value = offset + done
                self._set_status(f"{stage} stage: {done}/{total}", "#856404")

            summary = run_preprocessing_pipeline(
                self.raw_dir.value,
                self.geometry_dir.value,
                self.processed_dir.value,
                roi_dir=self.roi_dir.value,
                frame_count=self.frame_count.value or None,
                enable_geometry=self.enable_geometry.value,
                roi_only=self.roi_only.value,
                crop_to_roi_bounds=self.crop_to_roi_bounds.value,
                geometry_values=self._geometry_values(),
                background_values=self._preprocessing_values(),
                progress=update_stage,
            )
            if self.enable_geometry.value:
                shutil.copy2(
                    Path(self.geometry_dir.value) / "geom.json",
                    Path(self.processed_dir.value) / "geom.json",
                )
            self._refresh_frames()
            self._refresh_roi_frames()
            with self.chunk_output:
                print(json.dumps(summary, indent=2))
            self._set_status(
                f"preprocessing complete: {summary['chunk_only']['frame_count']} frames"
            )
            self.tabs.selected_index = 1
        except Exception as error:
            with self.chunk_output:
                traceback.print_exc()
            self._set_status(str(error), "#b21f2d")

    def _build_roi_tab(self) -> widgets.Widget:
        self.roi_source_dir.description = "Raw ROI source"
        self.roi_source_dir.style = {"description_width": "150px"}
        self.roi_source_dir.layout = widgets.Layout(width="95%")
        self.roi_dir.description = "Auto ROI output folder"
        self.roi_dir.style = {"description_width": "150px"}
        self.roi_dir.layout = widgets.Layout(width="95%")
        self.roi_frame_index = widgets.IntSlider(value=0, min=0, max=0, description="ROI reference frame", continuous_update=False)
        self.roi_frame_index.style = {"description_width": "150px"}
        self.wall_width = widgets.IntText(value=28, description="Wall half-width")
        self.node_radius = widgets.IntText(value=40, description="Passage node radius")
        self.roi_preview_width = widgets.IntText(value=1800, description="ROI tool max width")
        self.roi_output = widgets.Output(layout=widgets.Layout(border="1px solid #ddd"))
        self.roi_image = widgets.Image(format="png", layout=widgets.Layout(max_width="100%"))
        refresh_frames = widgets.Button(description="Refresh raw frames", icon="refresh")
        launch = widgets.Button(description="Open ROI drawing tool", button_style="primary", icon="pencil")
        refresh_roi = widgets.Button(description="Refresh ROI status", icon="refresh")
        refresh_frames.on_click(lambda _: self._refresh_roi_frames())
        launch.on_click(self._launch_roi)
        refresh_roi.on_click(self._refresh_roi)
        return widgets.VBox(
            [
                widgets.HTML(
                    "<h3>Draw ROI directly on the source frame</h3><p>The default workflow skips rotation/crop and reads the original raw frame. "
                    "If the optional geometry stage is enabled, its output is used instead. "
                    "The button opens the existing OpenCV ROI editor in a separate visible window. "
                    "Press <b>N</b> there to place passage nodes, save with <b>S</b>, then return here and refresh.</p>"
                ),
                self.roi_source_dir,
                self.roi_dir,
                widgets.HBox([refresh_frames, self.roi_frame_index]),
                widgets.HBox([self.wall_width, self.node_radius, self.roi_preview_width]),
                widgets.HBox([launch, refresh_roi]),
                self.roi_output,
                self.roi_image,
            ]
        )

    def _refresh_frames(self) -> None:
        self.frames = list_images(self.processed_dir.value)
        maximum = max(0, len(self.frames) - 1)
        self.detection_frame_index.max = maximum
        self.detection_frame_index.value = min(self.detection_frame_index.value, maximum)
        self._set_status(f"found {len(self.frames)} processed frames")

    def _refresh_roi_frames(self) -> None:
        aligned_frames = list_images(self.geometry_dir.value)
        self.roi_source_dir.value = (
            self.geometry_dir.value if aligned_frames else self.raw_dir.value
        )
        self.roi_frames = aligned_frames or list_images(self.raw_dir.value)
        maximum = max(0, len(self.roi_frames) - 1)
        self.roi_frame_index.max = maximum
        self.roi_frame_index.value = min(self.roi_frame_index.value, maximum)
        self._set_status(f"found {len(self.roi_frames)} ROI reference frames")

    def _launch_roi(self, _: widgets.Button) -> None:
        self.roi_output.clear_output()
        try:
            self._refresh_roi_frames()
            if not self.roi_frames:
                raise RuntimeError("No ROI reference frames. Select raw frames or run Step 1 first.")
            Path(self.roi_dir.value).mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable,
                str(ROI_TOOL_PATH),
                "--image",
                str(self.roi_frames[self.roi_frame_index.value]),
                "--output",
                self.roi_dir.value,
                "--wall-half-width",
                str(self.wall_width.value),
                "--preview-max-width",
                str(self.roi_preview_width.value),
                "--node-radius",
                str(self.node_radius.value),
            ]
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            env = os.environ.copy()
            linking_dir = str(PIPELINE_ROOT / "03_linking")
            env["PYTHONPATH"] = linking_dir + os.pathsep + env.get("PYTHONPATH", "")
            self.run_process = subprocess.Popen(command, creationflags=flags, env=env)
            with self.roi_output:
                print(f"ROI editor started (PID {self.run_process.pid}).")
                print(
                    "Controls: left-click points, right-click close; A add; X subtract; "
                    "N node mode; D delete node; [ / ] node radius; U undo; C clear; S save; Q quit."
                )
            self._set_status("ROI editor opened; save with S")
        except Exception as error:
            with self.roi_output:
                traceback.print_exc()
            self._set_status(str(error), "#b21f2d")

    def _refresh_roi(self, _: widgets.Button | None = None) -> None:
        self.roi_output.clear_output()
        roi_dir = Path(self.roi_dir.value)
        required = ["roi_mask.png", "wall_mask.png", "roi_wall_overlay.png", "roi_regions.json"]
        missing = [name for name in required if not (roi_dir / name).is_file()]
        nodes = load_roi_nodes(roi_dir)
        if hasattr(self, "start_node"):
            self._refresh_passage_nodes()
        with self.roi_output:
            if missing:
                print("ROI is incomplete. Missing: " + ", ".join(missing))
            else:
                print("ROI is complete: " + str(roi_dir))
            print(f"Passage nodes: {len(nodes)}")
            if len(nodes) < 2:
                print("Mean passage time requires at least two nodes. Reopen the ROI tool and press N to add them.")
        node_overlay = roi_dir / "roi_nodes_overlay.png"
        overlay = node_overlay if node_overlay.is_file() else roi_dir / "roi_wall_overlay.png"
        self.roi_image.value = overlay.read_bytes() if overlay.is_file() else b""
        if not missing:
            self._set_status("ROI files are ready")
            self.tabs.selected_index = 2

    def _build_detection_tab(self) -> widgets.Widget:
        defaults = self.base_payload["detector"]
        self.detector_widgets = {
            name: _number_widget(name, defaults[name]) for name in defaults
        }
        main_fields = [name for name in MAIN_INTENSITY_FIELDS if name in defaults]
        group_boxes = [widgets.HTML(
            "<p>Golden main line: median cleanup → size class → tiny ellipse fit / medium solidity, "
            "compactness, convex fill, PCA / large PCA + split marking.</p>"
        )]
        for title, names in DETECTOR.MAIN_LINE_GROUPS.items():
            rest = [self.detector_widgets[name] for name in names if name not in main_fields]
            if rest:
                group_boxes += [widgets.HTML(f"<h4 style='margin:6px 0 2px'>{title}</h4>"), *rest]
        fallback_box = widgets.VBox([
            widgets.HTML("<p>Not part of the golden run; leave off unless testing.</p>"),
            *(self.detector_widgets[name] for name in DETECTOR.FALLBACK_FIELDS),
        ])

        self.seed_min_area = widgets.FloatText(value=28.0, description="Seed minimum area (px)")
        self.contrast_factor = widgets.FloatText(value=2.0, step=0.1, description="Contrast factor (×)")
        self.detection_frame_index = widgets.IntSlider(
            value=0, min=0, max=0, description="Preview frame", continuous_update=False
        )
        for item in (self.seed_min_area, self.contrast_factor, self.detection_frame_index):
            item.style = {"description_width": "220px"}
            item.layout = widgets.Layout(width="470px")
        for name in main_fields:
            self.detector_widgets[name].description = MAIN_INTENSITY_FIELDS[name]
        self._preview_running = False
        self.auto_preview = widgets.Checkbox(value=True, description="Auto-refresh preview when a value changes")
        for item in [self.seed_min_area, self.contrast_factor, self.detection_frame_index,
                     *(self.detector_widgets[name] for name in main_fields)]:
            item.observe(self._on_preview_setting_change, names="value")
        main_controls = widgets.VBox(
            [
                widgets.HBox([self.seed_min_area, self.contrast_factor]),
                widgets.HBox([self.detector_widgets[name] for name in main_fields[:2]]),
                widgets.HBox([self.detector_widgets[name] for name in main_fields[2:]]),
                widgets.HTML(
                    "<p style='margin:2px 0'>Every frame is multiplied by the contrast factor before detection, "
                    "in the preview and in tracking alike; the preview image shows that enhanced frame, and the "
                    "intensity thresholds apply to it. Tiny / large blobs must pass the larger of the minimum "
                    "median intensity and their own value.</p>"
                ),
            ]
        )

        self.preview_image = widgets.Image(format="png", layout=widgets.Layout(width="auto", max_width="none"))
        self.preview_viewport = widgets.Box(
            [self.preview_image],
            layout=widgets.Layout(
                width="100%", height="720px", overflow="auto", border="1px solid #bbb"
            ),
        )
        self.preview_output = widgets.Output(layout=widgets.Layout(border="1px solid #ddd"))
        preview_button = widgets.Button(description="Run one-frame preview", button_style="primary", icon="eye")
        preview_button.on_click(self._preview_detection)
        refresh_button = widgets.Button(description="Refresh frames", icon="refresh")
        refresh_button.on_click(lambda _: self._refresh_frames())
        save_button = widgets.Button(description="Save selected settings", icon="save")
        save_button.on_click(self._save_settings)
        reload_button = widgets.Button(description="Reload active detector config", icon="refresh",
                                       layout=widgets.Layout(width="260px"))
        reload_button.on_click(self._reload_detector)
        golden_button = widgets.Button(description="Load golden parameters", icon="star", button_style="warning",
                                       layout=widgets.Layout(width="220px"))
        golden_button.on_click(lambda _: self._reload_detector(None, GOLDEN_CONFIG_PATH))

        fallback_accordion = widgets.Accordion(children=[fallback_box])
        fallback_accordion.set_title(0, "Fallback filters (off by default)")
        debug_box = widgets.VBox(
            [
                widgets.HBox([golden_button, reload_button]),
                *group_boxes,
                fallback_accordion,
            ]
        )
        debug_accordion = widgets.Accordion(children=[debug_box])
        debug_accordion.set_title(0, "All detector parameters (golden main line)")

        self._syncing_preview_dataset = False
        self.preview_dataset = widgets.Dropdown(
            options=[], description="Batch dataset",
            style={"description_width": "110px"}, layout=widgets.Layout(width="70%"),
        )
        self.preview_dataset.observe(self._on_preview_dataset_change, names="value")
        previous_button = widgets.Button(description="◀ Previous", layout=widgets.Layout(width="110px"))
        next_button = widgets.Button(description="Next ▶", layout=widgets.Layout(width="110px"))
        approve_button = widgets.Button(description="Approve this dataset", button_style="success", icon="check")
        approve_next_button = widgets.Button(description="Approve + next ▶", button_style="success", icon="forward")
        apply_all_button = widgets.Button(
            description="Use these thresholds for ALL + approve all", button_style="warning", icon="copy",
            layout=widgets.Layout(width="330px"),
        )
        process_button = widgets.Button(
            description="PROCESS ALL: BG + linking + states + MFPT", button_style="danger", icon="play",
            layout=widgets.Layout(width="360px"),
        )
        redraw_button = widgets.Button(description="Redraw ROI / nodes", icon="pencil",
                                       layout=widgets.Layout(width="180px"))
        redraw_button.on_click(self._redraw_batch_roi)
        previous_button.on_click(lambda _: self._step_preview_dataset(-1))
        next_button.on_click(lambda _: self._step_preview_dataset(1))
        approve_button.on_click(lambda _: self._approve_from_preview(advance=False))
        approve_next_button.on_click(lambda _: self._approve_from_preview(advance=True))
        apply_all_button.on_click(self._apply_settings_to_all)
        process_button.on_click(
            lambda _: self._start_batch_stage("process", selected=False, output=self.preview_batch_output)
        )
        self.preview_batch_output = widgets.Output(layout=widgets.Layout(border="1px solid #ddd"))
        batch_panel = widgets.VBox(
            [
                widgets.HTML(
                    "<h3>Batch preview</h3><p>Pick a dataset: its ROI preview frames load and the preview runs. "
                    "Adjust thresholds, press <b>Run one-frame preview</b>, then approve. "
                    "When every dataset is approved, process all.</p>"
                ),
                widgets.HBox([self.preview_dataset, previous_button, next_button, redraw_button]),
                widgets.HBox([approve_button, approve_next_button, apply_all_button]),
                process_button,
                self.preview_batch_output,
            ],
            layout=widgets.Layout(border="2px solid #5b9bd5", padding="6px"),
        )
        return widgets.VBox(
            [
                batch_panel,
                widgets.HTML(
                    "<h3>One-frame detection and seed preview</h3>"
                    "<p>Adjust the seed size, contrast and intensity thresholds; the preview refreshes on every change.</p>"
                    "<p><span style='color:#00a000'>Green</span> = seed eligible; "
                    "<span style='color:#d48800'>amber</span> = accepted detection below seed area; "
                    "<span style='color:#d00000'>red</span> = needs split; cyan = ROI boundary. Outlines are one pixel.</p>"
                ),
                _browse_row(self.processed_dir, "Processed frame folder"),
                widgets.HBox([refresh_button, self.detection_frame_index, preview_button]),
                main_controls,
                widgets.HBox([self.auto_preview, save_button]),
                debug_accordion,
                self.preview_output,
                self.preview_viewport,
            ]
        )

    def _detector_values(self) -> dict[str, Any]:
        return {name: widget.value for name, widget in self.detector_widgets.items()}

    def _preview_signature(self) -> str:
        payload = {
            "frame": self.detection_frame_index.value,
            "processed_dir": self.processed_dir.value,
            "roi_dir": self.roi_dir.value,
            "seed_min_area": self.seed_min_area.value,
            "contrast_factor": self.contrast_factor.value,
            "detector": self._detector_values(),
            "roi_signature": BATCH.roi_signature(self.roi_dir.value),
        }
        return json.dumps(payload, sort_keys=True)

    def _on_preview_setting_change(self, _: dict[str, Any]) -> None:
        if self.auto_preview.value and not self._preview_running and getattr(self, "frames", None):
            self._preview_detection(None)

    def _preview_detection(self, _: widgets.Button | None) -> None:
        if self._preview_running:
            return
        self._preview_running = True
        self.preview_output.clear_output()
        try:
            self._refresh_frames()
            if not self.frames:
                raise RuntimeError("No processed frame available")
            index = self.detection_frame_index.value
            image_bytes, table, counts = render_seed_preview(
                self.frames[index],
                self._detector_values(),
                seed_min_area=self.seed_min_area.value,
                contrast_factor=self.contrast_factor.value,
                roi_dir=self.roi_dir.value,
            )
            self.preview_image.value = image_bytes
            self.last_preview_signature = self._preview_signature()
            with self.preview_output:
                print(
                    f"Frame: {self.frames[index].name} | contrast x{self.contrast_factor.value:g} | "
                    f"intensity >= {self.detector_widgets['candidate_intensity'].value} | "
                    f"min median intensity {self.detector_widgets['post_median_min_median_intensity'].value} | "
                    f"seed area >= {self.seed_min_area.value:g}"
                )
                print(json.dumps(counts, indent=2))
                if not table.empty:
                    display(table)
            self._set_status(f"preview ready: {counts['seed_count']} green seeds")
        except Exception as error:
            with self.preview_output:
                traceback.print_exc()
            self._set_status(str(error), "#b21f2d")
        finally:
            self._preview_running = False

    def _current_payload(self) -> dict[str, Any]:
        workers = self.batch_workers.value if hasattr(self, "batch_workers") else None
        return build_selected_config(
            self.base_payload,
            processed_dir=self.processed_dir.value,
            detector_values=self._detector_values(),
            seed_min_area=self.seed_min_area.value,
            contrast_factor=self.contrast_factor.value,
            roi_dir=self._active_processing_roi_dir(),
            workers=workers,
        )

    def _active_processing_roi_dir(self) -> Path:
        return processing_roi_dir(self.processed_dir.value, self.roi_dir.value)

    def _save_settings(self, _: widgets.Button | None = None) -> Path:
        target = write_selected_config(
            Path(self.run_dir.value) / "detection_ui_config_selected.json", self._current_payload()
        )
        self._set_status(f"settings saved: {target.name}")
        return target

    def _reload_detector(self, _: widgets.Button | None, path: Path = ACTIVE_CONFIG_PATH) -> None:
        try:
            payload = load_detector_payload(path)
            if path == ACTIVE_CONFIG_PATH:
                self.base_payload = payload
            self._preview_running = True
            try:
                for name, value in payload["detector"].items():
                    self.detector_widgets[name].value = value
            finally:
                self._preview_running = False
            self.last_preview_signature = None
            self._set_status(f"detector parameters loaded from {Path(path).name}")
            if self.auto_preview.value and getattr(self, "frames", None):
                self._preview_detection(None)
        except Exception as error:
            self._set_status(str(error), "#b21f2d")

    def _build_tracking_tab(self) -> widgets.Widget:
        self.tracking_output = widgets.Output(layout=widgets.Layout(border="1px solid #ddd"))
        self.stats_output = widgets.Output(layout=widgets.Layout(border="1px solid #ddd"))
        self.passage_output = widgets.Output(layout=widgets.Layout(border="1px solid #ddd"))
        start = widgets.Button(description="START TRACKING", button_style="success", icon="play")
        refresh = widgets.Button(description="Refresh tracking status / log", icon="refresh")
        view_stats = widgets.Button(description="View tracking stats", icon="table")
        refresh_nodes = widgets.Button(description="Refresh passage nodes", icon="refresh")
        calculate_pair = widgets.Button(description="Calculate selected passage", button_style="primary", icon="clock-o")
        calculate_all = widgets.Button(description="Calculate all pairs + routes", icon="calculator")
        self.passage_fps = widgets.FloatText(value=15.0, description="Video FPS")
        self.passage_real_only = widgets.Checkbox(value=True, description="Use local detections only")
        self.passage_routes = widgets.Text(
            value="", placeholder="e.g. N1>N2>N3, N3>N1", description="Extra routes",
            layout=widgets.Layout(width="420px"),
        )
        self.start_node = widgets.Dropdown(options=[], description="Start node")
        self.end_node = widgets.Dropdown(options=[], description="End node")
        start.on_click(self._start_tracking)
        refresh.on_click(self._refresh_tracking)
        view_stats.on_click(self._show_tracking_stats)
        refresh_nodes.on_click(self._refresh_passage_nodes)
        calculate_pair.on_click(lambda _: self._calculate_passage_times(all_pairs=False))
        calculate_all.on_click(lambda _: self._calculate_passage_times(all_pairs=True))
        return widgets.VBox(
            [
                widgets.HTML(
                    "<h3>One-click tracking</h3>"
                    "<p>This launches the current tracker with the settings from the latest preview. "
                    "It writes to a new run folder and does not edit the tracker or active detector config.</p>"
                ),
                _browse_row(self.tracking_dir, "Tracking output folder"),
                widgets.HTML(
                    f"<p><b>Tracker:</b> <code>{TRACKER_PATH}</code><br>"
                    "If input names use another prefix, the launcher makes a hard-linked compatible view inside the run.</p>"
                ),
                widgets.HBox([start, refresh, view_stats]),
                self.tracking_output,
                self.stats_output,
                widgets.HTML(
                    "<h3>Node states and mean first passage time</h3><p>Nodes come from <code>roi_nodes.json</code>. "
                    "Each track point gets the state of the node circle it is in (or OUT). For A → B the clock "
                    "starts when the track leaves A and stops when it enters B; returning to A does not restart it. "
                    "After each completed passage the state is cleared and scanning continues, so later rounds "
                    "count too. A route such as A&gt;B&gt;C must pass B before reaching C. Unfinished passages "
                    "are censored and not included in the mean.</p>"
                ),
                widgets.HBox([refresh_nodes, self.passage_fps, self.passage_real_only]),
                self.passage_routes,
                widgets.HBox([self.start_node, self.end_node, calculate_pair, calculate_all]),
                self.passage_output,
            ]
        )

    def _validate_tracking_inputs(self) -> None:
        if not list_images(self.processed_dir.value):
            raise RuntimeError("Processed folder has no frames")
        active_roi = self._active_processing_roi_dir()
        for name in ("roi_mask.png", "wall_mask.png"):
            if not (active_roi / name).is_file():
                raise FileNotFoundError(active_roi / name)
        if self.last_preview_signature is None:
            raise RuntimeError("Run the one-frame preview before tracking")
        if self.last_preview_signature != self._preview_signature():
            raise RuntimeError("Settings changed after the preview. Preview once more before tracking.")
        output = Path(self.tracking_dir.value)
        if output.exists():
            raise FileExistsError(f"Tracking output already exists: {output}. Select a new run folder.")

    def _start_tracking(self, _: widgets.Button) -> None:
        self.tracking_output.clear_output()
        try:
            if self.track_process is not None and self.track_process.poll() is None:
                raise RuntimeError(f"Tracking is already running (PID {self.track_process.pid})")
            self._validate_tracking_inputs()
            config_path = self._save_settings()
            output = Path(self.tracking_dir.value).resolve()
            log_path = output.parent / "tracking.log"
            runtime_root = Path(self.run_dir.value).resolve() / "_runtime_root"
            command = [
                sys.executable,
                "-u",
                str(LAUNCHER_PATH),
                "--tracker",
                str(TRACKER_PATH),
                "--source",
                str(Path(self.processed_dir.value).resolve()),
                "--roi-dir",
                str(self._active_processing_roi_dir()),
                "--output-dir",
                str(output),
                "--runtime-root",
                str(runtime_root),
                "--detector-config",
                str(config_path),
                "--seed-min-area",
                str(self.seed_min_area.value),
                "--contrast-factor",
                str(self.contrast_factor.value),
            ]
            log_path.parent.mkdir(parents=True, exist_ok=True)
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            with log_path.open("w", encoding="utf-8") as log:
                self.track_process = subprocess.Popen(
                    command, stdout=log, stderr=subprocess.STDOUT, creationflags=flags
                )
            with self.tracking_output:
                print(f"Tracking started (PID {self.track_process.pid}).")
                print(f"Log: {log_path}")
                print(f"Output: {output}")
            self._set_status("tracking is running", "#856404")
        except Exception as error:
            with self.tracking_output:
                traceback.print_exc()
            self._set_status(str(error), "#b21f2d")

    def _refresh_tracking(self, _: widgets.Button | None = None) -> None:
        self.tracking_output.clear_output()
        output = Path(self.tracking_dir.value).resolve()
        log_path = output.parent / "tracking.log"
        state = "not started"
        if self.track_process is not None:
            code = self.track_process.poll()
            state = "running" if code is None else f"finished with exit code {code}"
        with self.tracking_output:
            print(f"State: {state}")
            print(f"Output: {output}")
            if log_path.is_file():
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                print("\nLast log lines:")
                print("\n".join(lines[-35:]))
        if self.track_process is not None and self.track_process.poll() == 0:
            self._set_status("tracking completed successfully")
            self._show_tracking_stats()
            self._refresh_passage_nodes()
            if len(self.roi_nodes) >= 2:
                self._calculate_passage_times(all_pairs=True)
        elif self.track_process is not None and self.track_process.poll() not in (None, 0):
            self._set_status(state, "#b21f2d")

    def _show_tracking_stats(self, _: widgets.Button | None = None) -> None:
        self.stats_output.clear_output()
        stats_path = Path(self.tracking_dir.value).resolve() / "track_statistics.csv"
        try:
            if not stats_path.is_file():
                raise FileNotFoundError(
                    f"Tracking statistics are not ready yet: {stats_path}"
                )
            stats = pd.read_csv(stats_path)
            with self.stats_output:
                print(f"Statistics file: {stats_path}")
                if stats.empty:
                    print("Tracking finished, but no track reached the export requirement.")
                    display(stats)
                    return

                points = (
                    pd.to_numeric(stats["points"], errors="coerce")
                    if "points" in stats
                    else pd.Series(0, index=stats.index, dtype=float)
                )
                coverage = (
                    pd.to_numeric(stats["coverage_pct"], errors="coerce")
                    if "coverage_pct" in stats
                    else pd.Series(float("nan"), index=stats.index)
                )
                summary = pd.DataFrame(
                    [
                        {
                            "exported_tracks": len(stats),
                            "total_track_points": int(points.fillna(0).sum()),
                            "median_points_per_track": round(float(points.fillna(0).median()), 2),
                            "longest_track_points": int(points.fillna(0).max()),
                            "mean_coverage_pct": round(float(coverage.mean()), 2),
                            "max_coverage_pct": round(float(coverage.max()), 2),
                        }
                    ]
                )
                display(summary)
                ordered = stats.sort_values("points", ascending=False) if "points" in stats else stats
                display(ordered.head(500).reset_index(drop=True))
                if len(ordered) > 500:
                    print(f"Showing the first 500 of {len(ordered)} tracks, sorted by points.")
            self._set_status(f"showing statistics for {len(stats)} exported tracks")
        except Exception as error:
            with self.stats_output:
                traceback.print_exc()
            self._set_status(str(error), "#b21f2d")

    def _build_batch_tab(self) -> widgets.Widget:
        self.batch_stage: str | None = None
        self.batch_paths = widgets.Textarea(
            placeholder="One raw frame folder per line (copy the folder path from Explorer)",
            description="Raw folders",
            style={"description_width": "130px"},
            layout=widgets.Layout(width="92%", height="110px"),
        )
        self.batch_root = widgets.Text(
            value="",
            placeholder="blank = new folder '<raw parent>/batch_results_<time>' is created",
            description="Results folder",
            style={"description_width": "130px"},
            layout=widgets.Layout(width="92%"),
        )
        self.batch_workers = widgets.BoundedIntText(
            value=BATCH.DEFAULT_WORKERS, min=1, max=64, description="CPU workers",
            style={"description_width": "110px"}, layout=widgets.Layout(width="220px"),
        )
        self.batch_fps = widgets.FloatText(
            value=BATCH.DEFAULT_FPS, description="Video FPS",
            style={"description_width": "110px"}, layout=widgets.Layout(width="220px"),
        )
        self.batch_routes = widgets.Textarea(
            placeholder="Optional multi-node routes, one per line, e.g.\nN1>N2>N3\nN3>N2>N1",
            description="Extra routes",
            style={"description_width": "130px"},
            layout=widgets.Layout(width="60%", height="70px"),
        )
        self.batch_selector = widgets.Dropdown(
            options=[], description="Dataset",
            style={"description_width": "70px"}, layout=widgets.Layout(width="60%"),
        )
        self.batch_table = widgets.HTML()
        self.batch_output = widgets.Output(layout=widgets.Layout(border="1px solid #ddd"))
        self.batch_mfpt_output = widgets.Output(layout=widgets.Layout(border="1px solid #ddd"))

        setup = widgets.Button(description="① Add folders + 50-frame BG + ROI", button_style="primary",
                               icon="pencil", layout=widgets.Layout(width="330px"))
        roi_again = widgets.Button(description="Reopen ROI queue", icon="repeat",
                                   layout=widgets.Layout(width="200px"))
        to_preview = widgets.Button(description="② Detection preview", icon="eye", button_style="info",
                                    layout=widgets.Layout(width="200px"))
        process_all = widgets.Button(description="③ PROCESS ALL: BG + linking + states + MFPT",
                                     button_style="danger", icon="play", layout=widgets.Layout(width="400px"))
        analyze = widgets.Button(description="Recompute MFPT", icon="calculator",
                                 layout=widgets.Layout(width="180px"))
        show_mfpt = widgets.Button(description="Show MFPT", icon="table")
        refresh = widgets.Button(description="Refresh status", icon="refresh")
        remove = widgets.Button(description="Remove from batch", button_style="warning", icon="trash")

        setup.on_click(self._add_and_setup)
        roi_again.on_click(lambda _: self._start_batch_stage("roi", selected=False))
        to_preview.on_click(self._go_to_batch_preview)
        process_all.on_click(lambda _: self._start_batch_stage("process", selected=False))
        analyze.on_click(lambda _: self._start_batch_stage("analyze", selected=False))
        show_mfpt.on_click(self._show_batch_mfpt)
        refresh.on_click(self._refresh_batch_status)
        remove.on_click(self._remove_batch_dataset)
        self.batch_root.observe(lambda _: self._refresh_batch_list(), names="value")
        self._refresh_batch_list()
        return widgets.VBox(
            [
                widgets.HTML(
                    "<h3>Multi-dataset batch</h3>"
                    "<ol><li>Paste the raw frame folders (one per line). Results go to one new folder, "
                    "with a sub-folder per dataset.</li>"
                    "<li><b>①</b> 50-frame background subtraction for every dataset (in parallel), then the ROI "
                    "tool opens dataset by dataset: draw the ROI, press <b>N</b> to place your nodes, <b>S</b> to "
                    "save and open the next one (<b>T</b> = motion image, <b>Q</b> = stop).</li>"
                    "<li><b>②</b> Pick each dataset on the detection page, tune size / contrast / intensity, approve.</li>"
                    "<li><b>③</b> Full background subtraction → linking → node states → MFPT for all datasets.</li></ol>"
                    "<p><b>MFPT:</b> for route A&gt;B the clock starts when a track leaves A and stops when it "
                    "enters B; then the state is cleared and scanning continues, so every later round counts. "
                    "A&gt;B&gt;C must pass B before reaching C. All node pairs are computed automatically; add "
                    "longer routes below. Unfinished passages are censored.</p>"
                ),
                self.batch_paths,
                _browse_row(self.batch_root, "Results folder"),
                widgets.HBox([self.batch_workers, self.batch_fps]),
                self.batch_routes,
                widgets.HBox([setup, roi_again, to_preview]),
                widgets.HBox([process_all, analyze, show_mfpt, refresh]),
                self.batch_table,
                widgets.HBox([self.batch_selector, remove]),
                self.batch_output,
                self.batch_mfpt_output,
            ]
        )

    def _batch_manifest_path(self) -> Path:
        if not self.batch_root.value.strip():
            raise RuntimeError("No results folder yet: paste raw folders and press ①")
        return Path(self.batch_root.value).expanduser().resolve() / "batch_manifest.json"

    def _load_batch_manifest(self) -> dict[str, Any]:
        return BATCH.load_manifest(self._batch_manifest_path())

    @staticmethod
    def _dataset_label(item: dict[str, Any]) -> str:
        paths = BATCH.dataset_paths(item)
        roi = "ROI saved" if BATCH.roi_signature(paths["roi"]) else "no ROI"
        if item.get("preview_approved"):
            preview = "APPROVED"
        elif item.get("prepare_status") == "complete":
            preview = "preview ready"
        else:
            preview = f"preview frames {item.get('prepare_status', 'not started')}"
        return f"{item['name']} | {roi} | {preview} | full={item.get('process_status', 'not started')}"

    def _refresh_batch_list(self) -> None:
        if not self.batch_root.value.strip():
            self.batch_selector.options = []
            if hasattr(self, "preview_dataset"):
                self._syncing_preview_dataset = True
                try:
                    self.preview_dataset.options = []
                finally:
                    self._syncing_preview_dataset = False
            self.batch_table.value = "<i>No batch yet. Paste raw folders above and press ①.</i>"
            return
        try:
            payload = self._load_batch_manifest()
            options = [(self._dataset_label(item), item["id"]) for item in payload["datasets"]]
            ids = [value for _, value in options]
            previous = self.batch_selector.value
            self.batch_selector.options = options
            if previous in ids:
                self.batch_selector.value = previous
            if hasattr(self, "preview_dataset"):
                previous_preview = self.preview_dataset.value
                self._syncing_preview_dataset = True
                try:
                    self.preview_dataset.options = options
                    self.preview_dataset.value = previous_preview if previous_preview in ids else None
                finally:
                    self._syncing_preview_dataset = False
            rows = [
                "<table style='border-collapse:collapse' border='1' cellpadding='3'><tr><th>Name</th>"
                "<th>50-frame BG</th><th>ROI / nodes</th><th>ROI preview frames</th><th>Detection</th>"
                "<th>Full process</th><th>States / MFPT</th><th>Raw frames</th><th>Run folder</th></tr>"
            ]
            for item in payload["datasets"]:
                paths = BATCH.dataset_paths(item)
                has_roi = BATCH.roi_signature(paths["roi"]) is not None
                try:
                    node_count = len(load_roi_nodes(paths["roi"]))
                except Exception:
                    node_count = "?"
                rows.append(
                    "<tr>"
                    f"<td><b>{item['name']}</b></td>"
                    f"<td>{item.get('prescan_status', 'not started')}</td>"
                    f"<td>{'saved' if has_roi else 'missing'} / {node_count} nodes</td>"
                    f"<td>{item.get('prepare_status', 'not started')}</td>"
                    f"<td>{'approved' if item.get('preview_approved') else 'pending'}</td>"
                    f"<td>{item.get('process_status', 'not started')}</td>"
                    f"<td>{item.get('analysis_status', '')}</td>"
                    f"<td><small>{item['raw_dir']}</small></td><td><small>{item['run_dir']}</small></td></tr>"
                )
            rows.append("</table>")
            self.batch_table.value = "".join(rows)
        except Exception as error:
            self.batch_table.value = f"<span style='color:#b21f2d'>{error}</span>"

    def _batch_routes(self) -> list[str]:
        text = self.batch_routes.value.replace(",", "\n")
        return [line.strip().replace(" ", "") for line in text.splitlines() if line.strip()]

    def _batch_settings_from_tabs(self) -> dict[str, Any]:
        return {
            "geometry": self._geometry_values(),
            "preprocessing": self._preprocessing_values(),
            "pipeline": self._pipeline_values(),
            "detector": self._detector_values(),
            "seed_min_area": float(self.seed_min_area.value),
            "contrast_factor": float(self.contrast_factor.value),
            "fps": float(self.batch_fps.value),
            "analysis": {"routes": self._batch_routes(), "real_detections_only": True},
            "roi_tool": {
                "wall_half_width": int(self.wall_width.value),
                "node_radius": int(self.node_radius.value),
                "preview_max_width": int(self.roi_preview_width.value),
            },
        }

    def _current_batch_entry(self, existing: dict[str, Any]) -> dict[str, Any]:
        entry = deepcopy(existing)
        old_setup_inputs = (entry.get("geometry"), entry.get("preprocessing"), entry.get("pipeline"))
        old_preview_inputs = (
            entry.get("detector"), entry.get("seed_min_area"), entry.get("contrast_factor"),
            entry.get("preview_frame"),
        )
        entry.update(self._batch_settings_from_tabs())
        entry["preview_frame"] = int(self.detection_frame_index.value)
        if old_setup_inputs != (entry["geometry"], entry["preprocessing"], entry["pipeline"]):
            entry["prescan_status"] = "stale"
            entry["prepare_status"] = "stale"
            entry["preview_approved"] = False
        new_preview_inputs = (
            entry["detector"], entry["seed_min_area"], entry["contrast_factor"], entry["preview_frame"],
        )
        if old_preview_inputs != new_preview_inputs:
            entry["preview_approved"] = False
        return entry

    @staticmethod
    def _fresh_statuses() -> dict[str, Any]:
        return {
            "prescan_status": "not started",
            "prepare_status": "not started",
            "preview_approved": False,
            "process_status": "not started",
        }

    def _listed_batch_folders(self) -> list[Path]:
        lines = [line.strip().strip('"').strip("'") for line in self.batch_paths.value.splitlines()]
        return [Path(line).expanduser().resolve() for line in lines if line]

    def _ensure_results_root(self, folders: list[Path]) -> Path:
        if not self.batch_root.value.strip():
            parents = [folder.parent for folder in folders]
            try:
                common = Path(os.path.commonpath([str(parent) for parent in parents]))
            except ValueError:
                common = parents[0]
            self.batch_root.value = str(common / f"batch_results_{timestamp()}")
        root = Path(self.batch_root.value).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _add_batch_folders(self, folders: list[Path]) -> bool:
        self.batch_output.clear_output()
        try:
            if not folders:
                raise RuntimeError("Paste at least one raw frame folder")
            missing = [str(folder) for folder in folders if not list_images(folder)]
            if missing:
                raise RuntimeError("No images in: " + "; ".join(missing))
            root = self._ensure_results_root(folders)
            settings = self._batch_settings_from_tabs()
            added: list[str] = []
            skipped: list[str] = []

            def apply(payload: dict[str, Any]) -> None:
                known_raw = {Path(item["raw_dir"]).resolve() for item in payload["datasets"]}
                names = {item["name"] for item in payload["datasets"]}
                for folder in folders:
                    if folder in known_raw:
                        skipped.append(f"{folder} (already in the batch)")
                        continue
                    name = folder.name if folder.name not in names else f"{folder.parent.name}_{folder.name}"
                    base, suffix = name, 2
                    while name in names or (root / name).exists():
                        name = f"{base}_{suffix}"
                        suffix += 1
                    payload["datasets"].append({
                        "id": uuid.uuid4().hex[:12],
                        "name": name,
                        "raw_dir": str(folder),
                        "run_dir": str(root / name),
                        **deepcopy(settings),
                        "preview_frame": 0,
                        **self._fresh_statuses(),
                    })
                    known_raw.add(folder)
                    names.add(name)
                    added.append(f"{name}: {folder} ({len(list_images(folder))} frames) -> {root / name}")

            BATCH.update_manifest(self._batch_manifest_path(), apply)
            self._refresh_batch_list()
            with self.batch_output:
                print(f"Results folder: {root}")
                for line in added:
                    print("  + " + line)
                for line in skipped:
                    print("  - skipped " + line)
            return True
        except Exception as error:
            with self.batch_output:
                print(f"ERROR: {error}")
            self._set_status(str(error), "#b21f2d")
            return False

    def _add_and_setup(self, _: widgets.Button | None = None) -> None:
        folders = self._listed_batch_folders()
        if folders and not self._add_batch_folders(folders):
            return
        self._start_batch_stage("setup", selected=False, clear=not folders)

    def _save_batch_dataset(self, *, approve: bool = True, output: widgets.Output | None = None) -> bool:
        """Store the current detection settings for the loaded dataset and approve it."""
        output = output or self.batch_output
        output.clear_output()
        try:
            payload = self._load_batch_manifest()
            existing = next(
                (item for item in payload["datasets"] if item["id"] == self.loaded_batch_id), None
            )
            if existing is None:
                raise RuntimeError("Select a batch dataset on the detection page first")
            entry = self._current_batch_entry(existing)
            if approve:
                if entry.get("prepare_status") != "complete":
                    raise RuntimeError("This dataset's ROI preview frames are not ready yet")
                missing = [name for name in BATCH.REQUIRED_ROI_FILES if not (Path(self.roi_dir.value) / name).is_file()]
                if missing:
                    raise RuntimeError("ROI is incomplete: " + ", ".join(missing))
                signature = BATCH.roi_signature(self.roi_dir.value)
                if entry.get("prepared_roi_signature") not in (None, signature):
                    raise RuntimeError(
                        "The ROI was redrawn after its preview frames were made; wait for the new preview frames."
                    )
                if self.last_preview_signature != self._preview_signature():
                    raise RuntimeError("Run detection preview with the current dataset and settings before approval")
                config_path = self._save_settings()
                entry.update(
                    {
                        "preview_approved": True,
                        "preview_signature": self.last_preview_signature,
                        "config_path": str(config_path),
                        "config_sha256": BATCH.file_sha256(config_path),
                        "roi_signature": signature,
                        "approved_at": datetime.now().isoformat(timespec="seconds"),
                    }
                )
            changes = {key: value for key, value in entry.items() if existing.get(key) != value}
            BATCH.update_manifest(
                self._batch_manifest_path(), lambda fresh: BATCH._dataset(fresh, entry["id"]).update(changes)
            )
            self._refresh_batch_list()
            action = "approved" if approve else "saved"
            with output:
                print(f"Dataset {action}: {entry['name']} ({entry['run_dir']})")
            self._set_status(f"batch dataset {action}: {entry['name']}")
            return True
        except Exception as error:
            with output:
                print(f"ERROR: {error}")
            self._set_status(str(error), "#b21f2d")
            return False

    def _load_batch_entry(self, dataset_id: str) -> dict[str, Any]:
        payload = self._load_batch_manifest()
        entry = BATCH._dataset(payload, dataset_id)
        self.loaded_batch_id = entry["id"]
        self._preview_running = True
        try:
            self.raw_dir.value = entry["raw_dir"]
            self.run_dir.value = entry["run_dir"]
            paths = BATCH.dataset_paths(entry)
            self.geometry_dir.value = str(paths["setup_aligned"])
            self.processed_dir.value = str(paths["setup_chunk"])
            self.roi_dir.value = str(paths["roi"])
            pipeline = entry.get("pipeline", {})
            self.enable_geometry.value = bool(pipeline.get("enable_geometry", False))
            self.roi_only.value = bool(pipeline.get("roi_only", True))
            self.crop_to_roi_bounds.value = bool(pipeline.get("crop_to_roi_bounds", True))
            self.preview_frame_count.value = int(pipeline.get("preview_frame_count", 50))
            self.tracking_dir.value = str(paths["tracking"])
            for name, value in entry["geometry"].items():
                getattr(self, name).value = value
            for name, value in entry["preprocessing"].items():
                getattr(self, name).value = value
            for name, value in entry["detector"].items():
                if name in self.detector_widgets:
                    self.detector_widgets[name].value = value
            self.seed_min_area.value = entry["seed_min_area"]
            self.contrast_factor.value = entry["contrast_factor"]
            roi_tool = entry.get("roi_tool", {})
            self.wall_width.value = int(roi_tool.get("wall_half_width", self.wall_width.value))
            self.node_radius.value = int(roi_tool.get("node_radius", self.node_radius.value))
            self.last_preview_signature = None
            self._refresh_frames()
            self._refresh_roi_frames()
            if self.enable_geometry.value and list_images(paths["prescan_aligned"]):
                self.roi_source_dir.value = str(paths["prescan_aligned"])
                self.roi_frames = list_images(paths["prescan_aligned"])
            self._refresh_roi()
            self.detection_frame_index.value = min(
                int(entry.get("preview_frame", 0)), self.detection_frame_index.max
            )
        finally:
            self._preview_running = False
        return entry

    def _remove_batch_dataset(self, _: widgets.Button | None = None) -> None:
        self.batch_output.clear_output()
        try:
            dataset_id = self.batch_selector.value
            if not dataset_id:
                raise RuntimeError("Select a dataset")
            removed: list[dict[str, Any]] = []

            def apply(payload: dict[str, Any]) -> None:
                removed.append(BATCH._dataset(payload, dataset_id))
                payload["datasets"] = [item for item in payload["datasets"] if item["id"] != dataset_id]

            BATCH.update_manifest(self._batch_manifest_path(), apply)
            if self.loaded_batch_id == dataset_id:
                self.loaded_batch_id = None
            self._refresh_batch_list()
            with self.batch_output:
                print(f"Removed from the batch: {removed[0]['name']} (its files were not deleted)")
        except Exception as error:
            with self.batch_output:
                print(f"ERROR: {error}")
            self._set_status(str(error), "#b21f2d")

    def _redraw_batch_roi(self, _: widgets.Button | None = None) -> None:
        if not self.loaded_batch_id:
            self.preview_batch_output.clear_output()
            with self.preview_batch_output:
                print("Select a batch dataset first")
            return
        self._start_batch_stage("roi", selected=True, output=self.preview_batch_output,
                                dataset_id=self.loaded_batch_id, force=True)

    def _go_to_batch_preview(self, _: widgets.Button | None = None) -> None:
        self._refresh_batch_list()
        self.tabs.selected_index = 2
        if self.preview_dataset.value is None and self.preview_dataset.options:
            pending = [
                value for label, value in self.preview_dataset.options if "APPROVED" not in label
            ]
            self.preview_dataset.value = (pending or [self.preview_dataset.options[0][1]])[0]

    def _on_preview_dataset_change(self, change: dict[str, Any]) -> None:
        if self._syncing_preview_dataset or not change["new"]:
            return
        self._select_preview_dataset(change["new"])

    def _select_preview_dataset(self, dataset_id: str) -> None:
        self.preview_batch_output.clear_output()
        try:
            entry = self._load_batch_entry(dataset_id)
            self.tabs.selected_index = 2
            with self.preview_batch_output:
                print(f"Dataset: {entry['name']}   ({self._dataset_label(entry)})")
                if entry.get("prepare_status") != "complete":
                    print(
                        "ROI preview frames are not ready yet "
                        f"(status: {entry.get('prepare_status', 'not started')}). "
                        "Save its ROI first; the frames are made in the background. Refresh by reselecting."
                    )
            if self.frames and entry.get("prepare_status") == "complete":
                self._preview_detection(None)
        except Exception as error:
            with self.preview_batch_output:
                traceback.print_exc()
            self._set_status(str(error), "#b21f2d")

    def _step_preview_dataset(self, delta: int) -> None:
        self._refresh_batch_list()
        ids = [value for _, value in self.preview_dataset.options]
        if not ids:
            return
        current = self.preview_dataset.value
        index = ids.index(current) + delta if current in ids else 0
        target = ids[index % len(ids)]
        if target == current:
            self._select_preview_dataset(target)
        else:
            self.preview_dataset.value = target

    def _approve_from_preview(self, *, advance: bool) -> None:
        if not self.loaded_batch_id:
            self.preview_batch_output.clear_output()
            with self.preview_batch_output:
                print("Select a batch dataset first")
            return
        if self.last_preview_signature != self._preview_signature():
            self._preview_detection(None)
            self.preview_batch_output.clear_output()
            with self.preview_batch_output:
                print("Settings changed since the last preview. The preview was refreshed: check it and approve again.")
            return
        if not self._save_batch_dataset(approve=True, output=self.preview_batch_output):
            return
        if advance:
            self._refresh_batch_list()
            options = list(self.preview_dataset.options)
            ids = [value for _, value in options]
            start = ids.index(self.loaded_batch_id) if self.loaded_batch_id in ids else -1
            ordered = options[start + 1:] + options[: start + 1]
            pending = [value for label, value in ordered if "APPROVED" not in label]
            if pending:
                self.preview_dataset.value = pending[0]
            else:
                with self.preview_batch_output:
                    print("Every dataset is approved. Click PROCESS ALL.")

    def _approve_entry_with_settings(
        self, item: dict[str, Any], detector: dict[str, Any], seed_min_area: float, contrast_factor: float
    ) -> dict[str, int]:
        paths = BATCH.dataset_paths(item)
        if item.get("prepare_status") != "complete":
            raise RuntimeError(f"ROI preview frames not ready ({item.get('prepare_status', 'not started')})")
        signature = BATCH.roi_signature(paths["roi"])
        if signature is None:
            raise RuntimeError("ROI not saved")
        if item.get("prepared_roi_signature") not in (None, signature):
            raise RuntimeError("ROI redrawn after preview frames were made; rerun its preview frames")
        frames = list_images(paths["setup_chunk"])
        if not frames:
            raise RuntimeError("ROI preview frames are missing")
        frame = frames[min(int(item.get("preview_frame", 0)), len(frames) - 1)]
        image_bytes, _, counts = render_seed_preview(
            frame, detector, seed_min_area=seed_min_area, contrast_factor=contrast_factor, roi_dir=paths["roi"]
        )
        preview_path = paths["run"] / "approval_preview.png"
        preview_path.write_bytes(image_bytes)
        config = write_selected_config(
            paths["config"],
            build_selected_config(
                self.base_payload,
                processed_dir=paths["setup_chunk"],
                detector_values=detector,
                seed_min_area=seed_min_area,
                contrast_factor=contrast_factor,
                roi_dir=processing_roi_dir(paths["setup_chunk"], paths["roi"]),
                workers=self.batch_workers.value,
            ),
        )
        fields = {
            "detector": dict(detector),
            "seed_min_area": float(seed_min_area),
            "contrast_factor": float(contrast_factor),
            "preview_approved": True,
            "preview_signature": f"shared settings, preview image {preview_path}",
            "config_path": str(config),
            "config_sha256": BATCH.file_sha256(config),
            "roi_signature": signature,
            "approved_at": datetime.now().isoformat(timespec="seconds"),
        }
        BATCH.update_manifest(
            self._batch_manifest_path(), lambda payload: BATCH._dataset(payload, item["id"]).update(fields)
        )
        return counts

    def _apply_settings_to_all(self, _: widgets.Button | None = None) -> None:
        self.preview_batch_output.clear_output()
        try:
            detector = self._detector_values()
            seed = float(self.seed_min_area.value)
            contrast = float(self.contrast_factor.value)
            rows = []
            for item in self._load_batch_manifest()["datasets"]:
                if item.get("process_status") == "complete":
                    rows.append({"dataset": item["name"], "result": "already processed; unchanged"})
                    continue
                try:
                    counts = self._approve_entry_with_settings(item, detector, seed, contrast)
                    rows.append({"dataset": item["name"], "result": "approved", **counts})
                except Exception as error:
                    rows.append({"dataset": item["name"], "result": f"NOT approved: {error}"})
            self._refresh_batch_list()
            with self.preview_batch_output:
                print(f"Thresholds applied: seed min area={seed:g}, contrast={contrast:g}, detector from this page.")
                print("Each dataset's preview image is saved as approval_preview.png in its run folder.")
                display(pd.DataFrame(rows))
            self.last_preview_signature = None
            self._set_status("shared thresholds applied to the batch")
        except Exception as error:
            with self.preview_batch_output:
                traceback.print_exc()
            self._set_status(str(error), "#b21f2d")

    def _start_batch_stage(
        self,
        stage: str,
        *,
        selected: bool,
        output: widgets.Output | None = None,
        dataset_id: str | None = None,
        force: bool = False,
        clear: bool = True,
    ) -> None:
        output = output or self.batch_output
        if clear:
            output.clear_output()
        dataset_id = dataset_id or (self.batch_selector.value if selected else None)
        try:
            if self.batch_process is not None and self.batch_process.poll() is None:
                raise RuntimeError(
                    f"A batch job ({self.batch_stage}) is still running (PID {self.batch_process.pid}). "
                    "Wait for it or check 'Refresh batch status / log'."
                )
            manifest = self._batch_manifest_path()
            payload = self._load_batch_manifest()
            if not payload["datasets"]:
                raise RuntimeError("Add at least one dataset to the queue")
            if selected and not dataset_id:
                raise RuntimeError("Select a dataset")
            if stage in ("process", "analyze"):
                fps = float(self.batch_fps.value)
                if fps <= 0:
                    raise ValueError("Video FPS must be greater than zero")
                routes = self._batch_routes()

                def apply(fresh: dict[str, Any]) -> None:
                    for item in fresh["datasets"]:
                        if stage == "analyze" or item.get("process_status") != "complete":
                            item["fps"] = fps
                            analysis = item.setdefault("analysis", {})
                            analysis.pop("clock_start", None)
                            analysis["routes"] = routes

                BATCH.update_manifest(manifest, apply)
            if stage == "process":
                targets = [
                    item for item in self._load_batch_manifest()["datasets"]
                    if not dataset_id or item["id"] == dataset_id
                ]
                BATCH.validate_full_batch(targets)
            command = [
                sys.executable, "-u", str(BATCH_RUNNER_PATH), "--manifest", str(manifest),
                "--stage", stage, "--workers", str(int(self.batch_workers.value)),
            ]
            if dataset_id:
                command.extend(["--dataset-id", str(dataset_id)])
            if force:
                command.append("--force")
            log_path = Path(self.batch_root.value).expanduser().resolve() / f"batch_{stage}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            env = os.environ.copy()
            env["PYTHONPATH"] = str(Path(__file__).resolve().parent) + os.pathsep + env.get("PYTHONPATH", "")
            with log_path.open("w", encoding="utf-8") as log:
                self.batch_process = subprocess.Popen(
                    command, stdout=log, stderr=subprocess.STDOUT, creationflags=flags, env=env
                )
            self.batch_stage = stage
            with output:
                print(f"Batch {stage} started (PID {self.batch_process.pid}), workers={self.batch_workers.value}")
                print(f"Log: {log_path}")
                if stage in ("setup", "roi"):
                    print("The ROI tool opens in its own window. S = save and open the next dataset; Q = stop.")
                print("Use 'Refresh batch status / log' on the Batch page to follow progress.")
            self._set_status(f"batch {stage} is running", "#856404")
        except Exception as error:
            with output:
                print(f"NOT started: {error}")
            self._set_status(str(error).splitlines()[0], "#b21f2d")

    def _refresh_batch_status(self, _: widgets.Button | None = None) -> None:
        self.batch_output.clear_output()
        self._refresh_batch_list()
        state = "not running"
        code = None
        if self.batch_process is not None:
            code = self.batch_process.poll()
            state = "running" if code is None else f"finished with exit code {code}"
        with self.batch_output:
            print(f"Batch job ({self.batch_stage or '-'}): {state}")
            if not self.batch_root.value.strip():
                print("No batch yet: paste raw folders and press ①")
                return
            root = Path(self.batch_root.value).expanduser().resolve()
            logs = sorted(root.glob("batch_*.log"), key=lambda path: path.stat().st_mtime)
            if logs:
                latest = logs[-1]
                print(f"Latest log: {latest}")
                print("\n".join(latest.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]))
            try:
                datasets = self._load_batch_manifest()["datasets"]
            except Exception:
                datasets = []
            lines = []
            for item in datasets:
                run = Path(item["run_dir"])
                dataset_logs = sorted(run.glob("batch_*.log"), key=lambda path: path.stat().st_mtime) if run.is_dir() else []
                if dataset_logs:
                    tail = dataset_logs[-1].read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
                    lines.append(f"  {item['name']}: {tail[0] if tail else ''}")
            if lines:
                print("\nLatest line per dataset:")
                print("\n".join(lines))
        if code == 0:
            self._set_status(f"batch {self.batch_stage} completed successfully")
            if self.batch_stage in ("process", "analyze"):
                self._show_batch_mfpt()
        elif code is not None:
            self._set_status(state, "#b21f2d")

    def _show_batch_mfpt(self, _: widgets.Button | None = None) -> None:
        self.batch_mfpt_output.clear_output()
        if not self.batch_root.value.strip():
            return
        root = Path(self.batch_root.value).expanduser().resolve()
        summary_path = root / "batch_mfpt_summary.csv"
        with self.batch_mfpt_output:
            if not summary_path.is_file():
                print(f"No batch MFPT yet: {summary_path}")
                return
            print(f"Mean first passage time per dataset: {summary_path}")
            display(pd.read_csv(summary_path))
            wide = root / "batch_mfpt_seconds_by_dataset.csv"
            if wide.is_file():
                print("MFPT (seconds) side by side:")
                display(pd.read_csv(wide))
            occupancy = root / "batch_state_occupancy.csv"
            if occupancy.is_file():
                print("State occupancy:")
                display(pd.read_csv(occupancy))

    def _refresh_passage_nodes(self, _: widgets.Button | None = None) -> None:
        previous_start = self.start_node.value
        previous_end = self.end_node.value
        self.roi_nodes = load_roi_nodes(self._active_processing_roi_dir())
        options = [
            (
                f"{node['id']}  (x={node['x']:.0f}, y={node['y']:.0f}, r={node['radius']:.0f})",
                node["id"],
            )
            for node in self.roi_nodes
        ]
        self.start_node.options = options
        self.end_node.options = options
        ids = [node["id"] for node in self.roi_nodes]
        if previous_start in ids:
            self.start_node.value = previous_start
        elif ids:
            self.start_node.value = ids[0]
        if previous_end in ids and previous_end != self.start_node.value:
            self.end_node.value = previous_end
        elif len(ids) >= 2:
            self.end_node.value = ids[1]
        elif ids:
            self.end_node.value = ids[0]
        self._set_status(f"loaded {len(self.roi_nodes)} passage nodes")

    def _calculate_passage_times(self, *, all_pairs: bool) -> None:
        self.passage_output.clear_output()
        try:
            self._refresh_passage_nodes()
            if len(self.roi_nodes) < 2:
                raise RuntimeError("At least two ROI passage nodes are required")
            points_path = Path(self.tracking_dir.value).resolve() / "all_track_points.csv"
            if not points_path.is_file():
                raise FileNotFoundError(f"Tracking points are not ready yet: {points_path}")
            result = STATES.analyze_tracking_output(
                points_path.parent,
                self.roi_nodes,
                fps=float(self.passage_fps.value),
                real_detections_only=bool(self.passage_real_only.value),
                routes=self.passage_routes.value,
            )
            events = result["events"][result["events"]["reached"].astype(bool)]
            complete_summary = result["summary"]
            output_dir = result["output_dir"]

            if all_pairs:
                shown_events = events
                shown_summary = complete_summary
                label = "all node pairs and extra routes"
            else:
                start_id = self.start_node.value
                end_id = self.end_node.value
                if not start_id or not end_id or start_id == end_id:
                    raise ValueError("Choose two different passage nodes")
                route = f"{start_id}>{end_id}"
                shown_events = events[events["route"] == route].copy()
                shown_summary = complete_summary[complete_summary["route"] == route]
                label = f"{start_id} → {end_id}"

            with self.passage_output:
                print(
                    f"Mean first passage time: {label} | FPS={self.passage_fps.value:g} | "
                    f"local detections only={self.passage_real_only.value}"
                )
                print(f"States, visits, transitions, and MFPT tables saved in: {output_dir}")
                if shown_events.empty:
                    print("No valid node-to-node passages were found.")
                display(shown_summary)
                display(result["occupancy"])
                display(shown_events.sort_values("passage_seconds").head(500).reset_index(drop=True))
                if len(shown_events) > 500:
                    print(f"Showing the fastest 500 of {len(shown_events)} passage events.")
            self._set_status(
                f"calculated {len(shown_events)} passage events for {label}"
            )
        except Exception as error:
            with self.passage_output:
                traceback.print_exc()
            self._set_status(str(error), "#b21f2d")


def create_interface() -> widgets.Widget:
    """Create a fresh notebook interface."""
    return PipelineInterface().widget


__all__ = [
    "PipelineInterface",
    "create_interface",
    "compute_passage_events",
    "list_images",
    "load_detector_payload",
    "load_roi_nodes",
    "prepare_geometry_frames",
    "process_chunk_only",
    "run_background_stage",
    "run_geometry_stage",
    "run_preprocessing_pipeline",
    "render_geometry_preview",
    "render_seed_preview",
    "summarize_passage_events",
    "transform_gray_frame",
    "write_cropped_roi_bundle",
]
