"""Multi-dataset batch: 50-frame setup, ROI queue, full processing, and analysis.

Stages (``--stage``):

* ``prescan``  first N frames, full-frame background subtraction (no ROI needed);
               also writes a motion max-projection used as an ROI reference.
* ``roi``      opens the ROI tool for every dataset without a saved ROI, one after
               another; each save immediately queues that dataset's ``prepare``.
* ``setup``    ``prescan`` for all datasets in parallel, then the ``roi`` queue.
* ``prepare``  first N frames, ROI-only background subtraction for preview.
* ``process``  validates the whole batch, then full ROI background subtraction,
               tracking, and node states / MFPT for every dataset in parallel.
* ``analyze``  recompute node states / MFPT for completed datasets.

Every dataset keeps its own run folder.  Each worker updates only its own
entry in the manifest under a file lock, so the notebook can approve previews
while a batch job is running.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Callable

import cv2
import numpy as np


MANIFEST_VERSION = 1
REQUIRED_ROI_FILES = ("roi_mask.png", "wall_mask.png", "roi_wall_overlay.png", "roi_regions.json")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
PER_DATASET_STAGES = ("prescan", "prepare", "process", "analyze")
ALL_STAGES = ("prescan", "roi", "setup", "prepare", "process", "analyze")
DEFAULT_WORKERS = 4
DEFAULT_FPS = 15.0
ROI_SAVED_EXIT_CODE = 0
ROI_QUIT_EXIT_CODE = 2

INTERACTIVE_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = INTERACTIVE_DIR.parents[1]
ROI_TOOL_PATH = PACKAGE_ROOT / "08_latest_pipeline" / "01_roi" / "draw_roi_mask_v55.py"
_print_lock = threading.Lock()


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def log(message: str) -> None:
    with _print_lock:
        print(f"{datetime.now().strftime('%H:%M:%S')} {message}", flush=True)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def roi_signature(roi_dir: str | Path) -> str | None:
    root = Path(roi_dir)
    files = [root / name for name in REQUIRED_ROI_FILES]
    if not all(path.is_file() for path in files):
        return None
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(bytes.fromhex(file_sha256(path)))
    return digest.hexdigest()


@contextmanager
def manifest_lock(path: str | Path, timeout: float = 120.0):
    lock = Path(path).expanduser().resolve().with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    while True:
        try:
            handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > 300:
                    lock.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > deadline:
                raise TimeoutError(f"Manifest is locked: {lock}")
            time.sleep(0.05)
    try:
        yield
    finally:
        os.close(handle)
        lock.unlink(missing_ok=True)


def _retry(action: Callable[[], Any]) -> Any:
    # Windows refuses os.replace while another process is reading the file.
    for attempt in range(40):
        try:
            return action()
        except (PermissionError, json.JSONDecodeError):
            if attempt == 39:
                raise
            time.sleep(0.05)


def load_manifest(path: str | Path) -> dict[str, Any]:
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        return {"version": MANIFEST_VERSION, "created_at": now(), "datasets": []}
    payload = _retry(lambda: json.loads(target.read_text(encoding="utf-8")))
    if payload.get("version") != MANIFEST_VERSION or not isinstance(payload.get("datasets"), list):
        raise ValueError(f"Unsupported batch manifest: {target}")
    return payload


def save_manifest(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = now()
    temporary = target.with_suffix(f"{target.suffix}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _retry(lambda: temporary.replace(target))


def update_manifest(path: str | Path, change: Callable[[dict[str, Any]], Any]) -> Any:
    """Locked read-modify-write; ``change`` edits the payload in place."""
    with manifest_lock(path):
        payload = load_manifest(path)
        result = change(payload)
        save_manifest(path, payload)
    return result


def commit_entry(manifest_path: Path, entry: dict[str, Any], **fields: Any) -> None:
    entry.update(fields)

    def apply(payload: dict[str, Any]) -> None:
        _dataset(payload, entry["id"]).update(fields)

    update_manifest(manifest_path, apply)


def dataset_paths(entry: dict[str, Any]) -> dict[str, Path]:
    run = Path(entry["run_dir"]).expanduser().resolve()
    return {
        "run": run,
        "prescan": run / "prescan_50",
        "prescan_aligned": run / "prescan_50" / "aligned_gray",
        "prescan_chunk": run / "prescan_50" / "chunk_only",
        "prescan_motion": run / "prescan_50" / "motion_max_projection.png",
        "setup": run / "setup_100",
        "setup_aligned": run / "setup_100" / "aligned_gray",
        "setup_chunk": run / "setup_100" / "chunk_only",
        "roi": run / "roi",
        "full": run / "full",
        "full_aligned": run / "full" / "aligned_gray",
        "full_chunk": run / "full" / "chunk_only",
        "tracking": run / "tracking",
        "analysis": run / "tracking" / "state_analysis",
        "runtime": run / "_runtime_root",
        "config": run / "detection_ui_config_selected.json",
        "log": run / "tracking.log",
    }


def _dataset(payload: dict[str, Any], dataset_id: str) -> dict[str, Any]:
    matches = [item for item in payload["datasets"] if item["id"] == dataset_id]
    if len(matches) != 1:
        raise KeyError(f"Unknown dataset id: {dataset_id}")
    return matches[0]


def _targets(payload: dict[str, Any], dataset_id: str | None) -> list[dict[str, Any]]:
    return [_dataset(payload, dataset_id)] if dataset_id else list(payload["datasets"])


def _assert_new_or_empty(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {path}")


def _folder_has_files(path: Path) -> bool:
    return path.is_dir() and any(path.iterdir())


def archive_folder(path: Path) -> Path | None:
    """Keep an earlier result by renaming it, so a rerun starts from an empty folder."""
    if not _folder_has_files(path):
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = path.with_name(f"{path.name}_archived_{stamp}")
    suffix = 2
    while target.exists():
        target = path.with_name(f"{path.name}_archived_{stamp}_{suffix}")
        suffix += 1
    path.rename(target)
    return target


def _progress(name: str, stage: str):
    last = {"value": -1}

    def update(done: int, total: int) -> None:
        percent = int(100 * done / max(1, total))
        if percent == 100 or percent >= last["value"] + 10:
            log(f"[{name}] {stage}: {done}/{total} ({percent}%)")
            last["value"] = percent

    return update


def _preview_count(entry: dict[str, Any], available: int) -> int:
    requested = int(entry.get("pipeline", {}).get("preview_frame_count", 50))
    return min(max(2, requested), available)


def roi_reference_frame(entry: dict[str, Any]) -> Path:
    """Frame the ROI is drawn on: first aligned prescan frame if geometry is on, else raw."""
    from pipeline_interface import list_images

    paths = dataset_paths(entry)
    if entry.get("pipeline", {}).get("enable_geometry"):
        aligned = list_images(paths["prescan_aligned"])
        if not aligned:
            raise RuntimeError(f"[{entry['name']}] geometry is enabled; run the 50-frame prescan first")
        return aligned[0]
    frames = list_images(entry["raw_dir"])
    if not frames:
        raise RuntimeError(f"[{entry['name']}] No input images: {entry['raw_dir']}")
    return frames[0]


def write_motion_projection(chunk_dir: Path, target: Path) -> None:
    from pipeline_interface import list_images

    projection: np.ndarray | None = None
    for frame in list_images(chunk_dir):
        image = cv2.imread(str(frame), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        projection = image if projection is None else np.maximum(projection, image)
    if projection is None:
        return
    high = float(np.percentile(projection, 99.9))
    if high > 0:
        projection = np.clip(projection.astype(np.float32) * (255.0 / high), 0, 255).astype(np.uint8)
    cv2.imwrite(str(target), projection)


def prescan_dataset(entry: dict[str, Any], commit: Callable[..., None]) -> None:
    from pipeline_interface import list_images, run_preprocessing_pipeline

    paths = dataset_paths(entry)
    raw = Path(entry["raw_dir"]).expanduser().resolve()
    frames = list_images(raw)
    if not frames:
        raise RuntimeError(f"[{entry['name']}] No input images: {raw}")
    archived = archive_folder(paths["prescan"])
    if archived:
        log(f"[{entry['name']}] earlier prescan kept at {archived}")
    pipeline = entry.get("pipeline", {})
    count = _preview_count(entry, len(frames))
    progress = {
        "geometry": _progress(entry["name"], "prescan geometry"),
        "background": _progress(entry["name"], f"prescan background subtraction ({count} frames)"),
    }
    summary = run_preprocessing_pipeline(
        raw,
        paths["prescan_aligned"],
        paths["prescan_chunk"],
        roi_dir=None,
        frame_count=count,
        enable_geometry=bool(pipeline.get("enable_geometry", False)),
        roi_only=False,
        crop_to_roi_bounds=False,
        geometry_values=entry["geometry"],
        background_values=entry["preprocessing"],
        stages=tuple(pipeline.get("stages", ("geometry", "background"))),
        progress=lambda stage, done, total: progress[stage](done, total),
    )
    write_motion_projection(paths["prescan_chunk"], paths["prescan_motion"])
    (paths["prescan"] / "prescan_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    commit(prescan_status="complete", prescan_frames=count, prescan_at=now())


def prepare_dataset(entry: dict[str, Any], commit: Callable[..., None]) -> None:
    from pipeline_interface import list_images, run_preprocessing_pipeline

    paths = dataset_paths(entry)
    raw = Path(entry["raw_dir"]).expanduser().resolve()
    frames = list_images(raw)
    if not frames:
        raise RuntimeError(f"[{entry['name']}] No input images: {raw}")
    pipeline = entry.get("pipeline", {})
    count = _preview_count(entry, len(frames))
    enable_geometry = bool(pipeline.get("enable_geometry", False))
    roi_only = bool(pipeline.get("roi_only", True))
    stages = tuple(pipeline.get("stages", ("geometry", "background")))
    if roi_only:
        missing = [name for name in REQUIRED_ROI_FILES if not (paths["roi"] / name).is_file()]
        if missing:
            raise RuntimeError(
                f"[{entry['name']}] Draw and save ROI before preview processing: {', '.join(missing)}"
            )
    archived = archive_folder(paths["setup"])
    if archived:
        log(f"[{entry['name']}] earlier ROI preview frames kept at {archived}")
    signature = roi_signature(paths["roi"])
    commit(preview_approved=False)
    stage_progress = {
        "geometry": _progress(entry["name"], "optional geometry"),
        "background": _progress(entry["name"], f"ROI background preview ({count} frames)"),
    }
    summary = run_preprocessing_pipeline(
        raw,
        paths["setup_aligned"],
        paths["setup_chunk"],
        roi_dir=paths["roi"],
        frame_count=count,
        enable_geometry=enable_geometry,
        roi_only=roi_only,
        crop_to_roi_bounds=bool(pipeline.get("crop_to_roi_bounds", True)),
        geometry_values=entry["geometry"],
        background_values=entry["preprocessing"],
        stages=stages,
        progress=lambda stage, done, total: stage_progress[stage](done, total),
    )
    if enable_geometry:
        shutil.copy2(paths["setup_aligned"] / "geom.json", paths["setup_chunk"] / "geom.json")
    (paths["setup"] / "setup_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    commit(prepare_status="complete", prepared_frames=count, prepared_at=now(),
           prepared_roi_signature=signature)


def validate_full_batch(entries: list[dict[str, Any]]) -> None:
    if not entries:
        raise RuntimeError("The batch has no datasets")
    errors: list[str] = []
    seen_runs: set[Path] = set()
    for entry in entries:
        paths = dataset_paths(entry)
        raw = Path(entry["raw_dir"]).expanduser().resolve()
        if paths["run"] in seen_runs:
            errors.append(f"[{entry['name']}] duplicate run folder: {paths['run']}")
        seen_runs.add(paths["run"])
        if entry.get("process_status") == "complete":
            continue
        if not raw.is_dir():
            errors.append(f"[{entry['name']}] raw folder is missing: {raw}")
        elif not any(path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES for path in raw.iterdir()):
            errors.append(f"[{entry['name']}] raw folder contains no supported images: {raw}")
        if entry.get("prepare_status") != "complete":
            errors.append(f"[{entry['name']}] ROI preview frames are not ready")
        setup_frames = (
            sorted(
                path for path in paths["setup_chunk"].iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
            if paths["setup_chunk"].is_dir() else []
        )
        if not setup_frames:
            errors.append(f"[{entry['name']}] ROI preview frames are missing")
        if not entry.get("preview_approved"):
            errors.append(f"[{entry['name']}] detection preview is not approved")
        missing = [name for name in REQUIRED_ROI_FILES if not (paths["roi"] / name).is_file()]
        if missing:
            errors.append(f"[{entry['name']}] ROI is incomplete: {', '.join(missing)}")
        if not paths["config"].is_file():
            errors.append(f"[{entry['name']}] selected detector config is missing")
        elif entry.get("config_sha256") != file_sha256(paths["config"]):
            errors.append(f"[{entry['name']}] detector config changed after approval")
        current_roi_signature = roi_signature(paths["roi"])
        if current_roi_signature is not None and entry.get("roi_signature") != current_roi_signature:
            errors.append(f"[{entry['name']}] ROI changed after preview approval")
        prepared_signature = entry.get("prepared_roi_signature")
        if current_roi_signature is not None and prepared_signature not in (None, current_roi_signature):
            errors.append(f"[{entry['name']}] ROI was redrawn after the preview frames were made; rerun its preview")
        if setup_frames and not missing:
            setup_image = cv2.imread(str(setup_frames[0]), cv2.IMREAD_GRAYSCALE)
            preview_roi = paths["setup_chunk"] / "_roi_cropped"
            if not preview_roi.is_dir():
                preview_roi = paths["roi"]
            roi_image = cv2.imread(str(preview_roi / "roi_mask.png"), cv2.IMREAD_GRAYSCALE)
            wall_image = cv2.imread(str(preview_roi / "wall_mask.png"), cv2.IMREAD_GRAYSCALE)
            if setup_image is None or roi_image is None or wall_image is None:
                errors.append(f"[{entry['name']}] setup/ROI images could not be decoded")
            elif setup_image.shape != roi_image.shape or setup_image.shape != wall_image.shape:
                errors.append(
                    f"[{entry['name']}] ROI size {roi_image.shape} / wall size {wall_image.shape} "
                    f"does not match processed size {setup_image.shape}"
                )
    if errors:
        raise RuntimeError("Batch validation failed before processing:\n- " + "\n- ".join(errors))


def analyze_dataset(entry: dict[str, Any], commit: Callable[..., None]) -> None:
    from state_analysis import analyze_tracking_output, nodes_for_tracking_frames

    paths = dataset_paths(entry)
    if not (paths["tracking"] / "all_track_points.csv").is_file():
        raise RuntimeError(f"[{entry['name']}] tracking output is missing")
    nodes = nodes_for_tracking_frames(paths["roi"], paths["full_chunk"])
    if not nodes:
        commit(analysis_status="skipped: no passage nodes in ROI", analysis_at=now())
        log(f"[{entry['name']}] no passage nodes; states/MFPT skipped")
        return
    analysis = entry.get("analysis", {})
    node_ids = {str(node["id"]) for node in nodes}
    routes, skipped = [], []
    for route in analysis.get("routes", []):
        parts = [part.strip() for part in str(route).replace("->", ">").split(">") if part.strip()]
        (routes if set(parts) <= node_ids else skipped).append(route)
    if skipped:
        log(f"[{entry['name']}] routes skipped (nodes not in this ROI {sorted(node_ids)}): {skipped}")
    result = analyze_tracking_output(
        paths["tracking"],
        nodes,
        fps=float(entry.get("fps", DEFAULT_FPS)),
        output_dir=paths["analysis"],
        real_detections_only=bool(analysis.get("real_detections_only", True)),
        routes=routes,
    )
    reached = int(result["events"]["reached"].sum()) if not result["events"].empty else 0
    commit(analysis_status="complete", analysis_at=now(), analysis_nodes=len(nodes), analysis_passages=reached)
    log(f"[{entry['name']}] states + MFPT: {len(nodes)} nodes, {reached} passages -> {paths['analysis']}")


def process_dataset(entry: dict[str, Any], commit: Callable[..., None], package_root: Path = PACKAGE_ROOT) -> None:
    from pipeline_interface import list_images, run_preprocessing_pipeline

    paths = dataset_paths(entry)
    raw = Path(entry["raw_dir"]).expanduser().resolve()
    frame_count = len(list_images(raw))
    if frame_count == 0:
        raise RuntimeError(f"[{entry['name']}] No input images: {raw}")
    pipeline = entry.get("pipeline", {})
    enable_geometry = bool(pipeline.get("enable_geometry", False))
    for folder in (paths["full"], paths["tracking"]):
        archived = archive_folder(folder)
        if archived:
            log(f"[{entry['name']}] earlier partial output kept at {archived}")
        elif folder.is_dir():
            folder.rmdir()
    commit(process_status="background subtraction")
    stage_progress = {
        "geometry": _progress(entry["name"], "optional geometry full dataset"),
        "background": _progress(entry["name"], "ROI background full dataset"),
    }
    summary = run_preprocessing_pipeline(
        raw,
        paths["full_aligned"],
        paths["full_chunk"],
        roi_dir=paths["roi"],
        frame_count=None,
        enable_geometry=enable_geometry,
        roi_only=bool(pipeline.get("roi_only", True)),
        crop_to_roi_bounds=bool(pipeline.get("crop_to_roi_bounds", True)),
        geometry_values=entry["geometry"],
        background_values=entry["preprocessing"],
        stages=tuple(pipeline.get("stages", ("geometry", "background"))),
        progress=lambda stage, done, total: stage_progress[stage](done, total),
    )
    if enable_geometry:
        shutil.copy2(paths["full_aligned"] / "geom.json", paths["full_chunk"] / "geom.json")
    (paths["full"] / "processing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    commit(process_status="linking")
    log(f"[{entry['name']}] linking started; tracker log: {paths['log']}")
    tracking_roi = paths["full_chunk"] / "_roi_cropped"
    if not tracking_roi.is_dir():
        tracking_roi = paths["roi"]
    command = [
        sys.executable, "-u", str(package_root / "08_latest_pipeline/00_interactive/tracking_launcher.py"),
        "--tracker", str(package_root / "08_latest_pipeline/03_linking/run_accurate_tracking_160_withsc.py"),
        "--source", str(paths["full_chunk"]), "--roi-dir", str(tracking_roi),
        "--output-dir", str(paths["tracking"]), "--runtime-root", str(paths["runtime"]),
        "--detector-config", str(paths["config"]),
        "--seed-min-area", str(entry["seed_min_area"]),
        "--contrast-factor", str(entry["contrast_factor"]),
    ]
    with paths["log"].open("w", encoding="utf-8") as tracker_log:
        completed = subprocess.run(command, stdout=tracker_log, stderr=subprocess.STDOUT, check=False)
    if completed.returncode:
        raise RuntimeError(f"[{entry['name']}] tracking failed with exit code {completed.returncode}; see {paths['log']}")
    commit(process_status="states + MFPT", full_frame_count=frame_count)
    try:
        analyze_dataset(entry, commit)
    except Exception as error:
        commit(analysis_status=f"failed: {error}")
        log(f"[{entry['name']}] states/MFPT failed (tracking output is kept): {error}")
    commit(process_status="complete", completed_at=now())


STAGE_FUNCTIONS: dict[str, Callable[..., None]] = {
    "prescan": prescan_dataset,
    "prepare": prepare_dataset,
    "process": process_dataset,
    "analyze": analyze_dataset,
}


def _already_done(stage: str, entry: dict[str, Any]) -> bool:
    if stage == "prescan":
        return entry.get("prescan_status") == "complete"
    if stage == "prepare":
        return (
            entry.get("prepare_status") == "complete"
            and entry.get("prepared_roi_signature") == roi_signature(dataset_paths(entry)["roi"])
        )
    if stage == "process":
        return entry.get("process_status") == "complete"
    if stage == "analyze":
        return entry.get("process_status") != "complete"
    return False


def run_one(manifest_path: Path, stage: str, dataset_id: str, *, force: bool = False) -> None:
    """Run a per-dataset stage in this process and record its status."""
    payload = load_manifest(manifest_path)
    entry = _dataset(payload, dataset_id)
    if not force and _already_done(stage, entry):
        log(f"[{entry['name']}] {stage}: nothing to do; skipped")
        return
    if stage == "process":
        validate_full_batch([entry])

    def commit(**fields: Any) -> None:
        commit_entry(manifest_path, entry, **fields)

    log(f"[{entry['name']}] {stage} started")
    if stage != "analyze":
        commit(**{f"{stage}_status": "running", f"{stage}_error": None})
    try:
        STAGE_FUNCTIONS[stage](entry, commit)
    except Exception as error:
        commit(**{f"{stage}_status" if stage != "analyze" else "analysis_status": "failed",
                  f"{stage}_error": str(error)})
        traceback.print_exc()
        raise
    log(f"[{entry['name']}] {stage} complete")


def _dataset_log(entry: dict[str, Any], stage: str) -> Path:
    run = dataset_paths(entry)["run"]
    run.mkdir(parents=True, exist_ok=True)
    return run / f"batch_{stage}.log"


def _spawn_one(manifest_path: Path, stage: str, entry: dict[str, Any], force: bool) -> int:
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--manifest", str(manifest_path),
               "--stage", stage, "--dataset-id", entry["id"]]
    if force:
        command.append("--force")
    log_path = _dataset_log(entry, stage)
    log(f"[{entry['name']}] {stage} worker started; log: {log_path}")
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=False)
    tail = log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:] or [""]
    state = "finished" if completed.returncode == 0 else f"FAILED (exit {completed.returncode})"
    log(f"[{entry['name']}] {stage} worker {state}: {tail[0]}")
    return completed.returncode


def run_parallel(manifest_path: Path, stage: str, entries: list[dict[str, Any]], workers: int,
                 force: bool = False) -> list[str]:
    """Run one child process per dataset, at most ``workers`` at a time."""
    pending = [entry for entry in entries if force or not _already_done(stage, entry)]
    for entry in entries:
        if entry not in pending:
            log(f"[{entry['name']}] {stage}: already done; skipped")
    failures: list[str] = []
    if not pending:
        return failures
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futures = {entry["name"]: pool.submit(_spawn_one, manifest_path, stage, entry, force) for entry in pending}
        for name, future in futures.items():
            if future.result() != 0:
                failures.append(name)
    return failures


def _roi_command(entry: dict[str, Any], position: str) -> list[str]:
    paths = dataset_paths(entry)
    settings = entry.get("roi_tool", {})
    command = [
        sys.executable, str(ROI_TOOL_PATH),
        "--image", str(roi_reference_frame(entry)),
        "--output", str(paths["roi"]),
        "--wall-half-width", str(int(settings.get("wall_half_width", 28))),
        "--preview-max-width", str(int(settings.get("preview_max_width", 1800))),
        "--node-radius", str(int(settings.get("node_radius", 40))),
        "--title", f"{position} {entry['name']}",
        "--exit-on-save",
    ]
    if paths["prescan_motion"].is_file():
        command.extend(["--alt-image", str(paths["prescan_motion"])])
    return command


def run_roi_queue(
    manifest_path: Path,
    entries: list[dict[str, Any]],
    workers: int,
    prescans: dict[str, Future] | None = None,
    prepare_pool: ThreadPoolExecutor | None = None,
    redraw: bool = False,
) -> list[Future]:
    """Open the ROI tool for each dataset without an ROI (or every given one when redrawing); each save queues its preview frames."""
    todo = entries if redraw else [entry for entry in entries if roi_signature(dataset_paths(entry)["roi"]) is None]
    queued: list[Future] = []
    own_pool = prepare_pool is None
    pool = prepare_pool or ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        for entry in entries:
            if entry not in todo:
                log(f"[{entry['name']}] ROI already saved")
                queued.append(pool.submit(_spawn_one, manifest_path, "prepare", entry, False))
        env = os.environ.copy()
        env["PYTHONPATH"] = str(PACKAGE_ROOT / "08_latest_pipeline" / "03_linking") + os.pathsep + env.get("PYTHONPATH", "")
        for index, entry in enumerate(todo, start=1):
            if prescans and entry["id"] in prescans:
                if prescans[entry["id"]].result() != 0:
                    log(f"[{entry['name']}] prescan failed; opening ROI on the raw frame")
                entry.update(_dataset(load_manifest(manifest_path), entry["id"]))
            position = f"[{index}/{len(todo)}]"
            dataset_paths(entry)["roi"].mkdir(parents=True, exist_ok=True)
            log(f"{position} [{entry['name']}] ROI tool opened: draw ROI, press N for nodes, S to save and continue, Q to stop")
            completed = subprocess.run(_roi_command(entry, position), env=env, check=False)
            if completed.returncode != ROI_SAVED_EXIT_CODE or roi_signature(dataset_paths(entry)["roi"]) is None:
                log(f"{position} [{entry['name']}] ROI tool closed without saving; ROI queue stopped. "
                    "Start it again to continue with the remaining datasets.")
                break
            log(f"{position} [{entry['name']}] ROI saved; ROI-only preview frames queued")
            queued.append(pool.submit(_spawn_one, manifest_path, "prepare", entry, False))
        else:
            log("ROI queue finished: every dataset has an ROI")
    finally:
        if own_pool:
            for future in queued:
                future.result()
            pool.shutdown()
    return queued


def run_setup(manifest_path: Path, entries: list[dict[str, Any]], workers: int) -> list[str]:
    """Prescan every dataset in parallel while the ROI queue walks through them in order."""
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        prescans = {
            entry["id"]: pool.submit(_spawn_one, manifest_path, "prescan", entry, False)
            for entry in entries if not _already_done("prescan", entry)
        }
        prepares = run_roi_queue(manifest_path, entries, workers, prescans, pool)
        for entry in entries:
            if entry["id"] in prescans and prescans[entry["id"]].result() != 0:
                failures.append(f"{entry['name']} (prescan)")
        failures.extend(f"prepare #{index}" for index, future in enumerate(prepares) if future.result() != 0)
    return failures


def write_batch_summary(manifest_path: Path) -> None:
    import pandas as pd

    payload = load_manifest(manifest_path)
    root = manifest_path.parent
    tables: dict[str, list[pd.DataFrame]] = {"mfpt_summary": [], "state_occupancy": [], "state_transitions": []}
    for entry in payload["datasets"]:
        analysis = dataset_paths(entry)["analysis"]
        for name, frames in tables.items():
            path = analysis / f"{name}.csv"
            if path.is_file():
                table = pd.read_csv(path)
                table.insert(0, "dataset", entry["name"])
                frames.append(table)
    for name, frames in tables.items():
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(root / f"batch_{name}.csv", index=False)
    if tables["mfpt_summary"]:
        combined = pd.concat(tables["mfpt_summary"], ignore_index=True)
        wide = combined.pivot_table(index="route", columns="dataset", values="mfpt_seconds", dropna=False)
        wide = wide.reindex(combined["route"].drop_duplicates())
        wide.to_csv(root / "batch_mfpt_seconds_by_dataset.csv")
        log(f"Batch MFPT tables written to {root}")


def run_stage(manifest_path: Path, stage: str, dataset_id: str | None, *, workers: int = DEFAULT_WORKERS,
              force: bool = False, parallel: bool = True) -> None:
    manifest_path = Path(manifest_path).resolve()
    if dataset_id and stage in PER_DATASET_STAGES:
        run_one(manifest_path, stage, dataset_id, force=force)
        if stage in ("process", "analyze"):
            write_batch_summary(manifest_path)
        return
    entries = _targets(load_manifest(manifest_path), dataset_id)
    if not entries:
        raise RuntimeError("The batch has no datasets")
    log(f"Batch {stage}: {len(entries)} dataset(s), workers={workers}")
    if stage == "process":
        validate_full_batch(entries)
    if stage == "setup":
        failures = run_setup(manifest_path, entries, workers)
    elif stage == "roi":
        queued = run_roi_queue(manifest_path, entries, workers, redraw=force)
        failures = [f"prepare #{i}" for i, f in enumerate(queued) if f.result()]
    elif parallel:
        failures = run_parallel(manifest_path, stage, entries, workers, force)
    else:
        failures = []
        for entry in entries:
            try:
                run_one(manifest_path, stage, entry["id"], force=force)
            except Exception:
                failures.append(entry["name"])
    if stage in ("process", "analyze"):
        write_batch_summary(manifest_path)
    if failures:
        raise RuntimeError(f"Batch {stage} finished with failures: {', '.join(failures)}")
    log(f"Batch {stage} finished")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--stage", choices=ALL_STAGES, required=True)
    parser.add_argument("--dataset-id")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--force", action="store_true", help="rerun even if the stage is already complete")
    args = parser.parse_args()
    sys.path.insert(0, str(INTERACTIVE_DIR))
    run_stage(args.manifest.resolve(), args.stage, args.dataset_id, workers=args.workers, force=args.force)


if __name__ == "__main__":
    main()
