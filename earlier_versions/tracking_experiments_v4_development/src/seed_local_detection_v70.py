"""Frame-0 seed inventory and later local-tile detection for V70."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from overlap_mask_match_v70 import MaskBlob, mask_orientation
from unified_local_detection_plan_v59 import canonical_local_roi


SEED_TILE_CORE = 256
SEED_TILE_HALO = 96
SEED_CSV_COLUMNS = (
    "track_id",
    "x",
    "y",
    "area",
    "brightness",
    "needs_split",
    "source",
)


def detection_to_blob(detection, origin_x: int = 0, origin_y: int = 0) -> MaskBlob:
    """Convert a zip-detector Detection into a positioned mask blob."""
    mask = np.asarray(detection._mask, dtype=bool)
    orientation_x, orientation_y, aspect_ratio = mask_orientation(mask)
    return MaskBlob(
        x=float(detection.x) + origin_x,
        y=float(detection.y) + origin_y,
        area=int(detection.area),
        brightness=float(detection.median_intensity),
        orientation_x=orientation_x,
        orientation_y=orientation_y,
        aspect_ratio=aspect_ratio,
        needs_split=bool(detection.needs_split),
        x0=int(detection._x0) + origin_x,
        y0=int(detection._y0) + origin_y,
        mask=mask,
    )


def filter_blobs_in_roi(
    blobs: list[MaskBlob],
    roi_mask: np.ndarray,
    wall_mask: np.ndarray,
) -> list[MaskBlob]:
    from roi_wall_acceptance_v59 import detection_in_roi_or_wall

    return [
        blob
        for blob in blobs
        if detection_in_roi_or_wall(blob.x, blob.y, roi_mask, wall_mask)
    ]


def seed_table(blobs: list[MaskBlob], *, source: str = "auto") -> pd.DataFrame:
    rows = []
    for index, blob in enumerate(blobs):
        rows.append(
            {
                "track_id": index,
                "x": blob.x,
                "y": blob.y,
                "area": blob.area,
                "brightness": blob.brightness,
                "needs_split": bool(blob.needs_split),
                "source": source,
            }
        )
    return pd.DataFrame(rows, columns=list(SEED_CSV_COLUMNS))


def merge_manual_seeds(
    auto_seeds: pd.DataFrame,
    manual_path: Path | None,
) -> pd.DataFrame:
    """Append extra frame-0 points. Existing auto rows keep their track ids."""
    if manual_path is None or not Path(manual_path).exists():
        return auto_seeds.copy()
    extra = pd.read_csv(manual_path)
    if extra.empty:
        return auto_seeds.copy()
    needed = {"x", "y"}
    missing = needed - set(extra.columns)
    if missing:
        raise ValueError(f"manual seed CSV missing columns: {sorted(missing)}")
    start_id = 0 if auto_seeds.empty else int(auto_seeds["track_id"].max()) + 1
    rows = []
    for offset, row in enumerate(extra.itertuples(index=False)):
        rows.append(
            {
                "track_id": start_id + offset,
                "x": float(row.x),
                "y": float(row.y),
                "area": int(getattr(row, "area", 0) or 0),
                "brightness": float(getattr(row, "brightness", 0.0) or 0.0),
                "needs_split": bool(getattr(row, "needs_split", False)),
                "source": "manual",
            }
        )
    extra_table = pd.DataFrame(rows, columns=list(SEED_CSV_COLUMNS))
    if auto_seeds.empty:
        return extra_table
    return pd.concat([auto_seeds, extra_table], ignore_index=True)


def plan_local_tiles(
    points: list[tuple[float, float]],
    width: int,
    height: int,
    *,
    core: int = SEED_TILE_CORE,
    halo: int = SEED_TILE_HALO,
) -> list[tuple[int, int, int, int]]:
    """Unique grid tiles covering the given seed / track positions."""
    tiles = []
    seen = set()
    for x, y in points:
        tile = canonical_local_roi(
            x, y, width, height, core=core, halo=halo
        )
        if tile not in seen:
            seen.add(tile)
            tiles.append(tile)
    return tiles


def detect_tiles(
    gray: np.ndarray,
    tiles: list[tuple[int, int, int, int]],
    detect_frame: Callable,
    config,
) -> list[MaskBlob]:
    """Run the zip detector on each tile and shift coordinates back."""
    blobs: list[MaskBlob] = []
    for x0, x1, y0, y1 in tiles:
        crop = gray[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        result = detect_frame(crop, config)
        for detection in result.detections:
            blobs.append(detection_to_blob(detection, origin_x=x0, origin_y=y0))
    return dedupe_blobs(blobs)


def dedupe_blobs(
    blobs: list[MaskBlob], *, distance: float = 12.0
) -> list[MaskBlob]:
    """Keep the larger blob when two tile results land on the same worm."""
    kept: list[MaskBlob] = []
    for blob in sorted(blobs, key=lambda item: int(item.area), reverse=True):
        duplicate = False
        for existing in kept:
            gap = ((blob.x - existing.x) ** 2 + (blob.y - existing.y) ** 2) ** 0.5
            if gap <= distance:
                duplicate = True
                break
        if not duplicate:
            kept.append(blob)
    return kept


def enhance_gray(gray: np.ndarray, contrast_factor: float) -> np.ndarray:
    return np.clip(
        gray.astype(np.float32) * float(contrast_factor), 0, 255
    ).astype(np.uint8)
