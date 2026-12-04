"""ROI-mask helpers for the streaming V55 tracker.

The ROI mask is the user-kept channel area.  The wall mask is derived only
from the interface between kept and rejected pixels; no full-movie occupancy
scan is required.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def normalize_roi_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        raise ValueError("ROI mask is missing")
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    if tuple(mask.shape) != tuple(shape):
        raise ValueError(f"ROI mask shape {mask.shape} does not match frame {shape}")
    return np.where(mask > 0, 255, 0).astype(np.uint8)


def load_roi_mask(path: str | Path, shape: tuple[int, int]) -> np.ndarray:
    path = Path(path)
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return normalize_roi_mask(mask, shape)


def wall_mask_from_roi(roi_mask: np.ndarray, half_width: int = 28) -> np.ndarray:
    """Return a band centered on the ROI/non-ROI interface.

    Both sides of the interface are included.  This matches the physical-wall
    interpretation: the wall is not the whole rejected region, only the band
    where valid channel pixels meet invalid pixels.
    """
    if half_width < 1:
        raise ValueError("half_width must be at least 1")
    roi = np.where(roi_mask > 0, 255, 0).astype(np.uint8)
    diameter = int(2 * half_width + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    outside_edge = cv2.dilate(roi, kernel, iterations=1)
    inside_edge = cv2.erode(roi, kernel, iterations=1)
    return cv2.subtract(outside_edge, inside_edge)


def split_roi_boundary_pools(
    roi_mask: np.ndarray,
    half_width: int = 18,
) -> dict[str, np.ndarray]:
    """Return disjoint `outer` and `inner` boundary bands for a ring-like ROI.

    The two pools are generated from different contours, not by cutting one
    combined wall mask afterward. Any rare overlap is assigned to its nearest
    source contour so a pixel can never belong to both pools.
    """
    if half_width < 1:
        raise ValueError("half_width must be at least 1")
    roi = np.where(roi_mask > 0, 255, 0).astype(np.uint8)
    contours, hierarchy = cv2.findContours(
        roi, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )
    if hierarchy is None:
        raise ValueError("ROI has no boundary contours")
    hierarchy = hierarchy[0]
    outer_candidates = [
        index for index, row in enumerate(hierarchy) if int(row[3]) == -1
    ]
    if not outer_candidates:
        raise ValueError("ROI has no outer boundary")
    outer_index = max(outer_candidates, key=lambda i: cv2.contourArea(contours[i]))
    inner_candidates = [
        index for index, row in enumerate(hierarchy)
        if int(row[3]) == outer_index
    ]
    if not inner_candidates:
        raise ValueError("ROI has no inner boundary; two independent pools are required")
    inner_index = max(inner_candidates, key=lambda i: cv2.contourArea(contours[i]))

    source_masks: dict[str, np.ndarray] = {}
    for name, contour_index in (("outer", outer_index), ("inner", inner_index)):
        source = np.zeros_like(roi)
        cv2.drawContours(source, contours, contour_index, 255, 1)
        source_masks[name] = source

    diameter = int(2 * half_width + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    pools = {
        name: cv2.dilate(source, kernel, iterations=1)
        for name, source in source_masks.items()
    }
    overlap = (pools["outer"] > 0) & (pools["inner"] > 0)
    if np.any(overlap):
        distance_outer = cv2.distanceTransform(
            np.where(source_masks["outer"] == 0, 1, 0).astype(np.uint8),
            cv2.DIST_L2,
            5,
        )
        distance_inner = cv2.distanceTransform(
            np.where(source_masks["inner"] == 0, 1, 0).astype(np.uint8),
            cv2.DIST_L2,
            5,
        )
        outer_wins = overlap & (distance_outer <= distance_inner)
        inner_wins = overlap & ~outer_wins
        pools["inner"][outer_wins] = 0
        pools["outer"][inner_wins] = 0
    return pools


def point_in_roi(x: float, y: float, roi_mask: np.ndarray) -> bool:
    row = int(np.clip(round(y), 0, roi_mask.shape[0] - 1))
    column = int(np.clip(round(x), 0, roi_mask.shape[1] - 1))
    return bool(roi_mask[row, column] > 0)


def apply_roi_to_gray(gray: np.ndarray, roi_mask: np.ndarray) -> np.ndarray:
    """Zero pixels outside the manually retained ROI."""
    if gray.shape != roi_mask.shape:
        raise ValueError(f"image shape {gray.shape} does not match ROI {roi_mask.shape}")
    return cv2.bitwise_and(gray, roi_mask)
