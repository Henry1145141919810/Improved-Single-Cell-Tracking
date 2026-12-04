"""Acceptance rule for detections at the manual ROI/wall boundary."""

from __future__ import annotations

import numpy as np


def detection_in_roi_or_wall(
    x: float,
    y: float,
    roi_mask: np.ndarray,
    wall_mask: np.ndarray,
) -> bool:
    """Accept the ROI interior plus its calibrated wall expansion only."""
    xi = int(round(float(x)))
    yi = int(round(float(y)))
    if yi < 0 or xi < 0 or yi >= roi_mask.shape[0] or xi >= roi_mask.shape[1]:
        return False
    return bool(roi_mask[yi, xi]) or bool(wall_mask[yi, xi])

