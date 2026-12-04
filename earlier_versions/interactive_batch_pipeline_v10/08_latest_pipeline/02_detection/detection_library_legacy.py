# Legacy detector code paths, kept verbatim from the golden bundle (2026-09-23).
# Not imported by the pipeline.  Contains the strict / relaxed paths, the old
# ellipse-fill split sampling, _detect_post_median_ellipse, inspect_frame_candidates
# and render_detections.  The main line is in detection_library.py.
"""Experimental paramecium detector using PCA shape and convex-hull fill."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectorConfig:
    connectivity: int = 8
    candidate_intensity: int = 60
    candidate_min_area: int = 25
    strict_intensity: int = 120
    strict_min_area: int = 80
    strict_max_aspect_ratio: float = 4.0
    median_window_fraction: float = 0.30
    post_median_min_area: int = 25
    post_median_min_median_intensity: float = 60.0
    dynamic_intensity_area_enabled: bool = False
    dynamic_brightness_weight: float = 1.0
    dynamic_area_weight: float = 0.10
    dynamic_score_threshold: float = 60.0
    minimum_ellipse_fit_iou: float = 0.60
    tiny_max_area: int = 39
    large_min_area: int = 80
    tiny_min_median_intensity: float = 120.0
    large_min_median_intensity: float = 120.0
    tiny_max_boundary_ellipse_error: float = 0.22
    tiny_max_ellipse_aspect_ratio: float = 4.5
    large_max_pca_aspect_ratio: float = 3.0
    candidate_min_solid_area_ratio: float = 0.70
    candidate_min_compactness: float = 0.165
    candidate_max_aspect_ratio: float = 5.0
    relaxed_min_area: int = 50
    relaxed_min_top10_median: float = 100.0
    relaxed_max_aspect_ratio: float = 5.0
    ellipse_fill_threshold: float = 0.60
    small_ellipse_fill_threshold: float = 0.60
    large_split_ellipse_fill_threshold: float = 0.60
    candidate_max_pca_aspect_ratio: float = 4.0
    small_convex_fill_threshold: float = 0.80
    large_split_convex_fill_threshold: float = 0.80
    split_top_n_by_area: int = 10
    split_min_area: int = 550
    split_peak_gate_enabled: bool = False
    split_absolute_area_gate_enabled: bool = True
    enable_strict_path: bool = True
    enable_strict_area_filter: bool = True
    enable_strict_shape_filter: bool = True
    enable_candidate_area_filter: bool = True
    enable_median_cleanup: bool = True
    enable_post_median_area_filter: bool = True
    enable_post_median_intensity_filter: bool = True
    enable_ellipse_fit_filter: bool = False
    enable_tiny_boundary_ellipse_filter: bool = True
    enable_large_simple_filter: bool = True
    enable_candidate_solid_ratio_filter: bool = True
    enable_candidate_compactness_filter: bool = True
    enable_candidate_aspect_filter: bool = True
    enable_relaxed_acceptance: bool = True
    enable_relaxed_shape_filter: bool = True
    enable_ellipse_fill_filter: bool = True
    enable_split_analysis: bool = True


@dataclass
class Detection:
    x: float
    y: float
    area: int
    source_class: str
    component_id: int
    mean_intensity: float
    median_intensity: float
    peak_intensity: int
    aspect_ratio: float
    candidate_route: str | None = None
    top10_median: float | None = None
    ellipse_fill_ratio: float | None = None
    convex_fill_ratio: float | None = None
    solid_area_ratio: float | None = None
    perimeter: float | None = None
    compactness: float | None = None
    dynamic_intensity_area_score: float | None = None
    ellipse_fit_iou: float | None = None
    boundary_ellipse_error: float | None = None
    size_class: str | None = None
    sampled_for_split: bool = False
    area_rank: int | None = None
    needs_split: bool = False
    _x0: int = field(default=0, repr=False)
    _y0: int = field(default=0, repr=False)
    _mask: np.ndarray | None = field(default=None, repr=False)

    def as_record(self) -> dict[str, Any]:
        record = asdict(self)
        record.pop("_mask", None)
        record.pop("_x0", None)
        record.pop("_y0", None)
        return record


@dataclass
class Rejection:
    component_id: int
    original_area: int
    reason: str
    cleaned_area: int = 0
    cleaned_median_intensity: float | None = None
    ellipse_fill_ratio: float | None = None
    convex_fill_ratio: float | None = None
    solid_area_ratio: float | None = None
    perimeter: float | None = None
    compactness: float | None = None
    dynamic_intensity_area_score: float | None = None
    ellipse_fit_iou: float | None = None
    boundary_ellipse_error: float | None = None
    size_class: str | None = None
    candidate_route: str | None = None

    def as_record(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FrameResult:
    detections: list[Detection]
    rejections: list[Rejection]
    strict_count: int
    relaxed_count: int
    too_long_count: int
    uncertain_promoted_count: int
    top10_needs_split_count: int

    def detection_records(self) -> list[dict[str, Any]]:
        return [item.as_record() for item in self.detections]

    def rejection_records(self) -> list[dict[str, Any]]:
        return [item.as_record() for item in self.rejections]


def _component_crop(labels: np.ndarray, stats: np.ndarray, component_id: int):
    x0 = int(stats[component_id, cv2.CC_STAT_LEFT])
    y0 = int(stats[component_id, cv2.CC_STAT_TOP])
    width = int(stats[component_id, cv2.CC_STAT_WIDTH])
    height = int(stats[component_id, cv2.CC_STAT_HEIGHT])
    local_labels = labels[y0:y0 + height, x0:x0 + width]
    return x0, y0, local_labels == component_id


def _mask_aspect_ratio(mask: np.ndarray) -> float:
    """Return a fast, rotation-invariant aspect estimate from a rotated box."""
    ys, xs = np.nonzero(mask)
    if xs.size < 2:
        return float("inf")
    points = np.column_stack((xs, ys)).astype(np.float32)
    (_, _), (width, height), _ = cv2.minAreaRect(points)
    short_side = min(width, height)
    if short_side <= 1e-6:
        return float("inf")
    return float(max(width, height) / short_side)


def _refined_aspect_ratio(
    mask: np.ndarray,
    ellipse_trigger_ratio: float,
) -> float:
    """Refine elongated components with a fitted-ellipse major/minor ratio.

    The rotated-box ratio is used as a fast first pass. Ellipse fitting runs only
    when that coarse ratio exceeds the configured limit. This keeps the common
    path inexpensive while preventing a noisy rotated box from rejecting a
    genuinely elliptical paramecium.
    """
    rough_ratio = _mask_aspect_ratio(mask)
    if rough_ratio <= ellipse_trigger_ratio:
        return rough_ratio

    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return rough_ratio
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        return rough_ratio

    (_, _), (axis_a, axis_b), _ = cv2.fitEllipse(contour)
    minor_axis = min(axis_a, axis_b)
    if minor_axis <= 1e-6:
        return rough_ratio
    return float(max(axis_a, axis_b) / minor_axis)


def _minimum_enclosing_ellipse(
    mask: np.ndarray, tolerance: float = 1e-4, max_iterations: int = 1000
):
    """Approximate the minimum-area ellipse enclosing all foreground pixels."""
    binary = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(binary)
    if len(xs) < 3:
        return None
    centers = np.column_stack((xs, ys)).astype(np.float64)
    offsets = np.array(
        ((-0.5, -0.5), (-0.5, 0.5), (0.5, -0.5), (0.5, 0.5)),
        dtype=np.float64,
    )
    corners = (centers[:, None, :] + offsets[None, :, :]).reshape(-1, 2)
    hull = cv2.convexHull(corners.astype(np.float32), returnPoints=True)
    points = hull.reshape(-1, 2).astype(np.float64)
    if len(points) < 3:
        return None

    dimension = 2
    q = np.vstack((points.T, np.ones(len(points), dtype=np.float64)))
    weights = np.full(len(points), 1.0 / len(points), dtype=np.float64)
    for _ in range(max_iterations):
        x_matrix = (q * weights) @ q.T
        try:
            inverse = np.linalg.inv(x_matrix)
        except np.linalg.LinAlgError:
            inverse = np.linalg.pinv(x_matrix)
        leverage = np.einsum("ij,ji->i", q.T @ inverse, q)
        index = int(np.argmax(leverage))
        maximum = float(leverage[index])
        if maximum <= dimension + 1 + tolerance:
            break
        step = ((maximum - dimension - 1) /
                ((dimension + 1) * (maximum - 1)))
        updated = (1.0 - step) * weights
        updated[index] += step
        if np.linalg.norm(updated - weights) <= tolerance:
            weights = updated
            break
        weights = updated

    center = points.T @ weights
    covariance = (points.T * weights) @ points - np.outer(center, center)
    try:
        matrix = np.linalg.inv(covariance) / dimension
    except np.linalg.LinAlgError:
        matrix = np.linalg.pinv(covariance) / dimension
    delta = points - center
    maximum = float(np.max(np.einsum("ni,ij,nj->n", delta, matrix, delta)))
    if not np.isfinite(maximum) or maximum <= 0:
        return None
    if maximum > 1.0:
        matrix /= maximum
    eigenvalues, _ = np.linalg.eigh(matrix)
    if np.any(eigenvalues <= 0) or not np.all(np.isfinite(eigenvalues)):
        return None
    semiaxes = 1.0 / np.sqrt(eigenvalues)
    ellipse_area = float(np.pi * semiaxes[0] * semiaxes[1])
    foreground_area = float(np.count_nonzero(binary))
    return foreground_area / ellipse_area if ellipse_area > 0 else 1.0


def _ellipse_fill_ratio(mask: np.ndarray) -> float:
    value = _minimum_enclosing_ellipse(mask)
    return float(value) if value is not None else 1.0


def _normalized_ellipse_fit_iou(mask: np.ndarray) -> float:
    """Return mask/fitted-ellipse IoU, normalized to the inclusive range 0-1."""
    binary = np.asarray(mask, dtype=np.uint8)
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    if not contours:
        return float("nan")
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        return float("nan")
    try:
        (center_x, center_y), (axis_a, axis_b), angle = cv2.fitEllipse(
            contour
        )
    except cv2.error:
        return float("nan")
    if axis_a <= 0 or axis_b <= 0:
        return float("nan")

    padding = int(np.ceil(max(axis_a, axis_b))) + 4
    height, width = binary.shape
    padded_shape = (height + 2 * padding, width + 2 * padding)
    signal = np.zeros(padded_shape, dtype=np.uint8)
    signal[
        padding:padding + height,
        padding:padding + width,
    ] = binary
    fitted = np.zeros(padded_shape, dtype=np.uint8)
    shifted_ellipse = (
        (center_x + padding, center_y + padding),
        (axis_a, axis_b),
        angle,
    )
    cv2.ellipse(fitted, shifted_ellipse, 1, thickness=cv2.FILLED)
    intersection = int(np.count_nonzero(signal & fitted))
    union = int(np.count_nonzero(signal | fitted))
    if union == 0:
        return float("nan")
    return float(np.clip(intersection / union, 0.0, 1.0))


def _boundary_ellipse_profile(mask: np.ndarray) -> tuple[float, float]:
    """Fit only the largest external boundary and return (error, A/B).

    The error is the median absolute deviation of normalized contour radii
    from the fitted ellipse. It is scale-normalized, ignores internal holes,
    and is more stable than perimeter-based compactness for tiny objects.
    """
    contours, _ = cv2.findContours(
        np.asarray(mask, dtype=np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    if not contours:
        return float("nan"), float("nan")
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        return float("nan"), float("nan")
    try:
        (center_x, center_y), (axis_x, axis_y), angle = cv2.fitEllipse(
            contour
        )
    except cv2.error:
        return float("nan"), float("nan")
    semiaxis_x = float(axis_x) / 2.0
    semiaxis_y = float(axis_y) / 2.0
    minor = min(semiaxis_x, semiaxis_y)
    if minor <= 1e-6:
        return float("nan"), float("inf")

    points = contour[:, 0, :].astype(np.float64)
    dx = points[:, 0] - float(center_x)
    dy = points[:, 1] - float(center_y)
    theta = np.deg2rad(float(angle))
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    rotated_x = cos_theta * dx + sin_theta * dy
    rotated_y = -sin_theta * dx + cos_theta * dy
    normalized_radius = np.sqrt(
        (rotated_x / semiaxis_x) ** 2
        + (rotated_y / semiaxis_y) ** 2
    )
    error = float(np.median(np.abs(normalized_radius - 1.0)))
    aspect_ratio = float(max(axis_x, axis_y) / min(axis_x, axis_y))
    return error, aspect_ratio


def _convex_fill_ratio(mask: np.ndarray) -> float:
    """Return foreground pixels divided by the rasterized convex-hull area."""
    binary = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(binary)
    signal_area = int(xs.size)
    if signal_area < 3:
        return 1.0
    points = np.column_stack((xs, ys)).astype(np.int32)
    hull = cv2.convexHull(points)
    hull_mask = np.zeros(binary.shape, dtype=np.uint8)
    cv2.fillConvexPoly(hull_mask, hull, 1)
    hull_area = int(np.count_nonzero(hull_mask))
    return float(signal_area / hull_area) if hull_area > 0 else 1.0


def _pca_section_aspect_ratio(mask: np.ndarray) -> float:
    """Estimate length/width from PCA and three robust cross-sections.

    Length is the full projection range along the PCA major axis. Width is the
    median of perpendicular spans sampled near 25%, 50%, and 75% of the length.
    """
    binary = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(binary)
    if xs.size < 3:
        return float("inf")
    points = np.column_stack((xs, ys)).astype(np.float64)
    centered = points - points.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / float(len(points))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    major_axis = eigenvectors[:, int(np.argmax(eigenvalues))]
    minor_axis = np.array((-major_axis[1], major_axis[0]))
    major_projection = centered @ major_axis
    minor_projection = centered @ minor_axis
    low = float(major_projection.min())
    high = float(major_projection.max())
    span = high - low
    if span <= 1e-6:
        return float("inf")

    half_window = max(1.0, 0.06 * span)
    widths: list[float] = []
    for fraction in (0.25, 0.50, 0.75):
        position = low + fraction * span
        selected = np.abs(major_projection - position) <= half_window
        values = minor_projection[selected]
        if values.size < 3:
            continue
        width = float(np.percentile(values, 95) - np.percentile(values, 5) + 1.0)
        if width > 0:
            widths.append(width)
    if not widths:
        width = float(
            np.percentile(minor_projection, 95)
            - np.percentile(minor_projection, 5)
            + 1.0
        )
    else:
        width = float(np.median(widths))
    if width <= 1e-6:
        return float("inf")
    return float((span + 1.0) / width)


def _solid_area_profile(mask: np.ndarray) -> tuple[int, int, float]:
    """Return signal area, outer-boundary area, and signal/outer-area ratio."""
    binary = np.asarray(mask, dtype=bool)
    signal_area = int(np.count_nonzero(binary))
    if signal_area == 0:
        return 0, 0, float("nan")
    contours, _ = cv2.findContours(
        binary.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    enclosed = np.zeros(binary.shape, dtype=np.uint8)
    cv2.drawContours(enclosed, contours, -1, 1, thickness=cv2.FILLED)
    enclosed_area = int(np.count_nonzero(enclosed))
    ratio = signal_area / enclosed_area if enclosed_area > 0 else float("nan")
    return signal_area, enclosed_area, float(ratio)


def _perimeter_compactness(mask: np.ndarray) -> tuple[int, float, float]:
    """Return area, exposed-edge perimeter, and 4*pi*area/perimeter^2."""
    binary = np.asarray(mask, dtype=np.uint8)
    area = int(np.count_nonzero(binary))
    padded = np.pad(binary, 1, mode="constant")
    perimeter = float(
        np.abs(np.diff(padded.astype(np.int16), axis=0)).sum()
        + np.abs(np.diff(padded.astype(np.int16), axis=1)).sum()
    )
    compactness = (
        4.0 * np.pi * area / (perimeter * perimeter)
        if perimeter > 0
        else 0.0
    )
    return area, perimeter, float(compactness)


def _clean_largest_component(
    gray: np.ndarray,
    labels: np.ndarray,
    stats: np.ndarray,
    component_id: int,
    window_fraction: float,
    cleanup_enabled: bool = True,
) -> dict[str, Any]:
    x0, y0, raw_mask = _component_crop(labels, stats, component_id)
    height, width = raw_mask.shape
    local_gray = gray[y0:y0 + height, x0:x0 + width]
    values = local_gray[raw_mask].astype(np.float32)
    top_line = float(np.percentile(values, 90))
    top_values = values[values >= top_line]
    top10_median = float(np.median(top_values))
    low = max(0.0, top10_median * (1.0 - window_fraction))
    high = min(255.0, top10_median * (1.0 + window_fraction))
    cleaned = (
        raw_mask & (local_gray >= low) & (local_gray <= high)
        if cleanup_enabled
        else raw_mask.copy()
    )
    count, sub_labels, sub_stats, sub_centroids = cv2.connectedComponentsWithStats(
        cleaned.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return {
            "x0": x0, "y0": y0, "mask": cleaned, "area": 0,
            "x": float("nan"), "y": float("nan"),
            "aspect_ratio": float("inf"), "top10_median": top10_median,
            "mean_intensity": float("nan"),
            "median_intensity": float("nan"), "peak_intensity": 0,
        }
    largest_id = 1 + int(np.argmax(sub_stats[1:, cv2.CC_STAT_AREA]))
    largest_mask = sub_labels == largest_id
    largest_values = local_gray[largest_mask]
    return {
        "x0": x0, "y0": y0, "mask": largest_mask,
        "area": int(sub_stats[largest_id, cv2.CC_STAT_AREA]),
        "x": float(x0 + sub_centroids[largest_id, 0]),
        "y": float(y0 + sub_centroids[largest_id, 1]),
        "aspect_ratio": _mask_aspect_ratio(largest_mask),
        "top10_median": top10_median,
        "mean_intensity": float(largest_values.mean()),
        "median_intensity": float(np.median(largest_values)),
        "peak_intensity": int(largest_values.max()),
    }


def _validate_gray(gray: np.ndarray) -> np.ndarray:
    array = np.asarray(gray)
    if array.ndim == 3:
        array = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    if array.ndim != 2:
        raise ValueError("image must be a 2-D grayscale or 3-channel BGR array")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return array


def _fitted_ellipse_aspect_ratio(mask: np.ndarray) -> float:
    """Return fitted-ellipse major/minor axis ratio for a cleaned component."""
    contours, _ = cv2.findContours(
        np.asarray(mask, dtype=np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    if not contours:
        return float("inf")
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        return float("inf")
    (_, _), (axis_a, axis_b), _ = cv2.fitEllipse(contour)
    minor_axis = min(axis_a, axis_b)
    if minor_axis <= 1e-6:
        return float("inf")
    return float(max(axis_a, axis_b) / minor_axis)


def _detect_post_median_ellipse(
    gray: np.ndarray,
    cfg: DetectorConfig,
) -> FrameResult:
    """Run one path and make PCA/convex-hull decisions last."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (gray >= cfg.candidate_intensity).astype(np.uint8),
        connectivity=cfg.connectivity,
    )
    detections: list[Detection] = []
    rejections: list[Rejection] = []
    split_count = 0

    for component_id in range(1, count):
        original_area = int(stats[component_id, cv2.CC_STAT_AREA])
        if (
            cfg.enable_candidate_area_filter
            and original_area < cfg.candidate_min_area
        ):
            continue

        profile = _clean_largest_component(
            gray,
            labels,
            stats,
            component_id,
            cfg.median_window_fraction,
            cleanup_enabled=cfg.enable_median_cleanup,
        )
        solid_area_ratio = None
        perimeter = None
        compactness = None
        dynamic_intensity_area_score = None
        ellipse_fit_iou = None
        if (
            cfg.enable_post_median_area_filter
            and profile["area"] < cfg.post_median_min_area
        ):
            rejections.append(Rejection(
                component_id,
                original_area,
                "post_median_area",
                cleaned_area=profile["area"],
                candidate_route="post_median_ellipse",
            ))
            continue
        fixed_intensity_pass = (
            np.isfinite(profile["median_intensity"])
            and profile["median_intensity"]
            >= cfg.post_median_min_median_intensity
        )
        if cfg.dynamic_intensity_area_enabled:
            dynamic_intensity_area_score = (
                cfg.dynamic_brightness_weight * profile["median_intensity"]
                + cfg.dynamic_area_weight * profile["area"]
            )
        dynamic_intensity_area_pass = (
            np.isfinite(dynamic_intensity_area_score)
            and dynamic_intensity_area_score >= cfg.dynamic_score_threshold
            if cfg.dynamic_intensity_area_enabled
            else True
        )
        fixed_failed = (
            cfg.enable_post_median_intensity_filter
            and not fixed_intensity_pass
        )
        dynamic_failed = (
            cfg.dynamic_intensity_area_enabled
            and not dynamic_intensity_area_pass
        )
        if fixed_failed or dynamic_failed:
            if fixed_failed and dynamic_failed:
                rejection_reason = (
                    "post_median_intensity_and_dynamic_score"
                )
            elif fixed_failed:
                rejection_reason = "post_median_median_intensity"
            else:
                rejection_reason = "dynamic_intensity_area_score"
            rejections.append(Rejection(
                component_id,
                original_area,
                rejection_reason,
                cleaned_area=profile["area"],
                cleaned_median_intensity=profile["median_intensity"],
                dynamic_intensity_area_score=dynamic_intensity_area_score,
                candidate_route="post_median_ellipse",
            ))
            continue
        split_judgement_eligible = (
            not cfg.split_absolute_area_gate_enabled
            or profile["area"] >= cfg.split_min_area
        )
        ellipse_area_ratio = float("nan")
        fitted_a_over_b = float("nan")
        needs_split = False
        if split_judgement_eligible:
            ellipse_area_ratio = (
                _convex_fill_ratio(profile["mask"])
                if cfg.enable_ellipse_fill_filter and profile["area"] > 0
                else 0.0
            )
            ellipse_area_pass = (
                not cfg.enable_ellipse_fill_filter
                or ellipse_area_ratio
                >= cfg.large_split_convex_fill_threshold
            )
            if not ellipse_area_pass:
                # Large irregular regions are split candidates. A high PCA
                # A/B ratio is additional evidence of a merged/elongated
                # region and must not reject it before the split stage.
                fitted_a_over_b = _pca_section_aspect_ratio(
                    profile["mask"]
                )
                needs_split = True
        else:
            _, _, solid_area_ratio = _solid_area_profile(profile["mask"])
            _, perimeter, compactness = _perimeter_compactness(
                profile["mask"]
            )
            if (
                cfg.enable_candidate_solid_ratio_filter
                and (
                    not np.isfinite(solid_area_ratio)
                    or solid_area_ratio
                    < cfg.candidate_min_solid_area_ratio
                )
            ):
                rejections.append(Rejection(
                    component_id,
                    original_area,
                    "candidate_solid_area_ratio_below_threshold",
                    cleaned_area=profile["area"],
                    cleaned_median_intensity=profile["median_intensity"],
                    solid_area_ratio=solid_area_ratio,
                    perimeter=perimeter,
                    compactness=compactness,
                    candidate_route="post_median_small_shape",
                ))
                continue
            if (
                cfg.enable_candidate_compactness_filter
                and (
                    not np.isfinite(compactness)
                    or compactness < cfg.candidate_min_compactness
                )
            ):
                rejections.append(Rejection(
                    component_id,
                    original_area,
                    "candidate_compactness_below_threshold",
                    cleaned_area=profile["area"],
                    cleaned_median_intensity=profile["median_intensity"],
                    solid_area_ratio=solid_area_ratio,
                    perimeter=perimeter,
                    compactness=compactness,
                    candidate_route="post_median_small_shape",
                ))
                continue

            # PCA and convex-hull measurements are deliberately last.
            ellipse_area_ratio = (
                _convex_fill_ratio(profile["mask"])
                if cfg.enable_ellipse_fill_filter and profile["area"] > 0
                else 0.0
            )
            fitted_a_over_b = (
                _pca_section_aspect_ratio(profile["mask"])
                if cfg.enable_candidate_aspect_filter
                else float("nan")
            )
            small_area_ratio_pass = (
                not cfg.enable_ellipse_fill_filter
                or ellipse_area_ratio >= cfg.small_convex_fill_threshold
            )
            small_a_over_b_pass = (
                not cfg.enable_candidate_aspect_filter
                or (
                    np.isfinite(fitted_a_over_b)
                    and fitted_a_over_b <= cfg.candidate_max_pca_aspect_ratio
                )
            )
            if not small_area_ratio_pass or not small_a_over_b_pass:
                if not small_area_ratio_pass and not small_a_over_b_pass:
                    reason = "small_convex_fill_and_PCA_A_over_B_failed"
                elif not small_area_ratio_pass:
                    reason = "small_convex_fill_failed"
                else:
                    reason = "small_PCA_A_over_B_failed"
                rejections.append(Rejection(
                    component_id,
                    original_area,
                    reason,
                    cleaned_area=profile["area"],
                    cleaned_median_intensity=profile["median_intensity"],
                    convex_fill_ratio=ellipse_area_ratio,
                    solid_area_ratio=solid_area_ratio,
                    perimeter=perimeter,
                    compactness=compactness,
                    candidate_route="post_median_small_shape",
                ))
                continue

        if cfg.enable_ellipse_fit_filter and not needs_split:
            ellipse_fit_iou = _normalized_ellipse_fit_iou(profile["mask"])
            if (
                not np.isfinite(ellipse_fit_iou)
                or ellipse_fit_iou < cfg.minimum_ellipse_fit_iou
            ):
                rejections.append(Rejection(
                    component_id,
                    original_area,
                    "ellipse_fit_iou_below_threshold",
                    cleaned_area=profile["area"],
                    cleaned_median_intensity=profile["median_intensity"],
                    convex_fill_ratio=ellipse_area_ratio,
                    solid_area_ratio=solid_area_ratio,
                    perimeter=perimeter,
                    compactness=compactness,
                    dynamic_intensity_area_score=(
                        dynamic_intensity_area_score
                    ),
                    ellipse_fit_iou=ellipse_fit_iou,
                    candidate_route=(
                        "post_median_split_judgement"
                        if split_judgement_eligible
                        else "post_median_small_shape"
                    ),
                ))
                continue

        split_count += int(needs_split)
        detections.append(Detection(
            x=profile["x"],
            y=profile["y"],
            area=profile["area"],
            source_class=(
                "split_candidate" if needs_split else "good_point"
            ),
            component_id=component_id,
            mean_intensity=profile["mean_intensity"],
            median_intensity=profile["median_intensity"],
            peak_intensity=profile["peak_intensity"],
            aspect_ratio=fitted_a_over_b,
            candidate_route=(
                "post_median_split_judgement"
                if split_judgement_eligible
                else "post_median_small_shape"
            ),
            top10_median=profile["top10_median"],
            ellipse_fill_ratio=None,
            convex_fill_ratio=ellipse_area_ratio,
            solid_area_ratio=solid_area_ratio,
            perimeter=perimeter,
            compactness=compactness,
            dynamic_intensity_area_score=dynamic_intensity_area_score,
            ellipse_fit_iou=ellipse_fit_iou,
            sampled_for_split=split_judgement_eligible,
            needs_split=needs_split,
            _x0=profile["x0"],
            _y0=profile["y0"],
            _mask=profile["mask"],
        ))

    for rank, detection in enumerate(
        sorted(detections, key=lambda item: item.area, reverse=True),
        start=1,
    ):
        detection.area_rank = rank

    return FrameResult(
        detections=detections,
        rejections=rejections,
        strict_count=0,
        relaxed_count=0,
        too_long_count=0,
        uncertain_promoted_count=0,
        top10_needs_split_count=split_count,
    )


def _detect_three_size_branches(
    gray: np.ndarray,
    cfg: DetectorConfig,
) -> FrameResult:
    """Classify cleaned candidates by area before applying shape filters."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (gray >= cfg.candidate_intensity).astype(np.uint8),
        connectivity=cfg.connectivity,
    )
    detections: list[Detection] = []
    rejections: list[Rejection] = []
    split_count = 0

    for component_id in range(1, count):
        original_area = int(stats[component_id, cv2.CC_STAT_AREA])
        if (
            cfg.enable_candidate_area_filter
            and original_area < cfg.candidate_min_area
        ):
            continue
        profile = _clean_largest_component(
            gray,
            labels,
            stats,
            component_id,
            cfg.median_window_fraction,
            cleanup_enabled=cfg.enable_median_cleanup,
        )
        area = int(profile["area"])
        if area <= cfg.tiny_max_area:
            size_class = "tiny"
            route = "tiny_boundary_ellipse"
        elif area < cfg.large_min_area:
            size_class = "medium"
            route = "medium_default_filters"
        else:
            size_class = "large"
            route = "large_simple_filters"

        if cfg.enable_post_median_area_filter and area < cfg.post_median_min_area:
            rejections.append(Rejection(
                component_id,
                original_area,
                "post_median_area",
                cleaned_area=area,
                candidate_route=route,
                size_class=size_class,
            ))
            continue

        if size_class == "tiny":
            required_intensity = max(
                cfg.post_median_min_median_intensity,
                cfg.tiny_min_median_intensity,
            )
        elif size_class == "large":
            required_intensity = max(
                cfg.post_median_min_median_intensity,
                cfg.large_min_median_intensity,
            )
        else:
            required_intensity = cfg.post_median_min_median_intensity
        fixed_intensity_pass = (
            np.isfinite(profile["median_intensity"])
            and profile["median_intensity"] >= required_intensity
        )
        dynamic_score = None
        if cfg.dynamic_intensity_area_enabled:
            dynamic_score = (
                cfg.dynamic_brightness_weight * profile["median_intensity"]
                + cfg.dynamic_area_weight * area
            )
        dynamic_pass = (
            np.isfinite(dynamic_score)
            and dynamic_score >= cfg.dynamic_score_threshold
            if cfg.dynamic_intensity_area_enabled
            else True
        )
        if (
            (cfg.enable_post_median_intensity_filter and not fixed_intensity_pass)
            or not dynamic_pass
        ):
            rejections.append(Rejection(
                component_id,
                original_area,
                "tiny_intensity" if size_class == "tiny" else "post_median_intensity",
                cleaned_area=area,
                cleaned_median_intensity=profile["median_intensity"],
                dynamic_intensity_area_score=dynamic_score,
                candidate_route=route,
                size_class=size_class,
            ))
            continue

        solid_ratio = None
        perimeter = None
        compactness = None
        convex_fill = float("nan")
        aspect_ratio = float("nan")
        ellipse_fit_iou = None
        boundary_error = None
        needs_split = False

        if size_class == "tiny":
            if cfg.enable_tiny_boundary_ellipse_filter:
                boundary_error, aspect_ratio = _boundary_ellipse_profile(
                    profile["mask"]
                )
                boundary_pass = (
                    np.isfinite(boundary_error)
                    and boundary_error <= cfg.tiny_max_boundary_ellipse_error
                )
                aspect_pass = (
                    np.isfinite(aspect_ratio)
                    and aspect_ratio <= cfg.tiny_max_ellipse_aspect_ratio
                )
                if not boundary_pass or not aspect_pass:
                    if not boundary_pass and not aspect_pass:
                        reason = "tiny_boundary_ellipse_error_and_A_over_B"
                    elif not boundary_pass:
                        reason = "tiny_boundary_ellipse_error"
                    else:
                        reason = "tiny_boundary_ellipse_A_over_B"
                    rejections.append(Rejection(
                        component_id,
                        original_area,
                        reason,
                        cleaned_area=area,
                        cleaned_median_intensity=profile["median_intensity"],
                        boundary_ellipse_error=boundary_error,
                        candidate_route=route,
                        size_class=size_class,
                    ))
                    continue

        elif size_class == "medium":
            _, _, solid_ratio = _solid_area_profile(profile["mask"])
            _, perimeter, compactness = _perimeter_compactness(profile["mask"])
            if (
                cfg.enable_candidate_solid_ratio_filter
                and (
                    not np.isfinite(solid_ratio)
                    or solid_ratio < cfg.candidate_min_solid_area_ratio
                )
            ):
                rejections.append(Rejection(
                    component_id,
                    original_area,
                    "medium_solid_area_ratio",
                    cleaned_area=area,
                    cleaned_median_intensity=profile["median_intensity"],
                    solid_area_ratio=solid_ratio,
                    perimeter=perimeter,
                    compactness=compactness,
                    candidate_route=route,
                    size_class=size_class,
                ))
                continue
            if (
                cfg.enable_candidate_compactness_filter
                and (
                    not np.isfinite(compactness)
                    or compactness < cfg.candidate_min_compactness
                )
            ):
                rejections.append(Rejection(
                    component_id,
                    original_area,
                    "medium_compactness",
                    cleaned_area=area,
                    cleaned_median_intensity=profile["median_intensity"],
                    solid_area_ratio=solid_ratio,
                    perimeter=perimeter,
                    compactness=compactness,
                    candidate_route=route,
                    size_class=size_class,
                ))
                continue
            if cfg.enable_ellipse_fill_filter:
                convex_fill = _convex_fill_ratio(profile["mask"])
            if cfg.enable_candidate_aspect_filter:
                aspect_ratio = _pca_section_aspect_ratio(profile["mask"])
            fill_pass = (
                not cfg.enable_ellipse_fill_filter
                or (
                    np.isfinite(convex_fill)
                    and convex_fill >= cfg.small_convex_fill_threshold
                )
            )
            aspect_pass = (
                not cfg.enable_candidate_aspect_filter
                or (
                    np.isfinite(aspect_ratio)
                    and aspect_ratio <= cfg.candidate_max_pca_aspect_ratio
                )
            )
            if not fill_pass or not aspect_pass:
                rejections.append(Rejection(
                    component_id,
                    original_area,
                    "medium_convex_fill_or_PCA_A_over_B",
                    cleaned_area=area,
                    cleaned_median_intensity=profile["median_intensity"],
                    convex_fill_ratio=convex_fill,
                    solid_area_ratio=solid_ratio,
                    perimeter=perimeter,
                    compactness=compactness,
                    candidate_route=route,
                    size_class=size_class,
                ))
                continue
            if cfg.enable_ellipse_fit_filter:
                ellipse_fit_iou = _normalized_ellipse_fit_iou(profile["mask"])
                if (
                    not np.isfinite(ellipse_fit_iou)
                    or ellipse_fit_iou < cfg.minimum_ellipse_fit_iou
                ):
                    rejections.append(Rejection(
                        component_id,
                        original_area,
                        "medium_ellipse_fit_iou",
                        cleaned_area=area,
                        cleaned_median_intensity=profile["median_intensity"],
                        ellipse_fit_iou=ellipse_fit_iou,
                        candidate_route=route,
                        size_class=size_class,
                    ))
                    continue

        else:
            if cfg.enable_large_simple_filter or cfg.enable_candidate_aspect_filter:
                aspect_ratio = _pca_section_aspect_ratio(profile["mask"])
            if (
                cfg.enable_large_simple_filter
                and (
                    not np.isfinite(aspect_ratio)
                    or aspect_ratio > cfg.large_max_pca_aspect_ratio
                )
            ):
                rejections.append(Rejection(
                    component_id,
                    original_area,
                    "large_PCA_A_over_B",
                    cleaned_area=area,
                    cleaned_median_intensity=profile["median_intensity"],
                    candidate_route=route,
                    size_class=size_class,
                ))
                continue
            if (
                cfg.enable_ellipse_fill_filter
                and area >= cfg.split_min_area
            ):
                convex_fill = _convex_fill_ratio(profile["mask"])
                needs_split = (
                    convex_fill < cfg.large_split_convex_fill_threshold
                )

        split_count += int(needs_split)
        detections.append(Detection(
            x=profile["x"],
            y=profile["y"],
            area=area,
            source_class=(
                "split_candidate"
                if needs_split
                else f"{size_class}_good_point"
            ),
            component_id=component_id,
            mean_intensity=profile["mean_intensity"],
            median_intensity=profile["median_intensity"],
            peak_intensity=profile["peak_intensity"],
            aspect_ratio=aspect_ratio,
            candidate_route=route,
            top10_median=profile["top10_median"],
            convex_fill_ratio=convex_fill,
            solid_area_ratio=solid_ratio,
            perimeter=perimeter,
            compactness=compactness,
            dynamic_intensity_area_score=dynamic_score,
            ellipse_fit_iou=ellipse_fit_iou,
            boundary_ellipse_error=boundary_error,
            size_class=size_class,
            sampled_for_split=(size_class == "large"),
            needs_split=needs_split,
            _x0=profile["x0"],
            _y0=profile["y0"],
            _mask=profile["mask"],
        ))

    for rank, detection in enumerate(
        sorted(detections, key=lambda item: item.area, reverse=True),
        start=1,
    ):
        detection.area_rank = rank
    return FrameResult(
        detections=detections,
        rejections=rejections,
        strict_count=0,
        relaxed_count=0,
        too_long_count=0,
        uncertain_promoted_count=0,
        top10_needs_split_count=split_count,
    )


def detect_frame(
    image: np.ndarray | str | Path,
    config: DetectorConfig | None = None,
) -> FrameResult:
    """Detect one frame with small-shape filters or large-shape split marking."""
    cfg = config or DetectorConfig()
    if isinstance(image, (str, Path)):
        gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(image)
    else:
        gray = _validate_gray(image)

    return _detect_three_size_branches(gray, cfg)

    min_count, min_labels, min_stats, min_centroids = (
        cv2.connectedComponentsWithStats(
        (gray >= cfg.candidate_intensity).astype(np.uint8),
        connectivity=cfg.connectivity,
        )
    )

    strict_ids = []
    elongated_ids = []
    strict_aspects = {}
    strict_range = range(1, min_count) if cfg.enable_strict_path else ()
    for component_id in strict_range:
        area = int(min_stats[component_id, cv2.CC_STAT_AREA])
        if cfg.enable_strict_area_filter and area < cfg.strict_min_area:
            continue
        x0, y0, mask = _component_crop(min_labels, min_stats, component_id)
        height, width = mask.shape
        local_gray = gray[y0:y0 + height, x0:x0 + width]
        values = local_gray[mask]
        if values.size == 0 or float(values.mean()) < cfg.strict_intensity:
            continue
        if cfg.enable_strict_shape_filter:
            # Most components use the fast rotated-box estimate. Only apparently
            # elongated components pay the cost of ellipse fitting.
            aspect = _refined_aspect_ratio(mask, cfg.strict_max_aspect_ratio)
        else:
            aspect = _mask_aspect_ratio(mask)
        strict_aspects[component_id] = aspect
        if (
            not cfg.enable_strict_shape_filter
            or aspect <= cfg.strict_max_aspect_ratio
        ):
            strict_ids.append(component_id)
        else:
            elongated_ids.append(component_id)

    detections: list[Detection] = []
    rejections: list[Rejection] = []
    for component_id in strict_ids:
        x0, y0, mask = _component_crop(min_labels, min_stats, component_id)
        height, width = mask.shape
        local_gray = gray[y0:y0 + height, x0:x0 + width]
        values = local_gray[mask]
        x, y = map(float, min_centroids[component_id])
        detections.append(Detection(
            x=x, y=y,
            area=int(min_stats[component_id, cv2.CC_STAT_AREA]),
            source_class="certain_paramecium",
            component_id=component_id,
            mean_intensity=float(values.mean()),
            median_intensity=float(np.median(values)),
            peak_intensity=int(values.max()),
            aspect_ratio=strict_aspects[component_id],
            candidate_route="strict",
            _x0=x0, _y0=y0, _mask=mask,
        ))

    relaxed_count = 0
    too_long_count = 0
    uncertain_promoted_count = 0
    for component_id in range(1, min_count):
        original_area = int(min_stats[component_id, cv2.CC_STAT_AREA])
        if (
            (
                cfg.enable_candidate_area_filter
                and original_area < cfg.candidate_min_area
            )
            or component_id in strict_ids
        ):
            continue
        profile = _clean_largest_component(
            gray, min_labels, min_stats, component_id,
            cfg.median_window_fraction,
            cleanup_enabled=cfg.enable_median_cleanup,
        )
        _, _, cleaned_solid_area_ratio = _solid_area_profile(profile["mask"])
        if component_id in elongated_ids:
            fill = (
                _ellipse_fill_ratio(profile["mask"])
                if profile["area"] > 0
                else 0.0
            )
            if (
                cfg.enable_ellipse_fill_filter
                and fill < cfg.ellipse_fill_threshold
            ):
                rejections.append(Rejection(
                    component_id,
                    original_area,
                    "elongated_ellipse_fill_below_threshold",
                    cleaned_area=profile["area"],
                    cleaned_median_intensity=profile["median_intensity"],
                    ellipse_fill_ratio=fill,
                    candidate_route="too_long",
                ))
                continue
            detections.append(Detection(
                x=profile["x"],
                y=profile["y"],
                area=profile["area"],
                source_class=(
                    "retained_candidate_elongated_fill"
                    if cfg.enable_ellipse_fill_filter
                    else "retained_candidate_elongated_without_fill_filter"
                ),
                component_id=component_id,
                mean_intensity=profile["mean_intensity"],
                median_intensity=profile["median_intensity"],
                peak_intensity=profile["peak_intensity"],
                aspect_ratio=profile["aspect_ratio"],
                candidate_route="too_long",
                top10_median=profile["top10_median"],
                ellipse_fill_ratio=fill,
                solid_area_ratio=cleaned_solid_area_ratio,
                _x0=profile["x0"],
                _y0=profile["y0"],
                _mask=profile["mask"],
            ))
            too_long_count += 1
            continue
        if (
            cfg.enable_post_median_area_filter
            and profile["area"] < cfg.post_median_min_area
        ):
            rejections.append(Rejection(
                component_id, original_area, "post_median_area",
                cleaned_area=profile["area"],
                candidate_route="weak_signal",
            ))
            continue
        if (
            cfg.enable_post_median_intensity_filter
            and (
                not np.isfinite(profile["median_intensity"])
                or profile["median_intensity"]
                < cfg.post_median_min_median_intensity
            )
        ):
            rejections.append(Rejection(
                component_id, original_area, "post_median_median_intensity",
                cleaned_area=profile["area"],
                cleaned_median_intensity=profile["median_intensity"],
                candidate_route="weak_signal",
            ))
            continue
        if (
            cfg.enable_candidate_solid_ratio_filter
            and (
                not np.isfinite(cleaned_solid_area_ratio)
                or cleaned_solid_area_ratio
                < cfg.candidate_min_solid_area_ratio
            )
        ):
            rejections.append(Rejection(
                component_id,
                original_area,
                "candidate_solid_area_ratio_below_threshold",
                cleaned_area=profile["area"],
                cleaned_median_intensity=profile["median_intensity"],
                solid_area_ratio=cleaned_solid_area_ratio,
                candidate_route="weak_signal",
            ))
            continue
        if (
            cfg.enable_candidate_aspect_filter
            and (
                not np.isfinite(profile["aspect_ratio"])
                or profile["aspect_ratio"] > cfg.candidate_max_aspect_ratio
            )
        ):
            rejections.append(Rejection(
                component_id,
                original_area,
                "candidate_A_over_B_above_threshold",
                cleaned_area=profile["area"],
                cleaned_median_intensity=profile["median_intensity"],
                solid_area_ratio=cleaned_solid_area_ratio,
                candidate_route="weak_signal",
            ))
            continue

        relaxed = cfg.enable_relaxed_acceptance and (
            profile["area"] >= cfg.relaxed_min_area
            and profile["top10_median"] >= cfg.relaxed_min_top10_median
            and (
                not cfg.enable_relaxed_shape_filter
                or profile["aspect_ratio"] <= cfg.relaxed_max_aspect_ratio
            )
        )
        fill = None
        if relaxed:
            source_class = "retained_candidate_relaxed"
            relaxed_count += 1
        else:
            fill = (
                _ellipse_fill_ratio(profile["mask"])
                if cfg.enable_ellipse_fill_filter
                else None
            )
            if (
                cfg.enable_ellipse_fill_filter
                and fill < cfg.ellipse_fill_threshold
            ):
                rejections.append(Rejection(
                    component_id, original_area, "ellipse_fill_below_threshold",
                    cleaned_area=profile["area"],
                    cleaned_median_intensity=profile["median_intensity"],
                    ellipse_fill_ratio=fill,
                    candidate_route="weak_signal",
                ))
                continue
            source_class = (
                "uncertain_promoted_fill060"
                if cfg.enable_ellipse_fill_filter
                else "uncertain_promoted_without_fill_filter"
            )
            uncertain_promoted_count += 1
        detections.append(Detection(
            x=profile["x"], y=profile["y"], area=profile["area"],
            source_class=source_class, component_id=component_id,
            mean_intensity=profile["mean_intensity"],
            median_intensity=profile["median_intensity"],
            peak_intensity=profile["peak_intensity"],
            aspect_ratio=profile["aspect_ratio"],
            candidate_route="weak_signal",
            top10_median=profile["top10_median"],
            ellipse_fill_ratio=fill,
            solid_area_ratio=cleaned_solid_area_ratio,
            _x0=profile["x0"], _y0=profile["y0"], _mask=profile["mask"],
        ))

    split_count = 0
    top = (
        sorted(detections, key=lambda item: item.area, reverse=True)[
            :cfg.split_top_n_by_area
        ]
        if cfg.enable_split_analysis
        else []
    )
    for rank, detection in enumerate(top, 1):
        detection.sampled_for_split = True
        detection.area_rank = rank
        fill = _ellipse_fill_ratio(detection._mask)
        detection.ellipse_fill_ratio = fill
        detection.needs_split = fill < cfg.ellipse_fill_threshold
        split_count += int(detection.needs_split)

    return FrameResult(
        detections=detections,
        rejections=rejections,
        strict_count=len(strict_ids),
        relaxed_count=relaxed_count,
        too_long_count=too_long_count,
        uncertain_promoted_count=uncertain_promoted_count,
        top10_needs_split_count=split_count,
    )


def inspect_frame_candidates(
    image: np.ndarray | str | Path,
    config: DetectorConfig | None = None,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Return a profile for every low-threshold connected component.

    The profiles use the same component extraction, median cleanup, shape
    measurements, and final detector result as ``detect_frame``. The returned
    label image allows an interactive caller to identify the component under a
    mouse click without approximating by centroid distance.
    """
    cfg = config or DetectorConfig()
    if isinstance(image, (str, Path)):
        gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(image)
    else:
        gray = _validate_gray(image)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (gray >= cfg.candidate_intensity).astype(np.uint8),
        connectivity=cfg.connectivity,
    )
    result = detect_frame(gray, cfg)
    detections_by_low_id: dict[int, list[Detection]] = {}
    for detection in result.detections:
        detections_by_low_id.setdefault(
            int(detection.component_id), []
        ).append(detection)
    rejections_by_id: dict[int, list[Rejection]] = {}
    for rejection in result.rejections:
        rejections_by_id.setdefault(rejection.component_id, []).append(rejection)

    profiles: list[dict[str, Any]] = []
    for component_id in range(1, count):
        raw_area = int(stats[component_id, cv2.CC_STAT_AREA])
        if (
            cfg.enable_candidate_area_filter
            and raw_area < cfg.candidate_min_area
        ):
            continue
        x0, y0, raw_mask = _component_crop(labels, stats, component_id)
        height, width = raw_mask.shape
        local_gray = gray[y0:y0 + height, x0:x0 + width]
        raw_values = local_gray[raw_mask]
        raw_mean_intensity = float(raw_values.mean())
        raw_rough_aspect_ratio = _mask_aspect_ratio(raw_mask)
        profile = _clean_largest_component(
            gray,
            labels,
            stats,
            component_id,
            cfg.median_window_fraction,
            cleanup_enabled=cfg.enable_median_cleanup,
        )
        dynamic_intensity_area_score = (
            cfg.dynamic_brightness_weight * profile["median_intensity"]
            + cfg.dynamic_area_weight * profile["area"]
            if cfg.dynamic_intensity_area_enabled
            else float("nan")
        )
        dynamic_intensity_area_pass = (
            (
                np.isfinite(dynamic_intensity_area_score)
                and dynamic_intensity_area_score
                >= cfg.dynamic_score_threshold
            )
            if cfg.dynamic_intensity_area_enabled
            else None
        )
        fixed_post_median_intensity_pass = (
            (
                np.isfinite(profile["median_intensity"])
                and profile["median_intensity"]
                >= cfg.post_median_min_median_intensity
            )
            if cfg.enable_post_median_intensity_filter
            else None
        )
        combined_intensity_gate_pass = (
            (
                fixed_post_median_intensity_pass is not False
                and dynamic_intensity_area_pass is not False
            )
            if (
                cfg.enable_post_median_intensity_filter
                or cfg.dynamic_intensity_area_enabled
            )
            else None
        )
        raw_signal_area, raw_enclosed_area, raw_solid_area_ratio = (
            _solid_area_profile(raw_mask)
        )
        split_area_exceeds_threshold = (
            int(profile["area"]) >= int(cfg.split_min_area)
        )
        split_judgement_eligible = (
            not cfg.split_absolute_area_gate_enabled
            or split_area_exceeds_threshold
        )
        cleaned_signal_area = int(profile["area"])
        cleaned_enclosed_area = None
        cleaned_solid_area_ratio = float("nan")
        cleaned_perimeter = float("nan")
        cleaned_compactness = float("nan")
        cleaned_compactness_pass = None
        cleaned_fill = float("nan")
        ellipse_area_ratio_pass = None
        cleaned_fitted_a_over_b = float("nan")
        ellipse_a_over_b_pass = None

        if split_judgement_eligible:
            cleaned_fill = (
                _convex_fill_ratio(profile["mask"])
                if cfg.enable_ellipse_fill_filter and profile["area"] > 0
                else float("nan")
            )
            ellipse_area_ratio_pass = (
                not cfg.enable_ellipse_fill_filter
                or (
                    np.isfinite(cleaned_fill)
                    and cleaned_fill
                    >= cfg.large_split_convex_fill_threshold
                )
            )
        else:
            (
                cleaned_signal_area,
                cleaned_enclosed_area,
                cleaned_solid_area_ratio,
            ) = _solid_area_profile(profile["mask"])
            (
                _,
                cleaned_perimeter,
                cleaned_compactness,
            ) = _perimeter_compactness(profile["mask"])
            cleaned_compactness_pass = (
                not cfg.enable_candidate_compactness_filter
                or cleaned_compactness >= cfg.candidate_min_compactness
            )

        if not split_judgement_eligible:
            solid_pass = (
                not cfg.enable_candidate_solid_ratio_filter
                or (
                    np.isfinite(cleaned_solid_area_ratio)
                    and cleaned_solid_area_ratio
                    >= cfg.candidate_min_solid_area_ratio
                )
            )
            if not solid_pass or not cleaned_compactness_pass:
                ellipse_decision = "reject_small_before_ellipse"
            else:
                cleaned_fill = (
                    _convex_fill_ratio(profile["mask"])
                    if cfg.enable_ellipse_fill_filter and profile["area"] > 0
                    else float("nan")
                )
                cleaned_fitted_a_over_b = (
                    _pca_section_aspect_ratio(profile["mask"])
                    if cfg.enable_candidate_aspect_filter
                    else float("nan")
                )
                ellipse_area_ratio_pass = (
                    not cfg.enable_ellipse_fill_filter
                    or (
                        np.isfinite(cleaned_fill)
                        and cleaned_fill >= cfg.small_convex_fill_threshold
                    )
                )
                ellipse_a_over_b_pass = (
                    not cfg.enable_candidate_aspect_filter
                    or (
                        np.isfinite(cleaned_fitted_a_over_b)
                        and cleaned_fitted_a_over_b
                        <= cfg.candidate_max_pca_aspect_ratio
                    )
                )
                ellipse_decision = (
                    "good_small_shape"
                    if ellipse_area_ratio_pass and ellipse_a_over_b_pass
                    else "reject_small_shape"
                )
        elif ellipse_area_ratio_pass:
            cleaned_fitted_a_over_b = float("nan")
            ellipse_a_over_b_pass = None
            ellipse_decision = "good_large_no_split"
        else:
            cleaned_fitted_a_over_b = _pca_section_aspect_ratio(
                profile["mask"]
            )
            ellipse_a_over_b_pass = (
                not cfg.enable_candidate_aspect_filter
                or (
                    np.isfinite(cleaned_fitted_a_over_b)
                    and cleaned_fitted_a_over_b
                    <= cfg.candidate_max_pca_aspect_ratio
                )
            )
            ellipse_decision = "needs_split"
        ellipse_fit_filter_applied = (
            cfg.enable_ellipse_fit_filter
            and ellipse_decision
            in {"good_small_shape", "good_large_no_split"}
        )
        ellipse_fit_iou = (
            _normalized_ellipse_fit_iou(profile["mask"])
            if ellipse_fit_filter_applied
            else float("nan")
        )
        ellipse_fit_iou_pass = (
            (
                np.isfinite(ellipse_fit_iou)
                and ellipse_fit_iou >= cfg.minimum_ellipse_fit_iou
            )
            if ellipse_fit_filter_applied
            else None
        )
        if ellipse_fit_filter_applied and not ellipse_fit_iou_pass:
            ellipse_decision = "reject_ellipse_fit"
        matched = detections_by_low_id.get(component_id, [])
        rejected = rejections_by_id.get(component_id, [])
        if matched:
            decision = "accepted"
            decision_detail = ",".join(
                sorted({item.source_class for item in matched})
            )
        elif rejected:
            decision = "rejected"
            decision_detail = ",".join(
                sorted({item.reason for item in rejected})
            )
        elif (
            cfg.enable_candidate_area_filter
            and raw_area < cfg.candidate_min_area
        ):
            decision = "rejected"
            decision_detail = "candidate_area"
        else:
            decision = "not_emitted"
            decision_detail = "candidate_area_or_unreported"
        candidate_routes = {
            item.candidate_route
            for item in matched
            if item.candidate_route is not None
        }
        candidate_routes.update(
            item.candidate_route
            for item in rejected
            if item.candidate_route is not None
        )
        if candidate_routes:
            candidate_route = ",".join(sorted(candidate_routes))
        elif component_id in detections_by_low_id:
            candidate_route = "post_median_ellipse"
        else:
            candidate_route = "post_median_ellipse"

        actual_size_class = (
            matched[0].size_class
            if matched
            else rejected[0].size_class if rejected else None
        )
        actual_boundary_ellipse_error = (
            matched[0].boundary_ellipse_error
            if matched
            else (
                rejected[0].boundary_ellipse_error
                if rejected
                else None
            )
        )

        profiles.append({
            "component_id": component_id,
            "candidate_route": candidate_route,
            "size_class": actual_size_class,
            "boundary_ellipse_error": actual_boundary_ellipse_error,
            "x": float(centroids[component_id, 0]),
            "y": float(centroids[component_id, 1]),
            "bbox_x": int(stats[component_id, cv2.CC_STAT_LEFT]),
            "bbox_y": int(stats[component_id, cv2.CC_STAT_TOP]),
            "bbox_width": int(stats[component_id, cv2.CC_STAT_WIDTH]),
            "bbox_height": int(stats[component_id, cv2.CC_STAT_HEIGHT]),
            "raw_area": raw_area,
            "raw_mean_intensity": raw_mean_intensity,
            "raw_median_intensity": float(np.median(raw_values)),
            "raw_peak_intensity": int(raw_values.max()),
            "raw_rough_aspect_ratio": raw_rough_aspect_ratio,
            "raw_signal_area": raw_signal_area,
            "raw_enclosed_area": raw_enclosed_area,
            "raw_solid_area_ratio": raw_solid_area_ratio,
            "top10_median": float(profile["top10_median"]),
            "median_window_low": float(
                profile["top10_median"]
                * (1.0 - cfg.median_window_fraction)
            ),
            "median_window_high": float(
                profile["top10_median"]
                * (1.0 + cfg.median_window_fraction)
            ),
            "cleaned_area": int(profile["area"]),
            "cleaned_mean_intensity": float(profile["mean_intensity"]),
            "cleaned_median_intensity": float(profile["median_intensity"]),
            "cleaned_peak_intensity": int(profile["peak_intensity"]),
            "fixed_post_median_intensity_enabled": (
                cfg.enable_post_median_intensity_filter
            ),
            "fixed_post_median_intensity_threshold": (
                cfg.post_median_min_median_intensity
            ),
            "fixed_post_median_intensity_pass": (
                fixed_post_median_intensity_pass
            ),
            "dynamic_intensity_area_enabled": (
                cfg.dynamic_intensity_area_enabled
            ),
            "dynamic_brightness_weight_a": cfg.dynamic_brightness_weight,
            "dynamic_area_weight_b": cfg.dynamic_area_weight,
            "dynamic_score_threshold_c": cfg.dynamic_score_threshold,
            "dynamic_intensity_area_score": float(
                dynamic_intensity_area_score
            ),
            "dynamic_intensity_area_pass": dynamic_intensity_area_pass,
            "combined_intensity_gate_pass": combined_intensity_gate_pass,
            "ellipse_fit_filter_enabled": cfg.enable_ellipse_fit_filter,
            "ellipse_fit_filter_applied": ellipse_fit_filter_applied,
            "ellipse_fit_iou": float(ellipse_fit_iou),
            "minimum_ellipse_fit_iou": cfg.minimum_ellipse_fit_iou,
            "ellipse_fit_iou_pass": ellipse_fit_iou_pass,
            "cleaned_aspect_ratio": float(profile["aspect_ratio"]),
            "cleaned_signal_area": cleaned_signal_area,
            "cleaned_enclosed_area": cleaned_enclosed_area,
            "cleaned_solid_area_ratio": cleaned_solid_area_ratio,
            "cleaned_perimeter": cleaned_perimeter,
            "cleaned_compactness": cleaned_compactness,
            "cleaned_compactness_pass": cleaned_compactness_pass,
            "cleaned_convex_fill_ratio": float(cleaned_fill),
            "cleaned_PCA_A_over_B": float(cleaned_fitted_a_over_b),
            "convex_fill_pass": ellipse_area_ratio_pass,
            "convex_fill_threshold": (
                cfg.large_split_convex_fill_threshold
                if split_judgement_eligible
                else cfg.small_convex_fill_threshold
            ),
            "PCA_A_over_B_pass": ellipse_a_over_b_pass,
            "cleaned_ellipse_fill_ratio": float(cleaned_fill),
            "cleaned_fitted_A_over_B": float(cleaned_fitted_a_over_b),
            "ellipse_area_ratio_pass": ellipse_area_ratio_pass,
            "ellipse_area_ratio_threshold": (
                cfg.large_split_convex_fill_threshold
                if split_judgement_eligible
                else cfg.small_convex_fill_threshold
            ),
            "ellipse_A_over_B_pass": ellipse_a_over_b_pass,
            "split_area": int(profile["area"]),
            "split_area_threshold": int(cfg.split_min_area),
            "split_area_exceeds_threshold": split_area_exceeds_threshold,
            "split_judgement_eligible": split_judgement_eligible,
            "ellipse_decision": ellipse_decision,
            "decision": decision,
            "decision_detail": decision_detail,
            "final_detection_count": len(matched),
            "needs_split": any(item.needs_split for item in matched),
        })
    return profiles, labels


def _radius(area: int) -> int:
    return max(9, int(round(np.sqrt(max(area, 1) / np.pi))) + 4)


def render_detections(
    image: np.ndarray | str | Path,
    result: FrameResult,
    show_split_need: bool = True,
    color_by_class: bool = False,
) -> np.ndarray:
    """Return a BGR detection preview.

    Split-needed detections are red. When ``color_by_class`` is enabled,
    certain detections are green and retained candidate-path detections are
    cyan. Otherwise every non-split detection is green.
    """
    if isinstance(image, (str, Path)):
        gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(image)
    else:
        gray = _validate_gray(image)
    output = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for detection in result.detections:
        if show_split_need and detection.needs_split:
            color = (0, 0, 255)
        elif color_by_class and detection.size_class == "tiny":
            color = (255, 0, 255)
        elif color_by_class and detection.size_class == "medium":
            color = (255, 255, 0)
        elif color_by_class and detection.size_class == "large":
            color = (0, 255, 0)
        elif color_by_class and detection.source_class != "good_point":
            color = (255, 255, 0)
        else:
            color = (0, 255, 0)
        thickness = 1
        cv2.circle(
            output, (round(detection.x), round(detection.y)),
            _radius(detection.area), color, thickness, cv2.LINE_AA,
        )
    return output


def config_record(config: DetectorConfig | None = None) -> dict[str, Any]:
    return asdict(config or DetectorConfig())
