"""Paramecium detector: the golden main line (2026-09-23), simplified.

Main line, in order, for every thresholded component:

1. threshold ``gray >= candidate_intensity`` and drop components smaller than
   ``candidate_min_area``;
2. median cleanup: keep pixels within ``median_window_fraction`` of the
   component's top-10% median, then keep the largest cleaned piece;
3. size class from the cleaned area (tiny <= ``tiny_max_area`` < medium <
   ``large_min_area`` <= large), then minimum area and median intensity;
4. tiny: boundary ellipse fit (error and A/B);
   medium: solid-area ratio, perimeter compactness, convex fill, PCA A/B;
   large: PCA A/B, and convex fill below the split threshold marks
   ``needs_split`` for components of at least ``split_min_area``.

Defaults equal the golden ``detection_config_golden_20260923.json`` values.
The fallback filters at the end of this file are off by default.  Code paths
that the golden run never executes (strict / relaxed paths, old ellipse-fill
split sampling, per-click inspection) live in ``detection_library_legacy.py``;
their config keys are accepted and ignored, so older config files still load.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import cv2
import numpy as np


MAIN_LINE_GROUPS: dict[str, tuple[str, ...]] = {
    "Candidates": ("connectivity", "candidate_intensity", "enable_candidate_area_filter", "candidate_min_area"),
    "Median cleanup": ("enable_median_cleanup", "median_window_fraction"),
    "Size classes, area and intensity": (
        "tiny_max_area", "large_min_area",
        "enable_post_median_area_filter", "post_median_min_area",
        "enable_post_median_intensity_filter", "post_median_min_median_intensity",
        "tiny_min_median_intensity", "large_min_median_intensity",
    ),
    "Tiny: boundary ellipse fit": (
        "enable_tiny_boundary_ellipse_filter", "tiny_max_boundary_ellipse_error", "tiny_max_ellipse_aspect_ratio",
    ),
    "Medium: solidity, compactness, convex fill, PCA": (
        "enable_candidate_solid_ratio_filter", "candidate_min_solid_area_ratio",
        "enable_candidate_compactness_filter", "candidate_min_compactness",
        "enable_ellipse_fill_filter", "small_convex_fill_threshold",
        "enable_candidate_aspect_filter", "candidate_max_pca_aspect_ratio",
    ),
    "Large: PCA and split marking": (
        "enable_large_simple_filter", "large_max_pca_aspect_ratio",
        "split_min_area", "large_split_convex_fill_threshold",
    ),
}
FALLBACK_FIELDS: tuple[str, ...] = (
    "enable_ellipse_fit_filter", "minimum_ellipse_fit_iou",
    "dynamic_intensity_area_enabled", "dynamic_brightness_weight", "dynamic_area_weight", "dynamic_score_threshold",
)
LEGACY_IGNORED_KEYS = frozenset({
    "strict_intensity", "strict_min_area", "strict_max_aspect_ratio",
    "enable_strict_path", "enable_strict_area_filter", "enable_strict_shape_filter",
    "relaxed_min_area", "relaxed_min_top10_median", "relaxed_max_aspect_ratio",
    "enable_relaxed_acceptance", "enable_relaxed_shape_filter",
    "candidate_max_aspect_ratio",
    "ellipse_fill_threshold", "small_ellipse_fill_threshold", "large_split_ellipse_fill_threshold",
    "split_top_n_by_area", "split_peak_gate_enabled", "split_absolute_area_gate_enabled", "enable_split_analysis",
})


@dataclass(frozen=True, init=False)
class DetectorConfig:
    # Candidates
    connectivity: int = 8
    candidate_intensity: int = 8
    enable_candidate_area_filter: bool = True
    candidate_min_area: int = 15
    # Median cleanup
    enable_median_cleanup: bool = True
    median_window_fraction: float = 0.4
    # Size classes, area and intensity
    tiny_max_area: int = 25
    large_min_area: int = 80
    enable_post_median_area_filter: bool = True
    post_median_min_area: int = 15
    enable_post_median_intensity_filter: bool = True
    post_median_min_median_intensity: float = 18.0
    tiny_min_median_intensity: float = 18.0
    large_min_median_intensity: float = 18.0
    # Tiny: boundary ellipse fit
    enable_tiny_boundary_ellipse_filter: bool = True
    tiny_max_boundary_ellipse_error: float = 0.45
    tiny_max_ellipse_aspect_ratio: float = 8.0
    # Medium: solidity, compactness, convex fill, PCA
    enable_candidate_solid_ratio_filter: bool = True
    candidate_min_solid_area_ratio: float = 0.70
    enable_candidate_compactness_filter: bool = True
    candidate_min_compactness: float = 0.08
    enable_ellipse_fill_filter: bool = True
    small_convex_fill_threshold: float = 0.50
    enable_candidate_aspect_filter: bool = True
    candidate_max_pca_aspect_ratio: float = 12.0
    # Large: PCA and split marking
    enable_large_simple_filter: bool = True
    large_max_pca_aspect_ratio: float = 12.0
    split_min_area: int = 550
    large_split_convex_fill_threshold: float = 0.50
    # Fallback filters (off by default)
    enable_ellipse_fit_filter: bool = False
    minimum_ellipse_fit_iou: float = 0.60
    dynamic_intensity_area_enabled: bool = False
    dynamic_brightness_weight: float = 1.0
    dynamic_area_weight: float = 0.10
    dynamic_score_threshold: float = 60.0
    # 11/21 shape on the RAW (pre-cleanup) component, all default off:
    #   raw_fiber_reject: reject a component whose raw mask is a thin line: median local width (2 x distance transform
    #     on the skeleton) <= raw_fiber_width px (and convex fill < raw_fiber_fill).  Hand-labelled 120 missed blobs:
    #     width AUC 0.99 (fibers 2.0 px, worms 4.0 px); <= 2.5 px catches 97 % of fibers, 1.7 % of tracked worm blobs
    #   cleanup_fallback: the median cleanup (top-10 % median +-40 %) keeps only the bright spot of worms with a bright
    #     head (4-13 px of a 60-90 px worm) -> rejected as post_median_area.  When the cleaned piece is too small but the
    #     raw component is >= fallback_min_raw_area, use instead the raw pixels >= fallback_frac x top-10 % median that
    #     are connected to the brightest pixel; the usual intensity / shape filters then run on it
    raw_fiber_reject: bool = False
    raw_fiber_width: float = 2.5
    raw_fiber_fill: float = 1.01
    raw_fiber_elong: float = 0.0     # > 0: thin AND (PCA long/short axis >= raw_fiber_elong OR fill < raw_fiber_branch_fill)
    raw_fiber_wmax: float = 99.0          # 11/21: < 99 -> a component whose max local width (2 x max distance) exceeds
                                          # this is never a fiber (slender worms: max width 4 px vs fibers 2.8)
    raw_fiber_branch_fill: float = 0.35   # 11/21: dim out-of-focus worms are ragged at the gate (median width 2 px too)
                                          # but roundish (axis ratio 1.8) -> width alone killed them; fibers are long
                                          # (ratio 10) or branched (fill < 0.35)
    cleanup_fallback: bool = False
    fallback_min_raw_area: int = 40
    fallback_frac: float = 0.35
    #   shape_on_raw: the detector's shape filters (tiny boundary ellipse, solid ratio, compactness, convex fill, PCA
    #     aspect) and its size class use the raw component instead of the cleaned piece (blob mask / position unchanged)
    shape_on_raw: bool = False

    def __init__(self, **values: Any) -> None:
        known = {item.name: item for item in fields(type(self))}
        unknown = set(values) - set(known) - LEGACY_IGNORED_KEYS
        if unknown:
            raise TypeError(f"Unknown detector parameter(s): {sorted(unknown)}")
        for name, item in known.items():
            object.__setattr__(self, name, values.get(name, item.default))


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
    split_count: int

    def detection_records(self) -> list[dict[str, Any]]:
        return [item.as_record() for item in self.detections]

    def rejection_records(self) -> list[dict[str, Any]]:
        return [item.as_record() for item in self.rejections]


# ---------------------------------------------------------------------------
# Shape measurements used by the main line
# ---------------------------------------------------------------------------

# 11/21 speed (exact): np.percentile / np.median carry ~50 us of Python overhead per call and are called ~10^3 times
# per frame on small arrays of INTEGER-valued pixels.  For integer values the 90th-percentile threshold only selects
# {v >= a} (interpolation weight 0) or {v >= b} (weight > 0), a, b = the two order statistics numpy interpolates
# between; the index and the zero test are taken from numpy itself (percentile of arange(n)), cached per n.  The median
# of integer values is the middle element or the mean of the two middle ones (exact in float32 / float64).
_PCT_CACHE: dict = {}
import os as _os
_FAST = _os.environ.get("NOFAST") != "1"


def _median_int(a) -> float:
    m = a.size
    k = m // 2
    if m % 2:
        return float(np.partition(a, k)[k])
    p = np.partition(a, (k - 1, k))
    return (float(p[k - 1]) + float(p[k])) / 2.0


def _top10_median(values) -> float:
    """== float(np.median(values[values >= np.percentile(values, 90)])) for integer-valued float32 values."""
    n = values.size
    t = _PCT_CACHE.get(n)
    if t is None:
        r = np.percentile(np.arange(n, dtype=np.float32), 90)
        lo = int(np.floor(r))
        t = _PCT_CACHE[n] = (lo if r == lo else min(lo + 1, n - 1))
    thr = np.partition(values, t)[t]
    return _median_int(values[values >= thr])


def _component_crop(labels: np.ndarray, stats: np.ndarray, component_id: int):
    x0 = int(stats[component_id, cv2.CC_STAT_LEFT])
    y0 = int(stats[component_id, cv2.CC_STAT_TOP])
    width = int(stats[component_id, cv2.CC_STAT_WIDTH])
    height = int(stats[component_id, cv2.CC_STAT_HEIGHT])
    local_labels = labels[y0:y0 + height, x0:x0 + width]
    return x0, y0, local_labels == component_id


_FIB_CACHE: dict = {}   # 11/21 speed (exact): the same component recurs in many overlapping continuation crops


def _raw_is_fiber(labels, stats, component_id, cfg) -> bool:
    x0, y0, raw = _component_crop(labels, stats, component_id)
    key = (raw.shape, np.packbits(raw).tobytes(), cfg.raw_fiber_width, cfg.raw_fiber_wmax, cfg.raw_fiber_elong,
           cfg.raw_fiber_branch_fill, cfg.raw_fiber_fill)
    r = _FIB_CACHE.get(key) if _FAST else None
    if r is None:
        if len(_FIB_CACHE) > 100000:
            _FIB_CACHE.clear()
        r = _FIB_CACHE[key] = _raw_is_fiber_mask(raw, cfg)
    return r


def _raw_is_fiber_mask(raw, cfg) -> bool:
    """thin (median skeleton width <= raw_fiber_width) AND max width <= raw_fiber_wmax AND (long OR branched, when
    raw_fiber_elong > 0) AND fill < raw_fiber_fill.  11/21: the cheap conjuncts are tested before the skeleton."""
    from skimage.morphology import skeletonize
    m = np.pad(raw, 2)
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    if 2.0 * float(dt.max()) > cfg.raw_fiber_wmax:
        return False
    fill = None
    if cfg.raw_fiber_elong > 0:
        ys, xs = np.nonzero(raw)
        if len(xs) < 5:
            return False
        e = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(float)) + np.eye(2) * 1e-6)
        if np.sqrt(e[1] / max(e[0], 1e-6)) < cfg.raw_fiber_elong:
            fill = _convex_fill_ratio(raw)
            if fill >= cfg.raw_fiber_branch_fill:
                return False
    if cfg.raw_fiber_fill <= 1.0:
        fill = _convex_fill_ratio(raw) if fill is None else fill
        if fill >= cfg.raw_fiber_fill:
            return False
    sk = skeletonize(m)
    if not sk.any():
        return False
    return 2.0 * float(np.median(dt[sk])) <= cfg.raw_fiber_width


def _fallback_profile(gray, labels, stats, component_id, profile, cfg):
    x0, y0, raw = _component_crop(labels, stats, component_id)
    h, w = raw.shape
    local = gray[y0:y0 + h, x0:x0 + w]
    keep = raw & (local >= max(cfg.candidate_intensity, cfg.fallback_frac * profile["top10_median"]))
    n, lab, st, cen = cv2.connectedComponentsWithStats(keep.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    vals = np.where(keep, local.astype(np.int32), -1)
    yy, xx = np.unravel_index(int(np.argmax(vals)), vals.shape)
    i = lab[yy, xx]
    if i == 0 or st[i, cv2.CC_STAT_AREA] < cfg.post_median_min_area:
        return None
    m = lab == i
    v = local[m]
    return {"x0": x0, "y0": y0, "mask": m, "area": int(st[i, cv2.CC_STAT_AREA]),
            "x": float(x0 + cen[i, 0]), "y": float(y0 + cen[i, 1]), "top10_median": profile["top10_median"],
            "mean_intensity": float(v.mean()), "median_intensity": float(np.median(v)), "peak_intensity": int(v.max()),
            "fallback": True}


def _clean_largest_component(
    gray: np.ndarray,
    labels: np.ndarray,
    stats: np.ndarray,
    component_id: int,
    window_fraction: float,
    cleanup_enabled: bool = True,
) -> dict[str, Any]:
    """Median cleanup: keep pixels near the top-10% median, then the largest piece."""
    x0, y0, raw_mask = _component_crop(labels, stats, component_id)
    height, width = raw_mask.shape
    local_gray = gray[y0:y0 + height, x0:x0 + width]
    values = local_gray[raw_mask].astype(np.float32)
    top10_median = _top10_median(values) if _FAST else float(np.median(values[values >= np.percentile(values, 90)]))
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
            "x": float("nan"), "y": float("nan"), "top10_median": top10_median,
            "mean_intensity": float("nan"), "median_intensity": float("nan"), "peak_intensity": 0,
        }
    largest_id = 1 + int(np.argmax(sub_stats[1:, cv2.CC_STAT_AREA]))
    largest_mask = sub_labels == largest_id
    largest_values = local_gray[largest_mask]
    return {
        "x0": x0, "y0": y0, "mask": largest_mask,
        "area": int(sub_stats[largest_id, cv2.CC_STAT_AREA]),
        "x": float(x0 + sub_centroids[largest_id, 0]),
        "y": float(y0 + sub_centroids[largest_id, 1]),
        "top10_median": top10_median,
        "mean_intensity": float(largest_values.mean()),
        "median_intensity": _median_int(largest_values) if _FAST else float(np.median(largest_values)),
        "peak_intensity": int(largest_values.max()),
    }


def _boundary_ellipse_profile(mask: np.ndarray) -> tuple[float, float]:
    """Fit the largest external boundary with an ellipse; return (radial error, A/B).

    The error is the median absolute deviation of normalized contour radii from
    the fitted ellipse, which is scale-normalized and ignores internal holes.
    """
    contours, _ = cv2.findContours(np.asarray(mask, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return float("nan"), float("nan")
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        return float("nan"), float("nan")
    try:
        (center_x, center_y), (axis_x, axis_y), angle = cv2.fitEllipse(contour)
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
    normalized_radius = np.sqrt((rotated_x / semiaxis_x) ** 2 + (rotated_y / semiaxis_y) ** 2)
    error = float(np.median(np.abs(normalized_radius - 1.0)))
    aspect_ratio = float(max(axis_x, axis_y) / min(axis_x, axis_y))
    return error, aspect_ratio


def _solid_area_profile(mask: np.ndarray) -> tuple[int, int, float]:
    """Return signal area, outer-boundary area, and signal/outer-area ratio."""
    binary = np.asarray(mask, dtype=bool)
    signal_area = int(np.count_nonzero(binary))
    if signal_area == 0:
        return 0, 0, float("nan")
    contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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
    compactness = 4.0 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0.0
    return area, perimeter, float(compactness)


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
    """Length/width from the PCA major axis and three robust cross-sections.

    Length is the full projection range along the major axis; width is the
    median of perpendicular spans near 25%, 50%, and 75% of the length.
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
        width = float(np.percentile(minor_projection, 95) - np.percentile(minor_projection, 5) + 1.0)
    else:
        width = float(np.median(widths))
    if width <= 1e-6:
        return float("inf")
    return float((span + 1.0) / width)


def _validate_gray(gray: np.ndarray) -> np.ndarray:
    array = np.asarray(gray)
    if array.ndim == 3:
        array = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    if array.ndim != 2:
        raise ValueError("image must be a 2-D grayscale or 3-channel BGR array")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return array


# ---------------------------------------------------------------------------
# Main line
# ---------------------------------------------------------------------------

def detect_frame(image: np.ndarray | str | Path, config: DetectorConfig | None = None) -> FrameResult:
    """Detect one frame: threshold, median cleanup, size class, per-class shape filters."""
    cfg = config or DetectorConfig()
    if isinstance(image, (str, Path)):
        gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(image)
    else:
        gray = _validate_gray(image)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (gray >= cfg.candidate_intensity).astype(np.uint8), connectivity=cfg.connectivity,
    )
    detections: list[Detection] = []
    rejections: list[Rejection] = []
    split_count = 0

    for component_id in range(1, count):
        original_area = int(stats[component_id, cv2.CC_STAT_AREA])
        if cfg.enable_candidate_area_filter and original_area < cfg.candidate_min_area:
            continue
        if cfg.raw_fiber_reject and _raw_is_fiber(labels, stats, component_id, cfg):
            rejections.append(Rejection(component_id, original_area, "raw_fiber"))
            continue
        profile_list = [_clean_largest_component(
            gray, labels, stats, component_id, cfg.median_window_fraction,
            cleanup_enabled=cfg.enable_median_cleanup,
        )]
        raw_override_masks = [None]

        for profile, raw_ovr in zip(profile_list, raw_override_masks):
            if (cfg.cleanup_fallback and int(profile["area"]) < cfg.post_median_min_area
                    and original_area >= cfg.fallback_min_raw_area and raw_ovr is None):
                fb = _fallback_profile(gray, labels, stats, component_id, profile, cfg)
                if fb is not None:
                    profile = fb
            area = int(profile["area"])
            shape_mask = profile["mask"]
            if cfg.shape_on_raw:
                shape_mask = raw_ovr if raw_ovr is not None else _component_crop(labels, stats, component_id)[2]
            class_area = int(shape_mask.sum()) if cfg.shape_on_raw else area
            if class_area <= cfg.tiny_max_area:
                size_class, route = "tiny", "tiny_boundary_ellipse"
            elif class_area < cfg.large_min_area:
                size_class, route = "medium", "medium_default_filters"
            else:
                size_class, route = "large", "large_simple_filters"

            def reject(reason: str, **measurements: Any) -> None:
                rejections.append(Rejection(
                    component_id, original_area, reason, cleaned_area=area,
                    candidate_route=route, size_class=size_class, **measurements,
                ))

            if cfg.enable_post_median_area_filter and area < cfg.post_median_min_area:
                reject("post_median_area")
                continue

            if size_class == "tiny":
                required_intensity = max(cfg.post_median_min_median_intensity, cfg.tiny_min_median_intensity)
            elif size_class == "large":
                required_intensity = max(cfg.post_median_min_median_intensity, cfg.large_min_median_intensity)
            else:
                required_intensity = cfg.post_median_min_median_intensity
            fixed_intensity_pass = (
                np.isfinite(profile["median_intensity"]) and profile["median_intensity"] >= required_intensity
            )
            dynamic_score, dynamic_pass = _fallback_dynamic_score(cfg, profile["median_intensity"], area)
            if (cfg.enable_post_median_intensity_filter and not fixed_intensity_pass) or not dynamic_pass:
                reject(
                    "tiny_intensity" if size_class == "tiny" else "post_median_intensity",
                    cleaned_median_intensity=profile["median_intensity"],
                    dynamic_intensity_area_score=dynamic_score,
                )
                continue

            solid_ratio = None
            perimeter = None
            compactness = None
            convex_fill = float("nan")
            aspect_ratio = float("nan")
            ellipse_fit_iou = None
            boundary_error = None
            needs_split = False
            median_intensity = profile["median_intensity"]

            if size_class == "tiny":
                if cfg.enable_tiny_boundary_ellipse_filter:
                    boundary_error, aspect_ratio = _boundary_ellipse_profile(shape_mask)
                    boundary_pass = np.isfinite(boundary_error) and boundary_error <= cfg.tiny_max_boundary_ellipse_error
                    aspect_pass = np.isfinite(aspect_ratio) and aspect_ratio <= cfg.tiny_max_ellipse_aspect_ratio
                    if not boundary_pass or not aspect_pass:
                        if not boundary_pass and not aspect_pass:
                            reason = "tiny_boundary_ellipse_error_and_A_over_B"
                        elif not boundary_pass:
                            reason = "tiny_boundary_ellipse_error"
                        else:
                            reason = "tiny_boundary_ellipse_A_over_B"
                        reject(reason, cleaned_median_intensity=median_intensity, boundary_ellipse_error=boundary_error)
                        continue

            elif size_class == "medium":
                _, _, solid_ratio = _solid_area_profile(shape_mask)
                _, perimeter, compactness = _perimeter_compactness(shape_mask)
                shape = {"cleaned_median_intensity": median_intensity, "solid_area_ratio": solid_ratio,
                         "perimeter": perimeter, "compactness": compactness}
                if cfg.enable_candidate_solid_ratio_filter and (
                    not np.isfinite(solid_ratio) or solid_ratio < cfg.candidate_min_solid_area_ratio
                ):
                    reject("medium_solid_area_ratio", **shape)
                    continue
                if cfg.enable_candidate_compactness_filter and (
                    not np.isfinite(compactness) or compactness < cfg.candidate_min_compactness
                ):
                    reject("medium_compactness", **shape)
                    continue
                if cfg.enable_ellipse_fill_filter:
                    convex_fill = _convex_fill_ratio(shape_mask)
                if cfg.enable_candidate_aspect_filter:
                    aspect_ratio = _pca_section_aspect_ratio(shape_mask)
                fill_pass = not cfg.enable_ellipse_fill_filter or (
                    np.isfinite(convex_fill) and convex_fill >= cfg.small_convex_fill_threshold
                )
                aspect_pass = not cfg.enable_candidate_aspect_filter or (
                    np.isfinite(aspect_ratio) and aspect_ratio <= cfg.candidate_max_pca_aspect_ratio
                )
                if not fill_pass or not aspect_pass:
                    reject("medium_convex_fill_or_PCA_A_over_B", convex_fill_ratio=convex_fill, **shape)
                    continue
                if cfg.enable_ellipse_fit_filter:
                    ellipse_fit_iou = _fallback_ellipse_fit_iou(shape_mask)
                    if not np.isfinite(ellipse_fit_iou) or ellipse_fit_iou < cfg.minimum_ellipse_fit_iou:
                        reject("medium_ellipse_fit_iou", cleaned_median_intensity=median_intensity,
                               ellipse_fit_iou=ellipse_fit_iou)
                        continue

            else:
                if cfg.enable_large_simple_filter or cfg.enable_candidate_aspect_filter:
                    aspect_ratio = _pca_section_aspect_ratio(shape_mask)
                if cfg.enable_large_simple_filter and (
                    not np.isfinite(aspect_ratio) or aspect_ratio > cfg.large_max_pca_aspect_ratio
                ):
                    reject("large_PCA_A_over_B", cleaned_median_intensity=median_intensity)
                    continue
                if cfg.enable_ellipse_fill_filter and area >= cfg.split_min_area:
                    convex_fill = _convex_fill_ratio(shape_mask)
                    needs_split = convex_fill < cfg.large_split_convex_fill_threshold

            split_count += int(needs_split)
            detections.append(Detection(
                x=profile["x"],
                y=profile["y"],
                area=area,
                source_class="split_candidate" if needs_split else f"{size_class}_good_point",
                component_id=component_id,
                mean_intensity=profile["mean_intensity"],
                median_intensity=median_intensity,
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

    for rank, detection in enumerate(sorted(detections, key=lambda item: item.area, reverse=True), start=1):
        detection.area_rank = rank
    return FrameResult(detections=detections, rejections=rejections, split_count=split_count)


def config_record(config: DetectorConfig | None = None) -> dict[str, Any]:
    return asdict(config or DetectorConfig())


# ---------------------------------------------------------------------------
# Fallback filters: off by default (enable_ellipse_fit_filter,
# dynamic_intensity_area_enabled).  The golden run does not use them.
# ---------------------------------------------------------------------------

def _fallback_dynamic_score(cfg: DetectorConfig, median_intensity: float, area: int) -> tuple[float | None, bool]:
    """Optional brightness + area score; (None, True) when disabled."""
    if not cfg.dynamic_intensity_area_enabled:
        return None, True
    score = cfg.dynamic_brightness_weight * median_intensity + cfg.dynamic_area_weight * area
    return score, bool(np.isfinite(score) and score >= cfg.dynamic_score_threshold)


def _fallback_ellipse_fit_iou(mask: np.ndarray) -> float:
    """Return mask/fitted-ellipse IoU in 0-1 (medium candidates only)."""
    binary = np.asarray(mask, dtype=np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return float("nan")
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        return float("nan")
    try:
        (center_x, center_y), (axis_a, axis_b), angle = cv2.fitEllipse(contour)
    except cv2.error:
        return float("nan")
    if axis_a <= 0 or axis_b <= 0:
        return float("nan")

    padding = int(np.ceil(max(axis_a, axis_b))) + 4
    height, width = binary.shape
    padded_shape = (height + 2 * padding, width + 2 * padding)
    signal = np.zeros(padded_shape, dtype=np.uint8)
    signal[padding:padding + height, padding:padding + width] = binary
    fitted = np.zeros(padded_shape, dtype=np.uint8)
    cv2.ellipse(fitted, ((center_x + padding, center_y + padding), (axis_a, axis_b), angle), 1, thickness=cv2.FILLED)
    intersection = int(np.count_nonzero(signal & fitted))
    union = int(np.count_nonzero(signal | fitted))
    if union == 0:
        return float("nan")
    return float(np.clip(intersection / union, 0.0, 1.0))
