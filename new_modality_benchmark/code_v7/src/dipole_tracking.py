"""High-frame-rate paramecium tracking from signed frame-difference dipoles."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
from typing import Any, Iterable

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class DipoleConfig:
    frame_lag: int = 1
    diff_threshold: float = 12.0
    object_is_bright: bool = False
    normalize_global_brightness: bool = True
    register_translation: bool = False
    registration_max_shift: float = 5.0
    min_lobe_area: int = 4
    max_lobe_area: int = 2000
    max_lobes_per_sign: int = 600
    min_pair_distance: float = 3.0
    max_pair_distance: float = 90.0
    min_area_similarity: float = 0.40
    min_mass_similarity: float = 0.30
    distance_weight: float = 0.25
    area_weight: float = 0.35
    mass_weight: float = 0.30
    shape_weight: float = 0.10
    min_pair_confidence: float = 0.45
    observation_merge_distance: float = 8.0
    morphology_open_size: int = 0
    morphology_close_size: int = 0
    max_track_step: float = 35.0
    max_track_gap: int = 2
    track_direction_weight: float = 0.20


@dataclass
class Lobe:
    sign: int
    component_id: int
    x: float
    y: float
    area: int
    mass: float
    peak: float
    bbox_x: int
    bbox_y: int
    bbox_width: int
    bbox_height: int
    aspect_ratio: float
    contour: np.ndarray | None = field(default=None, repr=False)


@dataclass
class DipoleObservation:
    frame_index: int
    previous_frame_index: int
    observation_time: float
    pair_index: int
    departure: Lobe
    arrival: Lobe
    midpoint_x: float
    midpoint_y: float
    direction_x: float
    direction_y: float
    pair_distance: float
    area_similarity: float
    mass_similarity: float
    shape_similarity: float
    pair_confidence: float
    registration_dx: float = 0.0
    registration_dy: float = 0.0
    brightness_offset: float = 0.0
    track_id: int | None = None
    track_velocity_x_px_per_frame: float = float("nan")
    track_velocity_y_px_per_frame: float = float("nan")
    track_speed_px_per_frame: float = float("nan")

    def as_record(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "previous_frame_index": self.previous_frame_index,
            "observation_time": self.observation_time,
            "pair_index": self.pair_index,
            "track_id": self.track_id,
            "x": self.midpoint_x,
            "y": self.midpoint_y,
            "departure_x": self.departure.x,
            "departure_y": self.departure.y,
            "arrival_x": self.arrival.x,
            "arrival_y": self.arrival.y,
            "dipole_dx": self.arrival.x - self.departure.x,
            "dipole_dy": self.arrival.y - self.departure.y,
            "direction_x": self.direction_x,
            "direction_y": self.direction_y,
            "track_velocity_x_px_per_frame": self.track_velocity_x_px_per_frame,
            "track_velocity_y_px_per_frame": self.track_velocity_y_px_per_frame,
            "track_speed_px_per_frame": self.track_speed_px_per_frame,
            "pair_distance": self.pair_distance,
            "departure_area": self.departure.area,
            "arrival_area": self.arrival.area,
            "area_similarity": self.area_similarity,
            "departure_mass": self.departure.mass,
            "arrival_mass": self.arrival.mass,
            "mass_similarity": self.mass_similarity,
            "shape_similarity": self.shape_similarity,
            "pair_confidence": self.pair_confidence,
            "registration_dx": self.registration_dx,
            "registration_dy": self.registration_dy,
            "brightness_offset": self.brightness_offset,
        }


def _natural_key(path: Path) -> tuple[Any, ...]:
    return tuple(
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    )


def discover_frames(
    folder: str | Path,
    extensions: Iterable[str] = (".jpg", ".jpeg", ".png", ".tif", ".tiff"),
) -> list[Path]:
    root = Path(folder)
    allowed = {item.lower() for item in extensions}
    return sorted(
        (path for path in root.iterdir() if path.is_file() and path.suffix.lower() in allowed),
        key=_natural_key,
    )


def read_gray(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.dtype == np.uint8:
        return image
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros(image.shape, np.uint8)
    low, high = np.percentile(finite, [0.1, 99.9])
    if high <= low:
        return np.zeros(image.shape, np.uint8)
    return np.clip((image.astype(np.float32) - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)


def _estimate_translation(previous: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    previous_small = cv2.resize(previous, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    current_small = cv2.resize(current, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    previous_small = cv2.GaussianBlur(previous_small, (0, 0), 2.0).astype(np.float32)
    current_small = cv2.GaussianBlur(current_small, (0, 0), 2.0).astype(np.float32)
    (dx, dy), _ = cv2.phaseCorrelate(previous_small, current_small)
    return float(dx * 4.0), float(dy * 4.0)


def signed_difference(
    previous: np.ndarray,
    current: np.ndarray,
    config: DipoleConfig,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Return current-previous difference and the aligned current frame.

    Positive values are arrival lobes; negative values are departure lobes.
    """
    if previous.shape != current.shape:
        raise ValueError("Consecutive frames must have the same dimensions")
    aligned = current
    dx = dy = 0.0
    if config.register_translation:
        dx, dy = _estimate_translation(previous, current)
        shift = float(np.hypot(dx, dy))
        if np.isfinite(shift) and shift <= config.registration_max_shift:
            matrix = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], np.float32)
            aligned = cv2.warpAffine(
                current,
                matrix,
                (current.shape[1], current.shape[0]),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT,
            )
        else:
            dx = dy = 0.0
    raw = aligned.astype(np.float32) - previous.astype(np.float32)
    offset = float(np.median(raw)) if config.normalize_global_brightness else 0.0
    return raw - offset, aligned, dx, dy, offset


def _morphology(mask: np.ndarray, config: DipoleConfig) -> np.ndarray:
    output = mask.astype(np.uint8)
    if config.morphology_open_size > 1:
        kernel = np.ones((config.morphology_open_size,) * 2, np.uint8)
        output = cv2.morphologyEx(output, cv2.MORPH_OPEN, kernel)
    if config.morphology_close_size > 1:
        kernel = np.ones((config.morphology_close_size,) * 2, np.uint8)
        output = cv2.morphologyEx(output, cv2.MORPH_CLOSE, kernel)
    return output


def _component_aspect(points_x: np.ndarray, points_y: np.ndarray) -> float:
    if points_x.size < 3:
        return float("inf")
    points = np.column_stack([points_x, points_y]).astype(np.float32)
    (_, _), (width, height), _ = cv2.minAreaRect(points)
    short = min(width, height)
    return float(max(width, height) / short) if short > 1e-6 else float("inf")


def extract_lobes(
    difference: np.ndarray,
    sign: int,
    config: DipoleConfig,
) -> list[Lobe]:
    magnitude = difference if sign > 0 else -difference
    mask = _morphology(magnitude >= config.diff_threshold, config)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    lobes: list[Lobe] = []
    for component_id in range(1, count):
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        if area < config.min_lobe_area or area > config.max_lobe_area:
            continue
        left = int(stats[component_id, cv2.CC_STAT_LEFT])
        top = int(stats[component_id, cv2.CC_STAT_TOP])
        width = int(stats[component_id, cv2.CC_STAT_WIDTH])
        height = int(stats[component_id, cv2.CC_STAT_HEIGHT])
        label_crop = labels[top:top + height, left:left + width]
        component = label_crop == component_id
        magnitude_crop = magnitude[top:top + height, left:left + width]
        weights = magnitude_crop[component].astype(np.float64)
        mass = float(weights.sum())
        if mass <= 0:
            continue
        local_y, local_x = np.nonzero(component)
        xs = local_x + left
        ys = local_y + top
        x = float(np.dot(xs, weights) / mass)
        y = float(np.dot(ys, weights) / mass)
        contour_list, _ = cv2.findContours(
            component.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contour = max(contour_list, key=cv2.contourArea) if contour_list else None
        if contour is not None:
            contour = contour + np.array([[[left, top]]], dtype=contour.dtype)
        lobes.append(Lobe(
            sign=sign,
            component_id=component_id,
            x=x,
            y=y,
            area=area,
            mass=mass,
            peak=float(weights.max()),
            bbox_x=left,
            bbox_y=top,
            bbox_width=width,
            bbox_height=height,
            aspect_ratio=_component_aspect(xs, ys),
            contour=contour,
        ))
    return lobes


def _ratio_similarity(first: float, second: float) -> float:
    total = float(first + second)
    return float(2.0 * min(first, second) / total) if total > 0 else 0.0


def _shape_similarity(first: Lobe, second: Lobe) -> float:
    if not np.isfinite(first.aspect_ratio) or not np.isfinite(second.aspect_ratio):
        return 0.0
    return float(np.exp(-abs(np.log(max(first.aspect_ratio, 1e-6) / max(second.aspect_ratio, 1e-6)))))


def pair_lobes(
    departures: list[Lobe],
    arrivals: list[Lobe],
    frame_index: int,
    previous_frame_index: int,
    config: DipoleConfig,
    *,
    registration_dx: float = 0.0,
    registration_dy: float = 0.0,
    brightness_offset: float = 0.0,
) -> list[DipoleObservation]:
    if not departures or not arrivals:
        return []
    # A noisy full-resolution frame can contain thousands of tiny components.
    # Retaining the strongest lobes bounds the dense assignment matrix without
    # changing normal high-frame-rate data, where the count is much smaller.
    if config.max_lobes_per_sign > 0:
        departures = sorted(
            departures, key=lambda item: item.mass, reverse=True
        )[:config.max_lobes_per_sign]
        arrivals = sorted(
            arrivals, key=lambda item: item.mass, reverse=True
        )[:config.max_lobes_per_sign]
    weights = np.array([
        config.distance_weight,
        config.area_weight,
        config.mass_weight,
        config.shape_weight,
    ], dtype=float)
    weights /= max(float(weights.sum()), 1e-12)
    invalid = 1e6
    costs = np.full((len(departures), len(arrivals)), invalid, dtype=float)
    details: dict[tuple[int, int], tuple[float, float, float, float, float]] = {}
    for row, departure in enumerate(departures):
        for col, arrival in enumerate(arrivals):
            dx = arrival.x - departure.x
            dy = arrival.y - departure.y
            distance = float(np.hypot(dx, dy))
            if distance < config.min_pair_distance or distance > config.max_pair_distance:
                continue
            area_similarity = _ratio_similarity(departure.area, arrival.area)
            mass_similarity = _ratio_similarity(departure.mass, arrival.mass)
            if area_similarity < config.min_area_similarity:
                continue
            if mass_similarity < config.min_mass_similarity:
                continue
            shape_similarity = _shape_similarity(departure, arrival)
            distance_similarity = max(
                0.0,
                1.0 - (distance - config.min_pair_distance)
                / max(config.max_pair_distance - config.min_pair_distance, 1e-6),
            )
            confidence = float(np.dot(
                weights,
                [distance_similarity, area_similarity, mass_similarity, shape_similarity],
            ))
            costs[row, col] = 1.0 - confidence
            details[(row, col)] = (
                distance, area_similarity, mass_similarity, shape_similarity, confidence
            )
    rows, cols = linear_sum_assignment(costs)
    observations: list[DipoleObservation] = []
    for pair_index, (row, col) in enumerate(zip(rows, cols), start=1):
        if costs[row, col] >= invalid or (row, col) not in details:
            continue
        distance, area_similarity, mass_similarity, shape_similarity, confidence = details[(row, col)]
        if confidence < config.min_pair_confidence:
            continue
        departure = departures[row]
        arrival = arrivals[col]
        direction_x = (arrival.x - departure.x) / distance
        direction_y = (arrival.y - departure.y) / distance
        observations.append(DipoleObservation(
            frame_index=frame_index,
            previous_frame_index=previous_frame_index,
            observation_time=0.5 * (frame_index + previous_frame_index),
            pair_index=pair_index,
            departure=departure,
            arrival=arrival,
            midpoint_x=0.5 * (departure.x + arrival.x),
            midpoint_y=0.5 * (departure.y + arrival.y),
            direction_x=direction_x,
            direction_y=direction_y,
            pair_distance=distance,
            area_similarity=area_similarity,
            mass_similarity=mass_similarity,
            shape_similarity=shape_similarity,
            pair_confidence=confidence,
            registration_dx=registration_dx,
            registration_dy=registration_dy,
            brightness_offset=brightness_offset,
        ))
    if config.observation_merge_distance <= 0 or len(observations) < 2:
        return observations
    retained: list[DipoleObservation] = []
    for observation in sorted(
        observations, key=lambda item: item.pair_confidence, reverse=True
    ):
        duplicate = False
        for existing in retained:
            midpoint_distance = float(np.hypot(
                observation.midpoint_x - existing.midpoint_x,
                observation.midpoint_y - existing.midpoint_y,
            ))
            if midpoint_distance <= config.observation_merge_distance:
                duplicate = True
                break
        if not duplicate:
            retained.append(observation)
    retained.sort(key=lambda item: item.pair_index)
    for pair_index, observation in enumerate(retained, start=1):
        observation.pair_index = pair_index
    return retained


def detect_dipoles(
    previous: np.ndarray,
    current: np.ndarray,
    frame_index: int,
    previous_frame_index: int,
    config: DipoleConfig,
) -> tuple[list[DipoleObservation], np.ndarray, np.ndarray, np.ndarray]:
    difference, aligned, dx, dy, offset = signed_difference(previous, current, config)
    positive_lobes = extract_lobes(difference, +1, config)
    negative_lobes = extract_lobes(difference, -1, config)
    if config.object_is_bright:
        arrivals, departures = positive_lobes, negative_lobes
    else:
        # A dark object makes the old location brighter when it leaves and the
        # new location darker when it arrives.
        departures, arrivals = positive_lobes, negative_lobes
    observations = pair_lobes(
        departures,
        arrivals,
        frame_index,
        previous_frame_index,
        config,
        registration_dx=dx,
        registration_dy=dy,
        brightness_offset=offset,
    )
    return observations, difference, previous, aligned


class TrackLinker:
    def __init__(self, config: DipoleConfig):
        self.config = config
        self.next_id = 1
        self.active: dict[int, list[DipoleObservation]] = {}

    def update(self, observations: list[DipoleObservation], frame_index: int) -> None:
        candidate_ids = [
            track_id for track_id, history in self.active.items()
            if frame_index - history[-1].frame_index <= self.config.max_track_gap + 1
        ]
        if not candidate_ids:
            self._start_tracks(observations)
            return
        if not observations:
            self._prune(frame_index)
            return
        invalid = 1e6
        costs = np.full((len(candidate_ids), len(observations)), invalid, dtype=float)
        for row, track_id in enumerate(candidate_ids):
            history = self.active[track_id]
            last = history[-1]
            frame_gap = max(1, frame_index - last.frame_index)
            if len(history) >= 2:
                prior = history[-2]
                vx = (last.midpoint_x - prior.midpoint_x) / max(
                    last.frame_index - prior.frame_index, 1
                )
                vy = (last.midpoint_y - prior.midpoint_y) / max(
                    last.frame_index - prior.frame_index, 1
                )
                predicted_x = last.midpoint_x + vx * frame_gap
                predicted_y = last.midpoint_y + vy * frame_gap
            else:
                predicted_x = last.midpoint_x
                predicted_y = last.midpoint_y
            max_step = self.config.max_track_step * frame_gap
            for col, observation in enumerate(observations):
                distance = float(np.hypot(
                    observation.midpoint_x - predicted_x,
                    observation.midpoint_y - predicted_y,
                ))
                if distance > max_step:
                    continue
                direction_dot = float(np.clip(
                    last.direction_x * observation.direction_x
                    + last.direction_y * observation.direction_y,
                    -1.0,
                    1.0,
                ))
                direction_cost = 0.5 * (1.0 - direction_dot)
                weight = float(np.clip(self.config.track_direction_weight, 0.0, 1.0))
                costs[row, col] = (
                    (1.0 - weight) * distance / max(max_step, 1e-6)
                    + weight * direction_cost
                )
        rows, cols = linear_sum_assignment(costs)
        matched_observations: set[int] = set()
        for row, col in zip(rows, cols):
            if costs[row, col] >= invalid:
                continue
            track_id = candidate_ids[row]
            history = self.active[track_id]
            last = history[-1]
            frame_gap = max(1, frame_index - last.frame_index)
            observation = observations[col]
            observation.track_id = track_id
            observation.track_velocity_x_px_per_frame = (
                observation.midpoint_x - last.midpoint_x
            ) / frame_gap
            observation.track_velocity_y_px_per_frame = (
                observation.midpoint_y - last.midpoint_y
            ) / frame_gap
            observation.track_speed_px_per_frame = float(np.hypot(
                observation.track_velocity_x_px_per_frame,
                observation.track_velocity_y_px_per_frame,
            ))
            history.append(observation)
            matched_observations.add(col)
        self._start_tracks([
            observation for index, observation in enumerate(observations)
            if index not in matched_observations
        ])
        self._prune(frame_index)

    def _start_tracks(self, observations: list[DipoleObservation]) -> None:
        for observation in observations:
            observation.track_id = self.next_id
            self.active[self.next_id] = [observation]
            self.next_id += 1

    def _prune(self, frame_index: int) -> None:
        expired = [
            track_id for track_id, history in self.active.items()
            if frame_index - history[-1].frame_index > self.config.max_track_gap + 1
        ]
        for track_id in expired:
            self.active.pop(track_id, None)


def render_dipoles(
    image: np.ndarray,
    observations: list[DipoleObservation],
    *,
    draw_track_id: bool = True,
) -> np.ndarray:
    output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for observation in observations:
        departure = observation.departure
        arrival = observation.arrival
        if departure.contour is not None:
            cv2.drawContours(output, [departure.contour], -1, (0, 0, 255), 1, cv2.LINE_AA)
        if arrival.contour is not None:
            cv2.drawContours(output, [arrival.contour], -1, (255, 0, 0), 1, cv2.LINE_AA)
        departure_point = (round(departure.x), round(departure.y))
        arrival_point = (round(arrival.x), round(arrival.y))
        midpoint = (round(observation.midpoint_x), round(observation.midpoint_y))
        cv2.arrowedLine(
            output, departure_point, arrival_point, (0, 255, 255), 1, cv2.LINE_AA, tipLength=0.18
        )
        cv2.circle(output, midpoint, 3, (0, 255, 0), -1, cv2.LINE_AA)
        if draw_track_id and observation.track_id is not None:
            cv2.putText(
                output,
                str(observation.track_id),
                (midpoint[0] + 4, midpoint[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
    return output


def process_sequence(
    frame_paths: list[str | Path],
    config: DipoleConfig,
    *,
    output_folder: str | Path | None = None,
    preview_count: int = 0,
) -> tuple[pd.DataFrame, dict[int, list[DipoleObservation]]]:
    paths = [Path(path) for path in frame_paths]
    if config.frame_lag < 1:
        raise ValueError("frame_lag must be at least 1")
    linker = TrackLinker(config)
    by_frame: dict[int, list[DipoleObservation]] = {}
    records: list[dict[str, Any]] = []
    output = Path(output_folder) if output_folder is not None else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    cache: dict[int, np.ndarray] = {}
    for frame_index in range(config.frame_lag, len(paths)):
        previous_index = frame_index - config.frame_lag
        previous = cache.get(previous_index)
        if previous is None:
            previous = read_gray(paths[previous_index])
        current = read_gray(paths[frame_index])
        cache = {frame_index: current}
        observations, _, _, aligned = detect_dipoles(
            previous,
            current,
            frame_index,
            previous_index,
            config,
        )
        linker.update(observations, frame_index)
        by_frame[frame_index] = observations
        records.extend(observation.as_record() for observation in observations)
        if output is not None and frame_index < config.frame_lag + preview_count:
            preview = render_dipoles(aligned, observations)
            cv2.imwrite(str(output / f"dipole_{frame_index:06d}.jpg"), preview)
    table = pd.DataFrame.from_records(records)
    if output is not None:
        table.to_csv(output / "dipole_tracks.csv", index=False)
        pd.DataFrame([asdict(config)]).to_csv(output / "dipole_config.csv", index=False)
    return table, by_frame
