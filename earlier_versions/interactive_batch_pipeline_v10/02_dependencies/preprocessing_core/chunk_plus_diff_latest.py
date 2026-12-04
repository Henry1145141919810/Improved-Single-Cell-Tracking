from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = PROJECT_ROOT / "03_source_data" / "raw_frames"
OUTPUT_DIR = PROJECT_ROOT / "06_new_runs" / "chunk_plus_diff_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DIFF_CACHE_DIR = OUTPUT_DIR / "_diff_cache"
DIFF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = OUTPUT_DIR / "summary.txt"

# Output naming / frame range
FRAME_COUNT = None
FILENAME_BASE = "NAMEGOESHERE"

# Chunked sampled-background parameters
CHUNK_SIZE = 50
SAMPLE_SIZE = 10
INTENSITY_THRESHOLD = 2
MAX_AVG_BAD_COUNT = 0.1
MAX_P95_BAD_COUNT = 1
MIN_CHUNK_SIZE = 10
RANDOM_SEED = 0

# Fixed gain keeps weak signals visible without the slow percentile stretch.
SIGNAL_GAIN = 10.0

# Return all input frames in deterministic order.
def list_images(folder: Path) -> list[Path]:
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    )


# Load one frame as an 8-bit grayscale numpy array.
def read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("L"), dtype=np.uint8)


# Save one grayscale result frame to disk.
def save_gray(image: np.ndarray, path: Path) -> None:
    Image.fromarray(image, mode="L").save(path, quality=95)


# Sample frames across a chunk so the whole time span is represented.
def stratified_random_indices(start: int, end: int, n: int, rng: np.random.Generator) -> np.ndarray:
    length = end - start
    n = min(n, length)
    if n <= 0:
        return np.array([], dtype=int)
    edges = np.linspace(start, end, n + 1).astype(int)
    indices: list[int] = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            indices.append(a)
        else:
            indices.append(int(rng.integers(a, b)))
    return np.array(sorted(set(indices)), dtype=int)


# Build a sampled-median background and decide whether this chunk is stable enough to keep.
def estimate_background_and_stability(
    paths: list[Path], start: int, end: int, rng: np.random.Generator
) -> tuple[np.ndarray, bool]:
    sample_indices = stratified_random_indices(start, end, SAMPLE_SIZE, rng)
    sample_frames = np.stack([read_gray(paths[i]) for i in sample_indices], axis=0)
    background = np.median(sample_frames, axis=0).astype(np.uint8)
    diff = np.abs(sample_frames.astype(np.float32) - background.astype(np.float32))
    bad_counts = np.sum(diff > INTENSITY_THRESHOLD, axis=0)
    avg_bad_count = float(np.mean(bad_counts))
    p95_bad_count = float(np.percentile(bad_counts, 95))
    stable = (avg_bad_count <= MAX_AVG_BAD_COUNT) and (p95_bad_count <= MAX_P95_BAD_COUNT)
    return background, stable


# Yield final stable subchunks with their sampled-median backgrounds.
def iter_final_backgrounds(
    paths: list[Path], start: int, end: int, rng: np.random.Generator
):
    background, stable = estimate_background_and_stability(paths, start, end, rng)
    if stable or (end - start) <= MIN_CHUNK_SIZE:
        yield start, end, background
    else:
        mid = start + (end - start) // 2
        yield from iter_final_backgrounds(paths, start, mid, rng)
        yield from iter_final_backgrounds(paths, mid, end, rng)


# Subtract the current frame from its chunk background and keep only darker foreground signal.
def chunk_subtraction(frame: np.ndarray, background: np.ndarray) -> np.ndarray:
    out = background.astype(np.int16) - frame.astype(np.int16)
    out[out < 0] = 0
    return out.astype(np.uint8)


# Compute plain frame-to-frame darkening signal.
def frame_diff(prev_frame: np.ndarray, curr_frame: np.ndarray) -> np.ndarray:
    out = prev_frame.astype(np.int16) - curr_frame.astype(np.int16)
    out[out < 1] = 0
    return np.clip(out, 0, 255).astype(np.uint8)


# Apply a fast 3x3 median with edge padding before the final fusion.
def median_clip_chunk(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape
    padded = np.pad(frame, 1, mode="edge")
    neighborhood = np.empty((9, height, width), dtype=np.uint8)
    k = 0
    for y in range(3):
        for x in range(3):
            neighborhood[k] = padded[y : y + height, x : x + width]
            k += 1
    neighborhood.partition(4, axis=0)
    return neighborhood[4].copy()


# Apply the same fixed display gain to either signal branch.
def apply_fixed_gain(frame: np.ndarray) -> np.ndarray:
    return np.clip(frame.astype(np.float32) * SIGNAL_GAIN, 0, 255).astype(np.uint8)


# Save every gained diff frame immediately and return its global mean intensity.
def cache_diff_frames(paths: list[Path]) -> float:
    total = 0.0
    pixel_count = 0
    prev_frame: np.ndarray | None = None

    for i, path in enumerate(paths):
        current_frame = read_gray(path)
        cache_path = DIFF_CACHE_DIR / f"{FILENAME_BASE}{i}.jpg"
        if cache_path.exists():
            diff_frame = read_gray(cache_path)
            status = "reused diff"
        elif prev_frame is None:
            diff_frame = np.zeros_like(current_frame, dtype=np.uint8)
            save_gray(diff_frame, cache_path)
            status = "saved diff"
        else:
            diff_frame = apply_fixed_gain(frame_diff(prev_frame, current_frame))
            save_gray(diff_frame, cache_path)
            status = "saved diff"
        total += float(np.sum(diff_frame, dtype=np.float64))
        pixel_count += diff_frame.size
        print(f"{status} {i + 1}/{len(paths)}", flush=True)
        prev_frame = current_frame

    return total / pixel_count


# Measure raw chunk signal for mean-intensity balancing; median is only needed at final output.
def measure_chunk_mean(paths: list[Path]) -> float:
    rng = np.random.default_rng(RANDOM_SEED)
    chunk_sum = 0.0
    pixel_count = 0

    for chunk_start in range(0, len(paths), CHUNK_SIZE):
        chunk_end = min(chunk_start + CHUNK_SIZE, len(paths))
        for start, end, background in iter_final_backgrounds(paths, chunk_start, chunk_end, rng):
            for i in range(start, end):
                current_frame = read_gray(paths[i])
                chunk_frame = apply_fixed_gain(chunk_subtraction(current_frame, background))
                chunk_sum += float(np.sum(chunk_frame, dtype=np.float64))
                pixel_count += chunk_frame.size
                print(f"measured chunk {i + 1}/{len(paths)}", flush=True)

    return chunk_sum / pixel_count


# Rebuild chunk signal and fuse it with the cached diff, saving each final frame immediately.
def save_combined_frames(paths: list[Path], chunk_scale: float) -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    for chunk_start in range(0, len(paths), CHUNK_SIZE):
        chunk_end = min(chunk_start + CHUNK_SIZE, len(paths))
        for start, end, background in iter_final_backgrounds(paths, chunk_start, chunk_end, rng):
            for i in range(start, end):
                current_frame = read_gray(paths[i])
                chunk_frame = apply_fixed_gain(median_clip_chunk(chunk_subtraction(current_frame, background)))
                diff_frame = read_gray(DIFF_CACHE_DIR / f"{FILENAME_BASE}{i}.jpg")
                combined = (chunk_frame.astype(np.float32) * chunk_scale + diff_frame.astype(np.float32)) / 2.0
                save_gray(np.clip(combined, 0, 255).astype(np.uint8), OUTPUT_DIR / f"{FILENAME_BASE}{i}.jpg")
                print(f"saved final {i + 1}/{len(paths)}", flush=True)


# Cache the dynamic branch first, then match the chunk branch to its mean intensity.
def main() -> None:
    paths = list_images(INPUT_DIR)
    if FRAME_COUNT is not None:
        paths = paths[:FRAME_COUNT]
    if len(paths) < 2:
        raise RuntimeError(f"Need at least 2 input images in {INPUT_DIR}")

    mean_diff = cache_diff_frames(paths)
    mean_chunk = measure_chunk_mean(paths)
    chunk_scale = 0.0 if mean_chunk == 0 else mean_diff / mean_chunk
    save_combined_frames(paths, chunk_scale)

    SUMMARY_PATH.write_text(
        "\n".join(
            [
                f"input_dir={INPUT_DIR}",
                f"output_dir={OUTPUT_DIR}",
                f"frame_count={len(paths)}",
                f"chunk_size={CHUNK_SIZE}",
                f"sample_size={SAMPLE_SIZE}",
                f"intensity_threshold={INTENSITY_THRESHOLD}",
                f"max_avg_bad_count={MAX_AVG_BAD_COUNT}",
                f"max_p95_bad_count={MAX_P95_BAD_COUNT}",
                f"min_chunk_size={MIN_CHUNK_SIZE}",
                f"random_seed={RANDOM_SEED}",
                f"signal_gain={SIGNAL_GAIN}",
                "median_filter=fast_numpy_3x3_edge_padded_final_output_only",
                f"mean_diff={mean_diff}",
                f"mean_chunk={mean_chunk}",
                f"chunk_scale=mean_diff/mean_chunk={chunk_scale}",
                "combine=(scaled_gained_median_filtered_chunk + gained_cached_diff) / 2",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
