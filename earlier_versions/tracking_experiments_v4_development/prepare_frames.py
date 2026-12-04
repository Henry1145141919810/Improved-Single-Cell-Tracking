"""Make processed frames for the experiments with the pipeline's own background subtraction.

Same call the batch runner makes for the full run: process_chunk_only with
roi_only=True and crop_to_roi_bounds=True (chunk 50, samples 12, seed 0), using
the golden reference ROI.  Output: data/frames/chunk_only/160_degrees_WithSC{i}.jpg
and data/frames/chunk_only/_roi_cropped/ (ROI in tracking coordinates).
"""

from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
PKG = ROOT.parent / "interactive_batch_pipeline_v10" / "08_latest_pipeline" / "00_interactive"
sys.path.insert(0, str(PKG))
import pipeline_interface as ui  # noqa: E402  (needs the ipywidgets stub on PYTHONPATH)

raw = Path(sys.argv[1])
count = int(sys.argv[2]) if len(sys.argv) > 2 else 500
out = ROOT / "data" / "frames" / "chunk_only"
if out.exists():
    shutil.rmtree(out)
summary = ui.process_chunk_only(
    raw, out, filename_base="160_degrees_WithSC", frame_count=count,
    chunk_size=50, sample_size=12, intensity_threshold=2, max_avg_bad_count=0.1,
    max_p95_bad_count=1, min_chunk_size=10, random_seed=0,
    roi_dir=ROOT / "data" / "roi", roi_only=True, crop_to_roi_bounds=True,
    progress=lambda d, t: print(f"{d}/{t}", flush=True) if d % 50 == 0 or d == t else None,
)
print({k: summary[k] for k in ("frame_count", "final_subchunks", "roi_bounds_yx")})
