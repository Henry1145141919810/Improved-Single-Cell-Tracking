"""tracker_core with the default config must reproduce the original tracker exactly.

Runs the untouched run_accurate_tracking_160_withsc.run_accurate_tracking (globals
pointed at the test frames, exactly as tracking_launcher does) and
tracker_core.run_tracking + export_tables on the same frames, then compares the
two CSV pairs byte for byte.

Usage: python tests/test_regression.py [n_frames]
"""

from pathlib import Path
import json
import shutil
import sys
import tempfile

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import run_accurate_tracking_160_withsc as legacy  # noqa: E402
from detection_library import DetectorConfig  # noqa: E402
from tracker_core import TrackerConfig, export_tables, run_tracking  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
frames_dir = ROOT / "data" / "frames" / "chunk_only"
roi_dir = frames_dir / "_roi_cropped"
cfg_path = ROOT / "data" / "detection_ui_config.json"

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    src = tmp / "frames"
    src.mkdir()
    for i in range(n):
        name = f"160_degrees_WithSC{i}.jpg"
        (src / name).symlink_to(frames_dir / name)
    runtime = tmp / "runtime"
    (runtime / "08_latest_pipeline" / "02_detection").mkdir(parents=True)
    shutil.copy2(cfg_path, runtime / "08_latest_pipeline" / "02_detection" / "detection_ui_config.json")
    legacy.ROOT, legacy.SOURCE, legacy.ROI_DIR = runtime, src, roi_dir
    legacy.OUTPUT_DIR = tmp / "legacy_out"
    legacy.OUTPUT_DIR.mkdir()
    legacy.run_accurate_tracking()

    roi = cv2.imread(str(roi_dir / "roi_mask.png"), cv2.IMREAD_GRAYSCALE)
    wall = cv2.imread(str(roi_dir / "wall_mask.png"), cv2.IMREAD_GRAYSCALE)
    det = DetectorConfig(**json.loads(cfg_path.read_text())["detector"])
    paths = [src / f"160_degrees_WithSC{i}.jpg" for i in range(n)]
    res = run_tracking(paths, roi, wall, det, TrackerConfig())
    pts, st = export_tables(res["points"], res["total_frames"])
    out = tmp / "core_out"
    out.mkdir()
    pts.to_csv(out / "all_track_points.csv", index=False)
    st.to_csv(out / "track_statistics.csv", index=False)

    for name in ("all_track_points.csv", "track_statistics.csv"):
        a = (legacy.OUTPUT_DIR / name).read_bytes()
        b = (out / name).read_bytes()
        assert a == b, f"{name} differs"
    print(f"PASS: tracker_core default == original tracker on {n} frames "
          f"({len(st)} tracks, {len(pts)} points, byte-identical CSVs)")
