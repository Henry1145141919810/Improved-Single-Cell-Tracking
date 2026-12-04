"""Shared paths and helpers for the ML-baseline arms (design/06_ML_baseline_plan.md)."""
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT.parent
FRAMES = ROOT / "data/frames/chunk_only"
ROI_MASK = FRAMES / "_roi_cropped/roi_mask.png"
WORK = FINAL / "ml_work"
ENV = FINAL / "ml_env"
REC = ROOT / "design/local_runs/ml"
T2_POINTS = ROOT / "design/local_runs/round3/t2_final_record/all_track_points.csv.gz"
T, H, W = 2067, 647, 5845
GAIN_DIV = 20.0
LUT = np.minimum(255, np.round(np.arange(256) * 255.0 / GAIN_DIV)).astype(np.uint8)


def frame_path(f):
    return FRAMES / f"160_degrees_WithSC{int(f)}.jpg"


def read_gray(f):
    g = cv2.imread(str(frame_path(f)), cv2.IMREAD_GRAYSCALE)
    assert g is not None, f"cannot read frame {f}"
    assert g.shape == (H, W), (f, g.shape)
    return g


def our_points():
    d = pd.read_csv(T2_POINTS)
    return d[d.point_type == "local_detection"].reset_index(drop=True)


def machine_idle():
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq python.exe", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, timeout=20).stdout
        n = sum(1 for line in out.splitlines() if line.startswith('"python.exe"'))
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return {"python_processes": n, "gpu_util_pct": gpu, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    except Exception as e:
        return {"error": repr(e)}


def versions():
    v = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ("numpy", "pandas", "scipy", "cv2", "torch", "torchvision", "ultralytics", "trackastra"):
        try:
            m = __import__(mod)
            v[mod] = getattr(m, "__version__", "?")
        except Exception:
            v[mod] = None
    try:
        import torch
        v["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return v


def write_record(name, points, config, timings, log_lines=(), extra=None):
    d = REC / name
    d.mkdir(parents=True, exist_ok=True)
    if points is not None:
        points.to_csv(d / "all_track_points.csv.gz", index=False)
    (d / "config.json").write_text(json.dumps(config, indent=1, default=str), encoding="utf-8")
    (d / "versions.json").write_text(json.dumps(versions(), indent=1), encoding="utf-8")
    (d / "timings.json").write_text(json.dumps(timings, indent=1, default=str), encoding="utf-8")
    (d / "run_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    for k, v in (extra or {}).items():
        (d / k).write_text(json.dumps(v, indent=1, default=str), encoding="utf-8")
    return d


os.environ.setdefault("TQDM_DISABLE", "1")
