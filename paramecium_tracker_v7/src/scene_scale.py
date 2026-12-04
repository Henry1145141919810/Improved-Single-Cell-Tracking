"""Video-level physical scales estimated from high-confidence observations (one source for every module)."""
import math

import numpy as np
import pandas as pd


def estimate(points: pd.DataFrame, max_cost: float = 0.15) -> dict:
    sure = points[(points.point_type == "local_detection") & (points.match_stage == "mutual_match")
                  & (points.match_cost <= max_cost)]
    if sure.empty:
        nan = float("nan")
        return {"A0": nan, "L": nan, "B0": nan, "v0": nan, "v0_p95": nan, "n_points": 0, "n_steps": 0,
                "max_cost": max_cost}
    area = float(np.median(sure.local_detection_area))
    s = sure.sort_values(["track_id", "frame"])
    g = s.groupby("track_id")
    step = np.hypot(g["x"].diff(), g["y"].diff())[g["frame"].diff() == 1]
    return {
        "A0": area,
        "L": math.sqrt(area),
        "B0": float(np.median(sure.local_detection_median_intensity)),
        "v0": float(np.median(step)) if len(step) else float("nan"),
        "v0_p95": float(np.percentile(step, 95)) if len(step) else float("nan"),
        "n_points": int(len(sure)),
        "n_steps": int(len(step)),
        "max_cost": max_cost,
    }
