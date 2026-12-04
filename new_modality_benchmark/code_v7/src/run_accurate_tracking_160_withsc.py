"""Accurate Vectorized Multi-Worm Tracker with Strict Needs-Split Overlap & Median Clean-Up.

Strict Rules:
1. Overlap is ONLY entered when a blob is explicitly needs_split (or area >= 95px) OR when multiple tracks compete for the same single blob.
2. Normal tracks with separate blobs are tracked strictly 1-to-1 via Hungarian assignment.
3. Overlap blobs are subjected to local Median Clean-Up & Otsu split to separate into 2 individual children.
4. Fading tolerance max_missed_frames = 12 (0.8s) allows natural optical pauses (like Track 35 at F396-F407) to stay alive continuously.
"""

from __future__ import annotations

import sys, time, json, math, cv2
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_latest_pipeline" / "02_detection"))
sys.path.insert(0, str(ROOT / "08_latest_pipeline" / "03_linking"))

from detection_library import DetectorConfig, detect_frame
from overlap_mask_match_v70 import MaskBlob, appearance_cost
from seed_local_detection_v70 import detection_to_blob, filter_blobs_in_roi

SOURCE = ROOT / "03_source_data" / "processed_frames"
ROI_DIR = ROOT / "03_source_data" / "manual_roi_15fps_160_with_shortcut"
OUTPUT_DIR = ROOT / "06_new_runs" / "complete_link_15fps_160_withsc"

CONTRAST_FACTOR = 2.0
MAX_STEP_DIST = 35.0
MAX_MISSED_FRAMES = 12  # 0.8s tolerance for single-worm optical fading / micro-pause
OVERLAP_MAX_WAIT_FRAMES = 20
MIN_SEED_AREA = 28.0

# 11/29 round4 B: RECORD_SHAPE=1 (default off) writes the blob shape of every real point. Off: no extra keys/columns.
import os as _os
RECORD_SHAPE = _os.environ.get("RECORD_SHAPE") == "1"
SHAPE_COLS = ["aspect_ratio", "orientation", "blob_source"]
_PLACEHOLDER_SOURCES = ("split", "rescue")


def shape_fields(blob) -> dict:
    """aspect_ratio = sqrt(lmax/lmin) of the binary mask, orientation = major axis angle in [0, pi) (image coords,
    y down, 180-degree periodic). Placeholder blobs (zero axis, split/rescue) and missing blobs give NaN."""
    if blob is None:
        return {"aspect_ratio": np.nan, "orientation": np.nan, "blob_source": ""}
    src = str(getattr(blob, "source", "detector") or "")
    ox, oy = float(blob.orientation_x), float(blob.orientation_y)
    if src in _PLACEHOLDER_SOURCES or math.hypot(ox, oy) <= 1e-9 or not np.isfinite(blob.aspect_ratio):
        return {"aspect_ratio": np.nan, "orientation": np.nan, "blob_source": src}
    th = math.atan2(oy, ox) % math.pi
    if th >= math.pi:
        th = 0.0
    return {"aspect_ratio": float(blob.aspect_ratio), "orientation": th, "blob_source": src}


def enhance_gray(gray: np.ndarray) -> np.ndarray:
    return cv2.multiply(gray, CONTRAST_FACTOR)


def try_local_median_cleanup_split(crop_gray: np.ndarray, x0: int, y0: int) -> list[dict]:
    """Apply median filter cleanup & adaptive thresholding to split a merged clump."""
    if crop_gray is None or not isinstance(crop_gray, np.ndarray) or crop_gray.size == 0:
        return []
    if crop_gray.shape[0] < 5 or crop_gray.shape[1] < 5:
        return []

    # 1. Base foreground mask
    ret, bin_std = cv2.threshold(crop_gray, 18, 255, cv2.THRESH_BINARY)
    if bin_std is None or not isinstance(bin_std, np.ndarray) or bin_std.size == 0:
        return []
    
    fg_mask = bin_std > 0
    if np.count_nonzero(fg_mask) < 25:
        return []

    fg_pixels = crop_gray[fg_mask]
    if len(fg_pixels) < 25:
        return []

    # 2. Otsu thresholding specifically on the foreground clump
    otsu_th, _ = cv2.threshold(fg_pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    split_th = max(20, int(otsu_th))
    ret2, bin_split = cv2.threshold(crop_gray, split_th, 255, cv2.THRESH_BINARY)
    if bin_split is None or bin_split.size == 0:
        return []

    # 3. Median filter cleanup (removes 1px bridges/noise)
    bin_clean = cv2.medianBlur(bin_split, 3)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_clean)

    children = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= 14:  # Valid paramecium lobe
            children.append({
                "x": float(centroids[i][0] + x0),
                "y": float(centroids[i][1] + y0),
                "area": float(area),
                "brightness": float(np.median(crop_gray[labels == i])) if np.any(labels == i) else 120.0,
            })
    return children


WALL_BUFFER_PX = 38.0
WALL_SLIDE_PHYSICAL = False   # 12/01（默认关）：仅当按体长标定真正贴墙且朝墙内撞时才投影到墙切向
WALL_BODY_L = 0.0             # 可选视频体长 L（px）；<=0 时用该虫自身 sqrt(area) 自标定
FLUX_WAIT_DAMP = 1.0          # 12/02（默认 1.0 = 关）：合并块内等待外推时的无量纲速度衰减系数 (<1 防止等待 10 帧飞离合并块)


_WALL_CONTOUR_CACHE: dict = {}


def _wall_contour_index(contours_list):
    key = tuple(
        (id(c), len(c), float(c[0][0]), float(c[0][1]), float(c[-1][0]), float(c[-1][1]))
        for c in contours_list if len(c) >= 10
    )
    cached = _WALL_CONTOUR_CACHE.get(key)
    if cached is not None:
        return cached
    from scipy.spatial import cKDTree
    pts_all, tx_all, ty_all = [], [], []
    for c_pts in contours_list:
        n = len(c_pts)
        if n < 10:
            continue
        pts = np.asarray(c_pts, dtype=np.float64)
        idx = np.arange(n)
        nxt = pts[(idx + 10) % n]
        prv = pts[(idx - 10) % n]
        diff = nxt - prv
        mag = np.hypot(diff[:, 0], diff[:, 1])
        utx = np.where(mag > 1e-4, diff[:, 0] / np.where(mag > 1e-4, mag, 1.0), 1.0)
        uty = np.where(mag > 1e-4, diff[:, 1] / np.where(mag > 1e-4, mag, 1.0), 0.0)
        pts_all.append(pts)
        tx_all.append(utx)
        ty_all.append(uty)
    if not pts_all:
        res = None
    else:
        pts_cat = np.vstack(pts_all)
        res = (cKDTree(pts_cat), np.concatenate(tx_all), np.concatenate(ty_all))
    if len(_WALL_CONTOUR_CACHE) > 8:
        _WALL_CONTOUR_CACHE.clear()
    _WALL_CONTOUR_CACHE[key] = res
    return res


def get_wall_tangent_and_distance(x: float, y: float, wall_dt: np.ndarray, contours_data) -> tuple[float, float, float]:
    """Get distance to wall and wall tangent unit vector at (x, y) across multiple wall contours (inner + outer)."""
    px = int(np.clip(round(x), 0, wall_dt.shape[1] - 1))
    py = int(np.clip(round(y), 0, wall_dt.shape[0] - 1))
    d = float(wall_dt[py, px])

    if isinstance(contours_data, list):
        contours_list = contours_data
    elif isinstance(contours_data, np.ndarray):
        contours_list = [contours_data]
    else:
        return d, 1.0, 0.0

    idx = _wall_contour_index(contours_list)
    if idx is None:
        return d, 1.0, 0.0
    tree, utx, uty = idx
    _, mi = tree.query((x, y))
    return d, float(utx[mi]), float(uty[mi])


def local_dynamic_rescue(raw_crop: np.ndarray, x0: int, y0: int) -> list[MaskBlob]:
    """Dynamic SNR thresholding based on local patch statistics without rigid high threshold."""
    if raw_crop is None or raw_crop.size == 0 or raw_crop.shape[0] < 5 or raw_crop.shape[1] < 5:
        return []
    bg_med = float(np.median(raw_crop))
    bg_std = float(np.std(raw_crop))
    # 动态门槛 (Dynamic Threshold): 纯净基于信噪比，最低门槛降为 2.0 (背景为 0 时灵敏抓取 3~5 灰度真身)
    th = max(2.0, bg_med + 2.5 * max(0.5, bg_std))
    ret, bin_img = cv2.threshold(raw_crop, int(round(th)), 255, cv2.THRESH_BINARY)
    if bin_img is None or bin_img.size == 0:
        return []
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_img)
    cands = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= 8:  # Valid paramecium sub-blob
            gx = float(centroids[i][0] + x0)
            gy = float(centroids[i][1] + y0)
            bright = float(np.mean(raw_crop[labels == i]))
            cands.append(MaskBlob(
                x=gx, y=gy, area=area, brightness=bright,
                orientation_x=0.0, orientation_y=0.0, aspect_ratio=2.0,
                needs_split=False, x0=int(gx - 5), y0=int(gy - 5),
                mask=np.ones((10, 10), dtype=np.uint8)
            ))
    return cands


SEARCH_BASE = 16.0   # 11/25：一帧标准搜索半径（原来写死 16.0）

class AccurateTrack:
    def __init__(self, track_id: int, start_frame: int, blob: MaskBlob, stage: str = "seed"):
        self.track_id = track_id
        self.points: list[dict] = []
        self.last_blob = blob
        self.last_real_x = blob.x
        self.last_real_y = blob.y
        self.last_real_frame = start_frame
        self.private_x = blob.x
        self.private_y = blob.y
        self.vx = 0.0
        self.vy = 0.0
        self.missed = 0
        self.is_active = True
        
        # Pre-collision & prior velocity snapshot for unpolluted swap comparison
        self.prev_vx = 0.0
        self.prev_vy = 0.0
        self.prev_real_x = blob.x
        self.prev_real_y = blob.y
        self.prev_real_frame = start_frame
        
        # Overlap state
        self.in_overlap = False
        self.overlap_frames = 0
        self.overlap_partner_id: int | None = None

        # Robust pre-collision velocity history (rolling window of recent physical velocities)
        self.velocity_history: list[tuple[float, float]] = []
        
        self.add_point(start_frame, blob.x, blob.y, blob.area, blob.brightness, stage, cost=0.0, blob=blob)

    def get_stable_velocity(self) -> tuple[float, float]:
        """Compute robust pre-collision stable velocity using median over recent physical detections."""
        if len(self.velocity_history) >= 3:
            vxs = [v[0] for v in self.velocity_history[-6:]]
            vys = [v[1] for v in self.velocity_history[-6:]]
            return float(np.median(vxs)), float(np.median(vys))
        return self.vx, self.vy

    def add_point(
        self,
        frame: int,
        x: float,
        y: float,
        area: float,
        brightness: float,
        stage: str,
        cost: float = 0.0,
        blob: MaskBlob | None = None,
    ):
        dt = max(1, frame - self.last_real_frame)
        inst_vx = (x - self.last_real_x) / float(dt)
        inst_vy = (y - self.last_real_y) / float(dt)

        if dt <= 2 and stage in ("hungarian_match", "dynamic_snr_rescue"):
            self.velocity_history.append((inst_vx, inst_vy))
            if len(self.velocity_history) > 10:
                self.velocity_history.pop(0)
        
        if len(self.points) > 1:
            self.vx = 0.70 * self.vx + 0.30 * inst_vx
            self.vy = 0.70 * self.vy + 0.30 * inst_vy
        else:
            self.vx = inst_vx
            self.vy = inst_vy

        self.last_real_x = x
        self.last_real_y = y
        self.last_real_frame = frame
        self.private_x = x
        self.private_y = y
        if blob is not None:
            self.last_blob = blob
        self.missed = 0
        self.in_overlap = False
        self.overlap_frames = 0
        self.points.append({
            "frame": frame,
            "track_id": self.track_id,
            "x": x,
            "y": y,
            "local_detection_area": area,
            "local_detection_median_intensity": brightness,
            "match_stage": stage,
            "match_cost": cost,
            "point_type": "local_detection",
        })
        if RECORD_SHAPE:
            self.points[-1].update(shape_fields(blob))

    def _extrapolate_pos(self, gap_frames: int, wall_dt: np.ndarray, wall_dist: float, unit_tx: float, unit_ty: float) -> tuple[float, float]:
        eff_gap = float(gap_frames)
        if FLUX_WAIT_DAMP < 1.0 and getattr(self, "_flux_wait", False) and gap_frames > 1:
            eff_gap = (1.0 - (FLUX_WAIT_DAMP ** gap_frames)) / (1.0 - FLUX_WAIT_DAMP)
        if not WALL_SLIDE_PHYSICAL:
            if wall_dist <= WALL_BUFFER_PX:
                v_tan = self.vx * unit_tx + self.vy * unit_ty
                return self.last_real_x + (v_tan * unit_tx) * eff_gap, self.last_real_y + (v_tan * unit_ty) * eff_gap
            return self.last_real_x + self.vx * eff_gap, self.last_real_y + self.vy * eff_gap
        x_free = self.last_real_x + self.vx * eff_gap
        y_free = self.last_real_y + self.vy * eff_gap
        h, w = wall_dt.shape
        ix, iy = int(round(x_free)), int(round(y_free))
        d_free = float(wall_dt[iy, ix]) if (0 <= ix < w and 0 <= iy < h) else 0.0
        L_body = WALL_BODY_L if WALL_BODY_L > 0.0 else math.sqrt(max(float(getattr(self.last_blob, "area", 36.0) or 36.0), 1.0))
        if d_free < wall_dist and d_free <= L_body:
            v_tan = self.vx * unit_tx + self.vy * unit_ty
            return self.last_real_x + (v_tan * unit_tx) * eff_gap, self.last_real_y + (v_tan * unit_ty) * eff_gap
        return x_free, y_free

    def get_predicted_center_and_range(self, wall_dt: np.ndarray, contour_pts: np.ndarray) -> tuple[float, float, float]:
        """Determine search start point according to velocity (projected to wall if in wall zone), search range by disappeared seconds."""
        gap_frames = self.missed + 1
        gap_seconds = gap_frames / 15.0

        # 检查是否在贴墙区域 (Wall Zone)
        wall_dist, unit_tx, unit_ty = get_wall_tangent_and_distance(self.last_real_x, self.last_real_y, wall_dt, contour_pts)
        pred_x, pred_y = self._extrapolate_pos(gap_frames, wall_dt, wall_dist, unit_tx, unit_ty)

        # 一帧非重叠标准搜查窗口严格设为 16.0 px，丢失帧线性微幅外扩
        # 11/25：基础半径可调（SEARCH_BASE，默认 16.0 = 原行为；tracker_core 按 TrackerConfig.search_base_radius 设置）
        if self.missed == 0:
            search_radius = SEARCH_BASE
        else:
            if wall_dist <= WALL_BUFFER_PX:
                search_radius = SEARCH_BASE + 40.0 * (self.missed / 15.0)
            else:
                search_radius = SEARCH_BASE + 35.0 * (self.missed / 15.0)

        return pred_x, pred_y, search_radius

    def hold_or_extrapolate_step(self, frame: int, wall_dt: np.ndarray, contour_pts: np.ndarray, stage: str = "optical_fading_hold"):
        gap_frames = self.missed + 1
        wall_dist, unit_tx, unit_ty = get_wall_tangent_and_distance(self.last_real_x, self.last_real_y, wall_dt, contour_pts)
        nx, ny = self._extrapolate_pos(gap_frames, wall_dt, wall_dist, unit_tx, unit_ty)

        area = self.last_blob.area if self.last_blob else 35.0
        bright = self.last_blob.brightness if self.last_blob else 120.0
        
        self.private_x = nx
        self.private_y = ny
        self.missed += 1
        self.points.append({
            "frame": frame,
            "track_id": self.track_id,
            "x": nx,
            "y": ny,
            "local_detection_area": area,
            "local_detection_median_intensity": bright,
            "match_stage": stage,
            "match_cost": 0.0,
            "point_type": "extrapolated",
        })


def evaluate_and_apply_velocity_swap(t1: AccurateTrack, t2: AccurateTrack, f_idx: int) -> bool:
    """Evaluate pairwise momentum consistency for two interacting tracks using robust pre-collision stable velocities."""
    if len(t1.points) < 2 or len(t2.points) < 2:
        return False
    if t1.points[-1]["frame"] != f_idx or t2.points[-1]["frame"] != f_idx:
        return False
    if t1.points[-1]["point_type"] != "local_detection" or t2.points[-1]["point_type"] != "local_detection":
        return False

    p1_curr = t1.points[-1]
    p2_curr = t2.points[-1]
    if math.hypot(p1_curr["x"] - p2_curr["x"], p1_curr["y"] - p2_curr["y"]) > 45.0:
        return False

    dt1 = max(1, f_idx - t1.prev_real_frame)
    dt2 = max(1, f_idx - t2.prev_real_frame)

    v1_curr = ((p1_curr["x"] - t1.prev_real_x) / dt1, (p1_curr["y"] - t1.prev_real_y) / dt1)
    v2_curr = ((p2_curr["x"] - t2.prev_real_x) / dt2, (p2_curr["y"] - t2.prev_real_y) / dt2)

    v1_base_x, v1_base_y = t1.get_stable_velocity()
    v2_base_x, v2_base_y = t2.get_stable_velocity()

    err1_direct = (v1_curr[0] - v1_base_x)**2 + (v1_curr[1] - v1_base_y)**2
    err2_direct = (v2_curr[0] - v2_base_x)**2 + (v2_curr[1] - v2_base_y)**2
    total_err_direct = err1_direct + err2_direct

    v1_swapped = ((p2_curr["x"] - t1.prev_real_x) / dt1, (p2_curr["y"] - t1.prev_real_y) / dt1)
    v2_swapped = ((p1_curr["x"] - t2.prev_real_x) / dt2, (p1_curr["y"] - t2.prev_real_y) / dt2)

    err1_swapped = (v1_swapped[0] - v1_base_x)**2 + (v1_swapped[1] - v1_base_y)**2
    err2_swapped = (v2_swapped[0] - v2_base_x)**2 + (v2_swapped[1] - v2_base_y)**2
    total_err_swapped = err1_swapped + err2_swapped

    # If swapping yields a significant improvement (> 35.0 in squared error)
    if total_err_swapped + 35.0 < total_err_direct:
        # Swap the coordinate points between the two tracks
        t1.points[-1] = p2_curr
        t2.points[-1] = p1_curr

        # Fix: write correct track_id into each point AFTER assignment
        t1.points[-1]["track_id"] = t1.track_id
        t2.points[-1]["track_id"] = t2.track_id

        t1.last_real_x, t1.last_real_y = t1.points[-1]["x"], t1.points[-1]["y"]
        t2.last_real_x, t2.last_real_y = t2.points[-1]["x"], t2.points[-1]["y"]

        t1.private_x, t1.private_y = t1.points[-1]["x"], t1.points[-1]["y"]
        t2.private_x, t2.private_y = t2.points[-1]["x"], t2.points[-1]["y"]

        t1.vx = 0.70 * v1_base_x + 0.30 * v1_swapped[0]
        t1.vy = 0.70 * v1_base_y + 0.30 * v1_swapped[1]

        t2.vx = 0.70 * v2_base_x + 0.30 * v2_swapped[0]
        t2.vy = 0.70 * v2_base_y + 0.30 * v2_swapped[1]

        # Swap velocity_history to keep stable baseline consistent with new track identity
        t1.velocity_history, t2.velocity_history = t2.velocity_history, t1.velocity_history

        # Fix: swap last_blob so morphology (area/brightness) follows the physical body
        t1.last_blob, t2.last_blob = t2.last_blob, t1.last_blob
        return True
    return False


def check_backward_overlap_swap(
    new_t: AccurateTrack,
    active_tracks: dict[int, AccurateTrack],
    f_idx: int,
    swapped_this_frame: set[int],
) -> bool:
    """When a track is freshly born or moving, trace backward up to 8 frames.
    If its backward momentum overlaps with an active track at a collision point, test velocity swap."""
    if len(new_t.points) < 2:
        return False
    
    p0 = new_t.points[0]
    p1 = new_t.points[1]
    dt = max(1, p1["frame"] - p0["frame"])
    v_init_x = (p1["x"] - p0["x"]) / dt
    v_init_y = (p1["y"] - p0["y"]) / dt
    
    start_frame = p0["frame"]
    for k in range(1, 9):
        back_f = start_frame - k
        if back_f < 0:
            break
        back_x = p0["x"] - v_init_x * k
        back_y = p0["y"] - v_init_y * k
        
        for t_other in active_tracks.values():
            if t_other.track_id == new_t.track_id:
                continue
            if t_other.track_id in swapped_this_frame or new_t.track_id in swapped_this_frame:
                continue
            for pt in t_other.points:
                if pt["frame"] == back_f and pt["point_type"] == "local_detection":
                    d_back = math.hypot(pt["x"] - back_x, pt["y"] - back_y)
                    if d_back <= 35.0:
                        did_swap = evaluate_and_apply_velocity_swap(t_other, new_t, f_idx)
                        if did_swap:
                            swapped_this_frame.add(t_other.track_id)
                            swapped_this_frame.add(new_t.track_id)
                            return True
    return False


def run_accurate_tracking():
    roi = cv2.imread(str(ROI_DIR / "roi_mask.png"), cv2.IMREAD_GRAYSCALE)
    wall = cv2.imread(str(ROI_DIR / "wall_mask.png"), cv2.IMREAD_GRAYSCALE)
    wall_dt = cv2.distanceTransform(1 - (wall == 255).astype(np.uint8), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours((roi > 0).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    contour_pts = [c[:, 0, :].astype(np.float64) for c in contours if len(c) > 50]
    print(f"Loaded {len(contour_pts)} channel wall contours (Inner + Outer boundaries).")

    config_path = ROOT / "08_latest_pipeline" / "02_detection" / "detection_ui_config.json"
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = DetectorConfig(**saved["detector"])

    frames = sorted(
        list(SOURCE.glob("*.jpg")),
        key=lambda p: int(p.stem.replace("160_degrees_WithSC", "")),
    )
    total_frames = len(frames)
    print(f"Accurate Tracking starting for {total_frames} frames...", flush=True)

    active_tracks: dict[int, AccurateTrack] = {}
    finished_tracks: list[AccurateTrack] = []
    next_track_id = 0

    t0 = time.time()

    for f_idx, f_path in enumerate(frames):
        for t in active_tracks.values():
            t.prev_vx = t.vx
            t.prev_vy = t.vy
            t.prev_real_x = t.last_real_x
            t.prev_real_y = t.last_real_y
            t.prev_real_frame = t.last_real_frame

        raw = cv2.imread(str(f_path), cv2.IMREAD_GRAYSCALE)
        enh = enhance_gray(raw)

        # 1. Full-frame batch detection
        det_res = detect_frame(enh, cfg)
        blobs = [detection_to_blob(d) for d in det_res.detections]
        valid_blobs = filter_blobs_in_roi(blobs, roi, wall)

        # 2. Check for blobs that need split
        split_candidates = [b for b in valid_blobs if getattr(b, "needs_split", False) or b.area >= 95.0]
        normal_blobs = [b for b in valid_blobs if b not in split_candidates]

        # For any needs_split blob, attempt median clean-up split immediately
        expanded_blobs = []
        frame_height, frame_width = enh.shape[:2]
        for b in split_candidates:
            pad = 40
            x0, x1 = max(0, int(b.x - pad)), min(frame_width, int(b.x + pad))
            y0, y1 = max(0, int(b.y - pad)), min(frame_height, int(b.y + pad))
            crop = enh[y0:y1, x0:x1]
            children = try_local_median_cleanup_split(crop, x0, y0)
            if len(children) >= 2:
                for ch in children:
                    expanded_blobs.append(MaskBlob(
                        x=float(ch["x"]),
                        y=float(ch["y"]),
                        area=int(ch["area"]),
                        brightness=float(ch["brightness"]),
                        orientation_x=0.0,
                        orientation_y=0.0,
                        aspect_ratio=2.0,
                        needs_split=False,
                        x0=int(ch["x"] - 5),
                        y0=int(ch["y"] - 5),
                        mask=np.ones((10, 10), dtype=np.uint8),
                    ))
            else:
                expanded_blobs.append(b)

        all_candidate_blobs = normal_blobs + expanded_blobs
        live_list = list(active_tracks.values())

        assigned_blobs = set()
        matched_track_ids = set()

        # 3. Standard 1-to-1 Hungarian matching
        if live_list and all_candidate_blobs:
            cost_mat = np.ones((len(live_list), len(all_candidate_blobs)), dtype=float) * 999.0
            for r_idx, t in enumerate(live_list):
                # 按照贴墙投影/速度判定搜索起点，按照消失秒数计算 Search Range
                pred_x, pred_y, search_radius = t.get_predicted_center_and_range(wall_dt, contour_pts)
                for c_idx, b in enumerate(all_candidate_blobs):
                    dist_to_pred = math.hypot(b.x - pred_x, b.y - pred_y)
                    if dist_to_pred <= search_radius:
                        dist_norm = dist_to_pred / max(1.0, search_radius)

                        area_ratio = min(t.last_blob.area, b.area) / max(t.last_blob.area, b.area, 1)
                        if dist_to_pred <= 10.0:
                            area_cost = min(0.35, 1.0 - math.sqrt(area_ratio))
                        else:
                            area_cost = 1.0 - math.sqrt(area_ratio)

                        bright_ratio = min(t.last_blob.brightness, b.brightness) / max(t.last_blob.brightness, b.brightness, 1.0)
                        bright_cost = 1.0 - bright_ratio

                        total_c = 0.55 * dist_norm + 0.25 * area_cost + 0.20 * bright_cost
                        if total_c < 0.70:
                            cost_mat[r_idx, c_idx] = total_c

            row_ind, col_ind = linear_sum_assignment(cost_mat)
            for r, c in zip(row_ind, col_ind):
                if cost_mat[r, c] < 0.70:
                    t = live_list[r]
                    b = all_candidate_blobs[c]
                    t.add_point(f_idx, b.x, b.y, b.area, b.brightness, "hungarian_match", cost_mat[r, c], blob=b)
                    matched_track_ids.add(t.track_id)
                    assigned_blobs.add(c)

        # 4. Handle unmatched tracks with Dynamic SNR Rescue (No hard threshold)
        to_retire = []
        claimed_rescue_coords = []

        # Build exclusion list from Hungarian-assigned blob positions (Step 3)
        hungarian_assigned_coords = []
        for c_idx in assigned_blobs:
            b = all_candidate_blobs[c_idx]
            hungarian_assigned_coords.append((b.x, b.y))

        for t in live_list:
            if t.track_id not in matched_track_ids:
                pred_x, pred_y, search_radius = t.get_predicted_center_and_range(wall_dt, contour_pts)
                pad = 40
                x0, x1 = max(0, int(pred_x - pad)), min(6048, int(pred_x + pad))
                y0, y1 = max(0, int(pred_y - pad)), min(4032, int(pred_y + pad))
                local_cands = local_dynamic_rescue(raw[y0:y1, x0:x1], x0, y0)

                # Exclude blobs already claimed by Hungarian match OR by another rescue track
                all_claimed = hungarian_assigned_coords + claimed_rescue_coords
                avail_cands = [c for c in local_cands if not any(math.hypot(c.x - cx, c.y - cy) < 10.0 for cx, cy in all_claimed)]

                # Channel transverse guard: prevent jumping across parallel channel divider walls (perp distance > 16.0 px)
                t_speed = math.hypot(t.vx, t.vy)
                if t_speed >= 3.0:
                    avail_cands = [c for c in avail_cands if abs((c.x - pred_x) * (t.vy / t_speed) - (c.y - pred_y) * (t.vx / t_speed)) <= 16.0]

                rescued = False
                if avail_cands:
                    best_c = min(avail_cands, key=lambda c: math.hypot(c.x - pred_x, c.y - pred_y))
                    d = math.hypot(best_c.x - pred_x, best_c.y - pred_y)
                    if d <= search_radius:
                        t.add_point(f_idx, best_c.x, best_c.y, best_c.area, best_c.brightness, "dynamic_snr_rescue", cost=d/search_radius, blob=best_c)
                        matched_track_ids.add(t.track_id)
                        claimed_rescue_coords.append((best_c.x, best_c.y))
                        rescued = True
                        for c_idx, gb in enumerate(all_candidate_blobs):
                            if math.hypot(gb.x - best_c.x, gb.y - best_c.y) <= 25.0:
                                assigned_blobs.add(c_idx)

                if not rescued:
                    if t.missed < MAX_MISSED_FRAMES:
                        t.hold_or_extrapolate_step(f_idx, wall_dt, contour_pts, "optical_fading_hold")
                    else:
                        to_retire.append(t.track_id)

        for tid in to_retire:
            t = active_tracks.pop(tid)
            t.is_active = False
            finished_tracks.append(t)

        # 4.5. Post-Linking Velocity Swap (Forward Pass pairwise evaluation)
        # Chain-swap protection: a track that already swapped this frame is locked
        active_list = list(active_tracks.values())
        swapped_this_frame = set()
        for i in range(len(active_list)):
            if active_list[i].track_id in swapped_this_frame:
                continue
            for j in range(i + 1, len(active_list)):
                if active_list[j].track_id in swapped_this_frame:
                    continue
                did_swap = evaluate_and_apply_velocity_swap(active_list[i], active_list[j], f_idx)
                if did_swap:
                    swapped_this_frame.add(active_list[i].track_id)
                    swapped_this_frame.add(active_list[j].track_id)
                    break  # track i is locked, move to next i

        # 4.6. Backward Overlap Velocity Swap (Check for tracks with newly established momentum)
        for t in active_list:
            if len(t.points) == 2 and t.track_id not in swapped_this_frame:
                check_backward_overlap_swap(t, active_tracks, f_idx, swapped_this_frame)

        # 5. Spawn new tracks for free unassigned blobs
        for c_idx, b in enumerate(all_candidate_blobs):
            if c_idx not in assigned_blobs and b.area >= MIN_SEED_AREA:
                is_isolated = True
                for t in active_tracks.values():
                    d = math.hypot(b.x - t.private_x, b.y - t.private_y)
                    if d < MAX_STEP_DIST:
                        is_isolated = False
                        break

                if is_isolated:
                    new_t = AccurateTrack(next_track_id, f_idx, b, stage="new_free_seed")
                    active_tracks[next_track_id] = new_t
                    next_track_id += 1

        if f_idx % 100 == 0 or f_idx == total_frames - 1:
            fps = (f_idx + 1) / max(0.01, time.time() - t0)
            print(f"Frame {f_idx:4d}/{total_frames} | Active: {len(active_tracks):3d} | Total Tracks: {next_track_id:4d} | Speed: {fps:.1f} fps", flush=True)

    for t in active_tracks.values():
        t.is_active = False
        finished_tracks.append(t)

    print(f"\nFinished online tracking in {time.time() - t0:.1f}s. Total tracks generated: {len(finished_tracks)}", flush=True)

    # Export online tracking points and stats
    all_pts = []
    stats = []
    for t in finished_tracks:
        if len(t.points) >= 3:
            all_pts.extend(t.points)
            f_s = t.points[0]["frame"]
            f_e = t.points[-1]["frame"]
            dur = f_e - f_s + 1
            stats.append({
                "track_id": t.track_id,
                "points": len(t.points),
                "start_frame": f_s,
                "end_frame": f_e,
                "duration_frames": dur,
                "coverage_pct": round(dur / float(total_frames) * 100.0, 1),
            })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_all_pts = pd.DataFrame(all_pts).sort_values(by=["frame", "track_id"])
    df_all_pts.to_csv(OUTPUT_DIR / "all_track_points.csv", index=False)

    df_stats = pd.DataFrame(stats).sort_values("points", ascending=False)
    df_stats.to_csv(OUTPUT_DIR / "track_statistics.csv", index=False)

    print("=" * 60, flush=True)
    print("=== Accurate Tracking with Strict Needs-Split: Top 15 Tracks ===", flush=True)
    print("=" * 60, flush=True)
    print(df_stats.head(15).to_string(index=False), flush=True)

    return df_all_pts, df_stats


if __name__ == "__main__":
    run_accurate_tracking()
