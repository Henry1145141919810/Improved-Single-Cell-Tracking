"""Per-seed reverse tracking (11/18 evening: reverse tracking only from new seeds).

Instead of running the whole tracker on the reversed video, every forward track start (a "new seed") gets its own
backward pass: the SAME prediction (AccurateTrack.get_predicted_center_and_range, wall projection included), the SAME
per-frame candidates (detector + recursive split + ROI + fiber reject + big-blob median split), the SAME dynamic
continuation search and the SAME similarity / gate (mutual_shape_assign with this one track), stepping back one frame at
a time.  Time inside the pass runs forward in tau = seed_frame - frame, so velocities are reversed automatically.

The pass only produces candidate backward tracks; the stop / join rules are unchanged and stay in
reverse_extend.reverse_extend (speed jump, fade, shared run with another track, claimed points, gap, join confirmation).
The walker itself stops early when nothing more can be used downstream:
  - missed > max_gap frames in a row
  - fade_run consecutive matches under the fade gate (anchored on F, same rule as reverse_extend)
  - stop_shared consecutive frames within share_px of another forward track's real point (join or met is decided by then)
  - frame 0, or max_len frames walked
Output: points in FORWARD time (frame = seed_frame - tau), one track per seed (track_id = 10_000_000 + forward id),
including the seed point itself (so reverse_extend finds it with start_px)."""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

import run_accurate_tracking_160_withsc as legacy
from seed_local_detection_v70 import MaskBlob, detection_to_blob, filter_blobs_in_roi
import tracker_core as TC

REAL = "local_detection"


@dataclass
class SeedReverseConfig:
    min_seed_points: int = 3     # same as ReverseConfig.min_seed_points
    init_points: int = 4         # F's first real points used (reversed) to give the backward track its velocity
    max_gap: int = 12
    max_len: int = 400
    share_px: float = 5.0
    stop_shared: int = 6
    fade_ratio: float = 0.6
    fade_floor: float = 6.0
    fade_run: int = 2
    cache_frames: int = 160      # enhanced frames kept in memory
    workers: int = 1             # 11/21: > 1 -> seeds walked in parallel processes (exact, results in seed order)
    no_fade: bool = False        # 11/23 逆向不该"变暗就停"。True = 不因变暗停，门槛和正向一样
                                 # 跟着上一个点滑动（动态续接本来就是这样）；跑到噪点上交给 ghost 剪切。默认关 = 原来的行为


def _blob_from_point(r) -> MaskBlob:
    return MaskBlob(x=float(r.x), y=float(r.y), area=int(r.local_detection_area),
                    brightness=float(r.local_detection_median_intensity), orientation_x=0.0, orientation_y=0.0,
                    aspect_ratio=2.0, needs_split=False, x0=int(r.x) - 3, y0=int(r.y) - 3,
                    mask=np.ones((6, 6), dtype=np.uint8))


class _Frames:
    """Per-frame enhanced image + track-independent candidates, computed once and cached (LRU)."""

    def __init__(self, paths, roi, wall, detector_cfg, cfg, cache):
        self.paths, self.roi, self.wall, self.det, self.cfg, self.cache_n = paths, roi, wall, detector_cfg, cfg, cache
        from recursive_split import RecursiveSplitConfig
        self.rs_cfg = RecursiveSplitConfig(**cfg.recursive_split) if cfg.detector_recursive == "on" else None
        self.cache: OrderedDict = OrderedDict()
        self.fs_key = TC.frame_store_key(cfg, detector_cfg)
        self.fcd = TC.frame_cache_dir(cfg, detector_cfg, roi, wall)

    def get(self, f):
        if f in self.cache:
            self.cache.move_to_end(f)
            return self.cache[f]
        cfg = self.cfg
        if TC.FAST2:   # 11/24: same candidates the online pass computed for this frame (pickled right after creation)
            stored = TC.FRAME_STORE.get((self.fs_key, str(self.paths[f])))
            if stored is not None:
                import pickle as _pk
                raw = cv2.imread(str(self.paths[f]), cv2.IMREAD_GRAYSCALE)
                enh = cv2.multiply(raw, cfg.contrast_factor)
                cands, replaced = _pk.loads(stored)
                item = (enh, cands, replaced)
                self.cache[f] = item
                if len(self.cache) > self.cache_n:
                    self.cache.popitem(last=False)
                return item
        hit = TC.frame_cache_get(self.fcd, self.paths[f]) if self.fcd is not None else None
        if hit is not None:   # 11/28 FRAME_CACHE_DIR: candidates saved by an earlier online pass
            raw = cv2.imread(str(self.paths[f]), cv2.IMREAD_GRAYSCALE)
            enh = cv2.multiply(raw, cfg.contrast_factor)
            cands, replaced, _ = hit
            item = (enh, cands, replaced if cfg.detector_recursive == "on" else [])
            self.cache[f] = item
            if len(self.cache) > self.cache_n:
                self.cache.popitem(last=False)
            return item
        raw = cv2.imread(str(self.paths[f]), cv2.IMREAD_GRAYSCALE)
        enh = cv2.multiply(raw, cfg.contrast_factor)
        det_res = TC.detect_frame(enh, self.det)
        blobs = [TC._tag(detection_to_blob(d), "detector") for d in det_res.detections]
        replaced = []
        if self.rs_cfg is not None:
            blobs = TC._recursive_split_blobs(enh, self.det, self.rs_cfg, blobs, [], f, cfg, replaced)
        valid = filter_blobs_in_roi(blobs, self.roi, self.wall)
        if getattr(cfg, "fiber_reject", False):
            valid = [b for b in valid if not TC._fiber_like(b, raw, cfg)]
        split_c = [b for b in valid if getattr(b, "needs_split", False) or b.area >= cfg.split_area]
        normal = [b for b in valid if b not in split_c]
        if (cfg.merge_split == "canny" and cfg.canny_trigger == "any") or cfg.merge_split == "median_dyn":
            normal, split_c = normal + split_c, []
        H, W = enh.shape[:2]
        expanded = []
        for b in split_c:
            pad = 40
            x0, x1 = max(0, int(b.x - pad)), min(W, int(b.x + pad))
            y0, y1 = max(0, int(b.y - pad)), min(H, int(b.y + pad))
            children = legacy.try_local_median_cleanup_split(enh[y0:y1, x0:x1], x0, y0)
            if len(children) >= 2:
                for ch in children:
                    expanded.append(TC._tag(MaskBlob(
                        x=float(ch["x"]), y=float(ch["y"]), area=int(ch["area"]), brightness=float(ch["brightness"]),
                        orientation_x=0.0, orientation_y=0.0, aspect_ratio=2.0, needs_split=False,
                        x0=int(ch["x"] - 5), y0=int(ch["y"] - 5), mask=np.ones((10, 10), dtype=np.uint8)), "split"))
            else:
                expanded.append(b)
        item = (enh, normal + expanded, replaced)
        self.cache[f] = item
        if len(self.cache) > self.cache_n:
            self.cache.popitem(last=False)
        return item


def _walk(C, k, s, tid):
    """one seed's backward walk (11/24: moved out of seed_reverse_tracks unchanged, so spawn workers can run it)"""
    groups, byf, frames, wall_dt, cpts = C["groups"], C["byf"], C["frames"], C["wall_dt"], C["cpts"]
    scfg, cfg, detector_cfg, roi, wall, paths = C["scfg"], C["cfg"], C["det"], C["roi"], C["wall"], C["paths"]
    legacy.SEARCH_BASE = float(getattr(cfg, "search_base_radius", 16.0))   # 11/25：spawn 子进程里也用配置的半径（默认 16 = 原行为）
    rows, logs = [], []
    g = groups[tid]
    init = g.head(scfg.init_points).iloc[::-1]          # latest first -> tau increasing towards the seed point
    ref_b = float(np.nanmedian(g.head(5).local_detection_median_intensity.to_numpy(dtype=float)))
    fade_gate = max(scfg.fade_floor, scfg.fade_ratio * ref_b) if np.isfinite(ref_b) else scfg.fade_floor
    rid = 10_000_000 + int(tid)
    it = list(init.itertuples(index=False))
    t = legacy.AccurateTrack(rid, s - int(it[0].frame), _blob_from_point(it[0]), stage="hungarian_match")
    for r in it[1:]:
        t.add_point(s - int(r.frame), float(r.x), float(r.y), int(r.local_detection_area),
                    float(r.local_detection_median_intensity), "hungarian_match", 0.0, blob=_blob_from_point(r))
    if cfg.memory_ref or cfg.memory_sim:
        TC._mem_init(t)
        for r in it:
            TC.mem_update(t, TC._tag(_blob_from_point(r), "detector"), cfg)
    n_init = len(t.points)
    dim_run, share_run, share_tid, stop, tau = 0, 0, None, "frame0", 0
    while True:
        tau += 1
        f = s - tau
        if f < 0:
            stop = "frame0"; break
        if tau > scfg.max_len:
            stop = "max_len"; break
        enh, cands, replaced = frames.get(f)
        cands = list(cands)
        if cfg.dynamic_continuation:
            dyn = TC._dynamic_continuation_blobs([t], cands, enh, roi, wall, wall_dt, cpts, detector_cfg, cfg)
            if replaced:
                dyn = [b for b in dyn if not TC._in_components(b, replaced)]
            cands = cands + dyn
        if cfg.merge_split == "median_dyn":
            cands = TC._median_dyn_split(cands, enh, cfg, [], f)
        if cfg.patch_sim != "off":
            TC._PATCH["get"] = lambda tt, _s=s: (frames.get(_s - tt)[0] if 0 <= _s - tt < len(paths) else None)
            TC._PATCH["cur"] = enh
        pairs, _ = TC.mutual_shape_assign([t], cands, wall_dt, cpts, cfg, tau)
        if pairs:
            _, c, cost, stage = pairs[0]
            b = cands[c]
            t.add_point(tau, b.x, b.y, b.area, b.brightness,
                        "hungarian_match" if stage == "mutual_match" and cfg.mutual_velocity_fix else stage,
                        cost, blob=b)
            t.points[-1]["match_stage"] = "reverse_seed"
            if cfg.memory_ref or cfg.memory_sim:
                TC.mem_update(t, b, cfg)
            dim_run = dim_run + 1 if b.brightness < fade_gate else 0
            if dim_run >= scfg.fade_run and not scfg.no_fade:
                stop = "fade"; break
            a = byf.get(f)
            hit = None
            if a is not None:
                d = np.hypot(a[0] - b.x, a[1] - b.y)
                d = np.where(a[2] == tid, np.inf, d)
                i = int(np.argmin(d)) if len(d) else -1
                if i >= 0 and d[i] <= scfg.share_px:
                    hit = int(a[2][i])
            share_run = share_run + 1 if hit is not None and (hit == share_tid or share_run == 0) else (1 if hit is not None else 0)
            share_tid = hit
            if share_run >= scfg.stop_shared:
                stop = "shared"; break
        else:
            if t.missed >= scfg.max_gap:
                stop = "gap"
                break
            t.hold_or_extrapolate_step(tau, wall_dt, cpts)
            share_run = 0
    pts = t.points[n_init - 1:]                       # keep the seed point itself (tau 0)
    for p in pts:
        q = dict(p); q["seed_frame"] = s; q["forward_track_id"] = int(tid)
        rows.append(q)
    logs.append(dict(track_id=int(tid), seed_frame=s, walked=tau - 1, stop=stop,
                     real=sum(1 for p in pts[1:] if p.get("point_type") == REAL)))
    return rows, logs


_CW: dict = {}


def _sr_spawn_init(real, paths, roi, wall, detector_cfg, cfg, scfg, store):
    """11/24 Windows（没有 fork）：每个 spawn 子进程按同样的方式重建 seed_reverse_tracks 里的上下文"""
    if store:
        TC.FRAME_STORE.update(store)
    wall_dt = cv2.distanceTransform(1 - (wall == 255).astype(np.uint8), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours((roi > 0).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    cpts = [c[:, 0, :].astype(np.float64) for c in contours if len(c) > 50]
    byf = {f: (g.x.to_numpy(), g.y.to_numpy(), g.track_id.to_numpy()) for f, g in real.groupby("frame")}
    groups = {tid: g for tid, g in real.groupby("track_id")}
    frames = _Frames(paths, roi, wall, detector_cfg, cfg, scfg.cache_frames)
    _CW.update(groups=groups, byf=byf, frames=frames, wall_dt=wall_dt, cpts=cpts, scfg=scfg, cfg=cfg,
               det=detector_cfg, roi=roi, wall=wall, paths=paths)


def _run_chunk_spawn(chunk):
    return [_walk(_CW, k, s, tid) for k, s, tid in chunk]


_CTX: dict = {}


def _run_chunk(chunk):
    return [_CTX["fn"](k, s, tid) for k, s, tid in chunk]


def seed_reverse_tracks(points: pd.DataFrame, paths, roi, wall, detector_cfg, cfg: "TC.TrackerConfig",
                        scfg: SeedReverseConfig | None = None, log=print):
    """points: forward points (after ghost trim). Returns (tau-space points, per-seed log); tau-space frame = tau,
    column seed_frame gives the mapping frame = seed_frame - tau."""
    scfg = scfg or SeedReverseConfig()
    if getattr(cfg, "det_raw", None):
        from dataclasses import replace as _rp0
        detector_cfg = _rp0(detector_cfg, **cfg.det_raw)
    wall_dt = cv2.distanceTransform(1 - (wall == 255).astype(np.uint8), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours((roi > 0).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    cpts = [c[:, 0, :].astype(np.float64) for c in contours if len(c) > 50]
    real = points[points.point_type == REAL].sort_values(["track_id", "frame"])
    byf = {f: (g.x.to_numpy(), g.y.to_numpy(), g.track_id.to_numpy()) for f, g in real.groupby("frame")}
    frames = _Frames(paths, roi, wall, detector_cfg, cfg, scfg.cache_frames)
    groups = {tid: g for tid, g in real.groupby("track_id")}
    order = sorted((int(g.frame.iloc[0]), tid) for tid, g in groups.items()
                   if len(g) >= scfg.min_seed_points and int(g.frame.iloc[0]) > 0)
    C = dict(groups=groups, byf=byf, frames=frames, wall_dt=wall_dt, cpts=cpts, scfg=scfg, cfg=cfg,
             det=detector_cfg, roi=roi, wall=wall, paths=paths)

    def _walk_one(k, s, tid):
        return _walk(C, k, s, tid)

    rows, logs = [], []
    if scfg.workers > 1 and len(order) > 2 * scfg.workers:
        # 11/21 speed (exact): seeds are independent -> contiguous chunks (start-frame order, so each process keeps its
        # own frame cache warm) in parallel processes; results are merged back in the original seed order
        import multiprocessing as _mp
        n_chunks = scfg.workers * 4
        bounds = np.linspace(0, len(order), n_chunks + 1).astype(int)
        chunks = [[(k, order[k][0], order[k][1]) for k in range(bounds[i], bounds[i + 1])] for i in range(n_chunks)]
        if "fork" in _mp.get_all_start_methods():
            _CTX["fn"] = _walk_one
            with _mp.get_context("fork").Pool(scfg.workers) as pool:
                for i, res in enumerate(pool.imap(_run_chunk, chunks)):
                    for r_, l_ in res:
                        rows += r_; logs += l_
                    log(f"  seed reverse: chunk {i + 1}/{n_chunks}")
            _CTX.pop("fn", None)
        else:   # 11/24 Windows: spawn workers rebuild the same context (_sr_spawn_init); FAST2 candidates are shipped along
            fk = frames.fs_key
            store = {k_: v_ for k_, v_ in TC.FRAME_STORE.items() if k_[0] == fk} if TC.FAST2 else {}
            with _mp.get_context("spawn").Pool(scfg.workers, initializer=_sr_spawn_init,
                                               initargs=(real, paths, roi, wall, detector_cfg, cfg, scfg, store)) as pool:
                for i, res in enumerate(pool.imap(_run_chunk_spawn, chunks)):
                    for r_, l_ in res:
                        rows += r_; logs += l_
                    log(f"  seed reverse: chunk {i + 1}/{n_chunks}")
    else:
        for k, (s, tid) in enumerate(order):
            r_, l_ = _walk_one(k, s, tid)
            rows += r_; logs += l_
            if (k + 1) % 50 == 0:
                log(f"  seed reverse: {k + 1}/{len(order)} seeds")
    return pd.DataFrame(rows), pd.DataFrame(logs)


def tau_to_forward(tp: pd.DataFrame) -> pd.DataFrame:
    p = tp.copy()
    p["frame"] = (p["seed_frame"] - p["frame"]).astype(int)
    return p.sort_values(["track_id", "frame"], kind="mergesort").reset_index(drop=True)
