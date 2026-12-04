"""Configurable copy of run_accurate_tracking_160_withsc.run_accurate_tracking.

The default ``TrackerConfig`` reproduces the original tracker point for point
(checked by tests/test_regression.py).  Two switches exist for the experiments:

* ``rescue_enabled``  False skips step 4's local dynamic SNR rescue (experiment 1).
* ``matcher``         "legacy" = original 1-to-1 Hungarian (default);
                      "mutual" = bidirectional mutual-best matcher (experiment 2,
                      implemented in mutual_matcher.py).

Everything else (detector, split, hold/retire, swaps, seeding) is unchanged.
No globals are mutated; paths and parameters are passed in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Callable

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import merge_freeze as MF  # noqa: E402
from detection_library import DetectorConfig, detect_frame
from overlap_mask_match_v70 import MaskBlob
from seed_local_detection_v70 import detection_to_blob, filter_blobs_in_roi

# The original tracker module is the single source of the per-track mechanics.
import run_accurate_tracking_160_withsc as legacy

# 11/21 speed (exact): get_wall_tangent_and_distance scans every wall-contour point (hypot over ~10^4 points) and is
# called ~3x per track per frame with the same position (prediction in the vote, dynamic continuation, dual-centre
# context, overlap split, hold).  Memoised on (x, y, wall map, contours); results are bit-identical.
_WT_ORIG = legacy.get_wall_tangent_and_distance
_WT_CACHE: dict = {}
_WT_OWNER: list = [None, None]


def _wall_tangent_memo(x, y, wall_dt, contours_data):
    if _WT_OWNER[0] is not wall_dt or _WT_OWNER[1] is not contours_data:
        _WT_CACHE.clear(); _WT_OWNER[0], _WT_OWNER[1] = wall_dt, contours_data
    k = (float(x), float(y))
    r = _WT_CACHE.get(k)
    if r is None:
        if len(_WT_CACHE) > 200000:
            _WT_CACHE.clear()
        r = _WT_CACHE[k] = _WT_ORIG(x, y, wall_dt, contours_data)
    return r


import os as _os
FAST = _os.environ.get("NOFAST") != "1"   # 11/21: exact speed-ups on (set NOFAST=1 to time the old path)
# 11/24 FAST2=1（默认关）：在线阶段把每帧"与轨迹状态无关"的候选（全帧检测+递归拆分+ROI/纤维过滤+大块拆分）原样
# pickle 存下来，种子逆向直接取用，不再重算（profile：逆向 88% 时间在重算这些，每帧平均重算 2.8 次）。结果逐字节不变。
FAST2 = _os.environ.get("FAST2") == "1"
FRAME_STORE: dict = {}
# 11/28 FRAME_CACHE_DIR (off unless set): the same per-frame candidates (cands, replaced, split rows) on disk, shared by
# the online pass and seed reverse across runs. FRAME_CACHE_VERIFY=N recomputes every N-th cached frame and compares.
FRAME_CACHE_DIR = _os.environ.get("FRAME_CACHE_DIR")
FRAME_CACHE_VERIFY = int(_os.environ.get("FRAME_CACHE_VERIFY") or 0)
_CACHE_FIELD_PREFIXES = ("rs_", "fiber", "raw_fiber", "canny", "merge_split", "split_", "detector", "recursive_split",
                         "contrast")


def frame_cache_dir(cfg, detector_cfg, roi, wall):
    """Cache folder for this candidate stage: the key covers the detector config, every tracker field the candidate
    stage can read (the name prefixes above) and the ROI / wall masks, so matching-only changes reuse the cache."""
    if not FRAME_CACHE_DIR or getattr(cfg, "detector_recursive", "off") == "log":   # log mode needs det_res every frame
        return None
    import hashlib
    fields = sorted((k, repr(v)) for k, v in vars(cfg).items() if k.startswith(_CACHE_FIELD_PREFIXES))
    h = hashlib.sha256((repr(fields) + "|" + repr(detector_cfg)).encode())
    h.update(np.ascontiguousarray(roi).tobytes())
    h.update(np.ascontiguousarray(wall).tobytes())
    d = Path(FRAME_CACHE_DIR) / h.hexdigest()[:20]
    d.mkdir(parents=True, exist_ok=True)
    return d


def frame_cache_get(d, f_path):
    import pickle
    p = d / (Path(f_path).name + ".pkl")
    if not p.exists():
        return None
    with open(p, "rb") as fh:
        return pickle.load(fh)


def same_value(a, b) -> bool:
    """Deep equality for cached candidates (pickle bytes can differ for equal objects through shared references)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and a.dtype == b.dtype and bool(np.array_equal(a, b))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_value(a[k], b[k]) for k in a)
    if hasattr(a, "__dict__"):
        return same_value(vars(a), vars(b))
    if isinstance(a, float) and a != a:
        return b != b
    return bool(a == b)


def frame_cache_put(d, f_path, cands, replaced, rows):
    import pickle
    p = d / (Path(f_path).name + ".pkl")
    if p.exists():
        return
    tmp = p.with_name(f"{p.name}.{_os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump((cands, replaced, rows), fh, protocol=pickle.HIGHEST_PROTOCOL)
    try:
        _os.replace(tmp, p)
    except OSError:   # Windows: another run holds the same frame open; its copy has the same content
        tmp.unlink(missing_ok=True)
if FAST:
    legacy.get_wall_tangent_and_distance = _wall_tangent_memo


@dataclass
class TrackerConfig:
    contrast_factor: float = 2.0
    min_seed_area: float = 28.0
    # Online ghost backtrack: when a track's last ghost_min_run real points sit at the dynamic floor
    # (max <= ghost_dark, range <= ghost_flat; same rule as ghost_trim.GhostConfig), cut it back right away
    # to where it first went dark (brightness <= ghost_near), restore its state there, and keep searching
    # from that point; until it gets a fixed-gate match it gets no dynamic-continuation candidates.
    online_ghost: bool = False
    # Task 2: freeze track state inside merged blobs (see merge_freeze.py)
    merge_freeze: bool = False
    merge_split_gmm: bool = False        # task 5: place merged members with a known-count GMM split (method B)
    merge_gmm_share_ratio: float = 0.65  # blob area / sum of refs below this = heavy overlap, keep shared point
    merge_gmm_max_shift: float = 6.0
    merge_rider_max_gap: int = 10 ** 9
    merge_sum_min_growth: float = 0.0       # sum rule also needs blob area >= this x own ref (0 = off)      # rider must have a real detection within this many frames     # GMM centre farther than this from the prediction -> keep prediction
    merge_ratio: float = 1.8
    merge_sum_check: bool = True
    merge_require_rider: bool = True
    merge_min_ref: float = 30.0
    merge_r_growth: float = 4.0
    merge_max_frames: int = 20
    merge_weights: tuple = (0.5, 0.25, 0.25)
    # 11/17 bug fixes inside merge_freeze (only matter when merge_freeze=True; False = 11/16 behaviour):
    merge_dyn_cands: bool = True          # F1 frozen tracks still get dynamic-continuation candidates (at the frozen position)
    merge_reanchor_clip: bool = True      # F2 when a frozen point is clipped into the blob, the frozen trajectory follows it
    merge_r_cap: float = 30.0             # F3 group search radius cap (11/16: 60)
    merge_fit_min_bright: float = 0.5     # F3 a "separated" blob must be >= this x the member's pre-merge brightness (11/16: 0)
    merge_follow_min_area: float = 1.2    # F4 keep following only a blob >= this x the largest member ref (11/16: 0 -> could take a neighbour's blob)
    merge_rider_min_ref: bool = True      # F5 the sum rule also needs the rider's ref area >= merge_min_ref (11/16: any rider, incl. 5-12 px ghosts)
    ghost_min_run: int = 8
    ghost_dark: float = 8.0
    ghost_flat: float = 2.0
    ghost_near: float = 9.0
    max_step_dist: float = 35.0          # seed isolation distance
    max_missed_frames: int = 12
    split_area: float = 95.0
    hungarian_gate: float = 0.70
    rescue_enabled: bool = True
    matcher: str = "legacy"              # "legacy" | "mutual" | "legacy_shape"
    mutual: dict = field(default_factory=dict)   # MutualConfig overrides
    mutual_velocity_fix: bool = False    # True: mutual matches also update velocity_history (exp. 2 did not)
    # 11/17 switch A: a blob wanted (cost < gate) by a track that was matched last frame (missed == 0) is not
    # offered to coasting tracks (missed > 0) at all, so the column ratio test only compares fresh tracks.
    # Fixes the deadlock where a coasting track vetoes the worm's current track (both end up unmatched).
    mutual_fresh_priority: bool = False
    # 11/18 detection-layer recursive split (recursive_split.py). "off" = V4.  "on" = when a raw candidate component
    # is cut into >= 2 pieces (after merge-back) and >= 2 of the pieces pass the detector's OWN filters (each piece is
    # run through detect_frame on its own), the detector blob(s) of that component are replaced by those pieces.
    # "log" = run it on every raw candidate
    # component and write split_log (one row per component: pieces, merge-back, detector blobs and live-track
    # predictions inside) WITHOUT changing the candidates -> tracking output identical to "off".
    detector_recursive: str = "off"
    # 'on' mode, 11/18: a piece that fails the (seed-strict) detector may still enter as a CONTINUATION-ONLY candidate
    # (source "rsplit_dim": never seeds) when it passes the detector's shape filters with the brightness gate lowered
    # to rs_piece_gate and the area gate to rs_piece_min_area.  0 = off (pieces must pass the strict detector).
    rs_piece_gate: float = 0.0
    # 11/18 dual-hypothesis gate (turning worms): a blob is gated / costed against the NEARER of
    # (a) the usual prediction and (b) the track's last real point ("it stopped / slowed / turned").
    # Offline check on W1+W2 real tracks: blobs of turning worms inside 16 px at 2/3/4 frames look-ahead
    # 0.84/0.63/0.43 -> 0.96/0.91/0.86, straight motion unchanged; search area x1.57.
    dual_hypothesis: bool = False
    # 11/18 r2: the raw second center let lost tracks stick to dim noise near their last position (ghost segments
    # W1 213 -> 367).  With dual_memory, a blob may use the second center only if it matches the track's MEMORY
    # appearance (median of its last dual_mem_n real points, not the last blob): brightness >= dual_bright_ratio x
    # memory and area within dual_area_range x memory
    dual_memory: bool = True
    dual_mem_n: int = 5
    dual_bright_ratio: float = 0.7
    dual_area_range: tuple = (0.5, 2.0)
    dual_min_bright: float = 0.0     # 11/18 r3: absolute brightness floor for the second (slow) center
    # 11/18 dual v2: fast hypothesis first (prediction, normal weights); slow hypothesis = last real point
    # with distance weight up / orientation weight down (+ small penalty so fast wins ties).  Slow is evaluated together
    # with fast only in collision context (near a wall or another worm within dual_contact_px); elsewhere only when the
    # fast hypothesis has no candidate under the gate.  When a track's two best candidates come from different
    # hypotheses and are too close for the ratio test, the neighbours decide: a candidate that is another track's own
    # best is left to it; with no neighbour information the fast hypothesis wins.
    # 11/18 frozen memory (similarity with memory from before the anomaly).
    # Memory = median (area, brightness) of the last mem_n RELIABLE points: detector matches whose area is within
    # mem_area_range x memory and brightness >= mem_bright_ratio x memory.  Anything else (dynamic finds, merges, dim
    # frames) does not update it -> frozen during anomalies.  After mem_reanchor consecutive detector matches the memory
    # is re-anchored to them (genuine appearance change, e.g. focus).
    memory_ref: bool = False          # continuation gates (brightness, area) + dual slow-center check use the memory
    memory_sim: bool = False          # pair_terms area/brightness terms compare against the memory, not the last blob
    # 11/18 r2 (videos: memory-anchored BRIGHTNESS dropped out-of-focus worms -- dim but big, b10-16 a50-170): with
    # memory_bright False only the AREA gate (and the slow-center area check) use the memory; brightness slides as before
    memory_bright: bool = True
    mem_n: int = 5
    mem_area_range: tuple = (0.5, 2.0)
    mem_bright_ratio: float = 0.6
    mem_reanchor: int = 5
    dual_v2: bool = False
    # 11/18 young-track search (track 49: a fast worm lost right after its seed -- velocity 0, radius 16): while a track
    # has fewer than newseed_n real points its search radius is at least newseed_radius (matching and continuation)
    # 11/18 evening fiber reject (strict is fine; existing tracks rely on dynamic continuation): a DETECTOR blob that
    # is thin (area / long bbox side < fiber_thick) AND has a sparkly texture (intensity CV in its bbox on the raw frame
    # > fiber_cv) is removed from the detector output -> it cannot seed or be a detector match; dynamic continuation can
    # still re-find it near a live track's prediction.
    fiber_reject: bool = False
    fiber_cv: float = 0.95
    fiber_thick: float = 1.4
    newseed_radius: float = 0.0
    newseed_n: int = 3
    dual_slow_weights: tuple = (0.60, 0.20, 0.15, 0.05, 0.0)
    # 11/19 night (combine patch similarity with the bidirectional vote and the dual centre): image-patch NCC
    # term in the mutual similarity matrix.  Template = 33x33 at the track's last real point (frame last_real_frame),
    # searched in a 41x41 window around the candidate (+-4 px shifts, TM_CCOEFF_NORMED); cost = 1 - max NCC.
    #   "off"      no patch term (default; byte-identical)
    #   "shift"    shift only, every candidate
    #   "slow_rot" shift only for the fast hypothesis; candidates scored under the dual-v2 SLOW hypothesis (last real
    #              point = stop / turn) also get a rotation search +-patch_rot_max
    #   "all_rot"  rotation search for every candidate
    #   "pca"      rotate the candidate by the PCA relative angle when both the template and the candidate are trusted
    #              (elong >= patch_pca_elong and bend <= patch_pca_bend), else shift only
    patch_sim: str = "off"
    patch_weight: float = 0.25
    patch_rot_max: int = 30
    patch_rot_step: int = 5
    patch_pca_elong: float = 2.5
    patch_pca_bend: float = 0.5
    # 11/28 T3 (default off): patch_pca_max scores pca as max(unrotated, aligned); patch_clean_template takes the
    # template from the last real non-pos_split point; patch_neutral > 0 replaces a missing template by this cost
    # instead of dropping the term (dropping renormalises every other weight).
    patch_pca_max: bool = False
    patch_clean_template: bool = False
    patch_neutral: float = 0.0
    # orient_cost > 0: additive orientation term W * w(ar) * g(dtheta), outside the weighted mean, replacing the old
    # orientation weight. w = (ar^2 - 1) / (ar^2 + 1); free zone theta0 = kappa * ar / (ar^2 - 1) * sqrt(frames since
    # the reference) (PCA axis noise law, kappa from the p95 of true matches), doubled in the stop/turn hypothesis;
    # g = (exp(alpha * (dtheta - theta0)) - 1) / (exp(alpha * (pi/2 - theta0)) - 1) above theta0, 0 below.
    orient_cost: float = 0.0
    orient_kappa_deg: float = 40.0
    orient_alpha: float = 3.0
    orient_slow_mult: float = 2.0
    dual_slow_penalty: float = 0.05
    dual_contact_px: float = 30.0
    dual_tie: bool = True
    rs_piece_min_area: int = 15
    rs_min_raw_area: float = 0.0   # 11/24 一个草履虫不容易被切碎: >0 -> raw components smaller than this are never
                                   # recursively split (single dim worms were peeled into 2 halves by brightness); 0 = off
    recursive_split: dict = field(default_factory=dict)   # RecursiveSplitConfig overrides
    # 11/20 new split flow step 3 + track layer (overlap_split.py): "off" = V4.5; "log" = record triggers only;
    # "on" = unsplit oversized component with >= 2 track predictions on it -> GMM position split at the predictions
    overlap_split: str = "off"
    overlap_cfg: dict = field(default_factory=dict)       # OverlapSplitConfig overrides
    raw_fiber_dyn_wmax: float = 0.0  # > 0: inside dynamic continuation the raw fiber rule also needs max width <= this
                                     # (spares slender worms: max width 4 px; fibers 2.8 px)
    raw_fiber_in_dyn: bool = True    # False: the raw fiber rule only filters the detector (no seed / detector match);
                                     # dynamic continuation near a live track may still take the blob (11/18 design)
    det_raw: dict = field(default_factory=dict)           # 11/21 DetectorConfig overrides (raw_fiber_reject, cleanup_fallback, shape_on_raw)
    velocity_swap: str = "on"        # legacy step 4.5 (swap the last points of two close tracks when that fits their
                                     # pre-collision velocities better): "on" (original) | "skip_pos_split" (not when a
                                     # point comes from the overlap split, whose identity is fixed by appearance) | "off"
    velocity_swap_fix: bool = False  # 11/21 bug fix of the legacy swap (see _velocity_swap_fixed): keep each track's own
                                     # velocity history (only the current point changes hands) and leave the current
                                     # frame's velocity out of the pre-collision baseline
    single_retire: int = 0           # 11/21 > 0: a track that loses the overlap split's one-worm decision (single_gain)
                                     # in this many consecutive frames is a duplicate on another track's worm -> retire
                                     # it (holding it lets it drift off and grab a neighbour, full-length 324-338)
    single_retire_shared: int = 0    # 11/21 > 0: retire a one-worm loser at once when its last this-many points were all
                                     # overlap-split children (it has been riding on a shared blob = duplicate); a fresh
                                     # contact (real heavy overlap) just holds
    split_freeze_velocity: bool = False   # 11/21 idea: split children sit ~5 px off the blob centroid (W1 median)
                                     # and jitter 2.4 vs 1.5 px/frame^2 -> they do not update vx/vy or the velocity
                                     # history; through an overlap the track keeps its pre-contact (centroid) velocity
    mhyp: bool = False               # 11/22 multi-hypothesis for lost tracks (a lost track splits into "stay" and
                                     # "keep going"; in an overlap also "ride with the big blob for 1 / 2 / 3 frames");
                                     # the hypotheses run in parallel until a detection decides (see _mh_*)
    mh_ride: tuple = (1, 2, 3)
    mh_host_px: float = 20.0         # host = a matched track whose point is this close to the lost track's prediction
    mh_app_lo: float = 0.4           # a hypothesis only counts a blob whose brightness is within [lo, hi] x the track's
    mh_app_hi: float = 2.5           # recent median (11/21: tracks grabbed much brighter neighbours after a hold)
    mutual_stale_k: int = 0          # 11/22 > 0: a track lost for >= k frames (its search radius has grown, so its
                                     # distance cost looks as small as the real owner's) can no longer veto another
                                     # track's claim in the mutual ratio test (full length 110-115: two long-held tracks
                                     # blocked the owner of the blob for 5 frames -> the owner broke off)
    timeline: bool = False           # 11/22 multi-timeline v1: fork uncertain one-worm / two-worm decisions (see
    tl_k: int = 6                    #   _timeline_frame); frames of real global look-ahead per world
    tl_margin: float = 1.0           #   the flipped world must beat the default by this much
    tl_windows: tuple = ()          # 11/23 测试用：非空时多时间线只在这些 (f0, f1) 帧段里开（相对帧号），其余帧照常
    # 11/23 锁定核验（"两个锁到一块"要有分开的证据才算真，假就回溯到开始的那一帧换成一条虫）。默认关。
    lock_verify: bool = False
    # 11/24 非墙边断点设为回溯条件。一条轨道在离墙 > bk_wall_px 的地方丢了虫（上一帧真实、这一帧不是），
    # 而且最近 bk_k 帧里它参与过重合切分（接触）-> 退回接触开始那一帧，换几种决定重跑到 f+bk_l，用 _tl_score 选最好的世界：
    #   flip = 这一对的一条虫 / 两条虫判断反过来；swap_first / swap_last = 在接触第一帧 / 最后一帧把两个子块交换给对方
    break_backtrack: bool = False
    bk_wall_px: float = 10.0
    # 11/25 单独丢的断点（最近没有参与重合切分）也回溯，只试"换候选"（bk_cand，放宽半径）；默认关
    bk_isolated: bool = False
    # 11/25 正常搜索半径（missed=0 时的半径，丢失后的外扩也以它为基数）；默认 16.0 = 原行为
    search_base_radius: float = 16.0
    # 11/25 [B] B21（默认关）：回溯找致断事件（重合 / 低相似度 cost>bk_event_cost），从新到老试；
    # highly suspicious 最多往前插 bk_hs_bump 位（第 17 轮）。换选择后不走多世界评分：未占用信号强制拿了往下走，
    # 别人的点改 identity。墙边 10 px 仍跳过；bk_isolated 保留。关 = 原 break_backtrack 逐字节不变。
    bk_attach_seed: bool = False
    missed_distance_decay: float = 0.0
    # 11/26 s 快照（默认关）：顺向快速续接。刚断的轨（空走中、速度 >= 3 px/帧）对“本来要播新种子的无主块”
    # 用顺运动方向加长的搜索框：横向 <= 基础半径，向前 <= fast_reacquire_forward × 基础半径，向后 <= 基础半径；
    # 外观代价（距离项为 0）<= bk_event_cost；块只有这一条断轨够得着、这条断轨也只够得着这一个块才接。
    # 接上就不播新号。228→307（#558–560）是这种情况。
    fast_reacquire: bool = False
    fast_reacquire_forward: float = 2.0
    kinematic_fast_reacquire: bool = False
    # 11/26 s 快照（默认关）：重合切分期间按接触前的位置 + 速度滑行，切分子块不更新运动状态。
    # 114（#1082–1086 被连续切分往下带）是这种情况。最多滑行 contact_coast_max 帧。
    contact_coast: bool = False
    contact_coast_max: int = 15
    coast_forward_gate: bool = False
    clean_state_anchor: bool = False
    coast_keep_real_obs: bool = False
    coast_keep_nonsplit: bool = False   # 11/28 Q20: the coast prune keeps real non-pos_split observations
    bk_resolve_free_conflict: bool = False
    os_multi_member_fix: bool = False
    dipole_continuation: bool = False
    anti_backward_jump: bool = False
    # 12/02 r5_v5（默认关）：用按体长无量纲的连续倒退代价替换 _backward_jump_veto 的多项硬门槛（含 missed<=1 失效）
    backward_soft_loss: bool = False
    protect_continuous_claims: bool = False
    # 11/26 t 快照（默认关）：连续靠共享切分子块（pos_split >= 2帧）或久丢刚恢复首帧的轨，不能获得排他连续优先权或强切单虫块
    no_split_claim_priority: bool = False
    # 11/26 t 快照（默认关）：最后一个实测点是弱配对（cost > bk_event_cost）的久丢轨（missed >= 2），搜索半径不随丢失扩张，
    # 只用基础半径：弱跳点给出的位置/速度不可信，不能凭扩大的半径去接远处无主的另一只虫（#817 343 跨 53 px 接走 398 的虫）
    weak_lost_cap: bool = False
    bk_safe_events: bool = False
    bk_retry_limit: int = 0
    # 11/25 m 快照（默认关，需 bk_retry_limit > 0）：占用轨的保护拆成“前身 + 跨越”（代价按匹配前状态重算，
    # 切分强制写的 0.0 不当好匹配）；先试无主块，再试两条都能延续的换法，最后才挤掉对方；重试 5 次按提交计。
    bk_pair_compare: bool = False
    bk_observe_only: bool = False
    bk_by_event: bool = False
    seed_start_open: bool = False
    weak_trial_frames: int = 0
    # 11/26 t 快照（默认 0=关）：暗虫种子进入 active 享受局部动态续接，但未满 dim_probation 个实测点且有位移前处于试用期（_probation=True）：
    # 不参与 overlap_split，互选中排在正式轨之后（不抢正式轨候选、不否决正式轨、不碰正式轨 wanted 块），回溯中不受占用保护。
    dim_probation: int = 0
    bk_anomaly_jump_px: float = 25.0
    bk_anomaly_events: bool = False
    bk_event_cost: float = 0.4
    bk_event_hist: int = 80
    bk_event_max_try: int = 5          # 每次断点最多试几个致断事件（仍从新到老，含 HS 插队）
    # 11/25 主 21：动态匹配里没人用、质量不是特别差的信号记下来，给回溯当弱信号备选（默认随 bk_by_event）
    bk_unused_min_bright: float = 8.0
    bk_unused_min_area: float = 8.0
    bk_hs_bump: int = 2
    # 11/25 [B] B22（默认关；做在 B21 之后用）：接触开始前冻结外观；分开时外观判断 vs 速度判断，
    # 不一致 → highly suspicious，供 B21 插队。在线互选与离线 episode 都读这份标记。
    mem_contact_check: bool = False
    bk_k: int = 8
    bk_l: int = 3
    bk_min_real: int = 10
    # 11/30 第五轮（默认关 = 原行为）。主线规则模块 4：双轨归属比较只"绝对保护连续且高质量的干净老主人"。
    # 原实现把上一帧切分日志里出现过的轨道（任何附近有 >= 2 条轨的块，含 diag 行）整体排除在第二级之外，
    # 而相遇时断开的轨和抢走它的轨必然都在这个名单上，第二级在相遇中从不生效（全片 192 次可达占用块，成为候选 1 次）。
    # True：这份"接触名单"不再进入回溯保护（合并/双假设/骑行/分支等状态锁定的轨仍保护，种子尾部检查仍用原名单）；
    # 占用块主人是否受保护改由 owner_protected 判定，并加上"此前已走稳"（bk_min_real）这一条。
    bk_contact_pair: bool = False
    # 12/01（默认关）：回溯"合租"。断掉的轨可以和占用块的主人共用这个块（主人保留），当块的亮度总量
    # 用"主人 + 断轨"两只虫解释比只用主人一只更好，且断轨预测离块的像素不超过自身搜索半径。下一帧两条轨
    # 都是这个块的成员，由切分器的 flux_count 决定是两只（切）还是一只（等）。需要 overlap_split 打开。
    bk_share: bool = False
    # 12/01 Layer-1 minimal general fix (default off): physical share accounting (sum all owners in raw blob,
    # real-target distance, no cost=None bypass), unlock rollback past share points, retry during overlap wait,
    # and sync frame_evidence after EventRecovery commits.
    bk_share_v2: bool = False
    # 12/02 r5_v5（默认关）：合租倒退代价取瞬时速度与接触前稳态速度之强项，并标记合租客体防止在单虫投票中反抢原主人
    bk_share_v3: bool = False
    # 12/02 Layer-2 通用交汇平滑（默认关）：
    # split_vel_alpha > 0: pos_split 期间以无量纲惯性增益 alpha 平滑更新速度（不硬冻结也不被单帧抖动清零）
    # flux_wait_damp < 1: 合并块内等待外推时按无量纲指数衰减步长，避免等待 10 帧飞离合并块
    split_vel_alpha: float = 0.0
    flux_wait_damp: float = 1.0
    # 12/01（默认关）：保护切分器专属子块不被后置 contact_coast 误删或被 protect_continuous_claims 放回公共池抢走
    os_protect_children: bool = False
    # 12/01（默认关）：仅当按体长标定真正贴墙且朝墙内撞时才投影到墙切向，不再对离墙 38 px 内一律清零法向速度
    wall_slide_physical: bool = False
    bk_max_alts: int = 4
    bk_margin: float = 0.5
    bk_region_px: float = 60.0      # score every track near the break, not only the pair (11/24: a pair-only score
                                    # chose a world with 2 tracks on one worm and the neighbour lost)
    bk_dup_area: float = 120.0      # 2 tracks' real points on ONE raw blob smaller than this (one worm) = duplicate
    bk_dup_w: float = 3.0
    # 11/24 审核（34 号）：回溯的修复 + 等价提速，默认关（关 = rs33_bk 逐字节不变）
    #   1) 快照漏了暗斑播种的最近 3 帧历史 _DIM["hist"]：恢复到接触开始那一帧重跑时，头两帧拿"将来"的帧做持续/移动
    #      检查。不改任何决定的重跑也和原世界不一样（W2 52 次里 12 次），备选世界里会多出 / 少掉暗斑种子
    #   2) 交换子块的那一帧在原世界里只有一个子块（"一条虫"判断）-> 交换不起作用，世界和原来相同，不重跑
    #   3) 交换的备选从交换那一帧开始重跑（之前的帧和原世界逐字节相同，用那一帧的快照）
    #   4) 重跑时和轨迹无关的每帧结果按帧缓存：候选（没开 FRAME_WORKERS 时）、打分用的原始块连通域
    bk_fix: bool = False
    # 11/24 晚（设想，35 号）：断点处换候选。退回断点那一帧，断掉的轨道强制改拿另一个候选：放宽到 bk_cand_rmul × R，
    # 包括别的轨道拿走的块、动态续接在放宽半径里找到的块；按相似度（投票用的同一个 pair_terms，门限 hungarian_gate）
    # 取前 bk_cand_max 个，各自从断点那一帧重跑到 f1 打分。先试候选；都不比原世界好才试 flip/swap（bk_cand_then_os）
    bk_cand: bool = False
    bk_cand_rmul: float = 2.0
    bk_cand_max: int = 3
    bk_cand_then_os: bool = True
    # 选中原世界或换候选时，保留选中世界的逐帧快照：回溯后紧接着的断点也能回溯（不再因为快照清空而静默跳过）
    bk_keep_hist: bool = False
    #   开 bk_keep_hist 时，选完后不再直接跳到 f1：恢复选中世界在 f+1 的快照，从 f+1 正常往下走，这几帧的断点也检查
    # 打分：断点那一帧起，两条在同一个原始块上就算重复（不管块多大；之前只算 < bk_dup_area 的块或 < 8 px）
    bk_dup_after_break: bool = False
    lv_n: int = 5                    # 开始核验后最多等几帧
    lv_share: float = 0.8            # 两条轨道切一个 share < 这个值的块（只有一只虫大小）才开始核验
    lv_fill: float = 0.8             # 原始连通块凸包填充率 < 这个值连续 lv_fill_k 帧 = 在分开（算真）
    lv_fill_k: int = 2
    tl_dup_px: float = 8.0           #   score: frames where the decision's two tracks are closer than this ...
    tl_dup_w: float = 1.0            #   ... cost this much each (two tracks on one worm)
    overlap_mem_skip: bool = False                        # pos_split children do not update the frozen memory
    # 11/23 深夜 bug 修复（默认关）：播种隔离原来是"离任何活轨道的位置 >= 35 px"，丢失中轨道的外推位置和旁边另一只虫的
    # 轨道都会挡住（W1 610 个没人拿的检测块没播种，365 个最后没有轨道）。"same_worm"：只在同一只虫已有轨道时不播种——
    # 本帧有真实点的轨道里，有一个离这个块 < seed_iso_px，或者和它在同一个原始连通块上；丢失中（外推）的轨道不挡
    seed_iso: str = "off"
    seed_iso_px: float = 12.0
    # 11/24 深夜 纯 bug 修复（默认关）：same_worm 隔离只让“本帧有真实点”的轨道挡播种。可是互选因为拿不准（比率检验）
    # 没把块给它的真主人时，真主人这一帧就成了“外推中”，挡不住——它自己的块上马上播一颗新种子（W2 前 140 帧 80 个
    # 中途新种子里 25 个是这样来的，44 在 #1690 变成 150 就是）。True：本帧没配上的轨道，把它在互选里的合格候选块
    # （在半径内、代价 < 门限）也挡住，不在上面播种
    seed_iso_wanted: bool = False
    # 11/25（41 号 M25 / A13 / B14）：两个权限分开、共用一份恢复历史（默认关 = 原行为）
    seed_wanted_max_missed: int = -1   # >= 0：只有分配前丢失 <= 这个帧数的轨道的声明才挡播种（-1 = 任何没配上的都挡）
    trust_recover_k: int = 0           # > 0：丢 >= 4 帧后刚恢复、还没连续 k 帧真实点的轨道：没有否决权、声明不挡播种
    # 11/23 深夜 bug 修复（默认关）：重合切分"一条虫"判定的输家原来整帧不参加互选，连别处自己的块也拿不了
    # （W1 52 次自己的候选没人拿）。True：输家照常参加互选，只是拿不到这一块的子块
    os_loser_vote: bool = False
    # 11/23 深夜 bug 修复（默认关）：直接分配前看一眼——成员在别处有一个代价 <= 子块代价 + os_direct_margin 的候选时，
    # 不强制给它子块，交给互选（W1 17 次那个候选最后没人拿，25 号文档第七节断点 1）
    os_direct_check: bool = False
    os_direct_margin: float = 0.02
    # 11/23 深夜 思路："暗虫在一整个区间里肯定有除了亮以外其他参数特别优秀的时候，只要抓到一次就行"（默认关）。
    # 检测器没出块的原始连通块（x2 后 >= 8），如果这一帧形状像虫（σ1 平滑后、块内最亮 10% 一半处的掩码：长宽比 >=
    # dim_aspect、椭圆 IoU >= dim_iou、凸包填充 >= dim_fill、面积 dim_area），并且前 2 帧同一位置也有块（<= 15 px）、
    # 2 帧里移动 >= dim_move px（静止碎屑不播），就在这里播一次种（阶段 dim_seed）；之后和普通轨道一样跟。
    # 播种隔离照常（建议和 seed_iso="same_worm" 一起用）
    dim_seed: bool = False
    dim_aspect: float = 2.5
    dim_iou: float = 0.8
    dim_fill: float = 0.85
    dim_area: tuple = (40, 250)
    dim_top10: float = 10.0
    dim_move: float = 2.0
    progress_every: int = 100
    # Continuation with a dynamic threshold: around each live track's prediction, run the
    # normal detector on a local crop with the median-intensity gate lowered to
    # cont_ratio x the track's previous brightness (never above the seed gate).  These
    # blobs can only CONTINUE tracks; seeds still need the fixed detector gate.
    dynamic_continuation: bool = False
    cont_ratio: float = 0.6
    cont_margin: int = 20
    cont_shape_filter: bool = True       # False: continuation blobs skip the detector's shape filters
    # matcher "legacy_shape": legacy cost + shape terms (aspect ratio, orientation) as similarity, not filters
    shape_weights: tuple = (0.45, 0.20, 0.15, 0.10, 0.10)   # distance, area, brightness, aspect, orientation
    # "median": original median/Otsu split for big blobs (default).
    # "canny":  decide "two worms stuck together?" with Canny edges inside the blob (canny_split.py),
    #           for big blobs AND for continuation candidates that look like a merge
    #           (inside the search radius of >= 2 tracks, or area >= merge_area_ratio x the track's last area).
    merge_split: str = "median"
    merge_area_ratio: float = 1.5
    # which candidates get the Canny check:
    #   "any":           big blobs, blobs inside >= 2 search radii, or blobs that grew (first try)
    #   "overlap_group": ONLY blobs whose mask overlaps the previous-frame masks of >= 2 tracks,
    #                    found with the existing overlap_mask_match_v70.overlap_connected_groups
    #                    (entry rule as get_overlap_entry_blob); big blobs keep the median split.
    canny_trigger: str = "any"
    # merge_split "median_dyn": median/Otsu split with no fixed gate and children only inside the
    # blob (median_split_dyn.py); applied to every big candidate (detector AND dynamic continuation).
    median_split: dict = field(default_factory=dict)
    # Strategy 1: when a track loses its worm into a blob taken by another track (the blob
    # grew >= branch_grow x that track's previous area), split into two branches:
    #   follow -- rides the merged blob and tries median_split_dyn on it every frame; a split
    #             child that the track wins (similarity < gate) confirms it.
    #   coast  -- the track itself keeps its old velocity (normal hold) and normal matching;
    #             an exclusive match confirms it.
    # The first confirmed branch is kept, the other dropped.  No confirmation within
    # branch_max_wait frames (OVERLAP_MAX_WAIT_FRAMES of the overlap-group tracker) -> normal end.
    merge_branching: bool = False
    branch_grow: float = 0.0          # >0: also require the host blob to have grown by this factor
    branch_max_wait: int = 20
    branch_confirm: str = "stable"       # "stable": both branches run, a branch wins after branch_stable_k
                                         #   consecutive exclusive real points that are not ghost-like;
                                         # "first": (previous version) first match decides
    branch_stable_k: int = 5
    branch_host_radius: float = 30.0     # px: how far a riding branch looks for its (new) host blob
    branch_host_grow: float = 0.0        # extra px per frame since the branch started (capped at 60 px total)
    branch_host_miss: int = 0            # frames a riding branch may coast without any host before it dies
    # which blobs count as a merged clump when spawning a branch:
    #   "loose":        any blob taken by another track within the lost track's search radius (first version)
    #   "merged_blob":  the two tracks were close (last real positions <= branch_close_px) AND the blob is
    #                   area > 80, or area > 50 with a low ellipse fit (IoU < 0.6) or a PCA aspect ratio
    #                   outside the single-worm range [2.5, 9.6] (5th-95th pct of single worms, area 30-50)
    branch_trigger: str = "loose"
    branch_close_px: float = 10.0        # gap between the two bodies (nearest mask pixels) in the previous frame
    branch_big_area: float = 80.0
    branch_mid_area: float = 50.0
    branch_min_iou: float = 0.6
    branch_pca_range: tuple = (2.5, 9.6)
    branch_shape_on: str = "cleaned"     # "cleaned": the detector mask after median cleanup;
                                         # "region": the whole bright region before median cleanup
                                         # (cleanup often keeps only the brighter of two touching worms)
    branch_follow_can_win: bool = True   # False = control run: branches spawn and ride, but only the coast can win
    branch_ghost_dark: float = 8.0       # ghost-like = all of the k points <= dark AND range <= flat
    branch_ghost_flat: float = 2.0
    canny: dict = field(default_factory=dict)
    cont_area_ratio: float = 0.0         # >0: area gate = cont_area_ratio x previous area (capped at the detector gate)
    cont_cand_ratio: float = 0.0         # >0: component threshold = max(3, cont_cand_ratio x gate) instead of min(8, gate)
    cont_area_floor: int = 6             # px, lowest area gate
    cont_floor: float = 6.0              # lowest gate (x2-enhanced scale) so the 0.6^n chain cannot sink into noise
    trace: bool = False                  # record per-track / per-candidate cost terms (diagnosis only)


def _tag(blob: MaskBlob, source: str) -> MaskBlob:
    blob.source = source
    return blob


def _legacy_cost_matrix(live_list, blobs, wall_dt, contour_pts, gate):
    """Exactly the original step 3 cost matrix."""
    cost_mat = np.ones((len(live_list), len(blobs)), dtype=float) * 999.0
    for r_idx, t in enumerate(live_list):
        pred_x, pred_y, search_radius = t.get_predicted_center_and_range(wall_dt, contour_pts)
        for c_idx, b in enumerate(blobs):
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
                if total_c < gate:
                    cost_mat[r_idx, c_idx] = total_c
    return cost_mat


def _has_shape(b) -> bool:
    return math.hypot(getattr(b, "orientation_x", 0.0), getattr(b, "orientation_y", 0.0)) > 1e-9 \
        and getattr(b, "source", "") != "split"


_ORIENT = {"w": 0.0, "kappa": math.radians(40.0), "alpha": 3.0, "slow_mult": 2.0}


def set_orient(cfg):
    """Orientation-cost parameters for pair_terms (cfg.orient_*); called by every entry point that matches tracks."""
    _ORIENT.update(w=float(getattr(cfg, "orient_cost", 0.0)), kappa=math.radians(getattr(cfg, "orient_kappa_deg", 40.0)),
                   alpha=float(getattr(cfg, "orient_alpha", 3.0)), slow_mult=float(getattr(cfg, "orient_slow_mult", 2.0)))


def _orient_term(a, b, k, slow):
    if not (_has_shape(a) and _has_shape(b)):
        return 0.0
    ar = min(a.aspect_ratio, b.aspect_ratio)
    if not ar > 1.0:
        return 0.0
    th0 = _ORIENT["kappa"] * ar / (ar * ar - 1.0) * math.sqrt(max(k, 1)) * (_ORIENT["slow_mult"] if slow else 1.0)
    if th0 >= math.pi / 2:
        return 0.0
    dth = math.atan2(abs(a.orientation_x * b.orientation_y - a.orientation_y * b.orientation_x),
                     abs(a.orientation_x * b.orientation_x + a.orientation_y * b.orientation_y))
    if dth <= th0:
        return 0.0
    g = math.expm1(_ORIENT["alpha"] * (dth - th0)) / math.expm1(_ORIENT["alpha"] * (math.pi / 2 - th0))
    return _ORIENT["w"] * (ar * ar - 1.0) / (ar * ar + 1.0) * g


def pair_terms(t, b, px, py, R, weights=None, patch=None, distance_decay=0.0, slow=False, orient_k=None):
    """Cost terms for track t vs blob b.  weights=None -> exact legacy terms.
    With weights (d, area, bright, aspect, orient): shape enters the similarity; when either
    side has no shape information the shape weights are dropped and the rest renormalised."""
    d = math.hypot(b.x - px, b.y - py)
    dn = d / max(1.0, R)
    ms = getattr(t, "_mem_sim", None)
    ref_a, ref_b = (ms if ms is not None else (t.last_blob.area, t.last_blob.brightness))
    ar = min(ref_a, b.area) / max(ref_a, b.area, 1)
    area_cost = min(0.35, 1.0 - math.sqrt(ar)) if d <= 10.0 else 1.0 - math.sqrt(ar)
    br = min(ref_b, b.brightness) / max(ref_b, b.brightness, 1.0)
    bright_cost = 1.0 - br
    if weights is None:
        terms = {"dist_term": 0.55 * dn, "area_term": 0.25 * area_cost, "bright_term": 0.20 * bright_cost,
                 "aspect_term": 0.0, "orient_term": 0.0}
    else:
        wd, wa, wb, wasp, wo = weights
        aspect_cost = orient_cost = 0.0
        a = t.last_blob
        if _has_shape(a) and _has_shape(b):
            aspect_cost = 1.0 - min(a.aspect_ratio, b.aspect_ratio) / max(a.aspect_ratio, b.aspect_ratio, 1e-9)
            rel = float(np.clip((min(a.aspect_ratio, b.aspect_ratio) - 1.2) / 1.3, 0.0, 1.0))
            n = math.hypot(a.orientation_x, a.orientation_y) * math.hypot(b.orientation_x, b.orientation_y)
            cos = abs(a.orientation_x * b.orientation_x + a.orientation_y * b.orientation_y) / n
            wo = wo * rel
            orient_cost = 1.0 - cos
        else:
            wasp = wo = 0.0
        if _ORIENT["w"] > 0:
            wo = 0.0
        wp = patch[1] if patch is not None else 0.0
        tot_w = wd + wa + wb + wasp + wo + wp
        k = (0.45 + 0.20 + 0.15 + 0.10 + 0.10) / tot_w if tot_w > 0 else 1.0
        terms = {"dist_term": k * wd * dn, "area_term": k * wa * area_cost, "bright_term": k * wb * bright_cost,
                 "aspect_term": k * wasp * aspect_cost, "orient_term": k * wo * orient_cost}
        if patch is not None:
            terms["patch_term"] = k * wp * patch[0]
        if _ORIENT["w"] > 0:
            terms["orient2_term"] = _orient_term(a, b, orient_k or getattr(t, "missed", 0) + 1, slow)
    if distance_decay and t.missed:
        terms["dist_term"] /= 1.0 + distance_decay * t.missed
    terms["d"] = d
    terms["total"] = sum(v for kk, v in terms.items() if kk.endswith("_term"))
    return terms


# ---- 11/19 night: patch similarity (cfg.patch_sim) ----
_PATCH = {"get": None, "cur": None}     # get(frame_index) -> enhanced frame of that index; cur = current enhanced frame


def _pcrop(img, x, y, r):
    """(2r+1)^2 float32 crop centred on (x, y), zero padded at the borders"""
    cx, cy = int(round(x)), int(round(y))
    H, W = img.shape[:2]
    x0, y0, x1, y1 = cx - r, cy - r, cx + r + 1, cy + r + 1
    out = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def _pca_feats(big):
    """brightness-weighted PCA of the sigma-1 component (>= 8) at the centre of a 61x61 crop: (theta, elong, bend)"""
    s1 = cv2.GaussianBlur(big, (0, 0), 1.0)
    n, lab = cv2.connectedComponents((s1 >= 8).astype(np.uint8), connectivity=8)
    c = lab[30, 30]
    if c == 0:
        ys, xs = np.nonzero(lab)
        if len(ys) == 0:
            return 0.0, 1.0, 9.0
        i = int(np.argmin((ys - 30) ** 2 + (xs - 30) ** 2))
        if (ys[i] - 30) ** 2 + (xs[i] - 30) ** 2 > 36:
            return 0.0, 1.0, 9.0
        c = lab[ys[i], xs[i]]
    ys, xs = np.nonzero(lab == c)
    if len(ys) < 6:
        return 0.0, 1.0, 9.0
    w = s1[ys, xs].astype(np.float64); w /= max(w.sum(), 1e-9)
    mx, my = (w * xs).sum(), (w * ys).sum(); dx, dy = xs - mx, ys - my
    cxx, cyy, cxy = (w * dx * dx).sum(), (w * dy * dy).sum(), (w * dx * dy).sum()
    th = 0.5 * math.atan2(2 * cxy, cxx - cyy)
    tr, det = cxx + cyy, cxx * cyy - cxy * cxy
    disc = math.sqrt(max(tr * tr / 4 - det, 0)); l1, l2 = tr / 2 + disc, max(tr / 2 - disc, 1e-6)
    u = dx * math.cos(th) + dy * math.sin(th); v = -dx * math.sin(th) + dy * math.cos(th)
    bend = 0.0
    if np.ptp(u) > 2:
        sw = np.sqrt(w)
        coef = np.linalg.lstsq(np.column_stack([u * u, u, np.ones_like(u)]) * sw[:, None], v * sw, rcond=None)[0]
        bend = abs(coef[0]) * (2 * math.sqrt(l1)) ** 2 / max(2 * math.sqrt(l2), 0.5)
    return th, math.sqrt(l1 / l2), bend


def _tm(tpl, win):
    if tpl.std() == 0 or win.std() == 0:
        return 0.0
    return float(cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED).max())


def _rot41(big, deg):
    M = cv2.getRotationMatrix2D((30, 30), float(deg), 1.0)
    return cv2.warpAffine(big, M, (61, 61), flags=cv2.INTER_LINEAR)[10:51, 10:51]


def _patch_cost(t, b, cfg, slow=False):
    """(cost, weight) of the patch term for track t vs blob b, or None (term off / no template)"""
    if _PATCH_SF:
        return _patch_cost_sf(t, b, cfg, slow)
    mode = getattr(cfg, "patch_sim", "off")
    if mode == "off" or _PATCH["get"] is None or _PATCH["cur"] is None or not hasattr(t, "last_real_frame"):
        return None
    ref = (t.last_real_frame, t.last_real_x, t.last_real_y)
    if cfg.patch_clean_template:
        for p in reversed(getattr(t, "points", ())):
            if p.get("point_type") == "local_detection" and not str(p.get("match_stage", "")).startswith("pos_split"):
                ref = (p["frame"], p["x"], p["y"])
                break
    missing = (cfg.patch_neutral, cfg.patch_weight) if cfg.patch_neutral > 0 else None
    key = (ref[0], round(ref[1], 2), round(ref[2], 2))
    if getattr(t, "_ptpl_key", None) != key:
        ea = _PATCH["get"](ref[0])
        if ea is None:
            return missing
        bigA = _pcrop(ea, ref[1], ref[2], 30)
        t._ptpl = bigA[14:47, 14:47].copy(); t._ptpl_key = key
        t._ptpl_pca = _pca_feats(bigA) if mode == "pca" else None
    tpl = t._ptpl
    if tpl.std() == 0:
        return missing
    rot = mode == "all_rot" or (mode == "slow_rot" and slow) or mode == "pca"
    if not rot:
        best = _tm(tpl, _pcrop(_PATCH["cur"], b.x, b.y, 20))
    else:
        bigB = _pcrop(_PATCH["cur"], b.x, b.y, 30)
        best = _tm(tpl, bigB[10:51, 10:51])
        if mode == "pca":
            thA, eA, bA = t._ptpl_pca
            thB, eB, bB = _pca_feats(bigB)
            if min(eA, eB) >= cfg.patch_pca_elong and max(bA, bB) <= cfg.patch_pca_bend:
                d = (math.degrees(thB - thA) + 90.0) % 180.0 - 90.0
                aligned = _tm(tpl, _rot41(bigB, d))
                best = max(best, aligned) if cfg.patch_pca_max else aligned
        else:
            for a in range(-cfg.patch_rot_max, cfg.patch_rot_max + 1, cfg.patch_rot_step):
                if a:
                    best = max(best, _tm(tpl, _rot41(bigB, a)))
    return (1.0 - min(max(best, 0.0), 1.0), cfg.patch_weight)


# 11/29 round4 D (default off): PATCH_SCALE_FREE=1 makes the patch term dimensionless. Windows are multiples of the
# video's body length L (read from the scene_scale.json named by SCENE_SCALE_JSON; L = 6.16 px gives 33 / 41 / 61 px),
# the PCA axis comes from brightness-weighted moments of the template-sized window (no ">= 8" component), and the
# elongation / bend gates are replaced by w = (a^2 - 1)/(a^2 + 1) = (l1 - l2)/(l1 + l2) of the rounder of the two,
# which blends the unrotated score s0 with the aligned score: s0 + w * (aligned - s0) (pca_max: + w * max(.., 0)).
_PATCH_SF = _os.environ.get("PATCH_SCALE_FREE") == "1"
_PATCH_MULT = (5.4, 6.7, 9.9)   # template / search / crop side in body lengths


def _patch_radii(L):
    return tuple(max(1, int(round((m * L - 1.0) / 2.0))) for m in _PATCH_MULT)


_PATCH_R = None
if _PATCH_SF:
    import json as _json
    _PATCH_R = _patch_radii(float(_json.loads(Path(_os.environ["SCENE_SCALE_JSON"]).read_text(encoding="utf-8"))["L"]))


def _wmoments(img):
    """(theta, w) from brightness-weighted second moments of the whole crop; w = (l1 - l2)/(l1 + l2), 0 if empty"""
    I = img.astype(np.float64)
    m = I.sum()
    if m <= 0:
        return 0.0, 0.0
    ys, xs = np.mgrid[0:I.shape[0], 0:I.shape[1]]
    mx, my = (I * xs).sum() / m, (I * ys).sum() / m
    dx, dy = xs - mx, ys - my
    cxx, cyy, cxy = (I * dx * dx).sum() / m, (I * dy * dy).sum() / m, (I * dx * dy).sum() / m
    tr = cxx + cyy
    if tr <= 0:
        return 0.0, 0.0
    disc = math.sqrt(max((cxx - cyy) ** 2 / 4 + cxy * cxy, 0.0))
    return 0.5 * math.atan2(2 * cxy, cxx - cyy), min(2 * disc / tr, 1.0)


def _rotwin(big, deg, rb, rs):
    M = cv2.getRotationMatrix2D((rb, rb), float(deg), 1.0)
    return cv2.warpAffine(big, M, (2 * rb + 1, 2 * rb + 1), flags=cv2.INTER_LINEAR)[rb - rs:rb + rs + 1, rb - rs:rb + rs + 1]


def _patch_cost_sf(t, b, cfg, slow=False):
    """_patch_cost with PATCH_SCALE_FREE=1 (see above)"""
    mode = getattr(cfg, "patch_sim", "off")
    if mode == "off" or _PATCH["get"] is None or _PATCH["cur"] is None or not hasattr(t, "last_real_frame"):
        return None
    rt, rs, rb = _PATCH_R
    ref = (t.last_real_frame, t.last_real_x, t.last_real_y)
    if cfg.patch_clean_template:
        for p in reversed(getattr(t, "points", ())):
            if p.get("point_type") == "local_detection" and not str(p.get("match_stage", "")).startswith("pos_split"):
                ref = (p["frame"], p["x"], p["y"])
                break
    missing = (cfg.patch_neutral, cfg.patch_weight) if cfg.patch_neutral > 0 else None
    key = (ref[0], round(ref[1], 2), round(ref[2], 2))
    if getattr(t, "_ptpl_key", None) != key:
        ea = _PATCH["get"](ref[0])
        if ea is None:
            return missing
        bigA = _pcrop(ea, ref[1], ref[2], rb)
        t._ptpl = bigA[rb - rt:rb + rt + 1, rb - rt:rb + rt + 1].copy(); t._ptpl_key = key
        t._ptpl_pca = _wmoments(t._ptpl) if mode == "pca" else None
    tpl = t._ptpl
    if tpl.std() == 0:
        return missing
    rot = mode == "all_rot" or (mode == "slow_rot" and slow) or mode == "pca"
    if not rot:
        best = _tm(tpl, _pcrop(_PATCH["cur"], b.x, b.y, rs))
    else:
        bigB = _pcrop(_PATCH["cur"], b.x, b.y, rb)
        best = _tm(tpl, bigB[rb - rs:rb + rs + 1, rb - rs:rb + rs + 1])
        if mode == "pca":
            thA, wA = t._ptpl_pca
            thB, wB = _wmoments(bigB[rb - rt:rb + rt + 1, rb - rt:rb + rt + 1])
            w = min(wA, wB)
            if w > 0:
                d = (math.degrees(thB - thA) + 90.0) % 180.0 - 90.0
                gain = _tm(tpl, _rotwin(bigB, d, rb, rs)) - best
                best += w * (max(gain, 0.0) if cfg.patch_pca_max else gain)
        else:
            for a in range(-cfg.patch_rot_max, cfg.patch_rot_max + 1, cfg.patch_rot_step):
                if a:
                    best = max(best, _tm(tpl, _rotwin(bigB, a, rb, rs)))
    return (1.0 - min(max(best, 0.0), 1.0), cfg.patch_weight)


_DET_SOURCES = ("", "detector", "split", "canny_split")


def _mem_init(t):
    if not hasattr(t, "_mem_hist"):
        seed = [p for p in getattr(t, "points", []) if p.get("point_type") == "local_detection"][:1]
        t._mem_hist = [(float(p["local_detection_area"]), float(p["local_detection_median_intensity"])) for p in seed]
        t._mem_run = []
    return t._mem_hist


def mem_get(t):
    """Frozen memory (area, brightness) or None."""
    h = _mem_init(t) if hasattr(t, "points") else []
    if not h:
        return None
    key = tuple(h)                      # 11/21 speed (exact): memory changes only on update; cache the medians
    c = getattr(t, "_mem_get_cache", None) if FAST else None
    if c is not None and c[0] == key:
        return c[1]
    v = (float(np.median([a for a, _ in h])), float(np.median([b for _, b in h])))
    t._mem_get_cache = (key, v)
    return v


def mem_update(t, b, cfg):
    """Called after t takes blob b.  Reliable detector matches update the memory; others leave it frozen."""
    h = _mem_init(t)
    det = getattr(b, "source", "detector") in _DET_SOURCES
    m = mem_get(t)
    if det:
        t._mem_run.append((float(b.area), float(b.brightness)))
        t._mem_run = t._mem_run[-cfg.mem_reanchor:]
    else:
        t._mem_run = []
    lo, hi = cfg.mem_area_range
    ok = det and (m is None or (lo * m[0] <= b.area <= hi * m[0] and b.brightness >= cfg.mem_bright_ratio * m[1]))
    if ok:
        h.append((float(b.area), float(b.brightness)))
        del h[:-cfg.mem_n]
    elif det and len(t._mem_run) >= cfg.mem_reanchor:      # consistent new appearance -> re-anchor
        t._mem_hist = list(t._mem_run)
    if cfg.memory_sim:
        t._mem_sim = mem_get(t)


def _memory_ref(t, n):
    """(median area, median brightness) of the track's last n real points; cached per track length."""
    key = (len(getattr(t, "points", [])), n)
    c = getattr(t, "_memref", None)
    if c is not None and c[0] == key:
        return c[1]
    pts = [p for p in getattr(t, "points", []) if p.get("point_type") == "local_detection"][-n:]
    ref = (float(np.median([p["local_detection_area"] for p in pts])),
           float(np.median([p["local_detection_median_intensity"] for p in pts]))) if pts else (np.nan, np.nan)
    try:
        t._memref = (key, ref)
    except AttributeError:
        pass
    return ref


def _second_center_ok(t, b, cfg) -> bool:
    if not getattr(cfg, "dual_memory", False):
        return True
    m = mem_get(t) if getattr(cfg, "memory_ref", False) else None
    a_ref, b_ref = m if m is not None else _memory_ref(t, cfg.dual_mem_n)
    if not np.isfinite(a_ref):
        return False
    lo, hi = cfg.dual_area_range
    eff_min_b = cfg.dual_min_bright
    if m is not None and not getattr(cfg, "memory_bright", True):      # area-only memory check
        return b.brightness >= eff_min_b and lo * a_ref <= b.area <= hi * a_ref
    return b.brightness >= max(eff_min_b, cfg.dual_bright_ratio * b_ref) and lo * a_ref <= b.area <= hi * a_ref


def _center_for(t, b, px, py, cfg):
    """Prediction center used for blob b: the usual prediction, or with cfg.dual_hypothesis the nearer of
    (prediction, last real point) -- the second one only for blobs matching the track's memory appearance."""
    if not getattr(cfg, "dual_hypothesis", False) or not hasattr(t, "last_real_x"):
        return px, py
    if math.hypot(b.x - t.last_real_x, b.y - t.last_real_y) < math.hypot(b.x - px, b.y - py) \
            and _second_center_ok(t, b, cfg):
        return t.last_real_x, t.last_real_y
    return px, py


def _dual2_context(t, live, wall_dt, contour_pts, cfg) -> bool:
    """Collision context: last real point within the wall buffer, or another live track within dual_contact_px."""
    wd, _, _ = legacy.get_wall_tangent_and_distance(t.last_real_x, t.last_real_y, wall_dt, contour_pts)
    if wd <= legacy.WALL_BUFFER_PX:
        return True
    for o in live:
        if o is not t and hasattr(o, "last_real_x") and \
                math.hypot(o.last_real_x - t.last_real_x, o.last_real_y - t.last_real_y) <= cfg.dual_contact_px:
            return True
    return False


def _backward_jump_veto(t, b, wall_dt, cfg) -> bool:
    """开放水域（离墙 >12 px）且刚在平稳前进的轨迹（missed <= 1, v >= 2.8 px/帧），禁止单帧逆运动方向倒跳 >14 px 抓身后噪点/邻虫。"""
    if not getattr(cfg, "anti_backward_jump", False) or getattr(t, "missed", 0) > 1:
        return False
    vx, vy = float(getattr(t, "vx", 0.0)), float(getattr(t, "vy", 0.0))
    sp = math.hypot(vx, vy)
    if sp < 2.8:
        return False
    lx, ly = float(t.last_real_x), float(t.last_real_y)
    H, W = wall_dt.shape[:2]
    xi, yi = min(W - 1, max(0, int(round(lx)))), min(H - 1, max(0, int(round(ly))))
    if wall_dt[yi, xi] <= 12.0:
        return False
    dx, dy = float(b.x) - lx, float(b.y) - ly
    step = math.hypot(dx, dy)
    if step <= 14.0:
        return False
    cos_dir = (dx * vx + dy * vy) / max(1e-6, step * sp)
    return cos_dir < -0.55


def _backward_soft_loss(t, b, wall_dt, cfg) -> float:
    """无量纲连续倒退代价（替换 _backward_jump_veto 的五道硬门槛）：
    以体长 L 标定，不随 missed 失效；贴墙 (w <= L) 平滑归零，慢速/静止平滑衰减，开放水域大幅倒跳平滑飙升。"""
    if not getattr(cfg, "backward_soft_loss", False) or wall_dt is None:
        return 0.0
    vx, vy = float(getattr(t, "vx", 0.0)), float(getattr(t, "vy", 0.0))
    sp = math.hypot(vx, vy)
    if sp <= 1e-6:
        return 0.0
    lx, ly = float(t.last_real_x), float(t.last_real_y)
    dx, dy = float(b.x) - lx, float(b.y) - ly
    d_back = -(dx * vx + dy * vy) / sp
    if d_back <= 0.0:
        return 0.0
    L_body = float(getattr(legacy, "WALL_BODY_L", 0.0) or 0.0)
    if L_body <= 0.0:
        lb = getattr(t, "last_blob", None)
        area_ref = float(getattr(lb, "area", 36.0) or 36.0) if lb is not None else 36.0
        L_body = math.sqrt(max(area_ref, 16.0))
    H, W = wall_dt.shape[:2]
    xi, yi = min(W - 1, max(0, int(round(lx)))), min(H - 1, max(0, int(round(ly))))
    w_dist = float(wall_dt[yi, xi])
    wall_w = math.tanh(max(0.0, w_dist - L_body) / L_body)
    if wall_w <= 0.0:
        return 0.0
    speed_w = math.tanh(sp / L_body)
    return 0.20 * speed_w * wall_w * ((d_back / L_body) ** 2)


def _dual2_row(t, blobs, px, py, R, ctx, cfg, wall_dt=None):
    """Dual v2 cost row: (cost, hyp) with cost = min(fast, slow + penalty) over eligible pairs (inf otherwise),
    hyp 0 = fast, 1 = slow."""
    n = len(blobs)
    cf = np.full(n, np.inf); cs = np.full(n, np.inf)
    use_soft_back = bool(getattr(cfg, "backward_soft_loss", False))
    for c, b in enumerate(blobs):
        if math.hypot(b.x - px, b.y - py) <= R:
            if wall_dt is not None and not use_soft_back and _backward_jump_veto(t, b, wall_dt, cfg):
                continue
            tot = pair_terms(t, b, px, py, R, cfg.shape_weights, _patch_cost(t, b, cfg, False),
                             distance_decay=cfg.missed_distance_decay)["total"]
            if use_soft_back and wall_dt is not None:
                tot += _backward_soft_loss(t, b, wall_dt, cfg)
            if tot < cfg.hungarian_gate:
                cf[c] = tot
    if ctx or not np.isfinite(cf).any():
        lx, ly = t.last_real_x, t.last_real_y
        for c, b in enumerate(blobs):
            if math.hypot(b.x - lx, b.y - ly) <= R and _second_center_ok(t, b, cfg):
                if wall_dt is not None and not use_soft_back and _backward_jump_veto(t, b, wall_dt, cfg):
                    continue
                tot = pair_terms(t, b, lx, ly, R, cfg.dual_slow_weights, _patch_cost(t, b, cfg, True), cfg.missed_distance_decay,
                                 slow=True)["total"] \
                    + cfg.dual_slow_penalty
                if use_soft_back and wall_dt is not None:
                    tot += _backward_soft_loss(t, b, wall_dt, cfg)
                if tot < cfg.hungarian_gate:
                    cs[c] = tot
    return np.minimum(cf, cs), (cs < cf).astype(int)


def _dual2_tiebreak(cost, hyp, ratio):
    """Row ambiguity between the two hypotheses -> neighbours decide, else the fast hypothesis wins (in place)."""
    if ratio <= 0 or cost.size == 0:
        return 0
    fin = np.isfinite(cost)
    row_best = np.where(fin.any(axis=1), np.argmin(np.where(fin, cost, np.inf), axis=1), -1)
    changed = 0
    for r in range(cost.shape[0]):
        idx = np.where(np.isfinite(cost[r]))[0]
        if len(idx) < 2:
            continue
        o = idx[np.argsort(cost[r, idx])]; b1, b2 = int(o[0]), int(o[1])
        if cost[r, b1] <= ratio * cost[r, b2] or hyp[r, b1] == hyp[r, b2]:
            continue
        others = [j for j in range(cost.shape[0]) if j != r]
        cl1 = any(row_best[j] == b1 for j in others); cl2 = any(row_best[j] == b2 for j in others)
        if cl2 and not cl1:
            cost[r, b2] = np.inf
        elif cl1 and not cl2:
            cost[r, b1] = np.inf
        else:
            cost[r, b1 if hyp[r, b1] == 1 else b2] = np.inf
        changed += 1
    return changed


def shape_assign(live_list, blobs, wall_dt, contour_pts, cfg: TrackerConfig, frame_index: int):
    """Legacy Hungarian, but shape (aspect, orientation) is a similarity term, not a filter."""
    set_orient(cfg)
    if not live_list or not blobs:
        return [], {}
    cost_mat = np.full((len(live_list), len(blobs)), 999.0)
    for r_idx, t in enumerate(live_list):
        px, py, R = t.get_predicted_center_and_range(wall_dt, contour_pts)
        for c_idx, b in enumerate(blobs):
            cx, cy = _center_for(t, b, px, py, cfg)
            if math.hypot(b.x - cx, b.y - cy) > R:
                continue
            tot = pair_terms(t, b, cx, cy, R, cfg.shape_weights)["total"]
            if tot < cfg.hungarian_gate:
                cost_mat[r_idx, c_idx] = tot
    rows, cols = linear_sum_assignment(cost_mat)
    return [(int(r), int(c), float(cost_mat[r, c]), "hungarian_match")
            for r, c in zip(rows, cols) if cost_mat[r, c] < cfg.hungarian_gate], {}



def _recovering(t, k, gap_min=4):
    """11/25：轨道是不是"丢了 >= gap_min 帧后刚恢复、连续真实点还不到 k 帧"（看 t.points 末尾）。"""
    pts = t.points; i = len(pts) - 1; run = 0
    while i >= 0 and pts[i].get("point_type") == "local_detection" and (run == 0 or pts[i]["frame"] == pts[i + 1]["frame"] - 1):
        run += 1; i -= 1
    if run == 0 or run >= k:
        return False
    gap = 0
    while i >= 0 and pts[i].get("point_type") != "local_detection":
        gap += 1; i -= 1
    return gap >= gap_min and i >= 0

def _has_clean_continuity(t, frame: int, max_split_run: int = 2, check_share_guest: bool = False) -> bool:
    """轨道在上一帧有真实观测，且不是靠连续多帧 pos_split 寄生或久丢刚恢复首帧维持的伪连续。"""
    if t.missed != 0 or t.last_real_frame != frame - 1:
        return False
    if check_share_guest and getattr(t, "_share_guest_f", -999) >= frame - 2:
        return False
    if _recovering(t, k=2, gap_min=3):
        return False
    split_run = 0
    for p in reversed(t.points):
        if p.get("point_type") != "local_detection":
            break
        if str(p.get("match_stage", "")).startswith("pos_split"):
            split_run += 1
            if split_run >= max_split_run:
                return False
        else:
            break
    return True


def protect_continuous_claims(costs, tracks, frame, max_cost, clean_only: bool = False, check_share_guest: bool = False):
    """Reserve each unbroken track's best reliable candidate before gap recovery."""
    if clean_only:
        fresh = np.array([_has_clean_continuity(t, frame, check_share_guest=check_share_guest) for t in tracks])
    elif check_share_guest:
        fresh = np.array([t.missed == 0 and t.last_real_frame == frame - 1 and getattr(t, "_share_guest_f", -999) < frame - 2 for t in tracks])
    else:
        fresh = np.array([t.missed == 0 and t.last_real_frame == frame - 1 for t in tracks])
    if not fresh.any() or fresh.all():
        return
    rows = costs[fresh]
    best = rows.argmin(axis=1)
    protected = best[rows[np.arange(len(rows)), best] <= max_cost]
    costs[np.ix_(~fresh, np.unique(protected))] = np.inf


def mutual_shape_assign(live_list, blobs, wall_dt, contour_pts, cfg: TrackerConfig, frame_index: int):
    """Same similarity matrix as shape_assign, but the assignment is the bidirectional vote:
    a track and a blob are paired only if each is the other's lowest cost (repeated on the rest)."""
    set_orient(cfg)
    from mutual_matcher import mutual_best_pairs
    if not live_list or not blobs:
        return [], {}
    cost_mat = np.full((len(live_list), len(blobs)), np.inf)
    hyp_mat = np.zeros((len(live_list), len(blobs)), dtype=int)
    for r_idx, t in enumerate(live_list):
        px, py, R = t.get_predicted_center_and_range(wall_dt, contour_pts)
        if cfg.weak_lost_cap and t.missed >= 2:
            last_r = next((p for p in reversed(t.points) if p.get("point_type") == "local_detection"), None)
            if last_r is not None and float(last_r.get("match_cost") or 0.0) > cfg.bk_event_cost:
                R = min(R, float(legacy.SEARCH_BASE))
        if cfg.dual_hypothesis and cfg.dual_v2:
            ctx = _dual2_context(t, live_list, wall_dt, contour_pts, cfg)
            cost_mat[r_idx], hyp_mat[r_idx] = _dual2_row(t, blobs, px, py, R, ctx, cfg, wall_dt=wall_dt)
            continue
        for c_idx, b in enumerate(blobs):
            cx, cy = _center_for(t, b, px, py, cfg)
            if math.hypot(b.x - cx, b.y - cy) > R:
                continue
            tot = pair_terms(t, b, cx, cy, R, cfg.shape_weights,
                             _patch_cost(t, b, cfg, False), cfg.missed_distance_decay)["total"]
            if tot < cfg.hungarian_gate:
                cost_mat[r_idx, c_idx] = tot
    if cfg.dual_hypothesis and cfg.dual_v2 and cfg.dual_tie:
        _dual2_tiebreak(cost_mat, hyp_mat, cfg.mutual.get("ratio", 0.0))
    if cfg.mutual_fresh_priority and cost_mat.size:
        fresh = np.array([t.missed == 0 for t in live_list])
        if fresh.any() and (~fresh).any():
            wanted_by_fresh = np.isfinite(cost_mat[fresh]).any(axis=0)
            cost_mat[np.ix_(~fresh, wanted_by_fresh)] = np.inf
    if cfg.protect_continuous_claims:
        protect_continuous_claims(cost_mat, live_list, frame_index, cfg.bk_event_cost,
                                  clean_only=cfg.no_split_claim_priority, check_share_guest=cfg.bk_share_v3)
    if cfg.seed_iso_wanted:   # 记下每个块被哪些轨道列为合格候选（播种时用；本帧最后一次调用为准）
        wanted = {}           # 11/25（A 的修正）：声明随本次分配返回，不用全局表
        for c_idx, b in enumerate(blobs):
            rows_ = np.nonzero(np.isfinite(cost_mat[:, c_idx]))[0]
            rows_ = [r for r in rows_ if (cfg.seed_wanted_max_missed < 0 or live_list[r].missed <= cfg.seed_wanted_max_missed)
                     and not (cfg.trust_recover_k > 0 and _recovering(live_list[r], cfg.trust_recover_k))]
            if len(rows_):
                wanted[id(b)] = {live_list[r].track_id for r in rows_}
    nv = (np.array([t.missed >= cfg.mutual_stale_k for t in live_list]) if cfg.mutual_stale_k > 0 else None)
    if cfg.trust_recover_k > 0:   # 11/25：久丢后刚恢复、还没连续 trust_recover_k 帧真实点的轨道，也没有否决权
        rec = np.array([_recovering(t, cfg.trust_recover_k) for t in live_list])
        nv = rec if nv is None else (nv | rec)
    _defer = bool(cfg.mutual.get("defer", False))      # 11/23 task A: default off -> identical to before
    _dk = int(cfg.mutual.get("defer_fresh_k", 0))      # > 0: in the defer stage, tracks lost < k frames choose first
    _dfirst = np.array([t.missed < _dk for t in live_list]) if (_defer and _dk > 0) else None
    _dstats = {}
    pairs, rounds = mutual_best_pairs(cost_mat, cfg.mutual.get("ratio", 0.0), cfg.mutual.get("iterate", True),
                                      cfg.mutual.get("col_ratio", True), no_veto=nv,
                                      defer=_defer, defer_first=_dfirst, stats=_dstats,
                                      defer_max_cost=cfg.mutual.get("defer_max_cost"))
    n_defer = _dstats.get("by_defer", 0)
    n_vote = len(pairs) - n_defer
    if cfg.mutual.get("fallback_hungarian", False):
        # stage 2: tracks and blobs that never agreed are assigned by Hungarian among themselves
        used_r = {i for i, _ in pairs}; used_c = {j for _, j in pairs}
        rr = [i for i in range(len(live_list)) if i not in used_r]
        cc = [j for j in range(len(blobs)) if j not in used_c]
        if rr and cc:
            sub = cost_mat[np.ix_(rr, cc)]
            if np.isfinite(sub).any():
                big = np.where(np.isfinite(sub), sub, 1e6)
                a, b = linear_sum_assignment(big)
                pairs = pairs + [(rr[x], cc[y]) for x, y in zip(a, b) if big[x, y] < cfg.hungarian_gate]
    has = np.isfinite(cost_mat).any(axis=1)
    got = {i for i, _ in pairs}
    diag = {"tracks": len(live_list), "with_candidate": int(has.sum()), "matched": len(pairs),
            "rejected_no_agreement": int(sum(1 for i in range(len(live_list)) if has[i] and i not in got)),
            "rounds": rounds, "by_vote": n_vote, "by_fallback": len(pairs) - n_vote - n_defer}
    if cfg.seed_iso_wanted:
        diag["wanted_by_blob"] = wanted
    if _defer:
        diag["by_defer"] = n_defer
    return [(i, j, float(cost_mat[i, j]), "mutual_match") for i, j in pairs], diag


def legacy_assign(live_list, blobs, wall_dt, contour_pts, cfg: TrackerConfig, frame_index: int):
    """Return list of (track_row, blob_col, cost, stage)."""
    if not live_list or not blobs:
        return [], {}
    cost_mat = _legacy_cost_matrix(live_list, blobs, wall_dt, contour_pts, cfg.hungarian_gate)
    rows, cols = linear_sum_assignment(cost_mat)
    out = [(int(r), int(c), float(cost_mat[r, c]), "hungarian_match")
           for r, c in zip(rows, cols) if cost_mat[r, c] < cfg.hungarian_gate]
    return out, {}



def _cur_hist_entry(t, f_idx):
    """True if t.velocity_history[-1] was appended for this frame's point (add_point appends (cur - prev)/dt)."""
    if not t.velocity_history:
        return False
    p = t.points[-1]
    dt = max(1, f_idx - t.prev_real_frame)
    vx, vy = (p["x"] - t.prev_real_x) / dt, (p["y"] - t.prev_real_y) / dt
    hx, hy = t.velocity_history[-1]
    return abs(hx - vx) < 1e-9 and abs(hy - vy) < 1e-9


def _velocity_swap_fixed(t1, t2, f_idx):
    """Legacy evaluate_and_apply_velocity_swap with two bugs fixed (11/21, full-length frame 1578-1579):
    1. the legacy version also swapped velocity_history, but only the CURRENT point changes hands -- the past points
       (whose velocities the history holds) stay with their tracks.  After a correct swap the slow track therefore
       carried the fast worm's baseline, and the next frame's correct assignment was swapped back.
    2. the baseline median included the current frame's (possibly wrong) velocity.
    Now: baseline = median of the history WITHOUT this frame's entry; on swap each track keeps its own history and
    only its last entry is replaced by the velocity of the point it receives."""
    if len(t1.points) < 2 or len(t2.points) < 2:
        return False
    if t1.points[-1]["frame"] != f_idx or t2.points[-1]["frame"] != f_idx:
        return False
    if t1.points[-1]["point_type"] != "local_detection" or t2.points[-1]["point_type"] != "local_detection":
        return False
    p1, p2 = t1.points[-1], t2.points[-1]
    if math.hypot(p1["x"] - p2["x"], p1["y"] - p2["y"]) > 45.0:
        return False
    c1, c2 = _cur_hist_entry(t1, f_idx), _cur_hist_entry(t2, f_idx)

    def base(t, cur):
        h = t.velocity_history[:-1] if cur else t.velocity_history
        if len(h) >= 3:
            return float(np.median([v[0] for v in h[-6:]])), float(np.median([v[1] for v in h[-6:]]))
        return t.prev_vx, t.prev_vy
    b1, b2 = base(t1, c1), base(t2, c2)
    dt1 = max(1, f_idx - t1.prev_real_frame); dt2 = max(1, f_idx - t2.prev_real_frame)
    vel = lambda p, t, dt: ((p["x"] - t.prev_real_x) / dt, (p["y"] - t.prev_real_y) / dt)
    err = lambda v, b: (v[0] - b[0]) ** 2 + (v[1] - b[1]) ** 2
    v11, v12 = vel(p1, t1, dt1), vel(p2, t1, dt1)
    v22, v21 = vel(p2, t2, dt2), vel(p1, t2, dt2)
    direct = err(v11, b1) + err(v22, b2)
    swapped = err(v12, b1) + err(v21, b2)
    if not (swapped + 35.0 < direct):
        return False
    t1.points[-1], t2.points[-1] = p2, p1
    p2["track_id"], p1["track_id"] = t1.track_id, t2.track_id
    for t, p, v, b, cur in ((t1, p2, v12, b1, c1), (t2, p1, v21, b2, c2)):
        t.last_real_x, t.last_real_y = p["x"], p["y"]
        t.private_x, t.private_y = p["x"], p["y"]
        t.vx = 0.70 * b[0] + 0.30 * v[0]
        t.vy = 0.70 * b[1] + 0.30 * v[1]
        if cur:
            t.velocity_history[-1] = v
    t1.last_blob, t2.last_blob = t2.last_blob, t1.last_blob
    return True


def _backward_swap_fixed(new_t, active_tracks, f_idx, swapped_this_frame):
    """legacy.check_backward_overlap_swap calling _velocity_swap_fixed."""
    if len(new_t.points) < 2:
        return False
    p0, p1 = new_t.points[0], new_t.points[1]
    dt = max(1, p1["frame"] - p0["frame"])
    vix, viy = (p1["x"] - p0["x"]) / dt, (p1["y"] - p0["y"]) / dt
    for k in range(1, 9):
        bf = p0["frame"] - k
        if bf < 0:
            break
        bx, by = p0["x"] - vix * k, p0["y"] - viy * k
        for to in active_tracks.values():
            if to.track_id == new_t.track_id or to.track_id in swapped_this_frame or new_t.track_id in swapped_this_frame:
                continue
            for pt in to.points:
                if pt["frame"] == bf and pt["point_type"] == "local_detection" and math.hypot(pt["x"] - bx, pt["y"] - by) <= 35.0:
                    if _velocity_swap_fixed(to, new_t, f_idx):
                        swapped_this_frame.add(to.track_id); swapped_this_frame.add(new_t.track_id)
                        return True
    return False

def run_tracking(frame_paths, roi, wall, detector_cfg, cfg=None, log=print, initial_state=None, read_raw=None):
    """Run online tracking (wrapper: installs the young-track radius patch when cfg.newseed_radius > 0)."""
    cfg = cfg or TrackerConfig()
    if cfg.newseed_radius <= 0:
        return _run_tracking_impl(frame_paths, roi, wall, detector_cfg, cfg, log, initial_state=initial_state, read_raw=read_raw)
    orig = legacy.AccurateTrack.get_predicted_center_and_range
    def patched(self, wall_dt, contour_pts, _o=orig, _r=cfg.newseed_radius, _n=cfg.newseed_n):
        px, py, R = _o(self, wall_dt, contour_pts)
        pts = self.points
        if len(pts) < 60 and sum(1 for p in pts if p.get("point_type") == "local_detection") < _n:
            R = max(R, _r)
        return px, py, R
    legacy.AccurateTrack.get_predicted_center_and_range = patched
    try:
        return _run_tracking_impl(frame_paths, roi, wall, detector_cfg, cfg, log, initial_state=initial_state, read_raw=read_raw)
    finally:
        legacy.AccurateTrack.get_predicted_center_and_range = orig


def _run_tracking_impl(frame_paths, roi, wall, detector_cfg, cfg=None, log=print, initial_state=None, read_raw=None):
    cfg = cfg or TrackerConfig()
    if not cfg.mhyp:
        return _run_tracking_core(frame_paths, roi, wall, detector_cfg, cfg, log, initial_state=initial_state, read_raw=read_raw)
    inner = legacy.AccurateTrack.get_predicted_center_and_range

    def hyp_pred(self, wall_dt, contour_pts, _o=inner):
        px, py, R = _o(self, wall_dt, contour_pts)
        hc = getattr(self, "_hyp_c", None)
        if hc is not None and hc[0] == self.last_real_frame + self.missed + 1:
            return hc[1], hc[2], R
        return px, py, R
    legacy.AccurateTrack.get_predicted_center_and_range = hyp_pred
    try:
        return _run_tracking_core(frame_paths, roi, wall, detector_cfg, cfg, log, initial_state=initial_state, read_raw=read_raw)
    finally:
        legacy.AccurateTrack.get_predicted_center_and_range = inner


def _mh_pos(t, name, f):
    """position of hypothesis `name` of lost track t at frame f (None = legacy extrapolation)"""
    H = t._hyp
    k = f - H["f0"] + 1                      # frames since the last real point (f0 - 1)
    if name == "extrap":
        return None
    if name == "stay":
        return H["p0"]
    n = int(name[4:])                        # "rideN"
    hp = H["host_path"]
    if k <= n:
        return hp.get(f) or H["host_pred"].get(f)
    base_f = H["f0"] + n - 1
    b = hp.get(base_f) or H["host_pred"].get(base_f)
    if b is None:
        return None
    return (b[0] + H["v0"][0] * (k - n), b[1] + H["v0"][1] * (k - n))


def _run_tracking_core(
    frame_paths: list[Path],
    roi: np.ndarray,
    wall: np.ndarray,
    detector_cfg: DetectorConfig,
    cfg: TrackerConfig | None = None,
    log: Callable[[str], None] = print,
    initial_state: dict | None = None,
    read_raw: Callable[[int], np.ndarray] | None = None,
) -> dict:
    """Run online tracking. Returns all tracks (unfiltered) plus diagnostics."""
    cfg = cfg or TrackerConfig()
    legacy.SEARCH_BASE = float(cfg.search_base_radius)   # 11/25：默认 16.0 = 原行为
    _prev_wall_phys = getattr(legacy, "WALL_SLIDE_PHYSICAL", False)
    _prev_wall_L = getattr(legacy, "WALL_BODY_L", 0.0)
    _prev_wait_damp = getattr(legacy, "FLUX_WAIT_DAMP", 1.0)
    legacy.WALL_SLIDE_PHYSICAL = bool(cfg.wall_slide_physical)
    legacy.FLUX_WAIT_DAMP = float(cfg.flux_wait_damp)
    if (cfg.wall_slide_physical or cfg.backward_soft_loss) and _os.environ.get("SCENE_SCALE_JSON"):
        import json as _json_w
        try:
            legacy.WALL_BODY_L = float(_json_w.loads(Path(_os.environ["SCENE_SCALE_JSON"]).read_text(encoding="utf-8"))["L"])
        except Exception:
            legacy.WALL_BODY_L = 0.0
    else:
        legacy.WALL_BODY_L = 0.0
    if cfg.det_raw:
        from dataclasses import replace as _rp0
        detector_cfg = _rp0(detector_cfg, **cfg.det_raw)
    if cfg.matcher == "legacy":
        assign = legacy_assign
    elif cfg.matcher == "legacy_shape":
        assign = shape_assign
    elif cfg.matcher == "mutual_shape":
        assign = mutual_shape_assign
    elif cfg.matcher == "mutual":
        from mutual_matcher import MutualConfig, mutual_assign
        mcfg = MutualConfig(**cfg.mutual)
        assign = lambda live, blobs, wdt, cpts, c, f: mutual_assign(live, blobs, wdt, cpts, c, f, mcfg)
    else:
        raise ValueError(f"Unknown matcher: {cfg.matcher}")

    wall_dt = cv2.distanceTransform(1 - (wall == 255).astype(np.uint8), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours((roi > 0).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    contour_pts = [c[:, 0, :].astype(np.float64) for c in contours if len(c) > 50]

    set_orient(cfg)
    import copy_context   # 11/28 reverse_copy hooks (20261125_A): both None/False unless a reverse_copy pass is running
    record_masks = copy_context.capture.get()
    reverse_pass = copy_context.reverse.get()
    frame_evidence = []
    frame_evidence_map = {}

    active: dict[int, legacy.AccurateTrack] = {}
    finished: list[legacy.AccurateTrack] = []
    next_id = 0
    diag_rows: list[dict] = []
    merge_log: list[dict] = []
    followers: dict[int, dict] = {}
    next_branch_id = BRANCH_ID_BASE
    branch_log: list[dict] = []
    ghost_log: list[dict] = []
    mf_groups: dict = {}
    mf_log: list[dict] = []
    trace_tracks: list[dict] = []
    trace_cands: list[dict] = []
    trace_blobs: list[dict] = []
    split_log: list[dict] = []
    os_log: list[dict] = []
    swap_log: list[dict] = []
    mh_log: list[dict] = []
    if cfg.detector_recursive != "off":
        from recursive_split import RecursiveSplitConfig
        rs_cfg = RecursiveSplitConfig(**cfg.recursive_split)
    t0 = time.time()
    _pcache: dict = {}
    _PATCH["get"] = _PATCH["cur"] = None
    import overlap_split as _OS0                     # 11/22 review: per-run state of the timeline hooks
    _OS0._STICKY.clear(); _OS0._OVERRIDE.clear(); _OS0._UNCERTAIN.clear(); _OS0._SWAP.clear()

    _TL = {"look": False, "sticky": {}, "log": []}
    _DIM = {"hist": []}                                # dim_seed: visible-component centroids of the last frames
    # 34 号修复 4：回溯重跑时按帧缓存与轨迹无关的结果（只在 break_backtrack + bk_fix 时）
    _BK_SPEED = cfg.break_backtrack and cfg.bk_fix and _os.environ.get("BK_NOSPEED") != "1"   # 诊断：BK_NOSPEED=1 只修 1、不提速
    _BKC = {"cands": {}, "cc": {}} if (_BK_SPEED and cfg.detector_recursive != "log") else None
    _BKFORCE = {}                                   # 35 号：frame -> [(track_id, x, y, pickled blob)] 断点处强制拿的候选
    _BKCL = {} if (cfg.break_backtrack and (cfg.bk_cand or cfg.bk_by_event)) else None   # 35/B21：换候选备选
    _UNUSED = [] if cfg.bk_by_event and not cfg.bk_safe_events else None   # 主 21：没人用的合格候选，供事件回溯
    _CMEM: dict = {}                                # B22 接触前冻结的外观/速度
    _HS = {"hs": set(), "hs_log": []}               # B22 → B21：highly suspicious 分开事件
    _fs_key = frame_store_key(cfg, detector_cfg)
    _nw = int(_os.environ.get("FRAME_WORKERS") or 0)
    _fcd = frame_cache_dir(cfg, detector_cfg, roi, wall)
    _cache_full = _fcd is not None and all((_fcd / (Path(p).name + ".pkl")).exists() for p in frame_paths)
    _fcd_write = _fcd is not None and reverse_pass is None   # reversed passes log reversed frame indices: read only
    _PF = _FramePrefetch(frame_paths, detector_cfg, rs_cfg if cfg.detector_recursive == "on" else None, cfg, roi, wall,
                         _nw) if _nw > 1 and cfg.detector_recursive != "log" and not _cache_full else None
    if FAST2:
        for k_ in [k_ for k_ in FRAME_STORE if k_[0] != _fs_key]:
            del FRAME_STORE[k_]

    def _new_track(blob, stage):
        nonlocal next_id
        nt = legacy.AccurateTrack(next_id, f_idx_now[0], blob, stage=stage)
        if cfg.dim_probation > 0 and stage in ("dim_seed", "rsplit_dim"):
            nt._probation = True
        active[next_id] = nt
        next_id += 1
    f_idx_now = [0]
    from seed_probation import WeakTrials
    weak_trials=WeakTrials() if cfg.weak_trial_frames else None
    weak_offers=[]
    fast_log: list[dict] = []
    coast_log: list[dict] = []
    dipole_log: list[dict] = []
    if (weak_trials or cfg.seed_start_open or cfg.bk_anomaly_events) and not cfg.bk_safe_events:
        raise ValueError("起点认领、弱块试用和异常回溯需要事件回溯入口")


    if read_raw is not None:
        _raw_lru: dict[int, np.ndarray] = {}
        _orig_read_raw = read_raw
        def read_raw(fi: int):
            fi = int(fi)
            if fi not in _raw_lru:
                if len(_raw_lru) >= 16:
                    _raw_lru.pop(next(iter(_raw_lru)))
                _raw_lru[fi] = _orig_read_raw(fi)
            return _raw_lru[fi]

    safe_events = None

    def safe_predict(t):   # 11/28: defined unconditionally; claim protection and split costs use them too
        return t.get_predicted_center_and_range(wall_dt, contour_pts)

    def measured_cost(t, b, prediction):
        px, py, radius = prediction
        cx, cy = _center_for(t, b, px, py, cfg)
        eff_r = radius
        if math.hypot(b.x-cx, b.y-cy) > eff_r:
            return math.inf
        tot = pair_terms(t, b, cx, cy, eff_r, cfg.shape_weights,
                         distance_decay=cfg.missed_distance_decay)["total"]
        if cfg.backward_soft_loss:
            tot += _backward_soft_loss(t, b, wall_dt, cfg)
        return tot

    def safe_cost(t, b, prediction):
        cost = measured_cost(t, b, prediction)
        return cost if cost < cfg.hungarian_gate else None
    if cfg.bk_safe_events:
        from event_recovery import EventRecovery
        def safe_update(t, f, b, cost):
            t.prev_real_x, t.prev_real_y, t.prev_real_frame = t.last_real_x, t.last_real_y, t.last_real_frame
            t.prev_vx, t.prev_vy = t.vx, t.vy
            is_ps = getattr(b, "source", "") == "pos_split"
            frozen = (t.vx, t.vy, list(t.velocity_history)) if cfg.split_freeze_velocity and is_ps else None
            vel_blend = (t.vx, t.vy, list(t.velocity_history), t.last_real_x, t.last_real_y, t.last_real_frame) if (cfg.split_vel_alpha > 0.0 and is_ps) else None
            t.add_point(f,b.x,b.y,b.area,b.brightness,"hungarian_match" if cfg.mutual_velocity_fix else "mutual_match",cost,blob=b)
            t.points[-1]["match_stage"] = "backtrack_free"
            if frozen is not None:
                t.vx,t.vy,t.velocity_history = frozen
            elif vel_blend is not None:
                _a = cfg.split_vel_alpha
                _dt = max(1, f - vel_blend[5])
                t.vx = (1.0 - _a) * vel_blend[0] + _a * ((b.x - vel_blend[3]) / _dt)
                t.vy = (1.0 - _a) * vel_blend[1] + _a * ((b.y - vel_blend[4]) / _dt)
                t.velocity_history = vel_blend[2]
            if getattr(t, "_ghost_recover", False) and getattr(b,"source","") not in ("dynamic","canny_split_dynamic","split_dynamic","rsplit_dim"):
                t._ghost_recover=False
                t._max_missed=None
            if getattr(t, "_flux_wait", False):
                t._flux_wait = False
                t._max_missed = None
            if cfg.online_ghost:
                t.points[-1]["_snap"]=(t.vx,t.vy,t.last_blob,list(t.velocity_history))
            if (cfg.memory_ref or cfg.memory_sim) and not (cfg.overlap_mem_skip and b.source=="pos_split"):
                mem_update(t,b,cfg)
        def safe_hold(t,f):
            t.prev_vx,t.prev_vy=t.vx,t.vy
            t.prev_real_x,t.prev_real_y,t.prev_real_frame=t.last_real_x,t.last_real_y,t.last_real_frame
            t.hold_or_extrapolate_step(f,wall_dt,contour_pts,"optical_fading_hold")
        safe_events = EventRecovery(cfg, safe_predict, safe_cost, safe_update, safe_hold, measured_cost)

    if initial_state is not None:
        active.update(initial_state.get("active", {}))
        next_id = int(initial_state.get("next_id", next_id))
        if "dim_hist" in initial_state:
            _DIM["hist"] = list(initial_state["dim_hist"])
        if "os_log" in initial_state:
            os_log.extend(initial_state["os_log"])
        if safe_events is not None and "init_hook" in initial_state:
            initial_state["init_hook"](safe_events, active)

    def _step(f_idx, f_path):
        nonlocal next_id, next_branch_id
        f_idx_now[0] = f_idx
        weak_offers.clear()
        for t in active.values():
            t.prev_vx, t.prev_vy = t.vx, t.vy
            t.prev_real_x, t.prev_real_y = t.last_real_x, t.last_real_y
            t.prev_real_frame = t.last_real_frame

        if cfg.merge_freeze:
            MF.snapshot_frame_start(active)
        raw = cv2.imread(str(f_path), cv2.IMREAD_GRAYSCALE)
        enh = cv2.multiply(raw, cfg.contrast_factor)
        if cfg.merge_freeze:
            MF._ENH = enh
        if cfg.patch_sim != "off":
            _pcache[f_idx] = enh
            for k in [k for k in _pcache if k < f_idx - 40]:
                del _pcache[k]
            _PATCH["get"], _PATCH["cur"] = _pcache.get, enh
        _cached = frame_cache_get(_fcd, f_path) if _fcd is not None else None
        if _cached is not None:   # split rows carry the writer's frame index; windows start at different frames
            _cached = (_cached[0], _cached[1], [dict(r, frame=f_idx) if "frame" in r else r for r in _cached[2]])
        if _cached is not None and FRAME_CACHE_VERIFY and f_idx % FRAME_CACHE_VERIFY == 0:
            _, _c2, _r2, _w2 = _frame_cands(raw, enh, f_idx, detector_cfg, rs_cfg if cfg.detector_recursive == "on" else None,
                                            cfg, roi, wall)
            if not same_value(_cached, (_c2, _r2, _w2)):
                raise RuntimeError(f"FRAME_CACHE_DIR: cached candidates differ from a fresh computation at frame {f_idx}")
        if _cached is not None:
            det_res = None
            cands, rs_replaced, _rows = _cached
            split_log.extend(_rows)
            if FAST2:
                import pickle as _pk
                FRAME_STORE[(_fs_key, str(f_path))] = _pk.dumps(
                    (cands, rs_replaced if cfg.detector_recursive == "on" else []), protocol=_pk.HIGHEST_PROTOCOL)
        elif _PF is not None:   # 11/24 FRAME_WORKERS: computed ahead by worker processes (same function, see _frame_cands)
            det_res = None
            cands, rs_replaced, _rows, _b1 = _PF.get(f_idx)
            split_log.extend(_rows)
            if FAST2:
                FRAME_STORE[(_fs_key, str(f_path))] = _b1
            if _fcd_write:
                frame_cache_put(_fcd, f_path, cands, rs_replaced, _rows)
        elif initial_state is not None and f_idx in initial_state.get("cands_by_f", {}):
            import pickle as _pk
            det_res = None
            cands, rs_replaced, _rows = _pk.loads(initial_state["cands_by_f"][f_idx])
            split_log.extend(_rows)
        elif _BKC is not None and f_idx in _BKC["cands"]:   # 34 号修复 4：回溯重跑同一帧，候选和第一次算的一样
            import pickle as _pk
            det_res = None
            cands, rs_replaced, _rows = _pk.loads(_BKC["cands"][f_idx])
            split_log.extend(_rows)
            if FAST2:
                FRAME_STORE[(_fs_key, str(f_path))] = _pk.dumps(
                    (cands, rs_replaced if cfg.detector_recursive == "on" else []), protocol=_pk.HIGHEST_PROTOCOL)
        else:
            det_res, cands, rs_replaced, _rows = _frame_cands(
                raw, enh, f_idx, detector_cfg, rs_cfg if cfg.detector_recursive == "on" else None, cfg, roi, wall)
            if _fcd_write:
                frame_cache_put(_fcd, f_path, cands, rs_replaced, _rows)
            if _BKC is not None:
                import pickle as _pk
                _BKC["cands"][f_idx] = _pk.dumps((cands, rs_replaced, _rows), protocol=_pk.HIGHEST_PROTOCOL)
                for k_ in [k_ for k_ in _BKC["cands"] if k_ < f_idx - cfg.bk_k - 2]:
                    del _BKC["cands"][k_]
            split_log.extend(_rows)
            if FAST2:
                import pickle as _pk
                FRAME_STORE[(_fs_key, str(f_path))] = _pk.dumps(
                    (cands, rs_replaced if cfg.detector_recursive == "on" else []), protocol=_pk.HIGHEST_PROTOCOL)
        live = [t for t in active.values() if not getattr(t, "riding", False) and getattr(t, "_merge", None) is None]
        walker_count = len(live)
        if reverse_pass is not None:
            live = live + reverse_pass.competitors(f_idx, live, wall_dt, contour_pts, enh=enh, detector_cfg=detector_cfg)
        if cfg.mhyp:
            _mh_select(live, cands, active, wall_dt, contour_pts, cfg, f_idx)
        prev_blob = {t.track_id: t.last_blob for t in live}
        prev_blob_f = {t.track_id: t.last_real_frame for t in live}   # frame of that blob (orientation reference age)
        if cfg.dynamic_continuation and live:
            dyn_live = [t for t in live if not getattr(t, "_ghost_recover", False)]
            dyn_new = _dynamic_continuation_blobs(dyn_live, cands, enh, roi, wall, wall_dt, contour_pts,
                                                  detector_cfg, cfg)
            if cfg.detector_recursive == "on" and rs_replaced:
                # 11/18 fix: a component already replaced by its split pieces must not come back whole through the
                # continuation search (the 6 px duplicate check misses it when its centroid lies between the pieces)
                dyn_new = [b for b in dyn_new if not _in_components(b, rs_replaced)]
            cands = cands + dyn_new
        if cfg.contact_coast and cfg.dynamic_continuation and live:
            coast_proxies = []
            for t in live:
                _co = getattr(t, "_coast", None)
                if _co is None or not (1 <= f_idx - _co["f"] <= cfg.contact_coast_max):
                    continue
                dt_c = f_idx - _co["f"]
                cpx, cpy = _co["x"] + _co["vx"] * dt_c, _co["y"] + _co["vy"] * dt_c
                px0, py0, _ = t.get_predicted_center_and_range(wall_dt, contour_pts)
                if math.hypot(cpx - px0, cpy - py0) >= 6.0:
                    prox = legacy.AccurateTrack(t.track_id, f_idx - 1, _co["blob"], stage="mutual_match")
                    prox.last_real_x, prox.last_real_y = cpx, cpy
                    prox.vx = prox.vy = 0.0
                    if cfg.clean_state_anchor:
                        prox.missed = min(4, max(0, dt_c // 2))
                    coast_proxies.append(prox)
            if coast_proxies:
                coast_dyn = _dynamic_continuation_blobs(coast_proxies, cands, enh, roi, wall, wall_dt, contour_pts,
                                                        detector_cfg, cfg)
                if cfg.detector_recursive == "on" and rs_replaced:
                    coast_dyn = [b for b in coast_dyn if not _in_components(b, rs_replaced)]
                cands = cands + coast_dyn
        if cfg.dynamic_continuation and cfg.merge_freeze and cfg.merge_dyn_cands:
            frozen = [MF.frozen_proxy(t, f_idx, cfg) for t in active.values() if getattr(t, "_merge", None) is not None]
            if frozen:
                cands = cands + _dynamic_continuation_blobs(frozen, cands, enh, roi, wall, wall_dt, contour_pts,
                                                           detector_cfg, cfg)
        if cfg.merge_split == "median_dyn":
            cands = _median_dyn_split(cands, enh, cfg, merge_log, f_idx)
        if cfg.merge_split == "canny":
            cands = _canny_merge_check(live, cands, enh, wall_dt, contour_pts, cfg, merge_log, f_idx)
        os_forced = []
        if cfg.overlap_split != "off":
            import overlap_split as OS
            os_kw = dict(cfg.overlap_cfg)
            if cfg.no_split_claim_priority:
                os_kw["clean_member_priority"] = True
            if cfg.os_multi_member_fix:
                os_kw["multi_member_model_select"] = True
            os_cfg = OS.OverlapSplitConfig(**os_kw)
            if os_cfg.method == "gmm_joint":
                OS.remember(f_idx, enh, os_cfg.tmpl_back)
            if live:
                os_live = [t for t in live if not getattr(t, "_probation", False)] if cfg.dim_probation > 0 else live
                cands, os_forced = OS.apply(enh, os_live, cands, rs_replaced if cfg.detector_recursive == "on" else None,
                                            wall_dt, contour_pts, detector_cfg, os_cfg, f_idx, os_log,
                                            cfg.overlap_split == "on", _tag)
                if cfg.os_direct_check and os_forced:
                    os_forced = _os_direct_check(os_forced, live, cands, wall_dt, contour_pts, cfg, f_idx, os_log)
                if cfg.no_split_claim_priority and os_forced:
                    # 久丢刚抓 1 个碎点恢复（或仍在久丢）的未稳轨，不能在单虫量级块（share < 0.95）上寄生强切干净连续轨的虫
                    drop_kids = set()
                    for r_os in reversed(os_log):
                        if r_os.get("frame") != f_idx:
                            break
                        if r_os.get("action") == "split" and int(r_os.get("members", 0)) == 2 and float(r_os.get("share") or 9.0) < 0.95:
                            m_ids = [int(x) for x in str(r_os.get("tracks", "")).split(";") if x.isdigit()]
                            if len(m_ids) == 2:
                                m_map = {t.track_id: (t, b) for t, b in os_forced if t.track_id in m_ids}
                                if len(m_map) == 2:
                                    (ta_, ba_), (tb_, bb_) = m_map[m_ids[0]], m_map[m_ids[1]]
                                    ca_, cb_ = _has_clean_continuity(ta_, f_idx), _has_clean_continuity(tb_, f_idx)
                                    ua_ = ta_.missed >= 2 or (_recovering(ta_, k=2, gap_min=3) and float(ta_.last_blob.area) <= 24)
                                    ub_ = tb_.missed >= 2 or (_recovering(tb_, k=2, gap_min=3) and float(tb_.last_blob.area) <= 24)
                                    if ca_ and ub_ and not cb_:
                                        if bb_ is not None:
                                            drop_kids.add(id(bb_))
                                        os_forced = [(t, None if t is tb_ else b) for t, b in os_forced]
                                    elif cb_ and ua_ and not ca_:
                                        if ba_ is not None:
                                            drop_kids.add(id(ba_))
                                        os_forced = [(t, None if t is ta_ else b) for t, b in os_forced]
                    if drop_kids:
                        cands = [b for b in cands if id(b) not in drop_kids]
                if cfg.contact_coast and not cfg.os_protect_children and os_forced:
                    # 带有接触前干净 coast 假设的轨，如果强制切分子块已被拉偏，而 coast 预测处已出现独立的非切分暗虫块，则解除强制绑定
                    other_kids = [(t.track_id, b.x, b.y) for t, b in os_forced if b is not None]
                    new_os_forced = []
                    unbind_kids = set()
                    for t, kid in os_forced:
                        _co = getattr(t, "_coast", None)
                        if kid is not None and _co is not None and 1 <= f_idx - _co["f"] <= cfg.contact_coast_max:
                            dt_c = f_idx - _co["f"]
                            cpx, cpy = _co["x"] + _co["vx"] * dt_c, _co["y"] + _co["vy"] * dt_c
                            Rc = min(36.0, float(legacy.SEARCH_BASE) + 2.5 * dt_c)
                            if math.hypot(kid.x - cpx, kid.y - cpy) > 0.70 * float(legacy.SEARCH_BASE):
                                prox = legacy.AccurateTrack(t.track_id, f_idx - 1, _co["blob"], stage="mutual_match")
                                alts = [
                                    b for b in cands
                                    if getattr(b, "source", "") != "pos_split"
                                    and math.hypot(b.x - cpx, b.y - cpy) <= Rc
                                    and all(math.hypot(b.x - ox, b.y - oy) >= cfg.seed_iso_px for oid, ox, oy in other_kids if oid != t.track_id)
                                    and pair_terms(prox, b, cpx, cpy, Rc, cfg.shape_weights, orient_k=max(1, f_idx - _co.get("bf", _co["f"])))["total"] <= cfg.bk_event_cost
                                ]
                                if alts:
                                    unbind_kids.add(id(kid))
                                    continue  # 解绑：移除被拉偏的切分子块，交由普通互选或 Step 4 coast_reacquire 拾取该独立块
                        new_os_forced.append((t, kid))
                    if unbind_kids:
                        cands = [b for b in cands if id(b) not in unbind_kids]
                    os_forced = new_os_forced
                if cfg.protect_continuous_claims and not cfg.os_protect_children and any(b is not None and (t.missed or (cfg.no_split_claim_priority and not _has_clean_continuity(t, f_idx))) for t, b in os_forced):
                    reserved = {id(b) for _, b in os_forced if b is not None}
                    unforced = [b for b in cands if id(b) not in reserved]
                    available = unforced + [b for t, b in os_forced if b is not None and (t.missed or (cfg.no_split_claim_priority and not _has_clean_continuity(t, f_idx)))]
                    already_matched = {t.track_id for t, b in os_forced if b is not None and (_has_clean_continuity(t, f_idx) if cfg.no_split_claim_priority else not t.missed)}
                    protected_blobs = set()
                    for t in live:
                        is_clean = _has_clean_continuity(t, f_idx) if cfg.no_split_claim_priority else (not t.missed and t.last_real_frame == f_idx - 1)
                        if not is_clean or t.track_id in already_matched:
                            continue
                        prediction = safe_predict(t)
                        good = [(cost, id(b)) for b in available
                                if (cost := safe_cost(t, b, prediction)) is not None and cost <= cfg.bk_event_cost]
                        if good:
                            protected_blobs.add(min(good, key=lambda pair: pair[0])[1])
                    os_forced = [(t, b) for t, b in os_forced if b is None or id(b) not in protected_blobs]
                if cfg.mem_contact_check:
                    _mem_contact_step(f_idx, live, os_log, os_forced, _CMEM, _HS, cfg)
        if _BKFORCE and f_idx in _BKFORCE:      # 35 号：回溯选定（或正在试）的“这条轨道这一帧拿这个候选”
            import pickle as _pk
            for tid_, bx_, by_, bpk_ in _BKFORCE[f_idx]:
                T_ = next((t for t in live if t.track_id == tid_), None)
                if T_ is None:
                    continue
                b_ = next((b for b in cands if b.x == bx_ and b.y == by_), None)
                if b_ is None:                  # 放宽半径后才找到的动态块，原世界的候选里没有
                    b_ = _pk.loads(bpk_)
                    cands = cands + [b_]
                os_forced = [(t, b) for t, b in os_forced if t is not T_ and b is not b_]
                os_forced.append((T_, b_))
        if _BKCL is not None and not cfg.bk_safe_events:
            _BKCL[f_idx] = list(cands)
            _cl_keep = cfg.bk_event_hist if cfg.bk_by_event else cfg.bk_k
            for k_ in [k_ for k_ in _BKCL if k_ < f_idx - _cl_keep - 2]:
                del _BKCL[k_]
        mf_used, mf_handled = set(), set()
        if cfg.merge_freeze:
            was_merging = [t for t in active.values() if getattr(t, "_merge", None) is not None]
            mf_used, mf_handled = MF.process_groups(active, cands, mf_groups, cfg, f_idx, mf_log)
            live = live + [t for t in was_merging if t._merge is None and t.track_id not in mf_handled]
        assigned: set[int] = set(mf_used)
        matched: set[int] = set(mf_handled)

        if cfg.detector_recursive == "log":
            _recursive_split_log(enh, detector_cfg, rs_cfg, det_res, live, wall_dt, contour_pts, f_idx, split_log)
        if cfg.trace:   # snapshot before assignment changes track state
            snap = _trace_snapshot(live, cands, wall_dt, contour_pts, cfg, f_idx)
        if cfg.single_retire_shared > 0:
            K = cfg.single_retire_shared
            for t, b in os_forced:
                if b is None and len(t.points) >= K and all(p.get("match_stage") == "pos_split" for p in t.points[-K:]):
                    t._retire_now = True
        if cfg.single_retire > 0:
            losers_now = {id(t) for t, b in os_forced if b is None}
            for t in live:
                if id(t) in losers_now:
                    t._single_lose = getattr(t, "_single_lose", 0) + 1
                    if t._single_lose >= cfg.single_retire:
                        t._retire_now = True
                else:
                    t._single_lose = 0
        def _assign_tiered(sub_live, sub_cands):
            if cfg.dim_probation <= 0 or not any(getattr(t, "_probation", False) for t in sub_live):
                return assign(sub_live, sub_cands, wall_dt, contour_pts, cfg, f_idx)
            est_idx = [i for i, t in enumerate(sub_live) if not getattr(t, "_probation", False)]
            prob_idx = [i for i, t in enumerate(sub_live) if getattr(t, "_probation", False)]
            est_live = [sub_live[i] for i in est_idx]
            est_pairs, diag = assign(est_live, sub_cands, wall_dt, contour_pts, cfg, f_idx) if est_live else ([], {})
            mapped_pairs = [(est_idx[r], c, cost, stg) for r, c, cost, stg in est_pairs]
            taken_c = {c for _, c, _, _ in mapped_pairs}
            taken_xy = [(sub_cands[c].x, sub_cands[c].y) for c in taken_c]
            est_wanted_ids = set()
            if diag and "wanted_by_blob" in diag:
                for bid, tids in diag["wanted_by_blob"].items():
                    if tids:
                        est_wanted_ids.add(bid)
            rem_c = [
                c for c, b in enumerate(sub_cands)
                if c not in taken_c
                and id(b) not in est_wanted_ids
                and all(math.hypot(b.x - tx, b.y - ty) >= cfg.seed_iso_px for tx, ty in taken_xy)
            ]
            if prob_idx and rem_c:
                prob_live = [sub_live[i] for i in prob_idx]
                rem_blobs = [sub_cands[c] for c in rem_c]
                p_pairs, _ = assign(prob_live, rem_blobs, wall_dt, contour_pts, cfg, f_idx)
                mapped_pairs += [(prob_idx[r], rem_c[c], cost, stg) for r, c, cost, stg in p_pairs]
            return mapped_pairs, diag

        if os_forced:
            # 11/20 overlap_split assign="direct": the split fixed identity; members and their children skip the vote
            kid_idx = {id(b): i for i, b in enumerate(cands)}
            f_rows = {id(t) for t, b in os_forced if b is not None or not cfg.os_loser_vote}
            f_cols = {kid_idx[id(b)] for _, b in os_forced if b is not None}
            keep_idx = [i for i in range(len(cands)) if i not in mf_used and i not in f_cols]
            live_v = [t for t in live if id(t) not in f_rows]
            pairs, frame_diag = _assign_tiered(live_v, [cands[i] for i in keep_idx])
            row_of = {id(t): r for r, t in enumerate(live)}
            pairs = [(row_of[id(live_v[r])], keep_idx[c], cost, stage) for r, c, cost, stage in pairs]
            if cfg.os_multi_member_fix:
                def _forced_real_cost(t_f, b_f):
                    px_f, py_f, r_f = t_f.get_predicted_center_and_range(wall_dt, contour_pts)
                    cx_f, cy_f = _center_for(t_f, b_f, px_f, py_f, cfg)
                    return float(pair_terms(t_f, b_f, cx_f, cy_f, max(r_f, 1.0), cfg.shape_weights,
                                            distance_decay=cfg.missed_distance_decay)["total"])
                pairs += [(row_of[id(t)], kid_idx[id(b)], _forced_real_cost(t, b), "mutual_match") for t, b in os_forced if b is not None]
            else:
                pairs += [(row_of[id(t)], kid_idx[id(b)], 0.0, "mutual_match") for t, b in os_forced if b is not None]
        elif mf_used:
            keep_idx = [i for i in range(len(cands)) if i not in mf_used]
            pairs, frame_diag = _assign_tiered(live, [cands[i] for i in keep_idx])
            pairs = [(r, keep_idx[c], cost, stage) for r, c, cost, stage in pairs]
        else:
            pairs, frame_diag = _assign_tiered(live, cands)
        if reverse_pass is not None:
            pairs = reverse_pass.adjudicate(f_idx, raw, enh, cands, live, pairs, walker_count, wall_dt, contour_pts)
            live = live[:walker_count]
        wanted_by_blob = frame_diag.pop("wanted_by_blob", {}) if frame_diag else {}
        anomaly_tracks=set()
        if cfg.bk_anomaly_events:
            winners={id(cands[c]):live[r].track_id for r,c,_,_ in pairs}
            live_by_id={t.track_id:t for t in live}
            for b in cands:
                voters=wanted_by_blob.get(id(b),set())
                if len(voters)<2:continue
                for tid in voters:
                    if tid not in live_by_id:   # 11/30 reverse_copy: a forward competitor (rebuilt every frame) keeps no ledger
                        continue
                    safe_events.add_anomaly(tid,f_idx,'competition',b.x,b.y,
                        peers=';'.join(str(i) for i in sorted(voters-{tid})),winner=winners.get(id(b)),
                        source=getattr(b,'source','detector'))
                    anomaly_tracks.add(tid)
                    safe_events.remember(f_idx,live_by_id[tid])
        if cfg.trace:
            taken = {c: live[r].track_id for r, c, _, _ in pairs}
            got = {live[r].track_id: (c, cost) for r, c, cost, _ in pairs}
            for row in snap["tracks"]:
                c_cost = got.get(row["track_id"])
                row["matched_blob"] = c_cost[0] if c_cost else -1
                row["matched_cost"] = c_cost[1] if c_cost else np.nan
                trace_tracks.append(row)
            for row in snap["cands"]:
                row["taken_by"] = taken.get(row["blob"], -1)
                trace_cands.append(row)
            for c_idx, b in enumerate(cands):
                trace_blobs.append({"frame": f_idx, "blob": c_idx, "x": b.x, "y": b.y, "area": b.area,
                                    "brightness": b.brightness, "source": getattr(b, "source", ""),
                                    "bx0": getattr(b, "x0", -1), "by0": getattr(b, "y0", -1),
                                    "bw": b.mask.shape[1] if getattr(b, "mask", None) is not None else -1,
                                    "bh": b.mask.shape[0] if getattr(b, "mask", None) is not None else -1,
                                    "rsplit": bool(getattr(b, "rsplit", False)), "taken_by": taken.get(c_idx, -1)})
        competed = set()
        if safe_events is not None:
            for owners in wanted_by_blob.values():
                if len(owners)>1:
                    competed.update(owners)
        for r, c, cost, stage in pairs:
            t, b = live[r], cands[c]
            if cfg.bk_anomaly_events:
                dt=max(1,f_idx-t.last_real_frame)
                speed=math.hypot(b.x-t.last_real_x,b.y-t.last_real_y)/dt
                source=getattr(b,'source','detector')
                effective=safe_cost(t,b,safe_predict(t)) if source=='pos_split' else cost
                kinds=[]
                if speed>cfg.bk_anomaly_jump_px:kinds.append('jump')
                if effective is None or effective>cfg.bk_event_cost:kinds.append('weak_match')
                for kind in kinds:
                    safe_events.add_anomaly(t.track_id,f_idx,kind,b.x,b.y,cost=effective,speed=speed,source=source)
                    anomaly_tracks.add(t.track_id)
            if safe_events is not None and (t.track_id in anomaly_tracks or t.track_id in competed or cost > cfg.bk_event_cost or getattr(b, "source", "") == "pos_split"):
                safe_events.remember(f_idx, t)
            elif safe_events is not None and cfg.bk_pair_compare:
                safe_events.remember_now(f_idx, t)
            _is_ps = getattr(b, "source", "") == "pos_split"
            _frz = (t.vx, t.vy, list(t.velocity_history)) if (cfg.split_freeze_velocity and _is_ps) else None
            _vbl = (t.vx, t.vy, list(t.velocity_history), t.last_real_x, t.last_real_y, t.last_real_frame) if (cfg.split_vel_alpha > 0.0 and _is_ps) else None
            if cfg.contact_coast:
                # 统一干净状态锚点保护：接触切分（pos_split），或开启 clean_state_anchor 时的弱配对 / 面积骤塌碎点，均不覆盖接触前干净锚点
                _co = getattr(t, "_coast", None)
                is_degraded = getattr(b, "source", "") == "pos_split"
                if not is_degraded and cfg.clean_state_anchor and not getattr(t, "_probation", False):
                    clean_hist = [
                        p for p in t.points[-12:]
                        if p.get("point_type") == "local_detection"
                        and not str(p.get("match_stage", "")).startswith("pos_split")
                        and float(p.get("match_cost") or 0.0) <= cfg.bk_event_cost
                    ]
                    if len(clean_hist) >= 4:
                        med_a = float(np.median([float(p.get("local_detection_area") or 0.0) for p in clean_hist[-6:]]))
                        if cost > cfg.bk_event_cost or (not cfg.coast_keep_real_obs and med_a >= 30.0 and float(b.area) < 0.48 * med_a):
                            is_degraded = True
                if is_degraded:
                    if _co is None:
                        clean_pts = [
                            p for p in t.points
                            if p.get("point_type") == "local_detection"
                            and not str(p.get("match_stage", "")).startswith("pos_split")
                            and (not cfg.clean_state_anchor or float(p.get("match_cost") or 0.0) <= cfg.bk_event_cost)
                        ]
                        if len(clean_pts) >= 3:
                            cvx, cvy = float(t.prev_vx), float(t.prev_vy)
                            if math.hypot(cvx, cvy) < 0.8:
                                tail_c = clean_pts[-6:]
                                steps_c = [
                                    ((b_p["x"] - a_p["x"]) / max(1, b_p["frame"] - a_p["frame"]),
                                     (b_p["y"] - a_p["y"]) / max(1, b_p["frame"] - a_p["frame"]))
                                    for a_p, b_p in zip(tail_c[:-1], tail_c[1:])
                                    if 1 <= b_p["frame"] - a_p["frame"] <= 3
                                ]
                                if steps_c:
                                    cvx = float(np.median([s[0] for s in steps_c]))
                                    cvy = float(np.median([s[1] for s in steps_c]))
                            if math.hypot(cvx, cvy) >= 1.2:
                                anc = clean_pts[-1]
                                t._coast = {
                                    "x": float(anc["x"]), "y": float(anc["y"]), "f": int(anc["frame"]),
                                    "vx": cvx, "vy": cvy, "blob": prev_blob.get(t.track_id, t.last_blob),
                                    "bf": int(prev_blob_f.get(t.track_id, t.last_real_frame)),
                                    "last": f_idx,
                                }
                    elif f_idx - _co["f"] <= cfg.contact_coast_max:
                        _co["last"] = f_idx
                    else:
                        t._coast = None
                elif _co is not None and f_idx - _co["last"] >= 2:
                    t._coast = None              # 恢复正常观测满两帧，干净滑行假设自然退场
            # mutual matches update the velocity history exactly like Hungarian matches
            # (the original add_point only does that for stage "hungarian_match")
            t.add_point(f_idx, b.x, b.y, b.area, b.brightness,
                        "hungarian_match" if stage == "mutual_match" and cfg.mutual_velocity_fix else stage, cost, blob=b)
            if t.track_id in competed:
                t.points[-1]["_bk_competed"] = True
            if stage == "mutual_match":
                t.points[-1]["match_stage"] = "mutual_match"
            if getattr(b, "source", "") in ("dynamic", "canny_split_dynamic", "split_dynamic"):
                t.points[-1]["match_stage"] = "dynamic_continuation"
            if getattr(b, "source", "") == "rsplit_dim":
                t.points[-1]["match_stage"] = "rsplit_dim_continuation"
            if getattr(b, "source", "") == "pos_split":
                t.points[-1]["match_stage"] = "pos_split"
            if cfg.mhyp and getattr(t, "_hyp", None):
                _mh_resolve(t, f_idx, mh_log)
            if _frz is not None:
                t.vx, t.vy, t.velocity_history = _frz[0], _frz[1], _frz[2]
            elif _vbl is not None:
                _a = cfg.split_vel_alpha
                _dt = max(1, f_idx - _vbl[5])
                t.vx = (1.0 - _a) * _vbl[0] + _a * ((b.x - _vbl[3]) / _dt)
                t.vy = (1.0 - _a) * _vbl[1] + _a * ((b.y - _vbl[4]) / _dt)
                t.velocity_history = _vbl[2]
            if getattr(b, "source", "").startswith("canny_split"):
                t.points[-1]["match_stage"] = t.points[-1]["match_stage"] + "+canny_split"   # label only; velocity logic unchanged
            if getattr(t, "_ghost_recover", False) and getattr(b, "source", "") not in (
                    "dynamic", "canny_split_dynamic", "split_dynamic", "rsplit_dim"):
                t._ghost_recover = False
                t._max_missed = None
            if getattr(t, "_flux_wait", False):     # 11/30: waited inside a merged blob and got a real point again
                t._flux_wait = False
                t._max_missed = None
            if (cfg.memory_ref or cfg.memory_sim) and not (cfg.overlap_mem_skip and getattr(b, "source", "") == "pos_split"):
                mem_update(t, b, cfg)
            if getattr(t, "_probation", False):
                real_pts = [p for p in t.points if p.get("point_type") == "local_detection"]
                if len(real_pts) >= cfg.dim_probation and math.hypot(
                    real_pts[-1]["x"] - real_pts[0]["x"], real_pts[-1]["y"] - real_pts[0]["y"]
                ) >= cfg.dim_move:
                    t._probation = False
            matched.add(t.track_id)
            assigned.add(c)
        if cfg.merge_freeze:
            MF.detect_entries(live, cands, pairs, matched, active, mf_groups, cfg, f_idx, wall_dt, contour_pts, mf_log)
        if frame_diag:
            frame_diag["frame"] = f_idx
            diag_rows.append(frame_diag)
        if cfg.merge_branching and cfg.branch_confirm == "first":
            _branch_step(live, active, cands, pairs, matched, assigned, prev_blob, followers, branch_log,
                         enh, wall_dt, contour_pts, cfg, f_idx)
        if cfg.merge_branching and cfg.branch_confirm == "stable":
            next_branch_id = _branch_ride_and_spawn(live, active, cands, pairs, matched, assigned, prev_blob,
                                                    branch_log, enh, wall_dt, contour_pts, cfg, f_idx, next_branch_id)

        # Step 4: rescue (optional), hold, retire -- original logic.
        to_retire = []
        claimed_rescue = []
        hung_coords = [(cands[c].x, cands[c].y) for c in assigned]
        if cfg.contact_coast:
            # 先为所有带活跃 _coast 且本帧失配的轨收集 coast 预测处的独立无主候选，唯一互认才接，绝不抢已占块
            coast_claims: dict[int, list[tuple[int, float]]] = {}
            cand_claimants: dict[int, list[int]] = {}
            for t in live:
                if t.track_id in matched:
                    continue
                _co = getattr(t, "_coast", None)
                if _co is None or not (1 <= f_idx - _co["f"] <= cfg.contact_coast_max):
                    continue
                dt_c = f_idx - _co["f"]
                cpx, cpy = _co["x"] + _co["vx"] * dt_c, _co["y"] + _co["vy"] * dt_c
                Rc = min(40.0 if cfg.clean_state_anchor else 36.0, float(legacy.SEARCH_BASE) + (3.2 if cfg.clean_state_anchor else 2.5) * dt_c)
                prox = legacy.AccurateTrack(t.track_id, f_idx - 1, _co["blob"], stage="mutual_match")
                for ci, cb in enumerate(cands):
                    if ci in assigned or getattr(cb, "source", "") == "pos_split":
                        continue
                    if any(math.hypot(cb.x - hx, cb.y - hy) < cfg.seed_iso_px for hx, hy in hung_coords):
                        continue
                    dx, dy = cb.x - cpx, cb.y - cpy
                    if math.hypot(dx, dy) > Rc:
                        continue
                    if cfg.coast_forward_gate:
                        speed = math.hypot(_co["vx"], _co["vy"])
                        # 滑行仅因横向/领先误差放宽。快虫的邻近慢峰不能在身后很远处被接走。
                        if speed * dt_c > legacy.SEARCH_BASE and (
                            dx * _co["vx"] + dy * _co["vy"] < -0.65 * legacy.SEARCH_BASE * speed
                        ):
                            continue
                    ccost = pair_terms(prox, cb, cpx, cpy, Rc, cfg.shape_weights, orient_k=max(1, f_idx - _co.get("bf", _co["f"])))["total"]
                    if ccost <= cfg.bk_event_cost:
                        coast_claims.setdefault(t.track_id, []).append((ci, ccost))
                        cand_claimants.setdefault(ci, []).append(t.track_id)
            live_map_c = {t.track_id: t for t in live}
            for tid_c, opts_c in coast_claims.items():
                opts_c.sort(key=lambda z: z[1])
                ci_best, cost_best = opts_c[0]
                if len(cand_claimants.get(ci_best, [])) != 1:
                    continue
                if len(opts_c) >= 2 and opts_c[1][1] - cost_best < 0.05:
                    continue
                t = live_map_c[tid_c]
                _co = t._coast
                cb = cands[ci_best]
                # 剔除接触/降级期间被拉偏的假点（偏离干净锚点连线 > 8 px 的降级点弹出留空，不保留错拉坐标）
                dt_tot = max(1, f_idx - _co["f"])
                ux, uy = (cb.x - _co["x"]) / dt_tot, (cb.y - _co["y"]) / dt_tot
                kept_pts = []
                for p in t.points:
                    if p["frame"] <= _co["f"]:
                        kept_pts.append(p)
                    elif (cfg.coast_keep_nonsplit and p.get("point_type") == "local_detection"
                          and not str(p.get("match_stage", "")).startswith("pos_split")):
                        kept_pts.append(p)   # Q20: a real non-split observation is never dropped by the coast prune
                    elif p.get("point_type") == "local_detection" and (
                        str(p.get("match_stage", "")).startswith("pos_split")
                        or (cfg.clean_state_anchor and not cfg.coast_keep_real_obs)
                    ):
                        ex = _co["x"] + ux * (p["frame"] - _co["f"])
                        ey = _co["y"] + uy * (p["frame"] - _co["f"])
                        if math.hypot(p["x"] - ex, p["y"] - ey) <= 8.0:
                            kept_pts.append(p)
                        elif safe_events is not None and p["frame"] in safe_events.owners:
                            xy_old = (p["x"], p["y"])
                            if xy_old in safe_events.owners[p["frame"]]:
                                safe_events.owners[p["frame"]][xy_old].discard(t.track_id)
                                if not safe_events.owners[p["frame"]][xy_old]:
                                    del safe_events.owners[p["frame"]][xy_old]
                t.points = kept_pts
                last_r = next(p for p in reversed(t.points) if p.get("point_type") == "local_detection")
                t.last_real_x, t.last_real_y, t.last_real_frame = float(last_r["x"]), float(last_r["y"]), int(last_r["frame"])
                t.vx, t.vy = _co["vx"], _co["vy"]
                t.last_blob = _co["blob"]
                if safe_events is not None:
                    safe_events.remember(f_idx, t)
                t.add_point(f_idx, cb.x, cb.y, cb.area, cb.brightness, "hungarian_match", cost_best, blob=cb)
                t.points[-1]["match_stage"] = "coast_reacquire"
                t.vx, t.vy = 0.6 * _co["vx"] + 0.4 * ux, 0.6 * _co["vy"] + 0.4 * uy
                if cfg.memory_ref or cfg.memory_sim:
                    mem_update(t, cb, cfg)
                t._coast = None
                matched.add(tid_c)
                assigned.add(ci_best)
                hung_coords.append((cb.x, cb.y))
                coast_log.append({"frame": f_idx, "track_id": tid_c, "x": cb.x, "y": cb.y, "anchor_f": _co["f"]})
        for t in live:
            if t.track_id in matched:
                continue
            pred_x, pred_y, R = t.get_predicted_center_and_range(wall_dt, contour_pts)
            rescued = False
            if cfg.rescue_enabled:
                pad = 40
                x0, x1 = max(0, int(pred_x - pad)), min(6048, int(pred_x + pad))
                y0, y1 = max(0, int(pred_y - pad)), min(4032, int(pred_y + pad))
                local = [_tag(c, "rescue") for c in legacy.local_dynamic_rescue(raw[y0:y1, x0:x1], x0, y0)]
                claimed = hung_coords + claimed_rescue
                avail = [c for c in local if not any(math.hypot(c.x - cx, c.y - cy) < 10.0 for cx, cy in claimed)]
                speed = math.hypot(t.vx, t.vy)
                if speed >= 3.0:
                    avail = [c for c in avail if abs((c.x - pred_x) * (t.vy / speed) - (c.y - pred_y) * (t.vx / speed)) <= 16.0]
                if avail:
                    best = min(avail, key=lambda c: math.hypot(c.x - pred_x, c.y - pred_y))
                    d = math.hypot(best.x - pred_x, best.y - pred_y)
                    if d <= R:
                        t.add_point(f_idx, best.x, best.y, best.area, best.brightness, "dynamic_snr_rescue", cost=d / R, blob=best)
                        matched.add(t.track_id)
                        claimed_rescue.append((best.x, best.y))
                        rescued = True
                        for c_idx, gb in enumerate(cands):
                            if math.hypot(gb.x - best.x, gb.y - best.y) <= 25.0:
                                assigned.add(c_idx)
            if not rescued and cfg.dipole_continuation and read_raw is not None:
                from dipole_continuation import find_dipole_continuation
                taken_now = hung_coords + claimed_rescue
                crowd_now = [
                    (ot.private_x, ot.private_y)
                    for ot in live
                    if ot.track_id != t.track_id and not getattr(ot, "_probation", False)
                ] + taken_now
                dip_hit = find_dipole_continuation(
                    t, f_idx, pred_x, pred_y, R, read_raw, roi, wall_dt, taken_now,
                    iso_px=cfg.seed_iso_px, contrast_factor=cfg.contrast_factor, crowd_xy=crowd_now,
                )
                if dip_hit is not None:
                    db, stride_k, dcost = dip_hit
                    if safe_events is not None:
                        safe_events.remember(f_idx, t)
                    t.add_point(f_idx, db.x, db.y, db.area, db.brightness, "hungarian_match", cost=dcost, blob=db)
                    t.points[-1]["match_stage"] = "dipole_continuation"
                    matched.add(t.track_id)
                    claimed_rescue.append((db.x, db.y))
                    rescued = True
                    dipole_log.append({"frame": f_idx, "track_id": t.track_id, "x": db.x, "y": db.y, "stride": stride_k, "area": db.area})
            if not rescued and getattr(t, "_retire_now", False):
                to_retire.append(t.track_id)
                continue
            if not rescued:
                if t.missed < (getattr(t, "_max_missed", None) or cfg.max_missed_frames) or t.track_id in followers \
                        or _has_branch(active, t.track_id):
                    if cfg.mhyp and t.missed == 0:
                        _mh_create(t, live, matched, f_idx, wall_dt, contour_pts, cfg)
                    if safe_events is not None and (t.missed == 0 or cfg.seed_start_open):
                        safe_events.remember(f_idx, t)
                    t.hold_or_extrapolate_step(f_idx, wall_dt, contour_pts, "optical_fading_hold")
                else:
                    to_retire.append(t.track_id)
        if cfg.mhyp:
            for t in active.values():
                H = getattr(t, "_hyp", None)
                if H and H.get("host") is not None:
                    h = active.get(H["host"])
                    if h is not None and h.points and h.points[-1]["frame"] == f_idx:
                        H["host_path"][f_idx] = (h.points[-1]["x"], h.points[-1]["y"])
        for tid in to_retire:
            t = active.pop(tid)
            t.is_active = False
            finished.append(t)
        if cfg.merge_branching and cfg.branch_confirm == "stable":
            _branch_confirm(active, finished, branch_log, cfg, f_idx)

        # Step 4.5 / 4.6: swaps -- original logic.
        alist = [t for t in active.values() if t.track_id < BRANCH_ID_BASE and getattr(t, "_merge", None) is None]
        swapped: set[int] = set()
        for i in range(len(alist)):
            if alist[i].track_id in swapped:
                continue
            for j in range(i + 1, len(alist)):
                if alist[j].track_id in swapped:
                    continue
                if cfg.velocity_swap == "off":
                    continue
                if cfg.velocity_swap == "skip_pos_split" and any(
                        tt.points and tt.points[-1].get("frame") == f_idx and tt.points[-1].get("match_stage") == "pos_split"
                        for tt in (alist[i], alist[j])):
                    continue
                if (_velocity_swap_fixed if cfg.velocity_swap_fix else legacy.evaluate_and_apply_velocity_swap)(alist[i], alist[j], f_idx):
                    swapped.add(alist[i].track_id)
                    swapped.add(alist[j].track_id)
                    swap_log.append({"frame": f_idx, "a": alist[i].track_id, "b": alist[j].track_id,
                                     "stage_a": alist[i].points[-1].get("match_stage"),
                                     "stage_b": alist[j].points[-1].get("match_stage")})
                    break
        for t in alist:
            if len(t.points) == 2 and t.track_id not in swapped:
                (_backward_swap_fixed if cfg.velocity_swap_fix else legacy.check_backward_overlap_swap)(t, active, f_idx, swapped)

        if cfg.dim_seed and reverse_pass is None:
            offer = (lambda b,stage: weak_offers.append(b)) if weak_trials else _new_track
            _dim_seed_step(f_idx, enh, cands, active, detector_cfg, roi, wall, cfg, _DIM, offer)
        if weak_trials:
            weak_pieces=[b for i,b in enumerate(cands) if i not in assigned and getattr(b,'source','')=='rsplit_dim']
            if weak_pieces:
                labels=cv2.connectedComponents((enh>=detector_cfg.candidate_intensity).astype(np.uint8),connectivity=8)[1]
                weak_offers.extend(b for b in weak_pieces if _seed_free(b,active,f_idx,labels,cfg.seed_iso_px))
        # Step 5: seeds -- original logic.
        _lab = None
        fast_wait = {}           # 断轨号 -> [(候选下标, 块)]：这些块先不播种，循环后裁决
        if cfg.fast_reacquire:
            _Rb = float(legacy.SEARCH_BASE)
            fast_tracks = [t for t in active.values()
                           if t.track_id < BRANCH_ID_BASE and getattr(t, "_merge", None) is None
                           and not getattr(t, "riding", False) and 1 <= t.missed <= cfg.max_missed_frames
                           and t.points and t.points[-1]["frame"] == f_idx
                           and t.points[-1].get("point_type") != "local_detection"
                           and math.hypot(t.vx, t.vy) >= 3.0]

            def _fast_takers(b):
                out_ = []
                for t in fast_tracks:
                    sp = math.hypot(t.vx, t.vy)
                    if cfg.kinematic_fast_reacquire:
                        dt_f = max(1, f_idx - t.last_real_frame)
                        real_tail = [p for p in t.points[-10:] if p.get("point_type") == "local_detection"]
                        if len(real_tail) < 3:
                            continue
                        recent_sp = [
                            math.hypot(q2["x"] - q1["x"], q2["y"] - q1["y"]) / max(1, q2["frame"] - q1["frame"])
                            for q1, q2 in zip(real_tail[-4:-1], real_tail[-3:])
                            if 1 <= q2["frame"] - q1["frame"] <= 3
                        ]
                        v_med = float(np.median(recent_sp)) if recent_sp else sp
                        # 仅允许真正持续高速运动的轨迹顺向续接，且单帧平均位移速率受运动学与物理极速双重约束
                        if v_med < 4.5:
                            continue
                        step_d = math.hypot(b.x - t.last_real_x, b.y - t.last_real_y)
                        if step_d / dt_f > min(34.0, max(25.0, 2.8 * v_med)):
                            continue
                        if ((b.x - t.last_real_x) * t.vx + (b.y - t.last_real_y) * t.vy) / sp < 2.0:
                            continue
                    dx, dy = b.x - t.private_x, b.y - t.private_y      # private = 这一帧的外推位置
                    along = (dx * t.vx + dy * t.vy) / sp
                    lateral = abs(dx * t.vy - dy * t.vx) / sp
                    fwd_scale = max(1.0, 0.75 * max(1, f_idx - t.last_real_frame)) if cfg.kinematic_fast_reacquire else 1.0
                    if lateral > _Rb or along < -_Rb or along > cfg.fast_reacquire_forward * _Rb * fwd_scale:
                        continue
                    ref_t, _ref_k = t, max(1, f_idx - t.last_real_frame)
                    if cfg.clean_state_anchor and getattr(t, "_coast", None) is not None and t._coast.get("blob") is not None:
                        ref_t = legacy.AccurateTrack(t.track_id, f_idx - 1, t._coast["blob"], stage="mutual_match")
                        _ref_k = max(1, f_idx - t._coast.get("bf", t._coast["f"]))
                    if pair_terms(ref_t, b, b.x, b.y, _Rb, cfg.shape_weights, orient_k=_ref_k)["total"] > cfg.bk_event_cost:
                        continue
                    out_.append(t)
                return out_
        for c_idx, b in enumerate(cands if reverse_pass is None else ()):
            if getattr(b, "source", "detector") in ("dynamic", "canny_split_dynamic", "split_dynamic", "rsplit_dim", "pos_split"):
                continue   # dynamic-threshold blobs never seed
            if c_idx not in assigned and b.area >= cfg.min_seed_area:
                if cfg.seed_iso == "same_worm":
                    if _lab is None:
                        _lab = cv2.connectedComponents((enh >= detector_cfg.candidate_intensity).astype(np.uint8), connectivity=8)[1]
                    free = _seed_free(b, active, f_idx, _lab, cfg.seed_iso_px)
                else:
                    free = all(math.hypot(b.x - t.private_x, b.y - t.private_y) >= cfg.max_step_dist for t in active.values())
                if free and cfg.seed_iso_wanted and wanted_by_blob.get(id(b), set()) - matched:
                    free = False      # 这一帧没配上的轨道想要这个块（只是互选拿不准），不另开新身份
                if free and cfg.fast_reacquire:
                    takers = _fast_takers(b)
                    if len(takers) == 1:
                        fast_wait.setdefault(takers[0].track_id, []).append((c_idx, b))
                        continue
                if free and weak_trials and any(math.hypot(b.x-path[-1][1].x,b.y-path[-1][1].y)<=15 for path in weak_trials.paths):
                    weak_offers.append(b)
                    continue
                if free:
                    active[next_id] = legacy.AccurateTrack(next_id, f_idx, b, stage="new_free_seed")
                    next_id += 1
        for tid_, items in fast_wait.items():
            if len(items) != 1:          # 一条断轨够得着两个块：分不清，照旧各播各的
                for c_idx, b in items:
                    active[next_id] = legacy.AccurateTrack(next_id, f_idx, b, stage="new_free_seed")
                    next_id += 1
                continue
            c_idx, b = items[0]
            t = active[tid_]
            gap = t.missed
            t.points.pop()               # 这一帧的外推点换成实测点；更早的空帧保持为空
            t.missed -= 1
            if safe_events is not None:
                safe_events.remember(f_idx, t)
                if cfg.bk_anomaly_events:
                    safe_events.add_anomaly(tid_, f_idx, 'jump', b.x, b.y, source='fast_reacquire',
                                            speed=math.hypot(b.x - t.last_real_x, b.y - t.last_real_y) / (f_idx - t.last_real_frame))
            ref_t, _ref_k = t, max(1, f_idx - t.last_real_frame)
            if cfg.clean_state_anchor and getattr(t, "_coast", None) is not None and t._coast.get("blob") is not None:
                ref_t = legacy.AccurateTrack(t.track_id, f_idx - 1, t._coast["blob"], stage="mutual_match")
                _ref_k = max(1, f_idx - t._coast.get("bf", t._coast["f"]))
            t.add_point(f_idx, b.x, b.y, b.area, b.brightness, "hungarian_match",
                        pair_terms(ref_t, b, b.x, b.y, float(legacy.SEARCH_BASE), cfg.shape_weights, orient_k=_ref_k)["total"], blob=b)
            t.points[-1]["match_stage"] = "fast_reacquire"
            if cfg.memory_ref or cfg.memory_sim:
                mem_update(t, b, cfg)
            assigned.add(c_idx)
            fast_log.append({"frame": f_idx, "track_id": tid_, "x": b.x, "y": b.y, "gap": gap})

        if cfg.online_ghost:
            for t in list(active.values()):
                if t.track_id >= BRANCH_ID_BASE or not t.points:
                    continue
                last = t.points[-1]
                if last.get("point_type") != "local_detection" or last["frame"] != f_idx:
                    continue
                last["_snap"] = (t.vx, t.vy, t.last_blob, list(t.velocity_history))
                if _online_ghost_backtrack(t, f_idx, cfg):
                    ghost_log.append({"frame": f_idx, "track_id": t.track_id, "trim_frame": t.last_real_frame,
                                      "missed_after": t.missed})

        if safe_events is not None:
            safe_events.finish_observations(f_idx, active.values(), cands, assigned,
                                            extra_owners=reverse_pass.owned(f_idx) if reverse_pass is not None else None)
            if cfg.seed_start_open:
                for t in active.values():
                    if len(t.points)==1 and t.points[0]["frame"]==f_idx and t.points[0]["match_stage"] in ("new_free_seed","dim_seed","seed"):
                        safe_events.register_start(t,f_idx,t.last_blob)
            if weak_trials:
                owners=safe_events.owners[f_idx]
                free=safe_events.free[f_idx]
                present={(b.x,b.y) for b in free}
                for b in weak_offers:
                    if (b.x,b.y) not in present and all(math.hypot(b.x-x,b.y-y)>1 for x,y in owners):
                        free.append(b);present.add((b.x,b.y))
        if _UNUSED is not None:
            # 主 21 / A33：等救援和播种都结束后再记，仍无主的才算弱信号
            import pickle as _pk
            owned = [(t.points[-1]["x"], t.points[-1]["y"]) for t in active.values()
                     if t.points and t.points[-1]["frame"] == f_idx
                     and t.points[-1].get("point_type") == "local_detection"]
            _UNUSED[:] = [u for u in _UNUSED if u["frame"] != f_idx]
            for i, b in enumerate(cands):
                if i in assigned or any(math.hypot(b.x - x, b.y - y) <= 1.0 for x, y in owned):
                    continue
                if float(b.brightness) < cfg.bk_unused_min_bright or float(b.area) < cfg.bk_unused_min_area:
                    continue
                _UNUSED.append({"frame": f_idx, "x": float(b.x), "y": float(b.y),
                                "area": float(b.area), "bright": float(b.brightness),
                                "source": getattr(b, "source", ""),
                                "pk": _pk.dumps(b, protocol=_pk.HIGHEST_PROTOCOL)})
            _cut = f_idx - cfg.bk_event_hist
            if _cut > 0:
                _UNUSED[:] = [u for u in _UNUSED if u["frame"] >= _cut]
        if record_masks:
            observed = {}
            lookup = {(b.x, b.y): b for b in cands}
            for t in active.values():
                if t.last_real_frame == f_idx:
                    xy = (t.last_real_x, t.last_real_y)
                    b = t.last_blob
                    if (b.x, b.y) != xy:
                        b = lookup.get(xy)
                    if b is not None:
                        observed[xy] = b
            frame_evidence.append((f_idx, observed))
            frame_evidence_map[f_idx] = observed
        if reverse_pass is not None:
            reverse_pass.seed(active, f_idx)
        if cfg.progress_every and not _TL["look"] and (f_idx % cfg.progress_every == 0 or f_idx == len(frame_paths) - 1):
            fps = (f_idx + 1) / max(0.01, time.time() - t0)
            log(f"Frame {f_idx:4d}/{len(frame_paths)} | Active: {len(active):3d} | Total Tracks: {next_id:4d} | Speed: {fps:.1f} fps")

    import copy as _copy
    import overlap_split as _OSM

    _LOGS = (diag_rows, merge_log, branch_log, ghost_log, mf_log, split_log, os_log, swap_log,
             trace_tracks, trace_cands, trace_blobs, mh_log, frame_evidence)
    if reverse_pass is not None:
        _LOGS += (reverse_pass.events, reverse_pass.resolved)

    def _copy_track(t):
        """fast snapshot of a track: old point dicts are shared (never modified again), the last 80 are copied"""
        c = _copy.copy(t)
        for k, v in t.__dict__.items():
            if k == "points":
                c.points = v[:-80] + [dict(p) for p in v[-80:]]
            elif isinstance(v, list):
                setattr(c, k, list(v))
            elif isinstance(v, dict):
                setattr(c, k, _copy.deepcopy(v))
        return c

    def _snap():
        # 11/22 review: logs and finished are saved as lists (references), so restoring a world brings back ITS
        # entries, not the other world's
        return dict(active={k: _copy_track(t) for k, t in active.items()}, followers=_copy.deepcopy(followers),
                    mf=_copy.deepcopy(mf_groups), finished=list(finished), next_id=next_id,
                    next_branch_id=next_branch_id, enh=dict(_OSM._ENH), logs=[list(L) for L in _LOGS],
                    sticky=dict(_OSM._STICKY), dim=list(_DIM["hist"]))

    def _restore(S):
        """each snapshot is restored at most once, so its objects are put back without another copy"""
        nonlocal next_id, next_branch_id
        active.clear(); active.update(S["active"])
        followers.clear(); followers.update(S["followers"])
        mf_groups.clear(); mf_groups.update(S["mf"])
        finished[:] = S["finished"]
        next_id, next_branch_id = S["next_id"], S["next_branch_id"]
        _OSM._ENH.clear(); _OSM._ENH.update(S["enh"])
        _OSM._STICKY.clear(); _OSM._STICKY.update(S["sticky"])
        for L, saved in zip(_LOGS, S["logs"]):
            L[:] = saved
        if cfg.bk_fix:                 # 34 号修复 1：暗斑播种的历史也是世界的一部分
            _DIM["hist"] = list(S["dim"])

    def _tl_score(ids, f0, f1):
        """plan v2 score of the decision's tracks over frames f0..f1 in the current state"""
        tr = {t.track_id: t for t in list(active.values()) + finished[-200:] if t.track_id in ids}
        tot = 0.0
        pts = {}
        for tid in ids:
            t = tr.get(tid)
            if t is None:
                tot -= 5; continue
            win = [p for p in t.points if f0 <= p["frame"] <= f1]
            real = [p for p in win if p.get("point_type") == "local_detection"]
            pts[tid] = {p["frame"]: p for p in real}
            tot += sum(1 for p in real if float(p.get("local_detection_median_intensity") or 0) >= 12)
            tot -= sum(float(p.get("match_cost") or 0) for p in real)
            run = best = 0
            for p in win:
                run = run + 1 if p.get("point_type") != "local_detection" else 0
                best = max(best, run)
            if (not t.is_active and t.points and t.points[-1]["frame"] < f1) or best >= 3 or not win:
                tot -= 5
            for a, b in zip(real[:-1], real[1:]):
                if b["frame"] - a["frame"] == 1 and math.hypot(b["x"] - a["x"], b["y"] - a["y"]) > 19:
                    tot -= 3
            br = [float(p.get("local_detection_median_intensity") or 0) for p in real[-5:]]
            if len(br) >= 3 and float(np.median(br)) <= 8:
                tot -= 2
        if len(ids) == 2:
            a_, b_ = [pts.get(i, {}) for i in ids]
            for f in set(a_) & set(b_):
                if math.hypot(a_[f]["x"] - b_[f]["x"], a_[f]["y"] - b_[f]["y"]) < cfg.tl_dup_px:
                    tot -= cfg.tl_dup_w
        return tot

    def _lookahead(f_idx, ids, key=None, dec=None):
        S = _snap()
        if key is not None:          # 11/22 review: the world keeps ITS decision for the whole look-ahead (as the real
            _OSM._STICKY[key] = (f_idx + cfg.tl_k, dec)   # timeline will via sticky), not only in the fork frame
        _TL["look"] = True
        f1 = min(len(frame_paths) - 1, f_idx + cfg.tl_k)
        try:
            for ff in range(f_idx + 1, f1 + 1):
                _step(ff, frame_paths[ff])
            sc = _tl_score(ids, f_idx, f1)
        finally:
            _TL["look"] = False
            _OSM._UNCERTAIN.clear()
        _restore(S)
        return sc

    def _timeline_frame(f_idx, f_path):
        """11/22 multi-timeline v1 (TrackerConfig.timeline): the frame is run with the default decisions; if the overlap
        split flagged an UNCERTAIN one-worm / two-worm decision (OverlapSplitConfig.tl_*), the most uncertain one is
        forked: both versions of this frame are followed by tl_k real global frames (the whole tracker, not a local
        simulation), the decision's tracks are scored (plan v2 score + duplicate penalty) and the better world is kept;
        the chosen decision then sticks for that pair for tl_k frames."""
        _TL["sticky"] = {k: v for k, v in _TL["sticky"].items() if v[0] >= f_idx}
        _OSM._STICKY.clear(); _OSM._STICKY.update(_TL["sticky"])
        S0 = _snap()
        _OSM._OVERRIDE.clear(); _OSM._UNCERTAIN.clear()
        _step(f_idx, f_path)
        unc = sorted(_OSM._UNCERTAIN, key=lambda u: u[0])
        _OSM._UNCERTAIN.clear()
        if not unc:
            return
        _, key, dec = unc[0]
        ids = sorted(key)
        SA = _snap()
        sa = _lookahead(f_idx, ids, key, dec)
        _restore(S0)
        _OSM._OVERRIDE[key] = not dec
        _step(f_idx, f_path)
        _OSM._OVERRIDE.clear(); _OSM._UNCERTAIN.clear()
        sb = _lookahead(f_idx, ids, key, not dec)
        win = (not dec) if sb > sa + cfg.tl_margin else dec
        if win == dec:
            _restore(SA)
        _TL["sticky"][key] = (f_idx + cfg.tl_k, win)
        _TL["log"].append({"frame": f_idx, "tracks": ";".join(map(str, ids)), "default_single": int(dec),
                           "score_default": round(sa, 2), "score_flip": round(sb, 2), "chosen_single": int(win),
                           "flipped": int(win != dec), "n_uncertain": len(unc)})


    _LV = {"hist": {}, "eps": {}, "done": {}, "log": []}

    def _lv_fill(f_path, r):
        """原始连通块（清理前，检测器同样的阈值）的凸包填充率"""
        from recursive_split import _frame_components
        from detection_library import _convex_fill_ratio
        raw = cv2.imread(str(f_path), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            return float("nan")
        enh = cv2.multiply(raw, cfg.contrast_factor)
        for x0, y0, m, _ in _frame_components(enh, detector_cfg.candidate_intensity, detector_cfg.candidate_min_area):
            if x0 == r["x0"] and y0 == r["y0"]:
                return float(_convex_fill_ratio(m))
        return float("nan")

    def _lv_frame(f_idx, f_path):
        """11/23 锁定核验（TrackerConfig.lock_verify）：两条轨道一起切一个只有一只虫大小的块（share < lv_share）时开始核验。
        只有出现"在分开"的证据才算两条虫：块分裂（这一对不再一起切同一块）或者原始块凸包填充率连续 lv_fill_k 帧 < lv_fill。
        lv_n 帧内都没有证据 = 假：退回核验开始那一帧的快照，这一对强制按一条虫（只给一条，另一条去互选里找别的候选），
        把这几帧重跑一遍。子块间距不作证据（11/23 看视频：一只细长虫的头尾两端，间距也会变大）。"""
        H = _LV["hist"]
        H[f_idx] = _snap()
        for k in [k for k in H if k < f_idx - cfg.lv_n - 1]:
            del H[k]
        n0 = len(os_log)
        _step(f_idx, f_path)
        rows = [r for r in os_log[n0:] if r.get("action") == "split" and r.get("members") == 2]
        seen = set()
        for r in rows:
            key = frozenset(int(x) for x in str(r["tracks"]).split(";"))
            if _LV["done"].get(key, -1) >= f_idx:
                continue
            if r.get("share", 9) >= cfg.lv_share or r.get("single_worm") == 1:
                continue
            seen.add(key)
            ep = _LV["eps"].setdefault(key, {"f_s": f_idx, "n": 0, "low": 0})
            ep["n"] += 1
            fl = _lv_fill(f_path, r)
            ep["low"] = ep["low"] + 1 if (np.isfinite(fl) and fl < cfg.lv_fill) else 0
            if ep["low"] >= cfg.lv_fill_k:
                _LV["log"].append({"frame": f_idx, "tracks": r["tracks"], "f_start": ep["f_s"], "verdict": "真（凸包填充率低）",
                                   "fill": round(fl, 3)})
                _LV["done"][key] = f_idx + cfg.lv_n
                del _LV["eps"][key]
        for key in [k for k in _LV["eps"] if k not in seen]:      # 不再一起切同一块：分开了或结束了，不处理
            ep = _LV["eps"].pop(key)
            _LV["log"].append({"frame": f_idx, "tracks": ";".join(map(str, sorted(key))), "f_start": ep["f_s"],
                               "verdict": "自然结束", "fill": np.nan})
        bad = [(k, e) for k, e in _LV["eps"].items() if e["n"] >= cfg.lv_n]
        if not bad:
            return
        key, ep = min(bad, key=lambda kv: kv[1]["f_s"])
        f_s = ep["f_s"]
        if f_s not in H:
            del _LV["eps"][key]; return
        S = H.pop(f_s)
        for k in [k for k in H if k > f_s]:
            del H[k]
        _restore(S)
        if _os.environ.get("LV_NOOVR") != "1":      # 诊断：只回溯重跑、不强制，结果应与不核验完全一致
            _OSM._OVERRIDE[key] = True
        try:
            for ff in range(f_s, f_idx + 1):
                _step(ff, frame_paths[ff])
        finally:
            _OSM._OVERRIDE.pop(key, None)
        if _os.environ.get("LV_NOOVR") != "1":
            _OSM._STICKY[key] = (f_idx + cfg.lv_n, True)
        _LV["done"][key] = f_idx + 2 * cfg.lv_n
        _LV["eps"].clear()
        _LV["log"].append({"frame": f_idx, "tracks": ";".join(map(str, sorted(key))), "f_start": f_s,
                           "verdict": "假→回溯，按一条虫重跑", "fill": np.nan})

    _BK = {"hist": {}, "done": set(), "skip_until": -1, "log": [],
           "hs": _HS["hs"], "hs_log": _HS["hs_log"]}
    _Hh, _Ww = wall_dt.shape[:2]

    _os_split_idx: dict[int, list] = {}
    _os_split_cur = [0]

    def _sync_os_split_idx():
        if len(os_log) < _os_split_cur[0]:
            _os_split_idx.clear()
            _os_split_cur[0] = 0
        while _os_split_cur[0] < len(os_log):
            r = os_log[_os_split_cur[0]]
            _os_split_cur[0] += 1
            if r.get("action") != "split":
                continue
            mem_n = int(r.get("members", 0))
            if cfg.os_multi_member_fix:
                if mem_n < 2:
                    continue
            elif mem_n != 2:
                continue
            f = int(r.get("frame", -1))
            if f < 0:
                continue
            tr = {int(v) for v in str(r.get("tracks", "")).split(";") if str(v).strip().lstrip("-").isdigit()}
            if not tr:
                continue
            item = (f, tr, float(r.get("g1") or r.get("share") or 0), int(r.get("single_worm") == 1))
            for tid_i in tr:
                _os_split_idx.setdefault(tid_i, []).append(item)

    def _bk_breaks(f_idx):
        """(track id, contact start frame, {member sets}, {member set: (first, last split frame, single at last)})"""
        # B21：不限最近 bk_k；旧路径仍用 bk_k 窗口
        _win = cfg.bk_event_hist if cfg.bk_by_event else cfg.bk_k
        _min_f = f_idx - _win
        recent = []
        for r in reversed(os_log):
            rf = int(r.get("frame", -1))
            if rf < _min_f:
                break
            if r.get("action") == "split" and (
                int(r.get("members", 0)) >= 2 if cfg.os_multi_member_fix else int(r.get("members", 0)) == 2
            ):
                recent.append(r)
        recent.reverse()
        out = []
        for t in active.values():
            pts = t.points
            if len(pts) < 2 or pts[-1]["frame"] != f_idx or pts[-1].get("point_type") == "local_detection":
                continue
            if pts[-2].get("point_type") != "local_detection" or pts[-2]["frame"] != f_idx - 1:
                if not cfg.seed_start_open:continue
                before=safe_events._stamp(t.track_id,f_idx)
                if before is None:continue
                pred=safe_predict(before)
                if cfg.bk_share_v2 and getattr(t, "_flux_wait", False):
                    offers = list(safe_events.free[f_idx])
                else:
                    available={(b.x,b.y) for b in weak_offers}
                    offers=[b for b in safe_events.free[f_idx] if (f_idx,b.x,b.y) in safe_events.open_starts or (b.x,b.y) in available]
                if not any(safe_cost(before,b,pred) is not None for b in offers):continue
            if sum(1 for p in pts[-60:] if p.get("point_type") == "local_detection") < cfg.bk_min_real:
                continue
            x, y = pts[-1]["x"], pts[-1]["y"]
            if wall_dt[min(_Hh - 1, max(0, int(y))), min(_Ww - 1, max(0, int(x)))] <= cfg.bk_wall_px:
                continue
            mine = [r for r in recent if str(t.track_id) in str(r["tracks"]).split(";")]
            if not mine:
                if (cfg.bk_isolated and cfg.bk_cand) or cfg.bk_by_event:
                    out.append((t.track_id, f_idx, {}))   # 单独丢 / 按事件：从断开帧起找致断事件
                continue
            info = {}
            for r in mine:
                key = frozenset(int(v) for v in str(r["tracks"]).split(";"))
                a, b, _ = info.get(key, (int(r["frame"]), int(r["frame"]), 0))
                info[key] = (min(a, int(r["frame"])), max(b, int(r["frame"])), int(r.get("single_worm") == 1))
            out.append((t.track_id, min(v[0] for v in info.values()), info))
        return out

    def _bk_find_events(tid, f_idx):
        """致断事件：低相似度匹配（cost>阈值）+ 重合切分；从新到老，HS 插队。"""
        t0 = active.get(tid) or next((t for t in finished[-300:] if t.track_id == tid), None)
        if t0 is None:
            return []
        ev, seen = [], set()
        for p in reversed(t0.points):
            f = int(p["frame"])
            if f >= f_idx or p.get("point_type") != "local_detection":
                continue
            cost = float(p.get("match_cost") or 0.0)
            competition = cfg.bk_safe_events and p.get("_bk_competed",False)
            if cost <= cfg.bk_event_cost and not competition:
                continue
            if ("low_sim", f) in seen:
                continue
            seen.add(("low_sim", f))
            sus = any(f == hf and tid in tr for hf, tr in _BK["hs"])
            ev.append({"frame": f, "kind": "competition" if cost <= cfg.bk_event_cost else "low_sim", "cost": round(cost, 3), "tracks": {tid},
                       "suspicious": sus, "stage": p.get("match_stage")})
        _sync_os_split_idx()
        for f, tr, os_cost, os_single in reversed(_os_split_idx.get(tid, ())):
            if f >= f_idx:
                continue
            if ("overlap", f) in seen:
                continue
            seen.add(("overlap", f))
            sus = (f, frozenset(tr)) in _BK["hs"] or any(f == hf and tid in htr for hf, htr in _BK["hs"])
            ev.append({"frame": f, "kind": "overlap", "cost": os_cost,
                       "tracks": tr, "suspicious": sus, "single": os_single})
        if cfg.bk_anomaly_events:
            ev.extend(safe_events.anomaly_events(tid,f_idx))
        ev.sort(key=lambda e: -e["frame"])
        return order_recovery_events(ev, cfg.bk_hs_bump)

    def _bk_score(ids, f0, f1, fb=None):
        tot = sum(_tl_score([i], f0, f1) for i in ids)
        tr = {t.track_id: t for t in list(active.values()) + finished[-300:] if t.track_id in ids}
        for f in range(f0, f1 + 1):
            pts = [(i, p) for i, t in tr.items() for p in t.points[-(f1 - f0 + 80):]
                   if p["frame"] == f and p.get("point_type") == "local_detection"]
            if len(pts) < 2:
                continue
            if _BKC is not None and f in _BKC["cc"]:
                lab, st = _BKC["cc"][f]
            else:
                e = cv2.multiply(cv2.imread(str(frame_paths[f]), cv2.IMREAD_GRAYSCALE), cfg.contrast_factor)
                _, lab, st, _ = cv2.connectedComponentsWithStats((e >= detector_cfg.candidate_intensity).astype(np.uint8), connectivity=8)
                if _BKC is not None:       # 只在一次回溯里有效（_bk_frame 结束时清掉）；标签转 uint16 省内存
                    _BKC["cc"][f] = (lab.astype(np.uint16) if len(st) < 65535 else lab, st)
            hh, ww = lab.shape
            labs = [lab[min(hh - 1, max(0, int(round(p["y"])))), min(ww - 1, max(0, int(round(p["x"]))))] for _, p in pts]
            for a in range(len(pts)):
                for b in range(a + 1, len(pts)):
                    pa, pb = pts[a][1], pts[b][1]
                    same = labs[a] != 0 and labs[a] == labs[b] and (
                        st[labs[a], cv2.CC_STAT_AREA] < cfg.bk_dup_area or (cfg.bk_dup_after_break and fb is not None and f >= fb))
                    if same or math.hypot(pa["x"] - pb["x"], pa["y"] - pb["y"]) < cfg.tl_dup_px:
                        tot -= cfg.bk_dup_w
        return tot

    def _bk_sig(f0):
        """诊断用（BK_NOOP=1）：f0 之后所有轨道的点 + 轨道编号状态的摘要"""
        import hashlib
        h = hashlib.md5()
        for t in sorted(list(active.values()) + finished, key=lambda t: (t.track_id, len(t.points))):
            q = [(p["frame"], float(p["x"]), float(p["y"]), p.get("point_type"), p.get("match_stage"))
                 for p in t.points if p["frame"] >= f0]
            if q:
                h.update(repr((t.track_id, t.is_active, q)).encode())
        h.update(repr((next_id, len(finished), sorted(active), list(map(repr, _DIM["hist"])))).encode())
        return h.hexdigest()

    def _bk_cand_alts(tid, f, S_f):
        """35 号：断点那一帧，断掉的轨道的候选（放宽半径 + 相似度排序）"""
        import pickle as _pk
        T0 = S_f["active"].get(tid) if S_f is not None else None
        if T0 is None or _BKCL is None or f not in _BKCL:
            return []
        prox = _copy_track(T0)
        px, py, R = prox.get_predicted_center_and_range(wall_dt, contour_pts)
        R2 = cfg.bk_cand_rmul * R
        base = _BKCL[f]
        extra = []
        if cfg.dynamic_continuation:
            enh_f = cv2.multiply(cv2.imread(str(frame_paths[f]), cv2.IMREAD_GRAYSCALE), cfg.contrast_factor)
            prox.get_predicted_center_and_range = lambda *a, **k: (px, py, R2)
            extra = _dynamic_continuation_blobs([prox], base, enh_f, roi, wall, wall_dt, contour_pts, detector_cfg, cfg)
        out = []
        for b in list(base) + extra:
            cx, cy = _center_for(T0, b, px, py, cfg)
            if math.hypot(b.x - cx, b.y - cy) > R2:
                continue
            tot = pair_terms(T0, b, cx, cy, R2, cfg.shape_weights)["total"]
            if tot < cfg.hungarian_gate:
                out.append((tot, b))
        out.sort(key=lambda z: z[0])
        return [(tid, float(b.x), float(b.y), _pk.dumps(b, protocol=_pk.HIGHEST_PROTOCOL), round(float(tot), 3))
                for tot, b in out[:cfg.bk_cand_max]]

    def _bk_region(tid, f):
        t0 = active.get(tid) or next((t for t in finished[-300:] if t.track_id == tid), None)
        p0 = next((p for p in reversed(t0.points) if p["frame"] == f), None) if t0 else None
        if p0 is None:
            return set()
        out = set()
        for t in list(active.values()) + finished[-300:]:
            p = next((q for q in reversed(t.points[-40:]) if q["frame"] == f), None)
            if p is not None and math.hypot(p["x"] - p0["x"], p["y"] - p0["y"]) <= cfg.bk_region_px and t.track_id < BRANCH_ID_BASE:
                out.add(t.track_id)
        return out

    def _bk_identity_splice(tid_a, tid_b, from_f):
        """换选择后不重跑：从 from_f 起交换两条轨道的点身份（拼段）。"""
        ta = active.get(tid_a) or next((t for t in finished[-300:] if t.track_id == tid_a), None)
        tb = active.get(tid_b) or next((t for t in finished[-300:] if t.track_id == tid_b), None)
        if ta is None or tb is None:
            return False
        def _cut(t, f0):
            keep, move = [], []
            for p in t.points:
                (move if p["frame"] >= f0 else keep).append(p)
            return keep, move
        ka, ma = _cut(ta, from_f); kb, mb = _cut(tb, from_f)
        for p in ma:
            p["track_id"] = tid_b
        for p in mb:
            p["track_id"] = tid_a
        ta.points = ka + mb; tb.points = kb + ma
        return True

    def _bk_event_frame(f_idx, tid, info):
        """B21：从新到老试致断事件；未占用信号强制续跑，占用信号则 identity 拼段。"""
        H = _BK["hist"]
        events = _bk_find_events(tid, f_idx)
        ids = sorted({tid} | {i for k in info for i in k} | _bk_region(tid, f_idx))
        f1 = min(len(frame_paths) - 1, f_idx + cfg.bk_l)
        tried, chosen = [], "base"
        s_base = _bk_score(ids, max(0, f_idx - 1), f1, f_idx) if events else 0.0
        best_snap = _snap(); best_score = s_base; best_unused = list(_UNUSED) if _UNUSED is not None else None
        committed, committed_unused = best_snap, best_unused
        for ev in events[: max(1, int(cfg.bk_event_max_try))]:
            _restore(committed); committed = _snap()
            if _UNUSED is not None and committed_unused is not None:
                _UNUSED[:] = list(committed_unused)
            E = int(ev["frame"])
            tag = f"{ev['kind']}@{E}c{ev.get('cost', 0)}"
            if E not in H:
                tried.append(f"{tag}=no_snap")
                continue
            # 1) 未占用 / 弱信号：在候选自己的来源帧强制匹配（A35），不把断点帧的块写回更早的事件帧
            S_e = H[E]
            alts = []  # (tid, x, y, pk, cost, src_frame)
            _unused_before = list(_UNUSED) if _UNUSED is not None else None
            if _UNUSED is not None:
                t0 = active.get(tid)
                pE = next((p for p in reversed(t0.points) if p["frame"] == E), None) if t0 else None
                if pE is not None:
                    for u in _UNUSED:
                        if u["frame"] != E:
                            continue
                        if math.hypot(u["x"] - pE["x"], u["y"] - pE["y"]) > cfg.bk_region_px:
                            continue
                        alts.append((tid, u["x"], u["y"], u["pk"],
                                     f"unused a{u['area']:.0f} b{u['bright']:.0f} {u['source']}", E))
            if cfg.bk_cand or cfg.bk_by_event:
                alts += [(*a, E) for a in _bk_cand_alts(tid, E, S_e)]
            if E != f_idx and (cfg.bk_cand or cfg.bk_by_event):
                S_f = H.get(f_idx)
                if S_f is not None:
                    alts += [(*a, f_idx) for a in _bk_cand_alts(tid, f_idx, S_f)]
            took = False
            best_unused = _unused_before
            for ctid, bx, by, bpk, ccost, src_f in alts[: cfg.bk_cand_max]:
                if _UNUSED is not None:
                    _UNUSED[:] = [u for u in _unused_before if u["frame"] < src_f]
                _restore(S_e); S_e = _snap()
                force_f = src_f
                _BKFORCE.setdefault(force_f, []).append((ctid, bx, by, bpk))
                try:
                    for ff in range(E, f1 + 1):
                        _step(ff, frame_paths[ff])
                finally:
                    _BKFORCE[force_f].pop()
                    if not _BKFORCE[force_f]:
                        del _BKFORCE[force_f]
                sc = _bk_score(ids, E, f1, f_idx)
                _lab = f"{ccost:.2f}" if isinstance(ccost, (int, float)) else str(ccost)
                tried.append(f"{tag}:free@({bx:.0f},{by:.0f}){_lab} ev={E} src={src_f} use={force_f}={sc:.1f}")
                if sc > best_score + cfg.bk_margin:
                    best_score, best_snap, chosen = sc, _snap(), f"event_free:{tag}"
                    best_unused = list(_UNUSED) if _UNUSED is not None else None
                    took = True
                    break
            if took:
                break
            # 2) 占用信号：仅低相似度事件才 identity 拼段（重叠事件优先靠 free 候选；避免 overlap 乱拼把轨道数撑爆）
            if ev.get("kind") != "low_sim":
                tried.append(f"{tag}=skip_splice")
                continue
            rivals = sorted(ev.get("tracks", set()) - {tid})
            if not rivals and info:
                rivals = sorted({i for k in info for i in k if i != tid})
            if rivals:
                _restore(committed); committed = _snap()
                if _UNUSED is not None and committed_unused is not None:
                    _UNUSED[:] = list(committed_unused)
                ok = _bk_identity_splice(tid, rivals[0], E)
                tried.append(f"{tag}:splice:{tid}<->{rivals[0]}={'ok' if ok else 'fail'}")
                if ok:
                    chosen = f"event_splice:{tag}"
                    best_snap = _snap()
                    break
            else:
                tried.append(f"{tag}=no_alt")
        _restore(best_snap)
        if _UNUSED is not None and best_unused is not None:
            _UNUSED[:] = best_unused
        if chosen.startswith("event_free:"):
            # 强制候选在后续从更早快照重跑时保持
            pass
        _BK["skip_until"] = f1
        _BK["log"].append({"frame": f_idx, "track_id": tid, "contact_start": events[0]["frame"] if events else f_idx,
                           "tracks": ";".join(map(str, ids)),
                           "score_base": round(s_base, 2), "chosen": chosen, "score_chosen": round(best_score, 2),
                           "tried": " ".join(tried),
                           "events": " | ".join(f"{e['kind']}@{e['frame']}{'*' if e.get('suspicious') else ''}" for e in events)})
        if _BKC is not None:
            _BKC["cc"].clear()

    def _bk_frame(f_idx, f_path):
        if f_idx <= _BK["skip_until"]:
            return
        H = _BK["hist"]
        H[f_idx] = _snap()
        _keep = cfg.bk_event_hist if cfg.bk_by_event else cfg.bk_k
        for k in [k for k in H if k < f_idx - _keep - 1]:
            del H[k]
        _step(f_idx, f_path)
        br = [b for b in _bk_breaks(f_idx) if (b[0], b[1]) not in _BK["done"]]
        if not br:
            return
        tid, c, info = min(br, key=lambda b: b[1])
        _BK["done"].add((tid, c))
        if cfg.bk_by_event:
            _bk_event_frame(f_idx, tid, info)
            return
        if c not in H:
            return
        f1 = min(len(frame_paths) - 1, f_idx + cfg.bk_l)
        ids = sorted({tid} | {i for k in info for i in k} | _bk_region(tid, f_idx))
        S_c = H.pop(c)
        H_keep = {k: v for k, v in H.items() if c < k <= f_idx} if (_BK_SPEED or cfg.bk_cand or cfg.bk_keep_hist) else {}   # 交换帧的快照（修复 3）
        H_old = {k: v for k, v in H.items() if k < c} if cfg.bk_keep_hist else {}
        H.clear()
        rec_base, rec_best = {}, None
        for ff in range(f_idx + 1, f1 + 1):
            if cfg.bk_keep_hist:
                rec_base[ff] = _snap()
            _step(ff, frame_paths[ff])
        s_base = _bk_score(ids, c, f1, f_idx)
        best = ("base", None, s_base, _snap())
        alts = []
        for key, (a, b, single_last) in sorted(info.items(), key=lambda kv: -kv[1][1]):
            alts += [("flip", key, not bool(single_last)), ("swap_last", key, b), ("swap_first", key, a)]
        alts = [x for i_, x in enumerate(alts) if x[0] != "swap_first" or x[2] != alts[i_ - 1][2]][:cfg.bk_max_alts]
        tried = []
        if _BK_SPEED:
            # 34 号修复 2：原世界里交换那一帧这一对只有一个子块（或没切成两块）-> 交换不起作用，世界相同，跳过
            two_kids = {(int(r["frame"]), frozenset(int(v) for v in str(r["tracks"]).split(";"))) for r in os_log
                        if int(r.get("frame", -1)) >= c and r.get("action") == "split" and int(r.get("members", 0)) == 2
                        and r.get("single_worm") != 1 and not r.get("dropped_dup_children")}
            skipped = [x for x in alts if x[0] != "flip" and (x[2], x[1]) not in two_kids]
            alts = [x for x in alts if x[0] == "flip" or (x[2], x[1]) in two_kids]
            tried += [f"{k}:{'/'.join(map(str, sorted(key_)))}=skip" for k, key_, _ in skipped]
        if cfg.bk_cand:     # 35 号：先试“断掉的轨道在断点那一帧改拿另一个候选”
            S_f = S_c if c == f_idx else H_keep.get(f_idx)
            for ctid, bx, by, bpk, ccost in _bk_cand_alts(tid, f_idx, S_f):
                if c == f_idx:
                    _restore(S_c); S_c = _snap()
                else:
                    S_x = H_keep.pop(f_idx); _restore(S_x); H_keep[f_idx] = _snap()
                _BKFORCE.setdefault(f_idx, []).append((ctid, bx, by, bpk))
                rec = {}
                try:
                    for ff in range(f_idx, f1 + 1):
                        if cfg.bk_keep_hist:
                            rec[ff] = _snap()
                        _step(ff, frame_paths[ff])
                finally:
                    _BKFORCE[f_idx].pop()
                    if not _BKFORCE[f_idx]:
                        del _BKFORCE[f_idx]
                sc = _bk_score(ids, c, f1, f_idx)
                tried.append(f"cand:{ctid}@({bx:.0f},{by:.0f})c{ccost:.2f}={sc:.1f}")
                if sc > best[2] + cfg.bk_margin:
                    best = ("cand", (ctid, bx, by, bpk), sc, _snap()); rec_best = rec
            if best[0] == "cand" or not cfg.bk_cand_then_os:
                alts = []
        if cfg.bk_fix and _os.environ.get("BK_NOOP") == "1":   # 诊断：只做一次不改任何决定的重跑，世界应和原来逐字节相同
            alts = [("noop", next(iter(info)), None)]
        sig0 = _bk_sig(c) if (cfg.bk_fix and _os.environ.get("BK_NOOP") == "1") else None
        for kind, key, arg in alts:
            start = c
            if _BK_SPEED and kind in ("swap_last", "swap_first") and arg in H_keep:
                start = arg                # 34 号修复 3：交换帧之前和原世界相同，从交换那一帧的快照开始
                S_x = H_keep.pop(arg); _restore(S_x); H_keep[arg] = _snap()
            else:
                _restore(S_c)
                S_c = _snap()
            if kind == "flip":
                _OSM._OVERRIDE[key] = arg
            elif kind != "noop":
                _OSM._SWAP[key] = arg
            try:
                for ff in range(start, f1 + 1):
                    _step(ff, frame_paths[ff])
            finally:
                _OSM._OVERRIDE.pop(key, None); _OSM._SWAP.pop(key, None)
            sc = _bk_score(ids, c, f1, f_idx)
            tried.append(f"{kind}:{'/'.join(map(str, sorted(key)))}={sc:.1f}")
            if kind == "noop":
                tried[-1] += f" same={int(_bk_sig(c) == sig0)}"
            if sc > best[2] + cfg.bk_margin:
                best = (kind, (key, arg), sc, _snap())
        _restore(best[3])
        if best[0] == "flip":
            _OSM._STICKY[best[1][0]] = (f1 + cfg.bk_k, best[1][1])
        if best[0] == "cand":            # 选定的候选记下来，以后从更早的快照重跑到这一帧时照样拿它（世界可复现）
            _BKFORCE.setdefault(f_idx, []).append(best[1])
        if cfg.bk_keep_hist and best[0] in ("base", "cand") and f1 > f_idx:
            # 选中世界的快照留下（到 f 为止），恢复它在 f+1 的快照，从 f+1 正常往下走（这几帧的断点也检查）
            Hn = dict(H_old); Hn[c] = S_c
            if best[0] == "base":
                Hn.update(H_keep); S_go = rec_base[f_idx + 1]
            else:
                Hn.update({k: v for k, v in H_keep.items() if k < f_idx}); Hn[f_idx] = rec_best[f_idx]
                S_go = rec_best[f_idx + 1]
            H.update(Hn)
            _restore(S_go)
            _BK["skip_until"] = f_idx
        else:
            _BK["skip_until"] = f1
        if _BKC is not None:
            _BKC["cc"].clear()
        _BK["log"].append({"frame": f_idx, "track_id": tid, "contact_start": c, "tracks": ";".join(map(str, ids)),
                           "score_base": round(s_base, 2), "chosen": best[0], "score_chosen": round(best[2], 2),
                           "tried": " ".join(tried)})

    for f_idx, f_path in enumerate(frame_paths):
        if safe_events is not None:
            _step(f_idx, f_path)
            breaks = _bk_breaks(f_idx)
            if cfg.bk_attach_seed or cfg.bk_retry_limit:
                grouped = set(followers)
                contact = set()
                for r in reversed(os_log):
                    if r["frame"] < f_idx - 1:
                        break
                    contact.update(int(i) for i in str(r.get("tracks","")).split(";") if i.isdigit())
                for t in active.values():
                    if (getattr(t,"_merge",None) or getattr(t,"_hyp",None) or getattr(t,"riding",False)
                            or getattr(t,"in_overlap",False) or t.track_id >= BRANCH_ID_BASE):
                        grouped.add(t.track_id)
                bk_protected = grouped if cfg.bk_contact_pair else grouped | contact
                grouped = grouped | contact
            if cfg.bk_retry_limit:
                def outside_wall(tid):
                    x, y = active[tid].points[-1]["x"], active[tid].points[-1]["y"]
                    return wall_dt[min(_Hh-1,max(0,int(y))), min(_Ww-1,max(0,int(x)))] > cfg.bk_wall_px
                if cfg.bk_share and cfg.overlap_split != "off" and safe_events.share_ctx is None:
                    import overlap_split as _OSS   # 只用模板参数（tmpl_half / tmpl_max_ratio / typ_area），与切分器同一套
                    _kw = dict(cfg.overlap_cfg)
                    if cfg.no_split_claim_priority:
                        _kw["clean_member_priority"] = True
                    if cfg.os_multi_member_fix:
                        _kw["multi_member_model_select"] = True
                    safe_events.share_ctx = (_OSS.OverlapSplitConfig(**_kw), detector_cfg.candidate_intensity)
                safe_events.last_committed.clear()
                safe_events.handle_cascade(f_idx, active, breaks, _bk_find_events, bk_protected, outside_wall,
                                           commit=not cfg.bk_observe_only)
                if cfg.bk_share_v2 and record_masks and safe_events.last_committed:
                    for _, _, claims_c in safe_events.last_committed:
                        for f_c, x_c, y_c in claims_c:
                            d_c = frame_evidence_map.get(f_c)
                            b_c = safe_events.observed_blobs.get(f_c, {}).get((x_c, y_c))
                            if d_c is not None and b_c is not None:
                                d_c[(x_c, y_c)] = b_c
                    safe_events.last_committed.clear()
            else:
                safe_events.handle(f_idx, active, breaks, _bk_find_events, commit=not cfg.bk_observe_only)
            if weak_trials:
                for path in weak_trials.advance(f_idx,weak_offers,safe_events,cfg):
                    start,first=path[0]
                    new=legacy.AccurateTrack(next_id,start,first,stage="dim_seed")
                    for f,b in path[1:]:
                        safe_events.remember(f,new)
                        predicted=safe_predict(new)
                        cost=pair_terms(new,b,predicted[0],predicted[1],predicted[2],cfg.shape_weights)["total"]
                        if cfg.bk_anomaly_events and cost>cfg.bk_event_cost:
                            safe_events.add_anomaly(new.track_id,f,'weak_match',b.x,b.y,cost=cost,source='weak_trial')
                        safe_events.update(new,f,b,cost)
                        new.points[-1]["match_stage"]="weak_trial_observation"
                    active[next_id]=new
                    next_id+=1
                    for f,b in path:
                        safe_events.owners[f][b.x,b.y]={new.track_id}
                        safe_events.observed_blobs[f][b.x,b.y]=b
                    if cfg.seed_start_open:safe_events.register_start(new,start,first)
            if cfg.bk_attach_seed and not cfg.seed_start_open:
                safe_events.check_seed_tails(f_idx,active,breaks,grouped,not cfg.bk_observe_only)
        elif cfg.break_backtrack:
            _bk_frame(f_idx, f_path)
        elif cfg.lock_verify:
            _lv_frame(f_idx, f_path)
        elif not cfg.timeline or (cfg.tl_windows and not any(a <= f_idx <= b for a, b in cfg.tl_windows)):
            _step(f_idx, f_path)
        else:
            _timeline_frame(f_idx, f_path)
    if _PF is not None:
        _PF.close()


    for t in active.values():
        t.is_active = False
        finished.append(t)
    rows = [p for t in finished if t.track_id < BRANCH_ID_BASE for p in t.points]
    points = pd.DataFrame(rows, columns=["frame", "track_id", "x", "y", "local_detection_area",
                                         "local_detection_median_intensity", "match_stage",
                                         "match_cost", "point_type"] + (legacy.SHAPE_COLS if legacy.RECORD_SHAPE else []))
    out = {"points": points, "total_frames": len(frame_paths),
           "diagnostics": pd.DataFrame(diag_rows), "seconds": time.time() - t0}
    if record_masks:
        out["frame_evidence"] = dict(frame_evidence)
    out["merge_log"] = pd.DataFrame(merge_log)
    out["branch_log"] = pd.DataFrame(branch_log)
    out["ghost_log"] = pd.DataFrame(ghost_log)
    out["merge_freeze_log"] = pd.DataFrame(mf_log)
    out["split_log"] = pd.DataFrame(split_log)
    out["overlap_split_log"] = pd.DataFrame(os_log)
    out["swap_log"] = pd.DataFrame(swap_log)
    if cfg.fast_reacquire:
        out["fast_reacquire_log"] = pd.DataFrame(fast_log, columns=["frame", "track_id", "x", "y", "gap"])
    if cfg.contact_coast:
        out["coast_log"] = pd.DataFrame(coast_log, columns=["frame", "track_id", "x", "y", "anchor_f"])
    if cfg.dipole_continuation:
        out["dipole_continuation_log"] = pd.DataFrame(dipole_log, columns=["frame", "track_id", "x", "y", "stride", "area"])
    out["timeline_log"] = pd.DataFrame(_TL["log"])
    out["lock_verify_log"] = pd.DataFrame(_LV["log"])
    out["backtrack_log"] = pd.DataFrame(safe_events.audit if safe_events is not None else _BK["log"])
    if safe_events is not None:
        if cfg.seed_start_open:
            out["seed_start_claims"]=pd.DataFrame(safe_events.transfer_audit,columns=["frame","start","source_owner","receiver","x","y"])
        if weak_trials:
            out["weak_trials"]=pd.DataFrame(weak_trials.audit,columns=["frame","start","last","x","y","observations","decision"])
        if cfg.bk_anomaly_events:
            out["backtrack_anomalies"]=pd.DataFrame([r for items in safe_events.anomalies.values() for r in items.values()],
                columns=["frame","track_id","kind","x","y","peers","winner","cost","speed","source","last_consulted"])
        if cfg.bk_retry_limit:
            out["backtrack_retry_log"] = pd.DataFrame(safe_events.retry_audit, columns=["track_id","frame","origin","attempt","start","x","y","owner"])
        if cfg.bk_pair_compare:
            out["backtrack_steal_log"] = pd.DataFrame(safe_events.steal_audit, columns=[
                "frame","track_id","owner","x","y","cost","owner_cost","reason"])
        if cfg.bk_share:
            out["backtrack_share_log"] = pd.DataFrame(safe_events.share_audit, columns=[
                "frame","track_id","owner","x","y","cost","accepted","F","m_owner","m_lost","e_one","e_two","two","dist","R"])
        out["backtrack_frame_log"] = pd.DataFrame(safe_events.clock)
        if cfg.bk_attach_seed:
            out["backtrack_seed_log"]=pd.DataFrame(safe_events.seed_audit,columns=[
                "frame","start","track_id","source_owner","decision","first_cost","second_cost"] + (["donor_cost"] if cfg.bk_retry_limit else []))
        out["backtrack_owner_log"] = pd.DataFrame(safe_events.occupied_audit,
            columns=["frame","event_frame","track_id","owners","x","y","candidate_source","cost"])
    out["hs_split_log"] = pd.DataFrame(_HS["hs_log"])
    out["mhyp_log"] = pd.DataFrame(mh_log)
    if cfg.trace:
        out["trace_tracks"] = pd.DataFrame(trace_tracks)
        out["trace_cands"] = pd.DataFrame(trace_cands)
        out["trace_blobs"] = pd.DataFrame(trace_blobs)
    legacy.WALL_SLIDE_PHYSICAL = _prev_wall_phys
    legacy.WALL_BODY_L = _prev_wall_L
    legacy.FLUX_WAIT_DAMP = _prev_wait_damp
    return out



def _mh_ref_brightness(t):
    br = [float(p.get("local_detection_median_intensity") or 0) for p in t.points[-12:]
          if p.get("point_type") == "local_detection"][-5:]
    return float(np.median(br)) if br else None


def _mh_create(t, live, matched, f_idx, wall_dt, contour_pts, cfg):
    """first frame without a detection: open the hypotheses (extrap = legacy default, stay, rideN with a host)"""
    px, py, _ = t.get_predicted_center_and_range(wall_dt, contour_pts)
    host, best = None, cfg.mh_host_px
    for h in live:
        if h is t or h.track_id not in matched or not h.points or h.points[-1]["frame"] != f_idx:
            continue
        d = math.hypot(h.points[-1]["x"] - px, h.points[-1]["y"] - py)
        if d <= best:
            host, best = h, d
    names = ["extrap", "stay"] + ([f"ride{n}" for n in cfg.mh_ride] if host is not None else [])
    t._hyp = {"f0": f_idx, "p0": (t.last_real_x, t.last_real_y), "v0": t.get_stable_velocity(),
              "host": host.track_id if host is not None else None,
              "host_path": {f_idx: (host.points[-1]["x"], host.points[-1]["y"])} if host is not None else {},
              "host_pred": {}, "names": names, "ref_br": _mh_ref_brightness(t), "sel": "extrap"}
    t._hyp_c = None


def _mh_select(live, cands, active, wall_dt, contour_pts, cfg, f_idx):
    """for every lost track with hypotheses: the hypothesis whose position has the nearest appearance-compatible blob
    within the track's search radius sets this frame's prediction centre"""
    for t in live:
        H = getattr(t, "_hyp", None)
        if not H:
            continue
        if H["host"] is not None and H["host"] in active:
            h = active[H["host"]]
            hx, hy, _ = legacy.AccurateTrack.get_predicted_center_and_range.__defaults__[0](h, wall_dt, contour_pts) \
                if legacy.AccurateTrack.get_predicted_center_and_range.__defaults__ else (h.private_x, h.private_y, 0)
            H["host_pred"][f_idx] = (hx, hy)
        t._hyp_c = None
        lx, ly, R = t.get_predicted_center_and_range(wall_dt, contour_pts)      # legacy centre (no override yet)
        rb = H["ref_br"]
        best = None
        hb = None                                # the host's own blob is never claimed (would make a duplicate)
        if H["host"] is not None and f_idx in H["host_pred"]:
            hx, hy = H["host_pred"][f_idx]
            near = [(math.hypot(b.x - hx, b.y - hy), id(b)) for b in cands]
            if near and min(near)[0] <= 10.0:
                hb = min(near)[1]
        k = f_idx - H["f0"] + 1
        for name in H["names"]:
            if name.startswith("ride") and k <= int(name[4:]):
                continue                         # still hidden inside the big blob: nothing to claim yet
            p = _mh_pos(t, name, f_idx)
            cx, cy = (lx, ly) if p is None else p
            for b in cands:
                if id(b) == hb:
                    continue
                if rb and not (cfg.mh_app_lo * rb <= b.brightness <= cfg.mh_app_hi * rb):
                    continue
                d = math.hypot(b.x - cx, b.y - cy)
                if d <= R and (best is None or d < best[0] - 1e-9):
                    best = (d, name, cx, cy)
        if best is None or best[1] == "extrap":
            H["sel"] = "extrap"
        else:
            H["sel"] = best[1]
            t._hyp_c = (f_idx, best[2], best[3])


def _mh_resolve(t, f_idx, mh_log):
    """the track got a detection: its hold points since f0 are rewritten along the hypothesis that found it"""
    H = t._hyp
    name = H["sel"]
    n_rw = 0
    if name != "extrap":
        for p in t.points[:-1]:
            if p["frame"] >= H["f0"] and p.get("point_type") != "local_detection":
                q = _mh_pos(t, name, p["frame"])
                if q is not None:
                    p["x"], p["y"] = float(q[0]), float(q[1]); n_rw += 1
                p["match_stage"] = f"hyp_{name}"
    mh_log.append({"frame": f_idx, "track_id": t.track_id, "f0": H["f0"], "lost": f_idx - H["f0"], "hyp": name,
                   "host": H["host"], "rewritten": n_rw, "n_hyp": len(H["names"])})
    t._hyp = None
    t._hyp_c = None

def order_recovery_events(events, bump):
    """保持同优先级事件的时间顺序，每个可疑事件最多越过 bump 个普通事件。"""
    ordered = []
    for event in events:
        end = len(ordered)
        pos = end
        if event.get("suspicious"):
            while pos > max(0, end - bump) and not ordered[pos - 1].get("suspicious"):
                pos -= 1
        ordered.insert(pos, event)
    return ordered


def _mem_contact_freeze_one(t):
    """接触开始前：冻结当时外观（面积/亮度）和速度。"""
    m = mem_get(t)
    if m is None:
        lb = getattr(t, "last_blob", None)
        if lb is not None:
            m = (float(lb.area), float(lb.brightness))
        else:
            m = _memory_ref(t, 5)
    return {"area": float(m[0]), "bright": float(m[1]),
            "vx": float(getattr(t, "vx", 0.0) or 0.0), "vy": float(getattr(t, "vy", 0.0) or 0.0),
            "x": float(t.points[-1]["x"]) if t.points else float("nan"),
            "y": float(t.points[-1]["y"]) if t.points else float("nan")}


def _mem_contact_step(f_idx, live, os_log, os_forced, cmem, hs, cfg):
    """B22：接触行写入冻结；分开（split + 强制子块）时外观判断 vs 速度判断，不一致 → highly suspicious。"""
    by_id = {t.track_id: t for t in live}
    # 本帧 overlap 日志里出现的成员组：首次见到就冻结
    for r in os_log:
        if int(r.get("frame", -1)) != f_idx:
            continue
        if r.get("action") not in ("split", "split_logonly", "heavy_overlap_keep", "duplicate_keep",
                                   "override_single_keep"):
            continue
        try:
            tids = frozenset(int(v) for v in str(r.get("tracks", "")).split(";") if str(v).strip().lstrip("-").isdigit())
        except Exception:
            continue
        if len(tids) < 2:
            continue
        if tids not in cmem:
            freeze = {}
            for tid in tids:
                t = by_id.get(tid)
                if t is None:
                    continue
                freeze[tid] = {**_mem_contact_freeze_one(t), "frozen_at": f_idx}
            if len(freeze) >= 2:
                cmem[tids] = freeze
    # 分开：本帧 os_forced 里同一组分到两个子块
    forced = [(t, b) for t, b in os_forced if b is not None]
    if len(forced) < 2:
        return
    # 按两两组合检查有冻结记忆的
    for i in range(len(forced)):
        for j in range(i + 1, len(forced)):
            t1, b1 = forced[i]; t2, b2 = forced[j]
            key = frozenset((t1.track_id, t2.track_id))
            fr = cmem.get(key)
            if fr is None or t1.track_id not in fr or t2.track_id not in fr:
                continue
            f1, f2 = fr[t1.track_id], fr[t2.track_id]
            # 外观：谁更像冻结的面积/亮度（归一化差）
            def app_cost(f, b):
                return abs(b.area - f["area"]) / max(f["area"], 1.0) + abs(b.brightness - f["bright"]) / max(f["bright"], 1.0)
            # 直配 vs 交叉
            app_straight = app_cost(f1, b1) + app_cost(f2, b2)
            app_cross = app_cost(f1, b2) + app_cost(f2, b1)
            app_assign = "straight" if app_straight <= app_cross else "cross"
            # 速度：冻结速度外推一帧后，谁离子块更近
            def vel_cost(f, b):
                px = f["x"] + f["vx"]; py = f["y"] + f["vy"]
                return math.hypot(b.x - px, b.y - py)
            vel_straight = vel_cost(f1, b1) + vel_cost(f2, b2)
            vel_cross = vel_cost(f1, b2) + vel_cost(f2, b1)
            vel_assign = "straight" if vel_straight <= vel_cross else "cross"
            row = dict(frame=f_idx, tracks=f"{t1.track_id};{t2.track_id}",
                       frozen_at=f1.get("frozen_at"),
                       app_assign=app_assign, vel_assign=vel_assign,
                       app_straight=round(app_straight, 3), app_cross=round(app_cross, 3),
                       vel_straight=round(vel_straight, 2), vel_cross=round(vel_cross, 2),
                       child1=f"{b1.x:.1f},{b1.y:.1f}", child2=f"{b2.x:.1f},{b2.y:.1f}",
                       highly_suspicious=int(app_assign != vel_assign))
            hs["hs_log"].append(row)
            if app_assign != vel_assign:
                hs["hs"].add((f_idx, key))


def _os_direct_check(os_forced, live, cands, wall_dt, contour_pts, cfg, f_idx, os_log):
    """11/23 os_direct_check: un-force a member whose best non-split candidate is about as good as its child"""
    out = []
    kid_idx = {id(b): i for i, b in enumerate(cands)}
    for t, kid in os_forced:
        if kid is None:
            out.append((t, kid)); continue
        px, py, R = t.get_predicted_center_and_range(wall_dt, contour_pts)
        if cfg.dual_hypothesis and cfg.dual_v2:
            row, _ = _dual2_row(t, cands, px, py, R, _dual2_context(t, live, wall_dt, contour_pts, cfg), cfg)
        else:
            row = np.full(len(cands), np.inf)
            for j, b in enumerate(cands):
                cx, cy = _center_for(t, b, px, py, cfg)
                if math.hypot(b.x - cx, b.y - cy) <= R:
                    tot = pair_terms(t, b, cx, cy, R, cfg.shape_weights)["total"]
                    if tot < cfg.hungarian_gate:
                        row[j] = tot
        ck = row[kid_idx[id(kid)]]
        alt = [row[j] for j, b in enumerate(cands) if getattr(b, "source", "") != "pos_split" and np.isfinite(row[j])]
        if alt and min(alt) <= ck + cfg.os_direct_margin:
            os_log.append(dict(frame=f_idx, action="direct_unforced", tracks=str(t.track_id), share=np.nan,
                               children=f"{kid.x:.1f},{kid.y:.1f}", g1=round(float(ck), 3) if np.isfinite(ck) else np.nan,
                               sepf=round(float(min(alt)), 3)))
            continue
        out.append((t, kid))
    return out


def _dim_shape(enh, lab, st, l):
    """brightness-free shape of raw component l: sigma-1 image >= half its in-component top-10 % (largest piece)"""
    from detection_library import _convex_fill_ratio, _fallback_ellipse_fit_iou, _pca_section_aspect_ratio
    X0, Y0, W_, H_, a = st[l]
    m = lab[Y0:Y0 + H_, X0:X0 + W_] == l
    pad = 3
    ys0, xs0 = max(0, Y0 - pad), max(0, X0 - pad)
    big = enh[ys0:Y0 + H_ + pad, xs0:X0 + W_ + pad].astype(np.float32)
    s = cv2.GaussianBlur(big, (0, 0), 1.0)[Y0 - ys0:Y0 - ys0 + H_, X0 - xs0:X0 - xs0 + W_]
    v = s[m]
    t10 = float(np.median(v[v >= np.percentile(v, 90)]))
    ms = m & (s >= 0.5 * t10)
    nn, ll = cv2.connectedComponents(ms.astype(np.uint8), connectivity=8)
    if nn > 2:
        ms = ll == (1 + int(np.argmax(np.bincount(ll.ravel())[1:])))
    return int(ms.sum()), _pca_section_aspect_ratio(ms), _fallback_ellipse_fit_iou(ms), _convex_fill_ratio(ms)


def _dim_seed_step(f_idx, enh, cands, active, detector_cfg, roi, wall, cfg, state, new_track):
    """11/23 dim_seed: one seed for a dim worm at a frame where its shape (not brightness) looks like a worm"""
    from detection_library import _raw_is_fiber_mask
    n, lab, st, cen = cv2.connectedComponentsWithStats((enh >= detector_cfg.candidate_intensity).astype(np.uint8), connectivity=8)
    vis = []
    for l in range(1, n):
        a = st[l, cv2.CC_STAT_AREA]
        if a < cfg.dim_area[0] or a > 4 * cfg.dim_area[1]:
            continue
        X0, Y0, W_, H_ = st[l, :4]
        v = enh[Y0:Y0 + H_, X0:X0 + W_][lab[Y0:Y0 + H_, X0:X0 + W_] == l]
        if float(np.median(v[v >= np.percentile(v, 90)])) < cfg.dim_top10:
            continue
        vis.append((l, float(cen[l][0]), float(cen[l][1])))
    hist = state["hist"]
    state["hist"] = (hist + [np.array([(x, y) for _, x, y in vis]).reshape(-1, 2)])[-3:]
    if len(hist) < 2 and not cfg.weak_trial_frames:
        return
    if not cfg.weak_trial_frames:
        h1, h2 = hist[-1], hist[-2]
    taken = [(b.x, b.y) for b in cands]
    for l, x, y in vis:
        X0, Y0, W_, H_ = st[l, :4]
        m = lab[Y0:Y0 + H_, X0:X0 + W_] == l
        # a candidate (any source) already on this component -> the normal path handles it
        if any(X0 <= bx < X0 + W_ and Y0 <= by < Y0 + H_ and m[int(by) - Y0, int(bx) - X0] for bx, by in taken
               if 0 <= int(by) - Y0 < H_ and 0 <= int(bx) - X0 < W_):
            continue
        if not filter_blobs_in_roi([MaskBlob(x=x, y=y, area=1, brightness=0.0, orientation_x=0.0, orientation_y=0.0,
                                             aspect_ratio=1.0, needs_split=False, x0=0, y0=0,
                                             mask=np.ones((1, 1), np.uint8))], roi, wall):
            continue
        # persistence + motion: a visible component within 15 px in f-1, and one within 15 px of that in f-2
        if not cfg.weak_trial_frames:
            if not len(h1) or not len(h2):
                continue
            d1 = np.hypot(h1[:, 0] - x, h1[:, 1] - y); i1 = int(np.argmin(d1))
            if d1[i1] > 15:
                continue
            d2 = np.hypot(h2[:, 0] - h1[i1, 0], h2[:, 1] - h1[i1, 1]); i2 = int(np.argmin(d2))
            if d2[i2] > 15 or math.hypot(x - h2[i2, 0], y - h2[i2, 1]) < cfg.dim_move:
                continue
        if _raw_is_fiber_mask(m, detector_cfg):
            continue
        sa, asp, iou, fill = _dim_shape(enh, lab, st, l)
        if not (cfg.dim_area[0] <= sa <= cfg.dim_area[1] and asp >= cfg.dim_aspect and iou >= cfg.dim_iou and fill >= cfg.dim_fill):
            continue
        if cfg.seed_iso == "same_worm":
            probe = MaskBlob(x=x, y=y, area=sa, brightness=0.0, orientation_x=0.0, orientation_y=0.0, aspect_ratio=1.0,
                             needs_split=False, x0=0, y0=0, mask=np.ones((1, 1), np.uint8))
            if not _seed_free(probe, active, f_idx, lab, cfg.seed_iso_px):
                continue
        elif not all(math.hypot(x - t.private_x, y - t.private_y) >= cfg.max_step_dist for t in active.values()):
            continue
        mb = _floor_blob(x, y, enh, detector_cfg)
        if mb is not None:
            new_track(mb, "dim_seed")
            taken.append((mb.x, mb.y))


def _floor_blob(x, y, enh, detector_cfg):
    """the dynamic-continuation detector at its floor (gate 6, area 5, no shape filters) on a 61x61 crop; nearest <= 8 px"""
    from dataclasses import replace
    dcfg = replace(detector_cfg, post_median_min_median_intensity=6.0, tiny_min_median_intensity=6.0,
                   large_min_median_intensity=6.0, candidate_intensity=6, candidate_min_area=5, post_median_min_area=5,
                   enable_tiny_boundary_ellipse_filter=False, enable_candidate_solid_ratio_filter=False,
                   enable_candidate_compactness_filter=False, enable_ellipse_fill_filter=False,
                   enable_candidate_aspect_filter=False, enable_large_simple_filter=False, enable_ellipse_fit_filter=False,
                   raw_fiber_reject=False)
    H, W = enh.shape[:2]
    x0, y0 = max(0, int(x) - 30), max(0, int(y) - 30)
    crop = enh[y0:min(H, int(y) + 31), x0:min(W, int(x) + 31)]
    dets = [detection_to_blob(d, origin_x=x0, origin_y=y0) for d in detect_frame(crop, dcfg).detections]
    dets = [b for b in dets if math.hypot(b.x - x, b.y - y) <= 8]
    if not dets:
        return None
    return _tag(min(dets, key=lambda b: math.hypot(b.x - x, b.y - y)), "detector")


def _label_at(lab, x, y, r=3):
    H, W = lab.shape
    xi, yi = int(round(x)), int(round(y))
    if not (0 <= xi < W and 0 <= yi < H):
        return 0
    if lab[yi, xi]:
        return int(lab[yi, xi])
    win = lab[max(0, yi - r):min(H, yi + r + 1), max(0, xi - r):min(W, xi + r + 1)]
    ys, xs = np.nonzero(win)
    if len(ys) == 0:
        return 0
    j = int(np.argmin((ys + max(0, yi - r) - yi) ** 2 + (xs + max(0, xi - r) - xi) ** 2))
    return int(win[ys[j], xs[j]])


def _seed_free(b, active, f_idx, lab, px):
    """11/23 seed_iso='same_worm': blob b may seed unless a track with a REAL point this frame is within px of it or sits
    on the same raw component (= the same worm, or a worm touching it); lost (extrapolating) tracks never block"""
    lb = _label_at(lab, b.x, b.y)
    for t in active.values():
        p = t.points[-1] if t.points else None
        if p is None or p["frame"] != f_idx or p.get("point_type") != "local_detection":
            continue
        if math.hypot(b.x - p["x"], b.y - p["y"]) < px:
            return False
        if lb and _label_at(lab, p["x"], p["y"]) == lb:
            return False
    return True


def _in_components(b, comps) -> bool:
    """True when blob b's centroid lies on one of the given raw components [(x0, y0, mask), ...]."""
    for x0, y0, raw in comps:
        h, w = raw.shape
        xi, yi = int(round(b.x)) - x0, int(round(b.y)) - y0
        if 0 <= xi < w and 0 <= yi < h and raw[yi, xi]:
            return True
    return False


def _blob_overlaps(b, x0, y0, raw) -> bool:
    """11/18 fix: membership by mask overlap, not by centroid (0.26% of detector centroids fall off their component)."""
    m = getattr(b, "mask", None)
    if m is None:
        h, w = raw.shape
        xi, yi = int(round(b.x)) - x0, int(round(b.y)) - y0
        return 0 <= xi < w and 0 <= yi < h and bool(raw[yi, xi])
    m = np.asarray(m, bool); mh, mw = m.shape; h, w = raw.shape
    ax0, ay0 = max(b.x0, x0), max(b.y0, y0); ax1, ay1 = min(b.x0 + mw, x0 + w), min(b.y0 + mh, y0 + h)
    if ax1 <= ax0 or ay1 <= ay0:
        return False
    return bool((m[ay0 - b.y0:ay1 - b.y0, ax0 - b.x0:ax1 - b.x0] & raw[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]).any())


def _recursive_split_blobs(enh, detector_cfg, rs_cfg, blobs, rows, f_idx, cfg=None, replaced=None):
    """'on' mode: replace the detector blob(s) of a raw component by its recursive-split pieces that pass the detector
    (strict = detector source; with cfg.rs_piece_gate > 0, pieces passing only the relaxed gate = 'rsplit_dim')."""
    from dataclasses import replace as _rp
    from recursive_split import frame_components, split_component
    out = list(blobs)
    relaxed = None
    if cfg is not None and cfg.rs_piece_gate > 0:
        g = cfg.rs_piece_gate
        relaxed = _rp(detector_cfg, post_median_min_median_intensity=g, tiny_min_median_intensity=g,
                      large_min_median_intensity=g, candidate_intensity=int(min(detector_cfg.candidate_intensity, max(1, g))),
                      post_median_min_area=cfg.rs_piece_min_area,
                      candidate_min_area=min(detector_cfg.candidate_min_area, cfg.rs_piece_min_area))
    comps = list(frame_components(enh, detector_cfg.candidate_intensity, detector_cfg.candidate_min_area))
    if sum(int(c[2].sum()) for c in comps) > rs_cfg.frame_max_fg:
        rows.append({"frame": f_idx, "x0": -1, "y0": -1, "w": 0, "h": 0, "raw_area": sum(int(c[2].sum()) for c in comps),
                     "n_split": 0, "n_out": 0, "n_passed": 0, "replaced_detector_blobs": 0, "n_dim": 0,
                     "pieces": "frame_skipped_flash"})
        return out
    for x0, y0, raw, sub in comps:
        if cfg is not None and cfg.rs_min_raw_area > 0 and raw.sum() < cfg.rs_min_raw_area:
            continue
        res = split_component(sub, raw, rs_cfg)
        if res["n_out"] < 2:
            continue
        h, w = raw.shape
        passed = []
        for m in res["pieces"]:
            img = np.where(m, sub, 0).astype(np.uint8)     # this piece alone, same pixel values
            dets = detect_frame(img, detector_cfg).detections
            src = "detector"
            if len(dets) != 1 and relaxed is not None:
                dets = detect_frame(img, relaxed).detections
                src = "rsplit_dim"
            if len(dets) == 1:
                b = _tag(detection_to_blob(dets[0], origin_x=x0, origin_y=y0), src)
                b.rsplit = True
                passed.append(b)
        if len(passed) < 2:
            continue
        inside = [b for b in out if not getattr(b, "rsplit", False) and _blob_overlaps(b, x0, y0, raw)]
        out = [b for b in out if b not in inside] + passed
        if replaced is not None:
            replaced.append((x0, y0, raw))
        rows.append({"frame": f_idx, "x0": x0, "y0": y0, "w": w, "h": h, "raw_area": res["raw_area"],
                     "n_split": res["n_split"], "n_out": res["n_out"], "n_passed": len(passed),
                     "replaced_detector_blobs": len(inside),
                     "n_dim": sum(getattr(b, "source", "") == "rsplit_dim" for b in passed),
                     "pieces": ";".join(f"{b.x:.1f},{b.y:.1f},{b.area},{b.brightness:.0f}" for b in passed)})
    return out


def _recursive_split_log(enh, detector_cfg, rs_cfg, det_res, live, wall_dt, contour_pts, f_idx, rows):
    """Log-only pass of recursive_split over the frame's raw candidate components (no effect on tracking)."""
    from recursive_split import frame_components, split_component
    dets = [(d.x, d.y) for d in det_res.detections]
    preds = [(t.track_id,) + tuple(t.get_predicted_center_and_range(wall_dt, contour_pts)[:2]) + (t.missed,) for t in live]
    for x0, y0, raw, sub in frame_components(enh, detector_cfg.candidate_intensity, detector_cfg.candidate_min_area):
        h, w = raw.shape
        def inside(x, y, pad=0):
            xi, yi = int(round(x)) - x0, int(round(y)) - y0
            if not (-pad <= xi < w + pad and -pad <= yi < h + pad):
                return False
            ys, xs = slice(max(0, yi - pad), max(0, yi + pad + 1)), slice(max(0, xi - pad), max(0, xi + pad + 1))
            return bool(raw[ys, xs].any())
        n_det = sum(inside(x, y) for x, y in dets)
        in_preds = [p for p in preds if inside(p[1], p[2], pad=3)]
        res = split_component(sub, raw, rs_cfg)
        if res["n_split"] < 2 and n_det <= 1 and len(in_preds) <= 1:
            continue   # ordinary single component: nothing to log
        cen = [(float(np.nonzero(m)[1].mean() + x0), float(np.nonzero(m)[0].mean() + y0), int(m.sum()))
               for m in res["pieces"]]
        rows.append({"frame": f_idx, "x0": x0, "y0": y0, "w": w, "h": h, "raw_area": res["raw_area"],
                     "n_split": res["n_split"], "merged_back": res["merged_back"], "n_out": res["n_out"],
                     "fill": res["fill"], "iou": res["iou"], "n_detector_blobs": n_det,
                     "n_preds": len(in_preds), "n_fresh_preds": sum(p[3] == 0 for p in in_preds),
                     "pred_tracks": ";".join(str(p[0]) for p in in_preds),
                     "pieces": ";".join(f"{x:.1f},{y:.1f},{a}" for x, y, a in cen)})


def _online_ghost_backtrack(t, f_idx, cfg) -> bool:
    real_idx = [i for i, p in enumerate(t.points) if p.get("point_type") == "local_detection"]
    if len(real_idx) < cfg.ghost_min_run + 1:
        return False
    tail = [t.points[i]["local_detection_median_intensity"] for i in real_idx[-cfg.ghost_min_run:]]
    if max(tail) > cfg.ghost_dark or max(tail) - min(tail) > cfg.ghost_flat:
        return False
    k = len(real_idx) - cfg.ghost_min_run
    while k > 0 and t.points[real_idx[k - 1]]["local_detection_median_intensity"] <= cfg.ghost_near:
        k -= 1
    if k == 0:
        return False          # dark from the seed on: leave it (offline rules decide)
    keep = t.points[real_idx[k - 1]]  # last good real point
    trim_frame = t.points[real_idx[k]]["frame"]
    t.points = [p for p in t.points if p["frame"] < trim_frame]
    snap = keep.get("_snap")
    t.last_real_x = t.private_x = keep["x"]
    t.last_real_y = t.private_y = keep["y"]
    t.last_real_frame = keep["frame"]
    if snap is not None:
        t.vx, t.vy, t.last_blob, t.velocity_history = snap[0], snap[1], snap[2], list(snap[3])
    t.missed = f_idx - keep["frame"]
    t._ghost_recover = True
    t._max_missed = t.missed + cfg.max_missed_frames
    t.in_overlap, t.overlap_frames = False, 0
    return True


def _fiber_like(b, raw, cfg) -> bool:
    """Detector blob that looks like a fiber fragment: thin and sparkly (see v45_review/fiber_feats.py)."""
    if getattr(b, "source", "detector") != "detector" or getattr(b, "mask", None) is None:
        return False
    h, w = b.mask.shape[:2]
    c = raw[max(0, int(b.y0)):int(b.y0) + h, max(0, int(b.x0)):int(b.x0) + w].astype(np.float32)
    if c.size == 0:
        return False
    thick = b.area / max(1, max(h, w))
    cv = float(c.std() / max(1.0, float(c.mean())))
    return thick < cfg.fiber_thick and cv > cfg.fiber_cv


def _dynamic_continuation_blobs(live, cands, enh, roi, wall, wall_dt, contour_pts, detector_cfg, cfg):
    from dataclasses import replace
    H, W = enh.shape[:2]
    extra: list[MaskBlob] = []
    for t in live:
        px, py, R = t.get_predicted_center_and_range(wall_dt, contour_pts)
        prev = float(t.last_blob.brightness)
        prev_area = float(t.last_blob.area)
        if getattr(cfg, "memory_ref", False):
            m = mem_get(t)
            if m is not None:
                prev_area = m[0]
                if getattr(cfg, "memory_bright", True):
                    prev = m[1]
        gate = max(cfg.cont_floor, min(detector_cfg.post_median_min_median_intensity, cfg.cont_ratio * prev))
        dcfg = replace(detector_cfg, post_median_min_median_intensity=gate, tiny_min_median_intensity=gate,
                       large_min_median_intensity=gate,
                       candidate_intensity=int(min(detector_cfg.candidate_intensity, max(1, math.floor(gate)))))
        if cfg.cont_cand_ratio > 0:
            dcfg = replace(dcfg, candidate_intensity=int(max(3, math.floor(cfg.cont_cand_ratio * gate))))
        if not getattr(cfg, "raw_fiber_in_dyn", True) and getattr(dcfg, "raw_fiber_reject", False):
            dcfg = replace(dcfg, raw_fiber_reject=False)
        elif getattr(cfg, "raw_fiber_dyn_wmax", 0.0) > 0 and getattr(dcfg, "raw_fiber_reject", False):
            dcfg = replace(dcfg, raw_fiber_wmax=cfg.raw_fiber_dyn_wmax)
        if not cfg.cont_shape_filter:
            dcfg = replace(dcfg, enable_tiny_boundary_ellipse_filter=False, enable_candidate_solid_ratio_filter=False,
                           enable_candidate_compactness_filter=False, enable_ellipse_fill_filter=False,
                           enable_candidate_aspect_filter=False, enable_large_simple_filter=False,
                           enable_ellipse_fit_filter=False)
        if cfg.cont_area_ratio > 0:
            a_gate = int(max(cfg.cont_area_floor, min(detector_cfg.post_median_min_area,
                                                     round(cfg.cont_area_ratio * prev_area))))
            dcfg = replace(dcfg, candidate_min_area=min(dcfg.candidate_min_area, a_gate), post_median_min_area=a_gate)
        half = int(R) + cfg.cont_margin
        dual = getattr(cfg, "dual_hypothesis", False)
        if dual and getattr(cfg, "dual_v2", False) and hasattr(t, "last_real_x"):
            dual = _dual2_context(t, live, wall_dt, contour_pts, cfg) or \
                not any(math.hypot(o.x - px, o.y - py) <= R for o in cands)
        lx, ly = (getattr(t, "last_real_x", px), getattr(t, "last_real_y", py)) if dual else (px, py)
        x0, x1 = max(0, int(min(px, lx)) - half), min(W, int(max(px, lx)) + half + 1)
        y0, y1 = max(0, int(min(py, ly)) - half), min(H, int(max(py, ly)) + half + 1)
        crop = enh[y0:y1, x0:x1]
        if crop.size < 25:
            continue
        for d in detect_frame(crop, dcfg).detections:
            b = detection_to_blob(d, origin_x=x0, origin_y=y0)
            if math.hypot(b.x - px, b.y - py) > R and not (
                    dual and math.hypot(b.x - lx, b.y - ly) <= R and _second_center_ok(t, b, cfg)):
                continue
            if cfg.backward_soft_loss:
                if _backward_soft_loss(t, b, wall_dt, cfg) >= cfg.hungarian_gate:
                    continue
            elif _backward_jump_veto(t, b, wall_dt, cfg):
                continue
            if any(math.hypot(b.x - o.x, b.y - o.y) < 6.0 for o in cands + extra):
                continue   # already a normal detection (or found for another track)
            if not filter_blobs_in_roi([b], roi, wall):
                continue
            extra.append(_tag(b, "dynamic"))
    return extra


def _frame_cands(raw, enh, f_idx, detector_cfg, rs_cfg, cfg, roi, wall):
    """The tracking-state-independent first block of _step (moved here 11/24, code unchanged): full-frame detection,
    recursive split, ROI / fiber filter, big-blob median split.  Returns (det_res, cands, rs_replaced, split_log rows).
    Called inline by _step, or ahead of time by FRAME_WORKERS worker processes."""
    rows: list[dict] = []
    det_res = detect_frame(enh, detector_cfg)
    blobs = [_tag(detection_to_blob(d), "detector") for d in det_res.detections]
    rs_replaced: list = []
    if cfg.detector_recursive == "on":
        blobs = _recursive_split_blobs(enh, detector_cfg, rs_cfg, blobs, rows, f_idx, cfg, rs_replaced)
    valid = filter_blobs_in_roi(blobs, roi, wall)
    if getattr(cfg, "fiber_reject", False):
        valid = [b for b in valid if not _fiber_like(b, raw, cfg)]

    split_candidates = [b for b in valid if getattr(b, "needs_split", False) or b.area >= cfg.split_area]
    normal = [b for b in valid if b not in split_candidates]
    expanded = []
    H, W = enh.shape[:2]
    if (cfg.merge_split == "canny" and cfg.canny_trigger == "any") or cfg.merge_split == "median_dyn":
        normal, split_candidates = normal + split_candidates, []   # big blobs go through the Canny check below
    for b in split_candidates:
        pad = 40
        x0, x1 = max(0, int(b.x - pad)), min(W, int(b.x + pad))
        y0, y1 = max(0, int(b.y - pad)), min(H, int(b.y + pad))
        children = legacy.try_local_median_cleanup_split(enh[y0:y1, x0:x1], x0, y0)
        if len(children) >= 2:
            for ch in children:
                expanded.append(_tag(MaskBlob(
                    x=float(ch["x"]), y=float(ch["y"]), area=int(ch["area"]),
                    brightness=float(ch["brightness"]), orientation_x=0.0, orientation_y=0.0,
                    aspect_ratio=2.0, needs_split=False, x0=int(ch["x"] - 5), y0=int(ch["y"] - 5),
                    mask=np.ones((10, 10), dtype=np.uint8)), "split"))
        else:
            expanded.append(b)
    return det_res, normal + expanded, rs_replaced, rows


_PFC: dict = {}


def _pf_init(paths, detector_cfg, rs_cfg, cfg, roi, wall, threads):
    _PFC.update(paths=paths, det=detector_cfg, rs=rs_cfg, cfg=cfg, roi=roi, wall=wall)
    if threads:
        cv2.setNumThreads(threads)


def _pf_work(f_idx):
    import pickle
    c = _PFC
    raw = cv2.imread(str(c["paths"][f_idx]), cv2.IMREAD_GRAYSCALE)
    enh = cv2.multiply(raw, c["cfg"].contrast_factor)
    _, cands, rep, rows = _frame_cands(raw, enh, f_idx, c["det"], c["rs"], c["cfg"], c["roi"], c["wall"])
    return (pickle.dumps((cands, rep), protocol=pickle.HIGHEST_PROTOCOL),
            pickle.dumps(rows, protocol=pickle.HIGHEST_PROTOCOL))


class _FramePrefetch:
    """11/24 FRAME_WORKERS=N (>1)：N 个进程提前算后面帧的 _frame_cands（TrackMate / ultrack 的"检测按帧并行，连接串行"）。
    主进程按帧号取结果（pickle 往返，对象和现算的一样）；同一帧被重放（timeline / lock_verify）也能再取。"""

    def __init__(self, paths, detector_cfg, rs_cfg, cfg, roi, wall, workers):
        import multiprocessing as mp
        meth = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        # cv2.setNumThreads in a FORKED child deadlocks once the parent has used OpenCV's thread pool (11/24 test):
        # only fresh (spawn, Windows) workers set it
        threads = 0 if meth == "fork" else int(_os.environ.get("FRAME_WORKER_THREADS") or 1)
        self.pool = mp.get_context(meth).Pool(workers, initializer=_pf_init,
                                              initargs=(list(paths), detector_cfg, rs_cfg, cfg, roi, wall, threads))
        self.n, self.ahead = len(paths), max(8, 4 * workers)
        self.pending: dict = {}
        self.done: dict = {}
        self.next = 0

    def get(self, f):
        import pickle
        while self.next < self.n and self.next <= f + self.ahead:
            self.pending[self.next] = self.pool.apply_async(_pf_work, (self.next,))
            self.next += 1
        if f not in self.done:
            r = self.pending.pop(f, None)
            self.done[f] = r.get() if r is not None else self.pool.apply(_pf_work, (f,))
        for k in [k for k in self.done if k < f - 64]:
            del self.done[k]
        b1, b2 = self.done[f]
        cands, rep = pickle.loads(b1)
        return cands, rep, pickle.loads(b2), b1

    def close(self):
        self.pool.terminate()
        self.pool.join()


def frame_store_key(cfg, detector_cfg) -> str:
    """FAST2: online and seed reverse share per-frame candidates only when tracker + detector config are identical."""
    return repr(cfg) + "|" + repr(detector_cfg)


BRANCH_ID_BASE = 10_000_000


def _has_branch(active, tid) -> bool:
    return any(getattr(t, "branch_parent", None) == tid for t in active.values())


def _shared_point(f, tid, b):
    return {"frame": f, "track_id": tid, "x": b.x, "y": b.y, "local_detection_area": b.area,
            "local_detection_median_intensity": b.brightness, "match_stage": "merge_follow",
            "match_cost": 0.0, "point_type": "merge_shared"}


def _branch_ride_and_spawn(live, active, cands, pairs, matched, assigned, prev_blob, branch_log,
                           enh, wall_dt, contour_pts, cfg, f_idx, next_id):
    """Stable-confirm version of strategy 1, part 1 (after assignment, before hold).
    Riding follow branches move with their host blob and try to come free (split / emerged);
    new follow branches are spawned for tracks that just lost their worm into another track's blob."""
    from median_split_dyn import split
    owner = {c: live[r] for r, c, _, _ in pairs}
    by_id = {t.track_id: t for t in active.values()}
    for fb in [t for t in active.values() if getattr(t, "riding", False)]:
        host_t = by_id.get(fb.host_id)
        hc = [c for c, t in owner.items() if host_t is not None and t.track_id == host_t.track_id]
        if not hc:   # host lost: nearest taken blob within the host radius, else coast a few frames, else die
            rad = min(60.0, cfg.branch_host_radius + cfg.branch_host_grow * (f_idx - fb.branch_start))
            near = [(math.hypot(cands[c].x - fb.private_x, cands[c].y - fb.private_y), c) for c in owner]
            near = [x for x in near if x[0] <= rad]
            if not near:
                fb.host_miss = getattr(fb, "host_miss", 0) + 1
                if fb.host_miss > cfg.branch_host_miss:
                    fb.riding = False; fb.dead = True
                    branch_log.append({**fb.log, "end_frame": f_idx, "result": "follow_host_lost"})
                    continue
                hv = getattr(fb, "host_v", (0.0, 0.0))
                fb.private_x, fb.private_y = fb.private_x + hv[0], fb.private_y + hv[1]
                fb.points.append({"frame": f_idx, "track_id": fb.track_id, "x": fb.private_x, "y": fb.private_y,
                                  "local_detection_area": fb.u_ref.area,
                                  "local_detection_median_intensity": fb.u_ref.brightness,
                                  "match_stage": "merge_follow_coast", "match_cost": 0.0, "point_type": "merge_shared"})
                matched.add(fb.track_id)
                continue
            hc = [min(near)[1]]
        fb.host_miss = 0
        c = hc[0]
        host, v = cands[c], owner[c]
        R = 16.0 + 40.0 * min(f_idx - fb.branch_start, 15) / 15.0
        took = None
        a = split(enh, host) if getattr(host, "mask", None) is not None else {"merged": False}
        if a["merged"]:
            kids = a["children"]
            ufake = type("Ref", (), {"last_blob": fb.u_ref, "vx": 0.0, "vy": 0.0})()
            vfake = type("Ref", (), {"last_blob": fb.v_ref, "vx": 0.0, "vy": 0.0})()
            cm = np.array([[pair_terms(ufake, k, host.x, host.y, max(R, 16.0), cfg.shape_weights)["total"] for k in kids],
                           [pair_terms(vfake, k, host.x, host.y, max(R, 16.0), cfg.shape_weights)["total"] for k in kids]])
            rr, cc = linear_sum_assignment(cm)
            asg = dict(zip(rr, cc))
            if 0 in asg and cm[0, asg[0]] < cfg.hungarian_gate:
                took = (kids[asg[0]], cm[0, asg[0]], "merge_branch_split")
                if 1 in asg and v.points and v.points[-1]["frame"] == f_idx:
                    kv = kids[asg[1]]
                    v.points[-1].update(x=kv.x, y=kv.y, local_detection_area=kv.area,
                                        local_detection_median_intensity=kv.brightness)
                    if legacy.RECORD_SHAPE:
                        v.points[-1].update(legacy.shape_fields(kv))
                    v.last_real_x, v.last_real_y, v.private_x, v.private_y = kv.x, kv.y, kv.x, kv.y
                    v.last_blob = kv
        if took is None:
            ufake = type("Ref", (), {"last_blob": fb.u_ref, "vx": 0.0, "vy": 0.0})()
            free = [(pair_terms(ufake, cands[c2], host.x, host.y, max(R, 16.0), cfg.shape_weights)["total"], c2)
                    for c2 in range(len(cands)) if c2 not in assigned and c2 != c
                    and _mask_distance(host, cands[c2].x, cands[c2].y) <= 16.0]
            free = [x for x in free if x[0] < cfg.hungarian_gate]
            if free:
                cost_f, c2 = min(free)
                took = (cands[c2], cost_f, "merge_branch_emerged")
                assigned.add(c2)
        if took is not None:
            k, cost_k, stage = took
            fb.add_point(f_idx, k.x, k.y, k.area, k.brightness, "hungarian_match", cost_k, blob=k)
            fb.points[-1]["match_stage"] = stage
            fb.riding = False                    # from now on an ordinary track (still a branch)
            matched.add(fb.track_id)
            fb.came_free = f_idx
        else:
            fb.host_v = (host.x - fb.private_x, host.y - fb.private_y)
            fb.points.append(_shared_point(f_idx, fb.track_id, host))
            fb.private_x, fb.private_y = host.x, host.y
            fb.last_real_x, fb.last_real_y, fb.last_real_frame = host.x, host.y, f_idx
            fb.missed = 0
            matched.add(fb.track_id)
            if v.points and v.points[-1]["frame"] == f_idx:
                v.last_blob = fb.v_ref           # host keeps its pre-merge appearance as reference
    # spawn
    for u in live:
        if (u.track_id in matched or u.missed != 0 or u.track_id >= BRANCH_ID_BASE
                or _has_branch(active, u.track_id)):
            continue
        px, py, R = u.get_predicted_center_and_range(wall_dt, contour_pts)
        best = None
        for c, v in owner.items():
            if v.track_id == u.track_id or v.track_id >= BRANCH_ID_BASE:
                continue
            d = _mask_distance(cands[c], px, py)
            if d > R or (best is not None and d >= best[0]):
                continue
            if cfg.branch_trigger == "merged_blob":
                vb = prev_blob.get(v.track_id)
                if vb is None or _body_gap(u.last_blob, vb) > cfg.branch_close_px:
                    continue
                if not _looks_merged(cands[c], cfg, enh):
                    continue
            best = (d, c, v)
        if best is None:
            continue
        _, c, v = best
        host = cands[c]
        fb = legacy.AccurateTrack(next_id, f_idx, host, stage="merge_follow")
        next_id += 1
        fb.points = [_shared_point(f_idx, fb.track_id, host)]
        fb.last_blob = u.last_blob                   # appearance of the swallowed worm
        fb.vx, fb.vy = u.vx, u.vy
        fb.velocity_history = list(u.velocity_history)
        fb.riding, fb.dead = True, False
        fb.branch_parent, fb.branch_start, fb.host_id = u.track_id, f_idx, v.track_id
        fb.u_ref, fb.v_ref = u.last_blob, prev_blob.get(v.track_id, v.last_blob)
        fb.log = {"track_id": u.track_id, "branch_id": fb.track_id, "host_track_id": v.track_id, "start_frame": f_idx}
        if v.points and v.points[-1]["frame"] == f_idx:
            v.last_blob = fb.v_ref
        active[fb.track_id] = fb
    return next_id


def _body_gap(a, b) -> float:
    """Distance between the nearest pixels of two blob masks (centre distance if a mask is missing)."""
    ma, mb = getattr(a, "mask", None), getattr(b, "mask", None)
    if ma is None or mb is None:
        return math.hypot(a.x - b.x, a.y - b.y)
    ya, xa = np.nonzero(np.asarray(ma, bool)); yb, xb = np.nonzero(np.asarray(mb, bool))
    if len(xa) == 0 or len(xb) == 0:
        return math.hypot(a.x - b.x, a.y - b.y)
    pa = np.column_stack([xa + a.x0, ya + a.y0]).astype(float)
    pb = np.column_stack([xb + b.x0, yb + b.y0]).astype(float)
    from scipy.spatial import cKDTree
    return float(cKDTree(pb).query(pa, k=1)[0].min())


def _looks_merged(b, cfg, enh=None) -> bool:
    if getattr(b, "mask", None) is None:
        return b.area > cfg.branch_big_area
    if cfg.branch_shape_on == "region" and enh is not None:
        from median_split_dyn import split
        m = np.asarray(split(enh, b)["mask"], bool)
    else:
        m = np.asarray(b.mask, bool)
    area = int(m.sum())
    if area > cfg.branch_big_area:
        return True
    if area <= cfg.branch_mid_area:
        return False
    from detection_library import _fallback_ellipse_fit_iou, _pca_section_aspect_ratio
    iou = _fallback_ellipse_fit_iou(m)
    pca = _pca_section_aspect_ratio(m)
    lo, hi = cfg.branch_pca_range
    return (not np.isfinite(iou) or iou < cfg.branch_min_iou) or (not np.isfinite(pca) or pca < lo or pca > hi)


def _stable(points, start, k, dark, flat) -> bool:
    """k consecutive exclusive real points ending at the last point, all after start, not ghost-like."""
    run = []
    for p in reversed(points):
        if p["frame"] <= start or p["point_type"] != "local_detection":
            break
        if run and run[-1]["frame"] - p["frame"] != 1:
            break
        run.append(p)
    if len(run) < k:
        return False
    b = [p["local_detection_median_intensity"] for p in run[:k]]
    ghost = max(b) <= dark and max(b) - min(b) <= flat
    return not ghost


def _branch_confirm(active, finished, branch_log, cfg, f_idx):
    """Stable-confirm version of strategy 1, part 2 (after hold / retire)."""
    for fb in [t for t in list(active.values()) if getattr(t, "branch_parent", None) is not None]:
        u = active.get(fb.branch_parent)
        k, dk, fl = cfg.branch_stable_k, cfg.branch_ghost_dark, cfg.branch_ghost_flat
        if getattr(fb, "dead", False) or u is None:
            active.pop(fb.track_id, None)
            if not getattr(fb, "dead", False):
                branch_log.append({**fb.log, "end_frame": f_idx, "result": "parent_gone"})
            continue
        u_ok = _stable(u.points, fb.branch_start, k, dk, fl)
        f_ok = _stable(fb.points, fb.branch_start, k, dk, fl)
        if u_ok:                                       # coast branch stable -> drop follow branch
            active.pop(fb.track_id)
            branch_log.append({**fb.log, "end_frame": f_idx, "result": "coast_confirmed"})
        elif f_ok and cfg.branch_follow_can_win:       # follow branch stable -> it becomes the track
            keep = [p for p in u.points if p["frame"] < fb.branch_start]
            for p in fb.points:
                p["track_id"] = u.track_id
            u.points = keep + fb.points
            for attr in ("last_blob", "last_real_x", "last_real_y", "last_real_frame", "private_x", "private_y",
                         "vx", "vy", "missed", "prev_vx", "prev_vy", "prev_real_x", "prev_real_y", "prev_real_frame",
                         "velocity_history"):
                setattr(u, attr, getattr(fb, attr))
            active.pop(fb.track_id)
            branch_log.append({**fb.log, "end_frame": f_idx, "result": "follow_confirmed",
                               "came_free": getattr(fb, "came_free", None)})
        elif f_idx - fb.branch_start > cfg.branch_max_wait or fb.missed >= cfg.max_missed_frames:
            active.pop(fb.track_id)
            branch_log.append({**fb.log, "end_frame": f_idx, "result": "timeout_keep_coast"})


def _mask_distance(b, x, y) -> float:
    m = getattr(b, "mask", None)
    if m is None:
        return math.hypot(b.x - x, b.y - y)
    ys, xs = np.nonzero(np.asarray(m, bool))
    if len(xs) == 0:
        return math.hypot(b.x - x, b.y - y)
    return float(np.min(np.hypot(xs + b.x0 - x, ys + b.y0 - y)))


def _release_host(fo, by_id):
    """Nothing to undo: the host's reference is refreshed by its next real match."""
    return None


def _branch_step(live, active, cands, pairs, matched, assigned, prev_blob, followers, branch_log,
                 enh, wall_dt, contour_pts, cfg, f_idx):
    """Strategy 1 (see TrackerConfig.merge_branching).  Runs after assignment, before hold."""
    from median_split_dyn import split
    owner = {c: live[r] for r, c, _, _ in pairs}            # blob index -> track that took it
    by_id = {t.track_id: t for t in live}

    # --- existing followers: resolve or advance ---
    for tid in list(followers):
        fo = followers[tid]
        u = by_id.get(tid)
        if u is None:
            branch_log.append({**fo["log"], "end_frame": f_idx, "result": "track_gone"}); _release_host(fo, by_id); followers.pop(tid); continue
        if tid in matched:
            # the track got a blob: which branch explains it better?  closer to where the follow
            # branch is (the merged blob) -> follow confirmed (worms separated without needing a cut);
            # closer to the coasting prediction -> coast confirmed.
            p = u.points[-1]
            d_follow = math.hypot(p["x"] - fo["x"], p["y"] - fo["y"])
            d_coast = math.hypot(p["x"] - fo["coast_x"], p["y"] - fo["coast_y"])
            if d_follow < d_coast:
                shared = dict(fo["path"])
                for q in u.points:
                    if q["frame"] in shared and q["point_type"] != "local_detection":
                        q["x"], q["y"] = shared[q["frame"]]
                        q["match_stage"], q["point_type"] = "merge_follow", "merge_shared"
                res = "follow_confirmed_separated"
            else:
                res = "coast_confirmed"
            branch_log.append({**fo["log"], "end_frame": f_idx, "result": res, "d_follow": d_follow, "d_coast": d_coast})
            _release_host(fo, by_id)
            followers.pop(tid); continue
        if f_idx - fo["start"] > cfg.branch_max_wait:
            branch_log.append({**fo["log"], "end_frame": f_idx, "result": "timeout"}); _release_host(fo, by_id); followers.pop(tid); continue
        # host = taken blob nearest to the follower
        R = 16.0 + 40.0 * (f_idx - fo["start"]) / 15.0
        hosts = [(math.hypot(cands[c].x - fo["x"], cands[c].y - fo["y"]), c) for c in owner
                 if owner[c].track_id != tid]
        hosts = [h for h in hosts if h[0] <= min(R, 60.0)]
        if not hosts:
            branch_log.append({**fo["log"], "end_frame": f_idx, "result": "follow_lost"}); _release_host(fo, by_id); followers.pop(tid); continue
        _, c = min(hosts)
        host, v = cands[c], owner[c]
        a = split(enh, host) if getattr(host, "mask", None) is not None else {"merged": False}
        if a["merged"]:
            kids = a["children"]
            cu = [pair_terms(u, k, fo["x"], fo["y"], max(R, 16.0), cfg.shape_weights)["total"] for k in kids]
            vt = type("Ref", (), {"last_blob": fo["v_ref"]})()
            cv = [pair_terms(vt, k, host.x, host.y, max(R, 16.0), cfg.shape_weights)["total"] for k in kids]
            cm = np.array([cu, cv])
            rr, cc = linear_sum_assignment(cm)
            ku = dict(zip(rr, cc)).get(0)
            if ku is not None and cm[0, ku] < cfg.hungarian_gate:
                k_u = kids[ku]
                k_v = kids[dict(zip(rr, cc))[1]] if 1 in dict(zip(rr, cc)) else None
                # rewrite u's coasting points since the merge with the shared follow positions
                shared = dict(fo["path"])
                for p in u.points:
                    if p["frame"] in shared and p["point_type"] != "local_detection":
                        p["x"], p["y"] = shared[p["frame"]]
                        p["match_stage"], p["point_type"] = "merge_follow", "merge_shared"
                u.add_point(f_idx, k_u.x, k_u.y, k_u.area, k_u.brightness, "hungarian_match", cm[0, ku], blob=k_u)
                u.points[-1]["match_stage"] = "merge_branch_split"
                matched.add(tid)
                if k_v is not None and v.points and v.points[-1]["frame"] == f_idx:
                    v.points[-1].update(x=k_v.x, y=k_v.y, local_detection_area=k_v.area,
                                        local_detection_median_intensity=k_v.brightness)
                    if legacy.RECORD_SHAPE:
                        v.points[-1].update(legacy.shape_fields(k_v))
                    v.last_real_x, v.last_real_y = k_v.x, k_v.y
                    v.private_x, v.private_y = k_v.x, k_v.y
                    v.last_blob = k_v
                branch_log.append({**fo["log"], "end_frame": f_idx, "result": "follow_confirmed_split"})
                followers.pop(tid)
                continue
        # the worm may also come out by itself: a free (unassigned) blob right next to the host
        free = [(pair_terms(u, cands[c2], fo["x"], fo["y"], max(R, 16.0), cfg.shape_weights)["total"], c2)
                for c2 in range(len(cands)) if c2 not in assigned and c2 != c
                and _mask_distance(host, cands[c2].x, cands[c2].y) <= 16.0
                and math.hypot(cands[c2].x - fo["x"], cands[c2].y - fo["y"]) <= max(R, 16.0)]
        free = [x for x in free if x[0] < cfg.hungarian_gate]
        if free:
            cost_f, c2 = min(free)
            k_u = cands[c2]
            shared = dict(fo["path"])
            for q in u.points:
                if q["frame"] in shared and q["point_type"] != "local_detection":
                    q["x"], q["y"] = shared[q["frame"]]
                    q["match_stage"], q["point_type"] = "merge_follow", "merge_shared"
            u.add_point(f_idx, k_u.x, k_u.y, k_u.area, k_u.brightness, "hungarian_match", cost_f, blob=k_u)
            u.points[-1]["match_stage"] = "merge_branch_emerged"
            matched.add(tid)
            assigned.add(c2)
            branch_log.append({**fo["log"], "end_frame": f_idx, "result": "follow_confirmed_emerged"})
            followers.pop(tid)
            continue
        fo["x"], fo["y"] = host.x, host.y
        fo["path"].append((f_idx, (host.x, host.y)))
        # the host keeps its pre-merge appearance as reference while it carries the merged blob
        if v.points and v.points[-1]["frame"] == f_idx:
            v.last_blob = fo["v_ref"]
        fo["host_id"] = v.track_id
    # coast branch position for the next frame (where the track itself is predicted)
    for tid, fo in followers.items():
        u = by_id.get(tid)
        if u is not None:
            fo["coast_x"], fo["coast_y"], _ = u.get_predicted_center_and_range(wall_dt, contour_pts)

    # --- new branches: a track that just lost its worm into a grown blob taken by another track ---
    for u in live:
        if u.track_id in matched or u.track_id in followers or u.missed != 0:
            continue
        px, py, R = u.get_predicted_center_and_range(wall_dt, contour_pts)
        best = None
        for c, v in owner.items():
            b = cands[c]
            ref = prev_blob.get(v.track_id)
            if ref is None or v.track_id == u.track_id:
                continue
            d = _mask_distance(b, px, py)       # to the nearest pixel of the blob, not its centre
            if d <= R and (cfg.branch_grow <= 0 or b.area >= cfg.branch_grow * float(ref.area)) and (best is None or d < best[0]):
                best = (d, c, v)
        if best is None:
            continue
        _, c, v = best
        b = cands[c]
        if v.points and v.points[-1]["frame"] == f_idx:
            v.last_blob = prev_blob[v.track_id]          # freeze the host's appearance reference
        cx_, cy_, _ = u.get_predicted_center_and_range(wall_dt, contour_pts)
        followers[u.track_id] = {"start": f_idx, "x": b.x, "y": b.y, "v_ref": prev_blob[v.track_id],
                                 "coast_x": cx_, "coast_y": cy_, "host_id": v.track_id,
                                 "path": [(f_idx, (b.x, b.y))],
                                 "log": {"track_id": u.track_id, "host_track_id": v.track_id, "start_frame": f_idx,
                                         "host_area": b.area, "host_prev_area": prev_blob[v.track_id].area}}


def _median_dyn_split(cands, enh, cfg, merge_log, f_idx):
    from median_split_dyn import MedianSplitConfig, split
    mcfg = MedianSplitConfig(**cfg.median_split)
    out = []
    for b in cands:
        big = getattr(b, "needs_split", False) or b.area >= cfg.split_area
        if not big or getattr(b, "mask", None) is None:
            out.append(b)
            continue
        a = split(enh, b, mcfg)
        merge_log.append({"frame": f_idx, "x": b.x, "y": b.y, "area": b.area, "source": getattr(b, "source", ""),
                          "why": "big", "tracks_near": "", "merged": a["merged"], "children": len(a["children"])})
        if a["merged"]:
            tag = "split_dynamic" if getattr(b, "source", "") in ("dynamic", "rsplit_dim") else "split"
            out.extend(_tag(ch, tag) for ch in a["children"])
        else:
            out.append(b)
    return out


def _overlap_entry_blob(t, f_idx):
    """As get_overlap_entry_blob in the overlap-group tracker: real physical evidence from the previous frame only."""
    b = t.last_blob
    if t.missed or t.last_real_frame != f_idx - 1 or b is None or b.area < 14 or getattr(b, "mask", None) is None:
        return None
    return b


def _canny_merge_check(live, cands, enh, wall_dt, contour_pts, cfg, merge_log, f_idx):
    from canny_split import CannyConfig, analyse
    ccfg = CannyConfig(**cfg.canny)
    if cfg.canny_trigger == "overlap_group":
        from overlap_mask_match_v70 import overlap_connected_groups, mask_intersection_pixels, MIN_INTERSECTION
        entries = [(t, _overlap_entry_blob(t, f_idx)) for t in live]
        entries = [(t, b) for t, b in entries if b is not None]
        masked = [(c, b) for c, b in enumerate(cands) if getattr(b, "mask", None) is not None]
        groups = overlap_connected_groups([b for _, b in entries], [b for _, b in masked])
        check: dict[int, list] = {}
        for g in groups:
            if len(g["tracks"]) < 2:
                continue
            for d in g["detections"]:
                owners = [entries[ti][0] for ti, di, px in g["edges"] if di == d]
                if len(owners) >= 2:   # this blob covers the previous bodies of >= 2 tracks
                    check[masked[d][0]] = owners
        out = []
        for c_idx, b in enumerate(cands):
            if c_idx not in check:
                out.append(b)
                continue
            a = analyse(enh, b, ccfg)
            merge_log.append({"frame": f_idx, "x": b.x, "y": b.y, "area": b.area, "source": getattr(b, "source", ""),
                              "why": "overlap_group", "tracks_near": ",".join(str(t.track_id) for t in check[c_idx]),
                              "merged": a["merged"], "children": len(a["children"])})
            if a["merged"]:
                tag = "canny_split_dynamic" if getattr(b, "source", "") == "dynamic" else "canny_split"
                out.extend(_tag(ch, tag) for ch in a["children"])
            else:
                out.append(b)
        return out
    preds = [(t, *t.get_predicted_center_and_range(wall_dt, contour_pts)) for t in live]
    out = []
    for b in cands:
        near = [t for t, px, py, R in preds if math.hypot(b.x - px, b.y - py) <= R]
        big = getattr(b, "needs_split", False) or b.area >= cfg.split_area
        grew = any(b.area >= cfg.merge_area_ratio * float(t.last_blob.area) for t in near)
        if not (big or len(near) >= 2 or grew) or getattr(b, "mask", None) is None:
            out.append(b)
            continue
        a = analyse(enh, b, ccfg)
        merge_log.append({"frame": f_idx, "x": b.x, "y": b.y, "area": b.area, "source": getattr(b, "source", ""),
                          "why": "big" if big else ("2+tracks" if len(near) >= 2 else "grew"),
                          "tracks_near": ",".join(str(t.track_id) for t in near),
                          "merged": a["merged"], "children": len(a["children"])})
        if a["merged"]:
            tag = "canny_split_dynamic" if getattr(b, "source", "") == "dynamic" else "canny_split"
            out.extend(_tag(c, tag) for c in a["children"])
        else:
            out.append(b)
    return out


def _trace_snapshot(live, cands, wall_dt, contour_pts, cfg, f_idx):
    """Cost terms for every blob within 2R of each track's prediction, computed with the SAME weights the
    active matcher uses (fix 11/17: the mutual_shape matcher was previously traced with the legacy weights,
    so aspect/orientation terms were always 0 and 'total' / 'under_gate' did not match the real cost)."""
    weights = cfg.shape_weights if cfg.matcher in ("legacy_shape", "mutual_shape") else None
    tracks, rows = [], []
    for t in live:
        px, py, R = t.get_predicted_center_and_range(wall_dt, contour_pts)
        wd, _, _ = legacy.get_wall_tangent_and_distance(t.last_real_x, t.last_real_y, wall_dt, contour_pts)
        tracks.append({"frame": f_idx, "track_id": t.track_id, "pred_x": px, "pred_y": py, "radius": R,
                       "missed": t.missed, "vx": t.vx, "vy": t.vy, "near_wall": wd <= legacy.WALL_BUFFER_PX,
                       "ref_area": t.last_blob.area, "ref_brightness": t.last_blob.brightness,
                       "last_real_x": t.last_real_x, "last_real_y": t.last_real_y,
                       "last_real_frame": t.last_real_frame, "ref_area_med5": MF.ref_area(t),
                       "n_points": len(t.points)})
        v2 = cfg.dual_hypothesis and cfg.dual_v2
        if v2:
            crow, hrow = _dual2_row(t, cands, px, py, R, _dual2_context(t, live, wall_dt, contour_pts, cfg), cfg)
        for c_idx, b in enumerate(cands):
            if v2:
                slow = np.isfinite(crow[c_idx]) and hrow[c_idx] == 1
                cx, cy = (t.last_real_x, t.last_real_y) if slow else (px, py)
                if min(math.hypot(b.x - px, b.y - py), math.hypot(b.x - t.last_real_x, b.y - t.last_real_y)) > 2 * R:
                    continue
                d = math.hypot(b.x - cx, b.y - cy)
                tm = pair_terms(t, b, cx, cy, R, cfg.dual_slow_weights if slow else weights,
                                distance_decay=cfg.missed_distance_decay, slow=slow)
                total = float(crow[c_idx]) if np.isfinite(crow[c_idx]) else tm["total"]
            else:
                cx, cy = _center_for(t, b, px, py, cfg)
                d = math.hypot(b.x - cx, b.y - cy)
                if d > 2 * R:
                    continue
                tm = pair_terms(t, b, cx, cy, R, weights, distance_decay=cfg.missed_distance_decay)
                total = tm["total"]
            rows.append({"frame": f_idx, "track_id": t.track_id, "blob": c_idx, "bx": b.x, "by": b.y,
                         "area": b.area, "brightness": b.brightness, "source": getattr(b, "source", ""),
                         "aspect": getattr(b, "aspect_ratio", np.nan),
                         "orient_x": getattr(b, "orientation_x", np.nan), "orient_y": getattr(b, "orientation_y", np.nan),
                         "d": d, "dist_term": tm["dist_term"], "area_term": tm["area_term"],
                         "bright_term": tm["bright_term"], "aspect_term": tm["aspect_term"],
                         "orient_term": tm["orient_term"], "total": total,
                         "in_radius": d <= R, "under_gate": d <= R and total < cfg.hungarian_gate})
    return {"tracks": tracks, "cands": rows}


def export_tables(points: pd.DataFrame, total_frames: int, min_points: int = 3):
    """Original export rule: tracks with >= min_points points; same column order and sorting."""
    counts = points.groupby("track_id")["frame"].transform("size")
    kept = points[counts >= min_points]
    stats = []
    for tid, g in kept.groupby("track_id", sort=False):
        f_s, f_e = int(g["frame"].iloc[0]), int(g["frame"].iloc[-1])
        dur = f_e - f_s + 1
        stats.append({"track_id": int(tid), "points": len(g), "start_frame": f_s, "end_frame": f_e,
                      "duration_frames": dur, "coverage_pct": round(dur / float(total_frames) * 100.0, 1)})
    pts = kept.sort_values(by=["frame", "track_id"])
    st = pd.DataFrame(stats, columns=["track_id", "points", "start_frame", "end_frame",
                                      "duration_frames", "coverage_pct"]).sort_values("points", ascending=False)
    return pts, st
