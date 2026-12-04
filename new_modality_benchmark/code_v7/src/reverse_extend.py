"""Reverse-time tracking extension (11/18, replaces backward_seed search when spec["reverse"] is on).

Idea (11/18): backward search should be the SAME dynamic-continuation process as forward tracking.
So the whole tracker is run a second time on the reversed frame list (same TrackerConfig: mutual vote, dynamic
continuation, recursive split, hold 12, seeding -- every worm competes with every other worm in reverse time too).
A forward track F is then extended backwards along the reverse track that contains F's first real point, until that
reverse track reaches the END of another forward track G (same worm, earlier fragment) -> endpoint join G -> F.

Velocity: inside the reverse run all velocities are reverse-time velocities (that is what reverse tracking needs; the
reverse track holding F's start has already followed F's own path backwards, so its velocity there is ~ -v(F)).
When the reverse points are mapped back to forward time (frame f' -> n-1-f'), every velocity / heading column is
NEGATED (``VELOCITY_COLS``) and points are re-sorted in forward order, so anything derived later (stitching velocity,
wall tangent direction, speed metrics) sees forward-time motion.

Walking back from F's start s along reverse track Rv (real points only, frames < s, newest first):
  * a frame whose Rv point coincides (<= claim_px) with the LAST real point of another forward track G, confirmed by
    Rv also coinciding with at least ``confirm_points`` of G's last ``confirm_window`` real points -> join G -> F, stop
  * coincidence with a MID-track point of another forward track (crossing / passing / merged blob) -> keep going;
    the point is added (both worms on one blob, as in forward merges)
  * coincidence with the SAME other track for >= ``max_shared`` consecutive real points -> Rv has followed another
    worm: drop that shared run and stop ("followed_other_track")
  * Rv point already used by another extension -> stop ("claimed")
  * gap between consecutive Rv real points > max_gap -> stop ("gap");  Rv ends -> stop ("reverse_track_end")
  * 11/18 r2/r3: a step that is a speed jump = identity hop of the reverse track -> stop BEFORE it ("speed_jump").
    Two-sided (r3): step > jump_px px/frame AND > jump_ratio x min(median of the last jump_window walk steps (F side,
    F's own first steps included), median of the next jump_window reverse-track steps beyond it, and -- when the
    point lies on another track's tail -- median of that track's last steps).  A real fast worm is fast on both sides;
    a hop is large relative to at least one side (r2 only looked at the walk side and let hops from a fast extension
    onto a slow worm through).  Checked before the join test, so a hop onto a tail can never become a join
  * 11/18 r2: fade_run consecutive points dimmer than max(fade_floor, fade_ratio x F's reference brightness) -> drifted
    onto noise: drop them, stop ("faded").  The reference is F's own (median of its first 5 real points), not the
    previous point, so the gate cannot slide down
With fill_gaps=False, only accepted reverse observations are added. Archived variants can fill gaps.
Seeds are processed longest forward track first.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

REAL = "local_detection"
STAGE = "reverse_track"
SHAPE_COLS = ("aspect_ratio", "orientation", "blob_source")   # only present when RECORD_SHAPE=1
VELOCITY_COLS = ("vx", "vy", "heading_x", "heading_y", "velocity_x", "velocity_y")


@dataclass
class ReverseConfig:
    start_px: float = 5.0        # F's first real point <-> reverse track point (same blob in both runs)
    claim_px: float = 5.0        # "coincides with another forward track's real point"
    max_shared: int = 5          # consecutive coincident points with one other track -> it is that worm, stop
    confirm_points: int = 2      # endpoint join needs Rv on >= this many of G's last confirm_window real points
    confirm_window: int = 3
    max_gap: int = 12            # = online hold length
    min_seed_points: int = 3
    # 11/18 r2 (these jumps are not normal): the walk applies forward-tracking sanity itself
    jump_px: float = 16.0        # a step > jump_px px/frame AND > jump_ratio x median of the recent steps = identity hop
    jump_ratio: float = 3.0
    jump_window: int = 5
    fade_ratio: float = 0.6      # brightness gate anchored on F (median of F's first 5 real points), floor fade_floor
    fade_floor: float = 6.0
    fade_run: int = 2            # this many consecutive points under the gate -> drifted onto noise: drop them, stop
    # 11/20 bug fix (switch, default off = 11/18 behaviour): "claimed" was keyed by (reverse track id, frame); in seed
    # mode every seed walk has its own reverse id, so two walks could add the same detection to two tracks
    # (W1 134 / W2 167 shared real points).  claim_pos=True: a point within claim_px of a point already added by an
    # earlier extension at the same frame counts as claimed.
    claim_pos: bool = False
    no_fade: bool = False        # 11/23 逆向不该"变暗就停"。True = 去掉 faded 这个停止条件（默认关 = 原来的行为）
    # 11/23 深夜 bug 修复（默认关）：原来只有逆向走恰好在 G 的最后一个真实点那一帧有真实点、并且 <= claim_px 才接。
    # 那一帧逆向走没配上（外推偏了）时，后面和 G 的完全重合会被当成"跟上了别的虫"，不接（W1 37 -> 180）。
    # True：逆向走在任意一帧碰上一条在 F 开始之前就已经结束的轨道 G，并且通过同样的确认（逆向走和 G 最后
    # confirm_window 个真实点里 >= confirm_points 个重合），就按 G -> F 接上；逆向走落在 G 时间段里的点删掉（G 自己有）
    join_shared: bool = False
    drop_coincident: bool = False   # 11/24 bug: a shared run shorter than max_shared that ended in another stop kept
                                    # the other track's points (identical detections in two output tracks). True: points
                                    # within claim_px of another forward track's real point are not added (gaps interpolated)
    # 11/24 审核（34 号）：drop_coincident 的两个副作用，开关默认关：
    #   1) 去掉的点不再记 claimed，后面别的种子的逆向走能走得更远，停止原因和接上关系跟着变（W2 10 个停止原因、4 条接上变了）
    #      -> True 时先按原来的点记 claimed，再去掉重合点（只去重复点，不影响别的种子）
    #   2) 去掉中间一段后插值的间隔可以超过 max_gap（W2 最长 36 帧）-> True 时在第一个 > max_gap 的间隔处截断
    drop_v2: bool = False
    fill_gaps: bool = True  # Compatibility with archived experiment variants.
    # 11/28 T2a (default off). Scales come from scene_scale at run time.
    # own_speed_gate "max" / "min": replace the jump_px / jump_ratio test by kinematics.plausible on the step, with the
    # speed taken as the max / min of the walk-side, reverse-track-ahead and (on another track's tail) that track's
    # recent median speed, each shrunk toward v0 when it rests on fewer than 3 steps.
    # shared_tail_check: a join_shared meeting (walk meets G before G's last frame) needs every G point after the
    # meeting frame to lie within shared_tail_L * L of the reverse track at that frame; otherwise no join here.
    # shared_tail_interp: where the reverse track has no real point on such a G frame (it was coasting), compare with
    # the walk interpolated between its nearest real points on either side; no bracket -> no join.  Off: unchecked.
    # shared_tail_stop: when G's last points confirm the meeting but the tail check refuses the join, stop the walk and
    # keep only points after G's last frame (as a join does); otherwise the walk runs on through G's span and leaves
    # G's detections on frames where G has none in T, so T starts inside G and G -> T can never be stitched.
    own_speed_gate: str = ""     # "" = jump_px test; "max" / "min" / "self" (11/30: walk side only) = own-speed gate
    gate_kv: float = 2.5
    gate_kL: float = 1.0
    body_L: float = 0.0
    speed_v0: float = 0.0
    shared_tail_check: bool = False
    shared_tail_L: float = 2.0
    shared_tail_interp: bool = False
    shared_tail_stop: bool = False


def reverse_to_forward(points_rev: pd.DataFrame, n_frames: int) -> pd.DataFrame:
    """Reverse-run points (frame index f' in the reversed list) -> forward time: frame = n-1-f', velocities negated."""
    p = points_rev.copy()
    p["frame"] = (n_frames - 1) - p["frame"].astype(int)
    for c in VELOCITY_COLS:
        if c in p:
            p[c] = -p[c]
    return p.sort_values(["track_id", "frame"], kind="mergesort").reset_index(drop=True)


def _walk_at(rpos, rfr, f):
    """Reverse-track position at frame f: its real point, else linear between the nearest real frames around f."""
    if f in rpos:
        return rpos[f]
    j = int(np.searchsorted(rfr, f))
    if j == 0 or j == len(rfr):
        return None
    lo, hi = int(rfr[j - 1]), int(rfr[j])
    u = (f - lo) / (hi - lo)
    (x0, y0), (x1, y1) = rpos[lo], rpos[hi]
    return x0 + u * (x1 - x0), y0 + u * (y1 - y0)


def _index_real(points: pd.DataFrame):
    real = points[points.point_type == REAL]
    byf = {f: (g.x.to_numpy(), g.y.to_numpy(), g.track_id.to_numpy()) for f, g in real.groupby("frame")}
    return real, byf


def _near(byf, f, x, y, px, exclude=None):
    """(track_id, distance) of the nearest forward real point at frame f within px, or (None, inf)."""
    a = byf.get(f)
    if a is None:
        return None, np.inf
    xs, ys, ts = a
    d = np.hypot(xs - x, ys - y)
    if exclude is not None:
        d = np.where(ts == exclude, np.inf, d)
    i = int(np.argmin(d)) if len(d) else -1
    if i < 0 or not np.isfinite(d[i]) or d[i] > px:
        return None, np.inf
    return int(ts[i]), float(d[i])


def reverse_extend(points: pd.DataFrame, rev: pd.DataFrame, cfg: ReverseConfig | None = None):
    """points: forward points (after ghost trim); rev: reverse-run points ALREADY mapped to forward time.
    Returns (points with extensions added, info{seeds, joins, met})."""
    cfg = cfg or ReverseConfig()
    if (cfg.own_speed_gate or cfg.shared_tail_check) and cfg.body_L <= 0:
        raise ValueError("own_speed_gate / shared_tail_check need ReverseConfig.body_L and speed_v0 from scene_scale")
    from kinematics import plausible, shrink
    real, byf = _index_real(points)
    first = real.groupby("track_id").frame.min()
    last = real.groupby("track_id").frame.max()
    npts = real.groupby("track_id").size()
    gpos = {tid: g.set_index("frame")[["x", "y"]] for tid, g in real.groupby("track_id")}
    rreal = rev[rev.point_type == REAL]
    rtracks = {tid: g.sort_values("frame") for tid, g in rreal.groupby("track_id")}
    rbyf = {f: (g.x.to_numpy(), g.y.to_numpy(), g.track_id.to_numpy()) for f, g in rreal.groupby("frame")}
    claimed: set[tuple[int, int]] = set()          # (reverse track id, frame)
    claimed_xy: dict[int, list] = {}               # frame -> [(x, y)] added by earlier extensions (claim_pos)
    used_src: set[int] = set()
    new_rows, seeds, joins, met = [], [], [], []
    template = points.iloc[:0]
    for tid in sorted(first.index, key=lambda t: -int(npts[t])):
        if npts[tid] < cfg.min_seed_points:
            continue
        s = int(first[tid]); sx, sy = gpos[tid].loc[s, "x"], gpos[tid].loc[s, "y"]
        rid, _ = _near(rbyf, s, sx, sy, cfg.start_px)
        if rid is None:
            seeds.append(dict(track_id=int(tid), seed_frame=s, found=0, new_start=s, stop="no_reverse_track"))
            continue
        R = rtracks[rid]
        R = R[R.frame < s].iloc[::-1]            # walk back in time
        added, stop, prev_f = [], "reverse_track_end", s
        shared_tid, shared_run = None, []
        fg = real[real.track_id == tid].sort_values("frame").head(cfg.jump_window + 1)
        ref_b = float(np.nanmedian(fg.local_detection_median_intensity.to_numpy(dtype=float)))
        fade_gate = max(cfg.fade_floor, cfg.fade_ratio * ref_b) if np.isfinite(ref_b) else cfg.fade_floor
        steps = list(np.hypot(np.diff(fg.x.to_numpy()), np.diff(fg.y.to_numpy())) / np.maximum(1, np.diff(fg.frame.to_numpy())))
        px_, py_ = sx, sy
        dim_run = 0
        Rx, Ry, Rf = R.x.to_numpy(), R.y.to_numpy(), R.frame.to_numpy()
        Rst = np.hypot(np.diff(Rx), np.diff(Ry)) / np.maximum(1, -np.diff(Rf))   # walk-order steps of Rv itself
        rpos = dict(zip(Rf.tolist(), zip(Rx.tolist(), Ry.tolist()))) if cfg.shared_tail_check else {}
        rwalk = {**rpos, s: (float(sx), float(sy))} if cfg.shared_tail_interp else rpos   # the walk starts at T's first point
        rfr = np.sort(np.fromiter(rwalk, dtype=int)) if cfg.shared_tail_interp else None
        for i_r, r in enumerate(R.itertuples(index=False)):
            f = int(r.frame)
            if prev_f - f - 1 > cfg.max_gap:
                stop = "gap"; break
            if (rid, f) in claimed:
                stop = "claimed"; break
            if cfg.claim_pos and any(np.hypot(r.x - cx, r.y - cy) <= cfg.claim_px for cx, cy in claimed_xy.get(f, ())):
                stop = "claimed"; break
            st = float(np.hypot(r.x - px_, r.y - py_)) / max(1, prev_f - f)
            med_b = float(np.median(steps[-cfg.jump_window:])) if steps else np.inf
            ahead = Rst[i_r:i_r + cfg.jump_window]
            med_a = float(np.median(ahead)) if len(ahead) else np.inf
            g0, _ = _near(byf, f, r.x, r.y, cfg.claim_px, exclude=tid)
            med_g = np.inf
            n_g = 0
            if g0 is not None:
                gl0 = gpos[g0]; gl0 = gl0[gl0.index <= f].tail(cfg.jump_window + 1)
                if len(gl0) >= 2:
                    med_g = float(np.median(np.hypot(np.diff(gl0.x.to_numpy()), np.diff(gl0.y.to_numpy()))
                                            / np.maximum(1, np.diff(gl0.index.to_numpy()))))
                    n_g = len(gl0) - 1
            if cfg.own_speed_gate:
                sides = [shrink(med_b, min(len(steps), cfg.jump_window), cfg.speed_v0),
                         shrink(med_a, len(ahead), cfg.speed_v0)]
                if g0 is not None:
                    sides.append(shrink(med_g, n_g, cfg.speed_v0))
                # 11/30 "self": only the walk side -- this worm's own recent speed (F's first steps + accepted walk
                # steps).  "max" lets the reverse track's next steps or the tail of the track it lands on (the very
                # worm it may have hopped onto) justify the hop.
                v = sides[0] if cfg.own_speed_gate == "self" else (max(sides) if cfg.own_speed_gate == "max" else min(sides))
                gap = max(1, prev_f - f)
                if not plausible(st * gap, gap, v, cfg.body_L, cfg.gate_kv, cfg.gate_kL):
                    stop = "speed_jump"; break
            elif st > cfg.jump_px and st > cfg.jump_ratio * min(med_b, med_a, med_g):
                stop = "speed_jump"; break
            b_ = float(r.local_detection_median_intensity)
            dim_run = dim_run + 1 if (np.isfinite(b_) and b_ < fade_gate) else 0
            if dim_run >= cfg.fade_run and not cfg.no_fade:
                del added[len(added) - (cfg.fade_run - 1):]
                stop = "faded"; break
            g, _ = _near(byf, f, r.x, r.y, cfg.claim_px, exclude=tid)
            if g is not None and (int(last[g]) == f or (cfg.join_shared and f <= int(last[g]))) \
                    and g not in used_src and int(last[g]) < s:
                # candidate endpoint join: confirm on G's last real points
                fe = int(last[g])                                  # == f unless join_shared caught a missed end frame
                gl = gpos[g]; gfr = [int(x) for x in gl.index[gl.index <= fe][-cfg.confirm_window:]]
                tail_ok = True
                if cfg.shared_tail_check and fe != f:
                    for gf in gl.index[(gl.index > f) & (gl.index <= fe)]:
                        w = _walk_at(rwalk, rfr, int(gf)) if cfg.shared_tail_interp else rpos.get(int(gf))
                        if w is None and cfg.shared_tail_interp:
                            tail_ok = False
                            break
                        if w is not None and np.hypot(gl.loc[gf, "x"] - w[0], gl.loc[gf, "y"] - w[1]) > cfg.shared_tail_L * cfg.body_L:
                            tail_ok = False
                            break
                ok = 0
                for gf in gfr:
                    a = rbyf.get(gf)
                    if a is None:
                        continue
                    m = (a[2] == rid)
                    if m.any() and np.hypot(a[0][m] - gl.loc[gf, "x"], a[1][m] - gl.loc[gf, "y"]).min() <= cfg.claim_px:
                        ok += 1
                if tail_ok and ok >= cfg.confirm_points:
                    if fe != f:
                        added = [a_ for a_ in added if int(a_.frame) > fe]   # G covers its own span
                    joins.append(dict(source_track_id=int(g), target_track_id=int(tid), source_end_frame=fe,
                                      target_start_frame=s, gap_frames=s - fe,
                                      distance=float(np.hypot(gl.loc[fe, "x"] - sx, gl.loc[fe, "y"] - sy)),
                                      used_stationary=False, radius=np.nan, cost=0.0))
                    used_src.add(int(g)); met.append(dict(track_id=int(tid), frame=fe, met_track_id=int(g)))
                    stop = "joined" if fe == f else "joined_shared"; break
                if cfg.shared_tail_stop and not tail_ok and ok >= cfg.confirm_points:
                    added = [a_ for a_ in added if int(a_.frame) > fe]   # the walk is on G's worm: stop, G keeps its span
                    stop = "shared_tail_refused"; break
            if g is not None:
                if g == shared_tid:
                    shared_run.append(len(added))
                else:
                    shared_tid, shared_run = g, [len(added)]
                if len(shared_run) >= cfg.max_shared:
                    del added[shared_run[0]:]
                    met.append(dict(track_id=int(tid), frame=f, met_track_id=int(g)))
                    stop = "followed_other_track"; break
            else:
                shared_tid, shared_run = None, []
            added.append(r); prev_f = f; px_, py_ = r.x, r.y; steps.append(st)
        if cfg.drop_coincident and not cfg.drop_v2:
            added = [r for r in added if _near(byf, int(r.frame), r.x, r.y, cfg.claim_px, exclude=tid)[0] is None]
        for r in added:
            claimed.add((rid, int(r.frame)))
            if cfg.claim_pos:
                claimed_xy.setdefault(int(r.frame), []).append((float(r.x), float(r.y)))
        if cfg.drop_coincident and cfg.drop_v2:
            added = [r for r in added if _near(byf, int(r.frame), r.x, r.y, cfg.claim_px, exclude=tid)[0] is None]
            prev_ = s
            for i_, r in enumerate(added):            # newest first; cut at the first gap > max_gap
                if prev_ - int(r.frame) - 1 > cfg.max_gap:
                    added = added[:i_]; break
                prev_ = int(r.frame)
        if added:
            fs = [int(r.frame) for r in added]
            rows = [dict(frame=int(r.frame), track_id=int(tid), x=float(r.x), y=float(r.y),
                         local_detection_area=r.local_detection_area,
                         local_detection_median_intensity=r.local_detection_median_intensity,
                         match_stage=STAGE, match_cost=np.nan, point_type=REAL,
                         **{c: getattr(r, c) for c in SHAPE_COLS if hasattr(r, c)}) for r in added]
            if cfg.fill_gaps:
                # interpolate gaps (added is newest first; chain down to the forward start s)
                chain = [(s, sx, sy)] + [(int(r.frame), float(r.x), float(r.y)) for r in added]
                for (fa, xa, ya), (fb, xb, yb) in zip(chain[:-1], chain[1:]):
                    for k in range(fb + 1, fa):
                        w = (k - fb) / (fa - fb)
                        rows.append(dict(frame=k, track_id=int(tid), x=xb + w * (xa - xb), y=yb + w * (ya - yb),
                                         local_detection_area=np.nan, local_detection_median_intensity=np.nan,
                                         match_stage=STAGE, match_cost=np.nan, point_type="backward_interp"))
            new_rows += rows
            seeds.append(dict(track_id=int(tid), seed_frame=s, found=len(added), new_start=min(fs), stop=stop))
        else:
            seeds.append(dict(track_id=int(tid), seed_frame=s, found=0, new_start=s, stop=stop))
    out = points
    if new_rows:
        add = pd.DataFrame(new_rows)
        for c in points.columns:
            if c not in add:
                add[c] = np.nan
        # carry per-track id columns (original / online id) from the track the points now belong to
        for c in ("original_track_id", "online_track_id"):
            if c in points:
                m = points.drop_duplicates("track_id").set_index("track_id")[c]
                add[c] = add.track_id.map(m)
        out = pd.concat([points, add[points.columns]], ignore_index=True)
        out = out.sort_values(["track_id", "frame"], kind="mergesort").reset_index(drop=True)
    cols = ["source_track_id", "target_track_id", "source_end_frame", "target_start_frame",
            "gap_frames", "distance", "used_stationary", "radius", "cost"]
    info = dict(seeds=pd.DataFrame(seeds, columns=["track_id", "seed_frame", "found", "new_start", "stop"]),
                joins=pd.DataFrame(joins, columns=cols),
                met=pd.DataFrame(met, columns=["track_id", "frame", "met_track_id"]))
    return out, info
