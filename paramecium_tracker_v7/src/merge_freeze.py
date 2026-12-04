"""Task 2: freeze track state while two (or more) worms share one merged blob.

Hooks (all inside tracker_core.run_tracking, only when cfg.merge_freeze):
  snapshot_frame_start   -- remember each track's state before this frame's matching
  process_groups         -- existing merge groups: either stay frozen on the merged blob or, when it has
                            separated, do one group-level Hungarian assignment; runs BEFORE normal matching
                            and returns the candidate indices it used
  detect_entries         -- after normal matching: a track whose matched blob is much larger than its own
                            reference area (or a blob that two tracks can reach and whose area ~ their sum)
                            enters a merge group; the matched point is undone and replaced by a frozen point;
                            unmatched tracks that can reach the same blob join the group ("riders")
  update_ref_area        -- keep a 5-sample median of each track's real, non-merged areas
Frozen points have point_type "merge_shared" and are not counted as real observations.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment

FROZEN_TYPE = "merge_shared"
GMM_TYPE = "merge_gmm"       # position inside a merged blob from the known-count GMM split (task 5, method B)
_ENH = None                  # current x2-enhanced frame, set by tracker_core before the hooks run


def _prior_cov(t):
    """Covariance of the worm's own pre-merge blob (unweighted pixels); fallback = ellipse from area + heading."""
    b = getattr(t, "last_blob", None)
    if b is not None and b.mask is not None:
        m = np.asarray(b.mask, bool)
        if m.sum() >= 8 and not (m.all() and m.shape == (10, 10)):
            ys, xs = np.nonzero(m)
            c = np.cov(np.stack([xs, ys]).astype(float)) + np.eye(2) * 0.25
            if np.all(np.isfinite(c)) and np.linalg.det(c) > 0.05:
                return c
    area = ref_area(t) or 40.0
    bb = math.sqrt(area / (3 * math.pi)); aa = 3 * bb
    vx, vy = t.get_stable_velocity()
    th = math.atan2(vy, vx) if math.hypot(vx, vy) > 0.5 else 0.0
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return R @ np.diag([(aa / 2) ** 2, (bb / 2) ** 2]) @ R.T + np.eye(2) * 0.25


def _gmm_positions(members, b, f, cfg):
    """Known-count GMM split of blob b. Returns {tid: (x, y)} for members whose GMM centre is accepted."""
    if _ENH is None or len(members) < 2 or b is None or b.mask is None:
        return {}
    refs = [t._merge["ref"] for t in members]
    if b.area / max(1.0, sum(refs)) < cfg.merge_gmm_share_ratio:   # heavy overlap: do not cut, share
        return {}
    m = np.asarray(b.mask, bool)
    h, w = m.shape
    if m.sum() < 2 * len(members) or (m.all() and m.shape == (10, 10)):
        return {}
    y0, x0 = int(b.y0), int(b.x0)
    H, W = _ENH.shape[:2]
    if y0 < 0 or x0 < 0 or y0 + h > H or x0 + w > W:
        return {}
    img = _ENH[y0:y0 + h, x0:x0 + w].astype(np.float32)
    from split_prototype import Prior, method_B
    pri = []
    for t in members:
        fx, fy = _frozen_pos(t, f)
        pri.append(Prior(fx - x0, fy - y0, t._merge["cov"], t._merge["ref"]))
    try:
        out, _ = method_B(img, m, pri)
    except np.linalg.LinAlgError:
        return {}
    res = {}
    for t, p, (gx, gy) in zip(members, pri, out):
        if not (np.isfinite(gx) and np.isfinite(gy)):
            continue
        if math.hypot(gx - p.x, gy - p.y) <= cfg.merge_gmm_max_shift:
            res[t.track_id] = (gx + x0, gy + y0)
    return res


def _place_group(members, f, b, cfg, stage):
    """Add this frame's point for every member: GMM centre when accepted, else the frozen prediction."""
    pos = _gmm_positions(members, b, f, cfg) if getattr(cfg, "merge_split_gmm", False) else {}
    for t in members:
        if t.track_id in pos:
            x, y = pos[t.track_id]
            m = t._merge
            # re-anchor the frozen trajectory on the GMM centre (keeps the pre-merge velocity)
            m["x0"], m["y0"], m["f0"] = x, y, f
            t.private_x, t.private_y = x, y
            t.points.append({"frame": f, "track_id": t.track_id, "x": x, "y": y,
                             "local_detection_area": float(b.area), "local_detection_median_intensity": float(b.brightness),
                             "match_stage": stage + "_gmm", "match_cost": 0.0, "point_type": GMM_TYPE})
        else:
            _add_frozen_point(t, f, b, stage, cfg)


def ref_area(t) -> float | None:
    a = getattr(t, "_ref_areas", None)
    return float(np.median(a)) if a and len(a) >= 3 else None


def update_ref_area(t, area: float) -> None:
    a = getattr(t, "_ref_areas", None)
    if a is None:
        a = t._ref_areas = []
    a.append(float(area))
    if len(a) > 5:
        a.pop(0)


def snapshot_frame_start(active) -> None:
    for t in active.values():
        t._pre = dict(vx=t.vx, vy=t.vy, x=t.last_real_x, y=t.last_real_y, f=t.last_real_frame,
                      blob=t.last_blob, vh=list(t.velocity_history), px=t.private_x, py=t.private_y,
                      missed=t.missed, npts=len(t.points))


def _restore(t) -> None:
    p = t._pre
    t.vx, t.vy = p["vx"], p["vy"]
    t.last_real_x, t.last_real_y, t.last_real_frame = p["x"], p["y"], p["f"]
    t.last_blob, t.velocity_history = p["blob"], list(p["vh"])
    t.private_x, t.private_y, t.missed = p["px"], p["py"], p["missed"]
    del t.points[p["npts"]:]


def _group_radius(n, cfg):
    return min(getattr(cfg, "merge_r_cap", 60.0), 16.0 + cfg.merge_r_growth * max(1, n))


def frozen_proxy(t, f, cfg):
    """F1 (11/17): stand-in used to run the dynamic-continuation search around a frozen track's frozen position.
    Before the fix frozen tracks were excluded from that search, so a merged blob that only the dynamic search
    could find vanished from the candidates one frame after the merge started ("lost_blob")."""
    from types import SimpleNamespace
    fx, fy = _frozen_pos(t, f)
    R = _group_radius(f - t._merge["entered"], cfg)
    return SimpleNamespace(get_predicted_center_and_range=lambda *_a: (fx, fy, R), last_blob=t.last_blob,
                           track_id=t.track_id)


def _frozen_pos(t, f):
    m = t._merge
    n = f - m["f0"]
    return m["x0"] + m["vx"] * n, m["y0"] + m["vy"] * n


def _clip_to_blob(x, y, b):
    h, w = b.mask.shape[:2]
    return float(np.clip(x, b.x0, b.x0 + w - 1)), float(np.clip(y, b.y0, b.y0 + h - 1))


def _add_frozen_point(t, f, b, stage="merge_frozen", cfg=None):
    x, y = _frozen_pos(t, f)
    if b is not None:
        cx, cy = _clip_to_blob(x, y, b)
        if cfg is not None and getattr(cfg, "merge_reanchor_clip", False) and (cx, cy) != (x, y):
            # F2 (11/17): the point was clipped into the blob -> the frozen trajectory continues from there.
            # Before the fix only the output point was clipped; the state kept extrapolating with the old
            # velocity and _release() put the track at that runaway position.
            m = t._merge
            m["x0"], m["y0"], m["f0"] = cx, cy, f
        x, y = cx, cy
    t.private_x, t.private_y = x, y
    t.points.append({"frame": f, "track_id": t.track_id, "x": x, "y": y,
                     "local_detection_area": float(b.area) if b is not None else np.nan,
                     "local_detection_median_intensity": float(b.brightness) if b is not None else np.nan,
                     "match_stage": stage, "match_cost": 0.0, "point_type": FROZEN_TYPE})


def _enter(t, f, b, gid, groups):
    """t has been restored to its pre-frame state; freeze it from its last real point."""
    vx, vy = t.get_stable_velocity()
    t._merge = dict(gid=gid, f0=t.last_real_frame, x0=t.last_real_x, y0=t.last_real_y, vx=vx, vy=vy,
                    ref=ref_area(t) or float(t.last_blob.area), entered=f, cov=_prior_cov(t),
                    bright=float(t.last_blob.brightness) if t.last_blob is not None else 0.0)
    groups.setdefault(gid, []).append(t.track_id)
    if not getattr(_enter, "defer", False):
        _add_frozen_point(t, f, b)


def _release(t, f, x=None, y=None):
    """Leave the merge state without a split match: continue from the frozen position."""
    m = t._merge
    fx, fy = _frozen_pos(t, f) if x is None else (x, y)
    t.last_real_x, t.last_real_y, t.last_real_frame = fx, fy, f
    t.private_x, t.private_y = fx, fy
    t.vx, t.vy = m["vx"], m["vy"]
    t.missed = 0
    t._merge = None


def detect_entries(live, cands, pairs, matched, active, groups, cfg, f, wall_dt, contour_pts, log):
    """Called after normal matching. Returns indices of tracks that entered (for the caller's bookkeeping)."""
    unmatched = [t for t in live if t.track_id not in matched and getattr(t, "_merge", None) is None]
    preds = {}
    for t in unmatched:
        preds[t.track_id] = t.get_predicted_center_and_range(wall_dt, contour_pts)
    entered = []
    for r, c, cost, stage in pairs:
        t, b = live[r], cands[c]
        if getattr(t, "_merge", None) is not None:
            continue
        ref = ref_area(t)
        if ref is not None and ref < cfg.merge_min_ref:
            update_ref_area(t, b.area)
            continue
        riders = []
        for u in unmatched:
            if u.track_id in matched or getattr(u, "_merge", None) is not None:
                continue
            px, py, R = preds[u.track_id]
            # a rider not really seen for a while is usually a ghost / lost track, not a second worm
            if f - u.last_real_frame > getattr(cfg, "merge_rider_max_gap", 10 ** 9):
                continue
            if math.hypot(b.x - px, b.y - py) <= R:
                riders.append(u)
        rule1 = ref is not None and b.area >= cfg.merge_ratio * ref
        rule2 = False
        grew = ref is not None and b.area >= getattr(cfg, "merge_sum_min_growth", 0.0) * ref
        if cfg.merge_sum_check and riders and ref is not None and grew:
            for u in riders:
                ru = ref_area(u)
                if getattr(cfg, "merge_rider_min_ref", False) and (ru is None or ru < cfg.merge_min_ref):
                    continue   # F5 (11/17): a 5-12 px ghost rider made a normal single worm look like "sum of two"
                if ru is not None and 0.7 <= b.area / (ref + ru) <= 1.4:
                    rule2 = True
                    break
        if not (rule1 or rule2):
            update_ref_area(t, b.area)
            continue
        if cfg.merge_require_rider and not riders:
            update_ref_area(t, b.area)
            continue
        gid = f"{f}_{t.track_id}"
        _restore(t)
        _enter.defer = True
        try:
            _enter(t, f, b, gid, groups)
            for u in riders:
                _enter(u, f, b, gid, groups)
                matched.add(u.track_id)
        finally:
            _enter.defer = False
        _place_group([t] + riders, f, b, cfg, "merge_frozen")
        entered.append(t.track_id)
        log.append({"frame": f, "event": "enter", "group": gid, "tracks": [t.track_id] + [u.track_id for u in riders],
                    "blob_area": int(b.area), "ref": round(ref, 1) if ref else None,
                    "rule": "ratio" if rule1 else "sum", "source": getattr(b, "source", "")})
    return entered


def _group_cost(t, b, f, R, cfg):
    fx, fy = _frozen_pos(t, f)
    d = math.hypot(b.x - fx, b.y - fy)
    if d > R:
        return None
    m = t._merge
    w_d, w_a, w_o = cfg.merge_weights
    area_term = min(1.0, abs(1.0 - b.area / max(m["ref"], 1.0)))
    sp = math.hypot(m["vx"], m["vy"])
    if sp >= 2.0 and w_o > 0:
        dx, dy = b.x - m["x0"], b.y - m["y0"]
        dn = math.hypot(dx, dy)
        cosang = (dx * m["vx"] + dy * m["vy"]) / (dn * sp) if dn > 1e-6 else 1.0
        orient_term = (1.0 - cosang) / 2.0
        return w_d * d / R + w_a * area_term + w_o * orient_term
    total = w_d + w_a
    return (w_d * d / R + w_a * area_term) / total


def _fits(t, b, cfg):
    """Blob could be this member alone: area 0.5-1.5 x its ref and (F3, 11/17) not much dimmer than it was."""
    m = t._merge
    if not 0.5 <= b.area / max(m["ref"], 1.0) <= 1.5:
        return False
    k = getattr(cfg, "merge_fit_min_bright", 0.0)
    return k <= 0 or b.brightness >= k * m.get("bright", 0.0)


def group_assign(members, blobs, f, cfg):
    """Group-level Hungarian assignment. Returns {track_id: blob_index}."""
    n = max(1, f - min(t._merge["entered"] for t in members))
    R = _group_radius(n, cfg)
    C = np.full((len(members), len(blobs)), 1e6)
    for i, t in enumerate(members):
        for j, b in enumerate(blobs):
            ok = _fits(t, b, cfg)
            c = _group_cost(t, b, f, R, cfg) if ok else None
            if c is not None:
                C[i, j] = c
    if not len(blobs):
        return {}
    r, c = linear_sum_assignment(C)
    return {members[i].track_id: int(j) for i, j in zip(r, c) if C[i, j] < 1e6}


def process_groups(active, cands, groups, cfg, f, log):
    """Existing groups, BEFORE normal matching. Returns (used candidate indices, set of handled track ids)."""
    used, handled = set(), set()
    for gid in list(groups):
        members = [active[tid] for tid in groups[gid] if tid in active and getattr(active[tid], "_merge", None)]
        if not members:
            del groups[gid]
            continue
        n = f - min(t._merge["entered"] for t in members)
        R = _group_radius(n, cfg)
        near = []
        for j, b in enumerate(cands):
            if j in used:
                continue
            if any(math.hypot(b.x - _frozen_pos(t, f)[0], b.y - _frozen_pos(t, f)[1]) <= R for t in members):
                near.append(j)
        fits = [j for j in near if any(_fits(t, cands[j], cfg) for t in members)]
        separated = len(fits) >= len(members) and len(near) >= len(members)
        if separated:
            asg = group_assign(members, [cands[j] for j in fits], f, cfg)
            for t in members:
                if t.track_id in asg:
                    j = fits[asg[t.track_id]]
                    b = cands[j]
                    t.vx, t.vy = t._merge["vx"], t._merge["vy"]
                    t._merge = None
                    t.add_point(f, b.x, b.y, b.area, b.brightness, "hungarian_match", 0.0, blob=b)
                    t.points[-1]["match_stage"] = "merge_split_assign"
                    update_ref_area(t, b.area)
                    used.add(j)
                else:
                    _release(t, f)
                    t.points.append({"frame": f, "track_id": t.track_id, "x": t.private_x, "y": t.private_y,
                                     "local_detection_area": np.nan, "local_detection_median_intensity": np.nan,
                                     "match_stage": "merge_release_unassigned", "match_cost": 0.0,
                                     "point_type": FROZEN_TYPE})
                    t.missed = 1
                handled.add(t.track_id)
            log.append({"frame": f, "event": "split", "group": gid, "tracks": [t.track_id for t in members],
                        "assigned": {int(k): int(fits[v]) for k, v in asg.items()}, "frames_merged": n})
            del groups[gid]
            continue
        k_follow = getattr(cfg, "merge_follow_min_area", 0.0)
        if k_follow > 0:
            # F4 (11/17): only a blob that still looks merged may be followed; following "the nearest blob" used to
            # grab a neighbouring single worm and mark it used before normal matching ran
            big = max(t._merge["ref"] for t in members)
            near_follow = [j for j in near if cands[j].area >= k_follow * big]
        else:
            near_follow = near
        if n > cfg.merge_max_frames or not near_follow:
            for t in members:
                _release(t, f)
            log.append({"frame": f, "event": "timeout" if n > cfg.merge_max_frames else ("lost_blob" if not near else "no_merged_blob"), "group": gid,
                        "tracks": [t.track_id for t in members], "frames_merged": n})
            del groups[gid]
            continue   # released tracks take part in normal matching this frame
        # still merged: follow the blob closest to the group's frozen centre
        cx = np.mean([_frozen_pos(t, f)[0] for t in members])
        cy = np.mean([_frozen_pos(t, f)[1] for t in members])
        j = min(near_follow, key=lambda k: math.hypot(cands[k].x - cx, cands[k].y - cy))
        used.add(j)
        _place_group(members, f, cands[j], cfg, "merge_frozen")
        for t in members:
            handled.add(t.track_id)
    return used, handled
