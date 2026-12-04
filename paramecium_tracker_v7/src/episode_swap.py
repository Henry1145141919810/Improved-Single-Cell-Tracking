"""11/21 episode-level identity check (idea: decide who is who from velocities computed BEFORE the contact and
AFTER the separation, using blob centroids, not from per-frame velocities inside the overlap).

Why: inside an overlap the track points are split children (template fits); they sit ~5 px from the raw blob centroid
(median, W1) and their frame-to-frame second difference is 2.4 px/frame^2 vs 1.5 for clean detections, so per-frame
velocity comparisons (legacy step 4.5) are decided by noise.

Offline, on the final points:
  episode   two tracks closer than contact_px (or both pos_split and closer than split_px) in consecutive frames
            (gaps <= max_gap_in allowed)
  pre/post  for each track the clean centroid points (stages in CLEAN, point_type local_detection) within win frames
            before the episode / after it, while the two are farther apart than contact_px; a least-squares line gives
            position and velocity at the boundary
  decision  cost(pairing) = sum |v_pre_i - v_post_j|^2 + (|fwd_i(mid) - bwd_j(mid)| / max(1, gap/2))^2
            swap when cost_cross < ratio x cost_straight and cost_straight - cost_cross > margin
  swap      all points of the two tracks from the episode's first frame on are exchanged
Episodes are processed in time order on the current (already swapped) data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CLEAN = ("mutual_match", "hungarian_match", "dynamic_continuation", "reverse_track", "new_free_seed",
         "rsplit_dim_continuation", "dynamic_snr_rescue")


@dataclass
class EpisodeConfig:
    contact_px: float = 14.0
    split_px: float = 25.0
    max_gap_in: int = 2
    win: int = 8            # look this many frames before / after the episode
    min_pts: int = 3        # clean points per track per side
    ratio: float = 0.5
    margin: float = 4.0
    max_len: int = 60       # longer episodes are left alone
    # 11/21 rule (mode="gap"): only episodes in which a track LOST its own detection (split child, hold /
    # extrapolation, stitched interpolation) while next to the other; tracks followed continuously are never touched.
    # pre = clean points while still apart BEFORE the contact, post = clean points after FULL separation (> sep_px);
    # forward score uses the pre velocities (pre -> post time), backward score the post velocities (post -> pre time);
    # swap only when the crossed pairing is better in BOTH directions (cost_cross < ratio x cost_straight each)
    mode: str = "near"      # "near" (first version) | "gap" | "mutual"
    # 11/22 rule (mode="mutual"): the worms that met in one junction (a group of >= 2 tracks, joined through
    # gap-episodes that overlap in time) are matched pre <-> post by cost(pre_i, post_j) = |v_pre_i - v_post_j|^2 +
    # (|fwd_i(mid) - bwd_j(mid)| / max(1, gap/2))^2; the optimal assignment is accepted only if every changed pair is a
    # MUTUAL best (pre_i's best post is j AND post_j's best pre is i) and better than the current pairing by margin
    sep_px: float = 16.0
    mutual_required: bool = True   # False only for inspection (accept the optimal assignment without the mutual test)
    # 11/24 (same rule as the overlap split): two tracks only "met" if, in at least one frame, their points lie on
    # ONE raw bright blob (enh >= candidate_intensity, 8-connected, before cleanup). mode="mutual" only:
    #   - a gap-episode pair without such a frame is dropped before the groups are formed
    #   - a swap is made only in a frame where all exchanged tracks sit on one raw blob (none -> no swap, logged)
    # needs resolve(..., label_fn=); off by default (byte-identical)
    same_blob: bool = False


def _line(fr, x, y, t0):
    """least squares x(t), y(t); returns position at t0 and velocity"""
    A = np.vstack([fr - t0, np.ones_like(fr)]).T.astype(float)
    (vx, x0), *_ = np.linalg.lstsq(A, x, rcond=None)
    (vy, y0), *_ = np.linalg.lstsq(A, y, rcond=None)
    return np.array([x0, y0]), np.array([vx, vy])


def _episodes(P: pd.DataFrame, cfg: EpisodeConfig):
    """candidate pairs and their contact runs"""
    by_f = {f: g for f, g in P.groupby("frame")}
    runs = {}
    for f, g in by_f.items():
        xy = g[["x", "y"]].to_numpy(); ids = g["track_id"].to_numpy(); st = g["match_stage"].to_numpy()
        if len(g) < 2:
            continue
        d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        ii, jj = np.nonzero(np.triu(d <= cfg.split_px, 1))
        for i, j in zip(ii, jj):
            if ids[i] == ids[j]:
                continue
            if d[i, j] <= cfg.contact_px or (st[i] == "pos_split" and st[j] == "pos_split"):
                runs.setdefault(tuple(sorted((int(ids[i]), int(ids[j])))), []).append(int(f))
    eps = []
    for pair, fr in runs.items():
        fr = np.unique(fr)
        cut = np.where(np.diff(fr) > cfg.max_gap_in + 1)[0]
        for seg in np.split(fr, cut + 1):
            eps.append((int(seg[0]), int(seg[-1]), pair))
    return sorted(eps)


def _episodes_gap(P: pd.DataFrame, cfg: EpisodeConfig):
    """pairs within split_px in a frame where at least one of the two has no clean own detection"""
    runs = {}
    clean = (P.point_type == "local_detection") & P.match_stage.isin(CLEAN)
    for f, g in P.assign(_c=clean).groupby("frame"):
        if len(g) < 2:
            continue
        xy = g[["x", "y"]].to_numpy(); ids = g["track_id"].to_numpy(); c = g["_c"].to_numpy()
        d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        ii, jj = np.nonzero(np.triu(d <= cfg.split_px, 1))
        for i, j in zip(ii, jj):
            if ids[i] != ids[j] and not (c[i] and c[j]):
                runs.setdefault(tuple(sorted((int(ids[i]), int(ids[j])))), []).append(int(f))
    eps = []
    for pair, fr in runs.items():
        fr = np.unique(fr)
        cut = np.where(np.diff(fr) > cfg.max_gap_in + 1)[0]
        for seg in np.split(fr, cut + 1):
            eps.append((int(seg[0]), int(seg[-1]), pair))
    return sorted(eps)


def _side(P, tid, other_id, lo, hi, t0, cfg, sep):
    g = P[(P.track_id == tid) & (P.frame >= lo) & (P.frame <= hi) & (P.point_type == "local_detection")
          & P.match_stage.isin(CLEAN)]
    if len(g):
        o = P[P.track_id == other_id].set_index("frame").reindex(g.frame)
        far = ~(np.hypot(g.x.to_numpy() - o.x.to_numpy(), g.y.to_numpy() - o.y.to_numpy()) <= sep)
        g = g[far]
    if len(g) < cfg.min_pts:
        return None
    return _line(g.frame.to_numpy(float), g.x.to_numpy(float), g.y.to_numpy(float), t0)


def _resolve_gap(P, cfg):
    log, swaps = [], []
    for a, b, (A, B) in _episodes_gap(P, cfg):
        for f0, x, y in swaps:
            if a >= f0:
                A = y if A == x else x if A == y else A
                B = y if B == x else x if B == y else B
        if b - a + 1 > cfg.max_len:
            continue
        s = {}
        for tid, oth in ((A, B), (B, A)):
            s[(tid, "pre")] = _side(P, tid, oth, a - cfg.win, a - 1, a - 1, cfg, cfg.contact_px)
            s[(tid, "post")] = _side(P, tid, oth, b + 1, b + cfg.win, b + 1, cfg, cfg.sep_px)
        if any(v is None for v in s.values()):
            continue
        gap = (b + 1) - (a - 1)

        def fwd(i, j):   # pre of i pushed forward with ITS velocity, compared with post of j
            (pp, vp), (pq, _) = s[(i, "pre")], s[(j, "post")]
            return float(((pp + vp * gap - pq) ** 2).sum())

        def bwd(i, j):   # post of j pushed back with ITS velocity, compared with pre of i
            (pp, _), (pq, vq) = s[(i, "pre")], s[(j, "post")]
            return float(((pq - vq * gap - pp) ** 2).sum())
        fs, fx = fwd(A, A) + fwd(B, B), fwd(A, B) + fwd(B, A)
        bs, bx = bwd(A, A) + bwd(B, B), bwd(A, B) + bwd(B, A)
        do = fx < cfg.ratio * fs and bx < cfg.ratio * bs and fs - fx > cfg.margin and bs - bx > cfg.margin
        row = dict(frame0=a, frame1=b, a=A, b=B, fwd_straight=round(fs, 1), fwd_cross=round(fx, 1),
                   bwd_straight=round(bs, 1), bwd_cross=round(bx, 1), swap=int(do))
        if do:
            ga = P[(P.track_id == A) & P.frame.between(a, b)].set_index("frame")
            gb = P[(P.track_id == B) & P.frame.between(a, b)].set_index("frame")
            com = ga.index.intersection(gb.index)
            fsw = int(com[np.argmin(np.hypot(ga.loc[com, "x"] - gb.loc[com, "x"], ga.loc[com, "y"] - gb.loc[com, "y"]))]) if len(com) else a
            row["swap_frame"] = fsw
            ma = (P.track_id == A) & (P.frame >= fsw); mb = (P.track_id == B) & (P.frame >= fsw)
            P.loc[ma, "track_id"] = -1
            P.loc[mb, "track_id"] = A
            P.loc[P.track_id == -1, "track_id"] = B
            swaps.append((fsw, A, B))
        log.append(row)
    return P, pd.DataFrame(log)


def _groups(eps):
    """union of gap-episodes sharing a track with overlapping frames -> (a, b, set of tracks)"""
    eps = sorted(eps)
    groups = []
    for a, b, (A, B) in eps:
        hit = [g for g in groups if g[0] <= b and a <= g[1] and (A in g[2] or B in g[2])]
        if hit:
            g0 = hit[0]
            for g in hit[1:]:
                g0[0] = min(g0[0], g[0]); g0[1] = max(g0[1], g[1]); g0[2] |= g[2]; groups.remove(g)
            g0[0] = min(g0[0], a); g0[1] = max(g0[1], b); g0[2] |= {A, B}
        else:
            groups.append([a, b, {A, B}])
    return sorted((g[0], g[1], tuple(sorted(g[2]))) for g in groups)


def _same_blob(label_fn, f, pts):
    """all (x, y) in pts on the same non-zero raw component of frame f"""
    labs = [label_fn(int(f), float(x), float(y)) for x, y in pts]
    return labs[0] != 0 and all(l == labs[0] for l in labs)


def _blob_filter(P, eps, label_fn):
    """keep only gap-episode pairs that share one raw blob in at least one frame of their run"""
    out = []
    for a, b, (A, B) in eps:
        ga = P[(P.track_id == A) & P.frame.between(a, b)].set_index("frame")
        gb = P[(P.track_id == B) & P.frame.between(a, b)].set_index("frame")
        com = sorted(ga.index.intersection(gb.index))
        if any(_same_blob(label_fn, f, [(ga.at[f, "x"], ga.at[f, "y"]), (gb.at[f, "x"], gb.at[f, "y"])]) for f in com):
            out.append((a, b, (A, B)))
    return out


def _resolve_mutual(P, cfg, label_fn=None):
    from scipy.optimize import linear_sum_assignment
    log = []
    clean = (P.point_type == "local_detection") & P.match_stage.isin(CLEAN)
    relabels = []                                # (from_frame, {old label: new label}) applied so far
    blob = cfg.same_blob and label_fn is not None
    eps = _episodes_gap(P, cfg)
    if blob:
        eps = _blob_filter(P, eps, label_fn)
    for a, b, tids in _groups(eps):
        # 11/22 review: groups were found on the ORIGINAL labels; map them through the relabelings already applied
        for f0, m in relabels:
            if a >= f0:
                tids = tuple(m.get(t, t) for t in tids)
        if b - a + 1 > cfg.max_len:
            continue
        pre, post = {}, {}
        for t in tids:
            others = [o for o in tids if o != t]

            def side(lo, hi, t0, sep):
                g = P[(P.track_id == t) & P.frame.between(lo, hi) & clean]
                if len(g):
                    far = np.ones(len(g), bool)
                    for o in others:
                        oo = P[P.track_id == o].set_index("frame").reindex(g.frame)
                        far &= ~(np.hypot(g.x.to_numpy() - oo.x.to_numpy(), g.y.to_numpy() - oo.y.to_numpy()) <= sep)
                    g = g[far]
                if len(g) < cfg.min_pts:
                    return None
                return _line(g.frame.to_numpy(float), g.x.to_numpy(float), g.y.to_numpy(float), t0)
            pre[t] = side(a - cfg.win, a - 1, a - 1, cfg.contact_px)
            post[t] = side(b + 1, b + cfg.win, b + 1, cfg.sep_px)
        T = [t for t in tids if pre[t] is not None and post[t] is not None]
        if len(T) < 2:
            continue
        gap = (b + 1) - (a - 1); tm = (a - 1 + b + 1) / 2.0
        C = np.zeros((len(T), len(T)))
        for i, ti in enumerate(T):
            for j, tj in enumerate(T):
                (pp, vp), (pq, vq) = pre[ti], post[tj]
                fwd = pp + vp * (tm - (a - 1)); bwd = pq - vq * ((b + 1) - tm)
                C[i, j] = float(((vp - vq) ** 2).sum()) + (float(np.hypot(*(fwd - bwd))) / max(1.0, gap / 2.0)) ** 2
        r, c = linear_sum_assignment(C)
        perm = dict(zip(r, c))
        changed = [i for i in range(len(T)) if perm[i] != i]
        cur = float(np.trace(C)); new = float(C[r, c].sum())
        mutual = all(C[i].argmin() == perm[i] and C[:, perm[i]].argmin() == i for i in changed)
        do = bool(changed) and (mutual or not cfg.mutual_required) and cur - new > cfg.margin
        row = dict(frame0=a, frame1=b, tracks=";".join(map(str, T)), n=len(T), cost_current=round(cur, 1),
                   cost_best=round(new, 1), changed=len(changed), mutual=int(mutual), swap=int(do))
        if do:
            ch = [T[i] for i in changed]
            gs = {t: P[(P.track_id == t) & P.frame.between(a, b)].set_index("frame") for t in ch}
            com = None
            for g in gs.values():
                com = g.index if com is None else com.intersection(g.index)
            if blob:   # 11/24: only frames where all exchanged tracks are on one raw blob
                com = [f for f in (com if com is not None else []) if _same_blob(
                    label_fn, f, [(gs[u].at[f, "x"], gs[u].at[f, "y"]) for u in ch])]
                if not com:
                    row["swap"] = 0
                    row["blocked"] = "no_shared_blob"
                    log.append(row)
                    continue
            if com is not None and len(com):
                spread = [sum(np.hypot(gs[u].loc[f, "x"] - gs[v].loc[f, "x"], gs[u].loc[f, "y"] - gs[v].loc[f, "y"])
                              for k, u in enumerate(ch) for v in ch[k + 1:]) for f in com]
                fsw = int(com[int(np.argmin(spread))])
            else:
                fsw = (a + b) // 2
            row["swap_frame"] = fsw
            # post part (frame >= fsw) of label T[perm[i]] becomes label T[i]
            masks = {T[perm[i]]: (P.track_id == T[perm[i]]) & (P.frame >= fsw) for i in changed}
            for i in changed:
                P.loc[masks[T[perm[i]]], "track_id"] = T[i]
            relabels.append((fsw, {T[perm[i]]: T[i] for i in changed}))
        log.append(row)
    return P, pd.DataFrame(log)


def resolve(points: pd.DataFrame, cfg: EpisodeConfig | None = None, label_fn=None):
    """label_fn(frame, x, y) -> raw component label (0 = none); only used with cfg.same_blob (mode "mutual")"""
    cfg = cfg or EpisodeConfig()
    P = points.copy()
    if cfg.mode == "mutual":
        return _resolve_mutual(P, cfg, label_fn)
    if cfg.mode == "gap":
        return _resolve_gap(P, cfg)
    log = []
    swaps = []                                   # (from_frame, A, B): labels exchanged from that frame on
    for a, b, (A, B) in _episodes(P, cfg):
        for f0, x, y in swaps:                   # episodes were found on the original labels
            if a >= f0:
                A = y if A == x else x if A == y else A
                B = y if B == x else x if B == y else B
        if b - a + 1 > cfg.max_len:
            continue
        side = {}
        ok = True
        for tid in (A, B):
            g = P[P.track_id == tid]
            other = P[P.track_id == (B if tid == A else A)].set_index("frame")
            for name, lo, hi, t0 in (("pre", a - cfg.win, a - 1, a - 1), ("post", b + 1, b + cfg.win, b + 1)):
                h = g[(g.frame >= lo) & (g.frame <= hi) & (g.point_type == "local_detection") & g.match_stage.isin(CLEAN)]
                if len(h):
                    o = other.reindex(h.frame)
                    far = ~(np.hypot(h.x.to_numpy() - o.x.to_numpy(), h.y.to_numpy() - o.y.to_numpy()) <= cfg.contact_px)
                    h = h[far]
                if len(h) < cfg.min_pts:
                    ok = False; break
                side[(tid, name)] = _line(h.frame.to_numpy(float), h.x.to_numpy(float), h.y.to_numpy(float), t0)
            if not ok:
                break
        if not ok:
            continue
        g_ = b - a + 2
        tm = (a - 1 + b + 1) / 2.0

        def cost(i, j):
            pp, vp = side[(i, "pre")]; pq, vq = side[(j, "post")]
            fwd = pp + vp * (tm - (a - 1)); bwd = pq - vq * ((b + 1) - tm)
            return float(((vp - vq) ** 2).sum()) + (float(np.hypot(*(fwd - bwd))) / max(1.0, g_ / 2.0)) ** 2
        cs = cost(A, A) + cost(B, B)
        cx = cost(A, B) + cost(B, A)
        do = cx < cfg.ratio * cs and cs - cx > cfg.margin
        log.append(dict(frame0=a, frame1=b, a=A, b=B, cost_straight=round(cs, 2), cost_cross=round(cx, 2), swap=int(do)))
        if do:
            # exchange from the frame where the two are closest (the identities are ambiguous there anyway)
            ga = P[(P.track_id == A) & P.frame.between(a, b)].set_index("frame")
            gb = P[(P.track_id == B) & P.frame.between(a, b)].set_index("frame")
            com = ga.index.intersection(gb.index)
            fs = int(com[np.argmin(np.hypot(ga.loc[com, "x"] - gb.loc[com, "x"], ga.loc[com, "y"] - gb.loc[com, "y"]))]) if len(com) else a
            log[-1]["swap_frame"] = fs
            a = fs
            ma = (P.track_id == A) & (P.frame >= a); mb = (P.track_id == B) & (P.frame >= a)
            P.loc[ma, "track_id"] = -1
            P.loc[mb, "track_id"] = A
            P.loc[P.track_id == -1, "track_id"] = B
            swaps.append((a, A, B))
    return P, pd.DataFrame(log)
