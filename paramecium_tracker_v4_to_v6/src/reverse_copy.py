"""Seeded reverse-time pass through the normal tracking loop; forward observations are read-only."""

from bisect import bisect_left
from collections import defaultdict
import pandas as pd
import cv2
import copy_context
import tracker_core as TC
from signal_identity import blob_signal, compare

REAL = "local_detection"
JOIN_COLS = [
    "source_track_id",
    "target_track_id",
    "source_end_frame",
    "target_start_frame",
    "gap_frames",
    "distance",
    "used_stationary",
    "radius",
    "cost",
]


class ReversePass:
    def __init__(self, points, evidence, n, cfg, threshold):
        self.n, self.cfg, self.threshold = n, cfg, threshold
        self.births = defaultdict(list)
        self.owners = defaultdict(dict)
        self.samples = {}
        self.first = {}
        self.last = {}
        self.events = []
        self._stage = {}
        self.resolved = []
        self.missing = []
        self.owner_base = int(points.track_id.max()) + 1 if len(points) else 1
        real = points[points.point_type == REAL]
        for tid, group in real.groupby("track_id"):
            tid = int(tid)
            samples = {}
            for p in group.sort_values("frame").itertuples():
                b = evidence.get(p.frame, {}).get((p.x, p.y))
                if b is None:
                    # CSV floats may round-trip one ULP differently; this is an archive key lookup only.
                    hits = [
                        v
                        for (x, y), v in evidence.get(p.frame, {}).items()
                        if abs(x - p.x) < 1e-8 and abs(y - p.y) < 1e-8
                    ]
                    if len(hits) != 1:
                        # 11/28: points committed by EventRecovery after the frame was archived have no saved blob;
                        # they cannot act as read-only owners (about 0.1% of points, all backtrack_free)
                        self.missing.append((tid, int(p.frame)))
                        continue
                    b = hits[0]
                samples[int(p.frame)] = b
                self._stage[tid, int(p.frame)] = p.match_stage
                self.owners[int(p.frame)][tid] = b
            fs = list(samples)
            if not fs:
                continue
            self.samples[tid] = fs, samples
            self.first[tid], self.last[tid] = fs[0], fs[-1]
            if fs[0] > 0:
                self.births[n - 1 - fs[0]].append(tid)

    def history(self, tid, f, owner=False):
        fs, obs = self.samples[tid]
        k = bisect_left(fs, f)
        # At an interior contest the claimant predicts from later frames in reverse time.
        # Only an endpoint with no later sample needs an anchor on its known observation.
        track_id = self.owner_base + tid if owner else tid
        if owner and k + 1 < len(fs):
            k += 1
        seq = fs[k : k + 6][::-1]
        t = None
        for ff in seq:
            b = obs[ff]
            tau = self.n - 1 - ff
            if t is None:
                t = TC.legacy.AccurateTrack(track_id, tau, b, stage="hungarian_match")
                if self.cfg.memory_ref or self.cfg.memory_sim:
                    TC._mem_init(t)
            else:
                t.add_point(
                    tau, b.x, b.y, b.area, b.brightness, "hungarian_match", 0.0, blob=b
                )
            t.points[-1]["match_stage"] = self._stage[tid, ff]
            if (self.cfg.memory_ref or self.cfg.memory_sim) and not (
                self.cfg.overlap_mem_skip and getattr(b, "source", "") == "pos_split"
            ):
                TC.mem_update(t, b, self.cfg)
        return t

    def seed(self, active, tau):
        for tid in self.births.get(tau, ()):
            active[tid] = self.history(tid, self.n - 1 - tau)

    def competitors(self, tau, live, wall_dt, contour_pts):
        f = self.n - 1 - tau
        owners = self.owners.get(f, {})
        if not live:
            return []
        proxies = []
        for tid in sorted(owners):
            t = self.history(tid, f, True)
            if t.last_real_frame == tau:
                t.vx = t.vy = (
                    0.0  # Endpoint observed now, no later sample to predict from.
                )
            else:
                for missing in range(t.last_real_frame + 1, tau):
                    t.hold_or_extrapolate_step(missing, wall_dt, contour_pts)
            proxies.append(t)
        return proxies

    def adjudicate(
        self, tau, raw, enh, cands, live, pairs, walker_count, wall_dt, contour_pts
    ):
        f = self.n - 1 - tau
        real_pairs = [p for p in pairs if p[0] < walker_count]
        if not walker_count:
            return real_pairs
        owners = self.owners.get(f, {})
        labels = None
        signatures = {}

        def signature(b):
            nonlocal labels
            if labels is None:
                labels = cv2.connectedComponents(
                    (enh >= self.threshold).astype("uint8"), connectivity=8
                )[1]
            if id(b) not in signatures:
                signatures[id(b)] = blob_signal(labels, b, raw)
            return signatures[id(b)]

        # A forward endpoint can be both an occupied observation and the desired landing
        # point. First respect the complete vote, then offer confirmed endpoint observations
        # to otherwise-unassigned walkers as links. Interior occupied observations stay taken.
        matched = {r for r, _, _, _ in real_pairs}
        remaining = [r for r in range(walker_count) if r not in matched]
        terminal = []
        for r, c, _, _ in pairs:
            if r < walker_count:
                continue
            owner = live[r].track_id - self.owner_base
            if not any(
                self.last[owner] < self.first[live[i].track_id] for i in remaining
            ):
                continue
            v = compare(signature(cands[c]), signature(owners[owner]))
            if v.state == "same":
                # A common, unresolved parent cannot establish an endpoint correspondence.
                if not any(
                    other != owner and sig.parent and sig.parent == v.parent_a
                    for other, ob in owners.items()
                    for sig in [signature(ob)]
                ):
                    terminal.append(c)
        if remaining and terminal:
            occupied = {c for _, c, _, _ in pairs}
            options = [
                j for j in range(len(cands)) if j not in occupied or j in terminal
            ]
            joins, _ = TC.mutual_shape_assign(
                [live[i] for i in remaining],
                [cands[j] for j in options],
                wall_dt,
                contour_pts,
                self.cfg,
                tau,
            )
            real_pairs += [
                (remaining[r], options[c], cost, stage)
                for r, c, cost, stage in joins
                if options[c] in terminal
            ]
        for r, c, cost, stage in real_pairs:
            b = cands[c]
            tid = live[r].track_id
            encounters = []
            for other, ob in owners.items():
                # Disjoint image windows have identically zero inner product.
                if (
                    b.x0 + b.mask.shape[1] <= ob.x0
                    or ob.x0 + ob.mask.shape[1] <= b.x0
                    or b.y0 + b.mask.shape[0] <= ob.y0
                    or ob.y0 + ob.mask.shape[0] <= b.y0
                ):
                    continue
                sa, sb = signature(b), signature(ob)
                v = compare(sa, sb)
                if v.state == "different" and not (
                    v.parent_a and v.parent_a == v.parent_b
                ):
                    continue
                self.events.append(
                    dict(
                        frame=f,
                        track_id=tid,
                        owner=other,
                        state=v.state,
                        reason=v.reason,
                        parent_a=v.parent_a,
                        parent_b=v.parent_b,
                        raw_corr=v.raw_corr,
                        threshold=v.threshold,
                        owner_endpoint=self.last[other] == f,
                        fresh_before_vote=live[r].missed == 0,
                    )
                )
                if v.state != "different":
                    encounters.append((other, v))
            disposition = "free"
            endpoint = -1
            if encounters:
                disposition = "occupied"
                if len(encounters) == 1:
                    other, v = encounters[0]
                    if (
                        v.state == "same"
                        and self.last[other] < self.first[tid]
                        and self.first[tid] > f
                    ):
                        endpoint = other
                        disposition = "endpoint"
            self.resolved.append(
                (f, tid, float(b.x), float(b.y), disposition, endpoint)
            )
        return real_pairs


def run(points, paths, roi, wall, det, cfg, evidence):
    threshold = (cfg.det_raw or {}).get("candidate_intensity", det.candidate_intensity)
    ctx = ReversePass(points, evidence, len(paths), cfg, threshold)
    if ctx.missing:
        print(f"reverse_copy: {len(ctx.missing)} forward points have no saved blob (EventRecovery commits); "
              "they are not used as read-only owners", flush=True)
    import overlap_split

    # The two passes have different time origins even when they run in the same process.
    caches = [
        overlap_split._ENH,
        overlap_split._OVERRIDE,
        overlap_split._SWAP,
        overlap_split._STICKY,
    ]
    saved = [c.copy() for c in caches]
    uncertain = list(overlap_split._UNCERTAIN)
    patch_state = TC._PATCH.copy()
    for cache in caches:
        cache.clear()
    overlap_split._UNCERTAIN.clear()
    token = copy_context.reverse.set(ctx)
    from dataclasses import replace
    # 11/28: the backtracking layers added after 20261125_A must not rewrite walker history around the read-only
    # forward owners, and EventRecovery's ledger does not know the proxy owners: the reverse pass runs without it.
    rcfg = replace(cfg, bk_safe_events=False, seed_start_open=False, bk_anomaly_events=False, weak_trial_frames=0,
                   break_backtrack=False, lock_verify=False, timeline=False, mhyp=False)
    try:
        out = TC.run_tracking(paths[::-1], roi, wall, det, rcfg)
    finally:
        copy_context.reverse.reset(token)
        for cache, previous in zip(caches, saved):
            cache.clear()
            cache.update(previous)
        overlap_split._UNCERTAIN[:] = uncertain
        TC._PATCH.clear()
        TC._PATCH.update(patch_state)
    # Use the final replay log. Group membership identifies the two participants.
    ctx.contact_frames = defaultdict(set)
    for event in out["overlap_split_log"].itertuples():
        if event.action not in ("split", "heavy_overlap_keep"):
            continue
        ids = [int(x) for x in str(event.tracks).split(";") if x.isdigit()]
        for walker in (x for x in ids if x < ctx.owner_base):
            for owner in (x - ctx.owner_base for x in ids if x >= ctx.owner_base):
                ctx.contact_frames[walker, owner].add(ctx.n - 1 - int(event.frame))
    q = out["points"].copy()
    q["forward_track_id"] = q.track_id
    q["seed_frame"] = q.track_id.map(ctx.first)
    q["frame"] = q.seed_frame - (len(paths) - 1 - q.frame)
    q = q[q.frame >= 0].copy()
    q["track_id"] = q.track_id + 10_000_000
    return q, ctx, out


def attach(points, rp, ctx, for_stitch=False):
    """Commit only observations selected in the final replay world. Join edges go strictly back in time.
    for_stitch=True (11/28): do not merge joined tracks here; return seeds with new_start and one met row per join,
    the tables mainline_stitch.stitch_confirmed turns into gated forced links."""
    votes = {(f, t, x, y): (decision, o) for f, t, x, y, decision, o in ctx.resolved}
    attached = set(
        rp.loc[(rp.frame == rp.seed_frame) & (rp.point_type == REAL), "track_id"]
    )
    rp = rp[rp.track_id.isin(attached)]
    real = rp[(rp.point_type == REAL) & (rp.frame < rp.seed_frame)].sort_values(
        "frame", ascending=False
    )
    base = points.drop_duplicates("track_id").set_index("track_id")
    edges = {}
    claimed = set()
    added = []
    joins = []
    met = []
    counts = defaultdict(int)
    # forward observations stay with their forward owner even when the evidence has no blob for them
    fwd = points[points.point_type == REAL]
    fwd_xy = {(int(f), round(float(x), 3), round(float(y), 3)) for f, x, y in zip(fwd.frame, fwd.x, fwd.y)}
    fwd_tf = set(zip(fwd.track_id.astype(int), fwd.frame.astype(int)))
    for p in real.itertuples():
        tid = int(p.forward_track_id)
        if tid in edges:
            continue
        key = (p.frame, tid, p.x, p.y)
        if key not in votes:
            continue
        decision, other = votes[key]
        if decision == "endpoint":
            if any(
                p.frame <= f <= ctx.first[tid] for f in ctx.contact_frames[tid, other]
            ):
                decision = "overlap_encounter"
            elif any(
                row["track_id"] == tid
                and row["frame"] in ctx.owners
                and other in ctx.owners[row["frame"]]
                for row in added
            ):
                decision = "conflicting_observations"
        if decision == "endpoint" and other not in claimed:
            edges[tid] = other
            claimed.add(other)
            joins.append(
                [
                    other,
                    tid,
                    p.frame,
                    ctx.first[tid],
                    ctx.first[tid] - p.frame - 1,
                    0,
                    False,
                    0,
                    p.match_cost,
                ]
            )
        if decision != "free":
            met.append((tid, p.frame, other, decision))
            continue
        if (int(p.frame), round(float(p.x), 3), round(float(p.y), 3)) in fwd_xy or (tid, int(p.frame)) in fwd_tf:
            continue
        row = dict(
            frame=p.frame,
            track_id=tid,
            x=p.x,
            y=p.y,
            point_type=REAL,
            match_stage="reverse_track",
            local_detection_area=p.local_detection_area,
            local_detection_median_intensity=p.local_detection_median_intensity,
            match_cost=p.match_cost,
        )
        for k in ("online_track_id", "original_track_id"):
            if k in base:
                row[k] = base.at[tid, k]
        added.append(row)
        counts[tid] += 1
    out = pd.concat(
        [points, pd.DataFrame(added, columns=points.columns)], ignore_index=True
    )
    if for_stitch:
        out = out.sort_values(["track_id", "frame"], kind="stable").reset_index(drop=True)
        start = out[out.point_type == REAL].groupby("track_id").frame.min()
        seeds = [
            (t, s, counts[t], int(start.get(t, s)), "joined" if t in edges else "forward_tracker")
            for t, s in ctx.first.items()
            if s > 0
        ]
        join_rows = [(int(j[1]), int(j[2]), int(j[0])) for j in joins]
        return out, dict(
            joins=pd.DataFrame(joins, columns=JOIN_COLS),
            seeds=pd.DataFrame(seeds, columns=["track_id", "seed_frame", "found", "new_start", "stop"]),
            met=pd.DataFrame(join_rows, columns=["track_id", "frame", "met_track_id"]),
            encounters=pd.DataFrame(met, columns=["track_id", "frame", "met_track_id", "decision"]),
        )

    def root(t):
        while t in edges:
            t = edges[t]
        return t

    out["track_id"] = out.track_id.map(root)
    # Collapse only colliding extrapolated tails where a join supplies an actual observation.
    out["_real"] = out.point_type == REAL
    if out[out._real].duplicated(["track_id", "frame"]).any():
        raise ValueError("endpoint join would overlap real observations")
    out = (
        out.sort_values(
            ["track_id", "frame", "_real"], ascending=[True, True, False], kind="stable"
        )
        .drop_duplicates(["track_id", "frame"])
        .drop(columns="_real")
    )
    seeds = [
        (t, s, counts[t], "joined" if t in edges else "forward_tracker")
        for t, s in ctx.first.items()
        if s > 0
    ]
    return out, dict(
        joins=pd.DataFrame(joins, columns=JOIN_COLS),
        seeds=pd.DataFrame(seeds, columns=["track_id", "seed_frame", "found", "stop"]),
        met=pd.DataFrame(
            met, columns=["track_id", "frame", "met_track_id", "decision"]
        ),
    )
