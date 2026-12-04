"""Apply offline identity stitching to the reviewed, real-only ghost-corrected table."""
from dataclasses import replace
from collections import defaultdict
import math
import numpy as np
import pandas as pd
from stitching import stitch, _own_speed_loss, _path_len, _soft_dir_loss, _vel_slice


def unambiguous_joins(proposals):
    edges = proposals.drop_duplicates(["source_track_id", "target_track_id"])
    conflicts = edges.source_track_id.duplicated(keep=False) | edges.target_track_id.duplicated(keep=False)
    return edges.loc[~conflicts]


def gate_reverse_joins(forced, points, config, wall):
    """Keep a forced reverse join only if its displacement is plausible for the worms' own recent speed;
    the rest are returned so their ends stay in the ordinary candidate pool."""
    from kinematics import end_speed, plausible
    from stitching import _path_len
    if config.body_L <= 0:
        raise ValueError("rev_gate needs StitchConfig.body_L and speed_v0 from scene_scale")
    tracks = {int(t): g.sort_values("frame") for t, g in points.groupby("track_id")}
    keep, rejected = [], []
    for r in forced.itertuples(index=False):
        a, b = tracks[int(r.source_track_id)], tracks[int(r.target_track_id)]
        v_src = end_speed(a.frame, a.x, a.y, config.speed_v0, at_end=True)
        v_tgt = end_speed(b.frame, b.x, b.y, config.speed_v0, at_end=False)
        v = min(v_src, v_tgt) if config.rev_gate == "min" else max(v_src, v_tgt)
        end, head = a.iloc[-1], b.iloc[0]
        dist = _path_len(wall, config, end.x, end.y, head.x, head.y)
        ok = plausible(dist, r.gap_frames, v, config.body_L, config.rev_gate_kv, config.rev_gate_kL)
        keep.append(ok)
        if not ok:
            rejected.append({**r._asdict(), "path_distance": dist, "v_source": v_src, "v_target": v_tgt})
    return forced[np.array(keep, bool)].reset_index(drop=True), pd.DataFrame(rejected)


def reverse_near_tail_candidates(points, reverse_points, by_frame_on, source_fn, config, wall):
    """Extract high-confidence reverse-walker near-tail multi-frame handoff candidates (soft_stitch=True).
    When a reverse walker walks pixel-for-pixel (<= 1*L) onto an upstream fragment near its dying tail
    (within 15 frames of its end) for >= 3 frames, propose a clean handoff candidate at the hit frame
    subject to own-speed, wall-crossing, and direction checks (no forced bypass)."""
    from kinematics import end_speed, plausible
    if reverse_points is None or reverse_points.empty or "forward_track_id" not in reverse_points.columns:
        return pd.DataFrame()
    L = config.body_L if config.body_L > 0 else 6.2
    v0 = config.speed_v0 if config.speed_v0 > 0 else 6.56
    real = points[points.point_type == "local_detection"].sort_values(["track_id", "frame"])
    by_tid = {int(t): g.set_index("frame") for t, g in real.groupby("track_id", sort=False)}
    by_f = {int(f): (g["x"].to_numpy(float), g["y"].to_numpy(float), g["track_id"].to_numpy(int))
            for f, g in real.groupby("frame", sort=False)}
    end_f = {tid: int(g.index[-1]) for tid, g in by_tid.items()}
    rp_real = reverse_points[reverse_points.point_type == "local_detection"]
    out = []
    for ftid, rg in rp_real.groupby("forward_track_id", sort=False):
        ftid = int(ftid)
        if "seed_frame" not in rg.columns:
            continue
        sf_seed = int(rg["seed_frame"].iloc[0])
        matched_b = by_frame_on.get((source_fn(ftid), sf_seed), [])
        if len(matched_b) != 1:
            continue
        t_tid = int(matched_b[0].track_id)
        if t_tid not in by_tid or len(by_tid[t_tid]) < 3:
            continue
        tg = by_tid[t_tid]
        rg_s = rg[rg.frame <= sf_seed].sort_values("frame", ascending=False)
        counts, first_hit = {}, {}
        prev_f, prev_x, prev_y = None, None, None
        for r in rg_s.itertuples(index=False):
            fi = int(r.frame)
            rx, ry = float(r.x), float(r.y)
            if prev_f is not None:
                df_step = prev_f - fi
                if df_step > 8:
                    break
                if math.hypot(rx - prev_x, ry - prev_y) > max(6.0 * L, 2.5 * v0 * max(1, df_step) + 3.0 * L):
                    break
            prev_f, prev_x, prev_y = fi, rx, ry
            entry = by_f.get(fi)
            if entry is None:
                continue
            xs, ys, ids = entry
            m = ids != t_tid
            if not m.any():
                continue
            ds = np.hypot(xs[m] - rx, ys[m] - ry)
            jmin = int(np.argmin(ds))
            if ds[jmin] <= 1.0 * L:
                s_tid = int(ids[m][jmin])
                counts[s_tid] = counts.get(s_tid, 0) + 1
                if s_tid not in first_hit:
                    first_hit[s_tid] = fi
        for s_tid, cnt in counts.items():
            if cnt < 3 or s_tid not in by_tid:
                continue
            hf = int(first_hit[s_tid])
            tail_left = end_f[s_tid] - hf
            if not (0 <= tail_left <= 15):
                continue
            # Require the hit to be close to the seed's appearance (no teleport across 100 frames)
            if sf_seed - hf > 25:
                continue
            sg = by_tid[s_tid]
            if hf not in sg.index:
                continue
            sg_pre = sg.loc[:hf]
            if len(sg_pre) < 2:
                continue
            # Find first real point of target strictly after handoff frame hf
            t_after = tg.index[tg.index > hf]
            if len(t_after) == 0:
                continue
            jf = int(t_after[0])
            if jf >= int(tg.index[-1]):
                continue
            k = jf - hf
            if k <= 0 or k > 25:
                continue
            tg_post = tg.loc[jf:]
            ex, ey = float(sg.at[hf, "x"]), float(sg.at[hf, "y"])
            qx, qy = float(tg.at[jf, "x"]), float(tg.at[jf, "y"])
            d_raw = math.hypot(qx - ex, qy - ey)
            detour = max(0.0, _path_len(wall, config, ex, ey, qx, qy) - d_raw) if config.crossing_check else 0.0
            if detour > 0.5 * L:
                continue
            v_src = end_speed(sg_pre.index.to_numpy(), sg_pre["x"].to_numpy(), sg_pre["y"].to_numpy(), v0, at_end=True)
            v_tgt = end_speed(tg_post.index.to_numpy(), tg_post["x"].to_numpy(), tg_post["y"].to_numpy(), v0, at_end=False)
            if not plausible(d_raw + detour, k, max(v_src, v_tgt, v0), L, config.rev_gate_kv, config.rev_gate_kL):
                continue
            evx, evy = _vel_slice(sg_pre, config.velocity_points, from_start=False)
            svx, svy = _vel_slice(tg_post, config.velocity_points, from_start=True)
            dir_loss, rev_pen = _soft_dir_loss(
                evx, evy, svx, svy, qx - ex, qy - ey, v0, L, len(sg_pre), len(tg_post), wall_mode=False,
            )
            if rev_pen > 0.25:
                continue
            speed_loss = _own_speed_loss(d_raw + detour, k, v_src, v_tgt, len(sg_pre), len(tg_post), v0, L)
            cost = min(0.55, 0.12 + 0.015 * min(tail_left, 10) + dir_loss) + speed_loss
            if cost >= config.gate:
                continue
            out.append({
                "source_track_id": int(s_tid), "target_track_id": int(t_tid),
                "source_end_frame": int(hf), "target_start_frame": int(jf),
                "gap_frames": int(k), "distance": float(d_raw + detour),
                "used_stationary": False, "radius": float(max(6.0 * L, d_raw)),
                "cost": float(cost), "mode": "reverse_tail_handoff",
                "rev_penalty": float(rev_pen), "detour": float(detour),
            })
    return pd.DataFrame(out)


def stitch_confirmed(points, seeds, encounters, ghosts, config, wall, directory, reverse_points=None):
    if not points.point_type.eq("local_detection").all():
        raise ValueError("Confirmed input must contain observed points only")
    by_frame = defaultdict(list)
    for r in points.itertuples():
        by_frame[int(r.online_track_id), int(r.frame)].append(r)
    parents = {int(r.remainder_track_id):int(r.track_id) for r in ghosts.itertuples()
               if pd.notna(r.remainder_track_id)}
    def source(tid):
        while tid in parents:
            tid=parents[tid]
        return tid
    heads=points.sort_values("frame").drop_duplicates("track_id").set_index("track_id")
    spans=points.groupby("track_id").frame.agg(["min","max"])
    links=[]
    joined = pd.DataFrame()
    if not seeds.empty and not encounters.empty:
        confirmed = seeds[seeds.stop.isin(["joined", "joined_shared"])]
        joined = encounters.merge(confirmed, on="track_id", validate="many_to_one")
    for row in joined.itertuples():
        # Both original endpoints must still exist after trimming and ID corrections.
        a=by_frame[source(row.met_track_id),int(row.frame)]
        b=by_frame[source(row.track_id),int(row.seed_frame)]
        if len(a)!=1 or len(b)!=1:
            continue
        a,b=a[0],b[0]
        start=int(spans.loc[b.track_id,"min"])
        if a.frame!=spans.loc[a.track_id,"max"] or start!=row.new_start or a.frame>=start:
            continue
        head=heads.loc[b.track_id]
        links.append(dict(source_track_id=a.track_id,target_track_id=b.track_id,
                          source_end_frame=a.frame,target_start_frame=start,gap_frames=start-a.frame,
                          distance=np.hypot(a.x-head.x,a.y-head.y),used_stationary=False,radius=np.nan,
                          cost=0.,mode="reverse_join"))
    forced=pd.DataFrame(links)
    rejected = pd.DataFrame()
    if len(forced) and getattr(config, "rev_gate", ""):
        forced, rejected = gate_reverse_joins(forced, points, config, wall)
        rejected.to_csv(directory / "reverse_join_rejected.csv", index=False)
    if len(forced):
        forced=unambiguous_joins(forced)
    flex={int(r.segment_track_id):int(min(60,max(0,r.ghost_end-r.trim_start+1)))
          for r in ghosts.itertuples() if r.trim_start>0}
    extra_cands = (reverse_near_tail_candidates(points, reverse_points, by_frame, source, config, wall)
                   if getattr(config, "soft_stitch", False) and reverse_points is not None else None)
    # apply_links stores the pre-stitch track ID in original_track_id.
    merged,info=stitch(points,replace(config,fill_gaps=False),wall,
                       forced=forced if len(forced) else None,flex=flex,extra_cands=extra_cands)
    info["links"].to_csv(directory/"stitch_links.csv",index=False)
    info["candidates"].to_csv(directory/"stitch_candidates.csv",index=False)
    forced.to_csv(directory/"reverse_endpoint_joins.csv",index=False)
    info["reverse_join_rejected"] = len(rejected)
    return merged,info
