"""Apply offline identity stitching to the reviewed, real-only ghost-corrected table."""
from dataclasses import replace
from collections import defaultdict
import numpy as np
import pandas as pd
from stitching import stitch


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


def stitch_confirmed(points, seeds, encounters, ghosts, config, wall, directory):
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
    # apply_links stores the pre-stitch track ID in original_track_id.
    merged,info=stitch(points,replace(config,fill_gaps=False),wall,
                       forced=forced if len(forced) else None,flex=flex)
    info["links"].to_csv(directory/"stitch_links.csv",index=False)
    if getattr(config, "reversal_min_speed", 0) > 0:
        info["reversal_links"].to_csv(directory/"reversal_dropped_links.csv",index=False)
    info["candidates"].to_csv(directory/"stitch_candidates.csv",index=False)
    forced.to_csv(directory/"reverse_endpoint_joins.csv",index=False)
    info["reverse_join_rejected"] = len(rejected)
    return merged,info
