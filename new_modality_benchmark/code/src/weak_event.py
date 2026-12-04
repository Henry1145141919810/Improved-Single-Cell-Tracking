"""接触结束后的弱峰回收及方差剪复核。输入仅为既有检测和裁剪原图。"""
from collections import defaultdict
import numpy as np
import pandas as pd
from raw_spots import spots


def frame_index(points):
    return {f:(g.track_id.to_numpy(),g[['x','y']].to_numpy()) for f,g in points.groupby('frame')}


def occupied(index,f,owner,loc,radius):
    if f not in index:return False
    ids,pos=index[f]
    return np.any(np.linalg.norm(pos[ids!=owner]-loc,axis=1)<radius)


def recover_split(points,read_raw):
    index=frame_index(points)
    last_frame=max(index, default=-1)
    drops=[]; additions=[]; logs=[]; claimed=defaultdict(list)
    for tid,group in points.groupby('track_id'):
        group=group.sort_values('frame'); tail=group.iloc[-5:]
        if len(group)<12 or not tail.match_stage.eq('pos_split').all() or not np.all(np.diff(tail.frame)==1):continue
        start=int(tail.frame.iloc[0]); end=int(tail.frame.iloc[-1])
        # Repeated earlier splitting has no uncontaminated incoming velocity.
        prefix=group[group.frame<start].iloc[-5:]
        if len(prefix)<5 or prefix.match_stage.str.contains('split').any() or start-prefix.frame.iloc[-1]>2:continue
        xy=prefix[['x','y']].to_numpy(); anchor=xy[-1]; anchor_f=int(prefix.frame.iloc[-1])
        v=(anchor-xy[0])/(anchor_f-prefix.frame.iloc[0])
        if not 1.5<=np.linalg.norm(v)<=12:continue
        # A continuously observed neighbour must occupy the ambiguous final split.
        ids,pos=index[end]; mask=(ids!=tid)&(np.linalg.norm(pos-tail[['x','y']].iloc[-1].to_numpy(),axis=1)<14)
        if sum(mask)!=1:continue
        other=ids[mask][0]
        if any(other not in index[f][0] for f in (anchor_f,end+1) if f in index) or end+1 not in index:continue
        oid,oxy=index[anchor_f]; other0=oxy[oid==other][0]
        if (pos[mask][0]-other0)@v>=0:continue
        path=[]; last=anchor; last_f=anchor_f; vel=v.copy()
        for f in range(start,min(last_frame,end+60)+1):
            elapsed=f-last_f; pred=last+elapsed*vel
            radius= min(24,8+2.5*elapsed)
            choices=[]
            for loc,strength,area,med in spots(read_raw(f),pred,radius):
                if occupied(index,f,tid,loc,14) or any(np.linalg.norm(loc-p)<14 for p in claimed[f]):continue
                if not path and (loc-anchor)@v<0.45*np.dot(v,v)*elapsed:continue
                choices.append((loc,strength,area,med))
            if len(choices)!=1:
                if (path and elapsed>=2) or (not path and f>=end+2):break
                continue
            loc,strength,area,med=choices[0]
            if path and elapsed==1 and np.linalg.norm(loc-last)>13:break
            path.append((f,loc,strength,area,med))
            vel=.4*vel+.6*(loc-last)/elapsed
            last=loc;last_f=f
        if len(path)<4 or np.any(np.diff([r[0] for r in path[:4]])!=1):continue
        if np.linalg.norm(path[3][1]-path[0][1])<4:continue
        # Retire ambiguous split children only after an independent outgoing body is verified.
        drops.extend(tail.index)
        template=tail.iloc[-1].to_dict()
        for f,loc,strength,area,med in path:
            additions.append(dict(template,frame=f,x=loc[0],y=loc[1],local_detection_area=area,
                  local_detection_median_intensity=med,match_stage='raw_split_recovery',match_cost=np.nan))
            logs.append((tid,other,start,end,f,*loc,strength))
            claimed[f].append(loc)
    return pd.concat([points.drop(index=drops),pd.DataFrame(additions)],ignore_index=True),pd.DataFrame(logs,
                columns=['track_id','neighbour','split_start','split_end','frame','x','y','raw_peak_above_background'])


def recover_variance(points,online,segments,read_raw):
    index=frame_index(points)
    tracks={i:g.sort_values('frame') for i,g in points.groupby('online_track_id')}
    originals={i:g for i,g in online.groupby('track_id')}
    additions=[];logs=[]; taken=defaultdict(list)
    for seg in segments[segments.rule.eq('var') & segments.remainder_track_id.notna()].itertuples():
        tid=seg.track_id; start,end=int(seg.trim_start),int(seg.ghost_end)
        if tid not in tracks or tid not in originals or end-start<5:continue
        g=tracks[tid]
        before=g[g.frame<start].tail(1);after=g[g.frame>end].head(1)
        if before.empty or after.empty or start-before.iloc[0].frame>4 or after.iloc[0].frame-end>2:continue
        left,right=before.iloc[0],after.iloc[0]
        if g.frame.between(start,end).any():continue
        obs=originals[tid];obs=obs[obs.frame.between(start,end)&obs.point_type.eq('local_detection')].sort_values('frame')
        if len(obs)<5 or max(np.diff([left.frame,*obs.frame,right.frame]))>4:continue
        locs=obs[['x','y']].to_numpy()
        if np.max(np.linalg.norm(locs-locs[0],axis=1))<10:continue
        fs=np.array([left.frame,*obs.frame,right.frame])
        all_xy=np.vstack([left[['x','y']].to_numpy(float),locs,right[['x','y']].to_numpy(float)])
        if max(np.linalg.norm(np.diff(all_xy,axis=0),axis=1)/np.diff(fs))>13:continue
        verified=[]
        for row in obs.itertuples():
            loc=np.array([row.x,row.y])
            peaks=spots(read_raw(row.frame),loc,9)
            dist=min((np.linalg.norm(p[0]-loc) for p in peaks),default=99.)
            owner=int(left.track_id)
            conflict=(row.frame in index and int(right.track_id) in index[row.frame][0]) or occupied(index,row.frame,owner,loc,11) or any(np.linalg.norm(loc-p)<11 for p in taken[row.frame])
            verified.append((row,dist,conflict))
        if sum(d<=4 and not c for _,d,c in verified)<.8*len(obs):continue
        # Keep only measurements on an image peak. Use the existing right-hand segment;
        # this step does not change segment IDs or invent missing observations.
        for row,dist,conflict in verified:
            keep=dist<=4 and not conflict
            logs.append((tid,row.frame,row.x,row.y,dist,conflict,keep))
            if keep:
                additions.append(dict(right.to_dict(),**{k:v for k,v in row._asdict().items()
                      if k in points.columns and k!='track_id'},track_id=right.track_id))
                taken[row.frame].append(np.array([row.x,row.y]))
    return pd.concat([points,pd.DataFrame(additions)],ignore_index=True),pd.DataFrame(logs,
             columns=['online_track_id','frame','x','y','raw_peak_distance','occupied','restored'])

