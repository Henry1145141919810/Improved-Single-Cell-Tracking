"""在纤维或墙纹附近，稀疏切分尾段可由有独立运动证据的逆向实测段接替。"""
import numpy as np
import pandas as pd
from crossing_repair import vector,xy
from raw_candidate import unit_cos
from raw_spots import spots

def repair_sparse_tail(points,raw):
    tracks={t:g.sort_values('frame') for t,g in points.groupby('track_id')}
    starts=[]
    for (tid,source),g in points.groupby(['track_id','online_track_id']):
        g=g.sort_values('frame');head=g.head(10)
        if len(head)<5 or head.match_stage.iloc[0]!='reverse_track':continue
        first=int(head.frame.iloc[0])
        for k in range(min(4,len(head)-4)):
            run=head.iloc[k:k+5]
            if run.frame.iloc[0]-first>5:break
            if run.match_stage.eq('reverse_track').all() and np.all(np.diff(run.frame)==1):
                starts.append((tid,source,first,run));break
    proposals=[]
    for tid,g in tracks.items():
        if len(g)<9:continue
        recent=g.tail(8)
        split=recent[recent.match_stage.eq('pos_split')]
        if split.empty:continue
        f=int(split.frame.iloc[-1]);tail=g[g.frame>=f]
        if len(tail)<2 or tail.frame.iloc[-1]-f>15 or len(tail)/(tail.frame.iloc[-1]-f+1)>.5:continue
        pre=g[g.frame<f].tail(6)
        if len(pre)<5 or not np.all(np.diff(pre.frame)==1) or pre.frame.iloc[-1]!=f-1:continue
        vin=vector(pre);last=xy(pre.iloc[-1])
        if np.linalg.norm(vin)<5:continue
        for dest,source,first,following in starts:
            if dest==tid or not 0<=first-f<=3:continue
            vout=vector(following)
            if unit_cos(vin,vout)<.94:continue
            # Reject a competing prefix with its own well-supported motion.
            prefix=tracks[dest][tracks[dest].frame<first].tail(10)
            if len(prefix)>=3 and prefix.frame.iloc[-1]-prefix.frame.iloc[0]<=len(prefix)+1:continue
            probe=xy(following.iloc[0]);dt=following.frame.iloc[0]-pre.frame.iloc[-1]
            if np.linalg.norm(probe-last-vin*dt)>25:continue
            # The observed reverse path must lead back past the true incoming body.
            if np.linalg.norm(probe-last-vout*dt)>23:continue
            if any(np.linalg.norm(xy(t)-probe-vout*(t.frame-following.frame.iloc[0]))<15 for t in tail.iloc[1:].itertuples()):continue
            # Repeated raw peaks must support the outgoing run away from the stationary texture.
            valid=sum(any(np.linalg.norm(p[0]-xy(r))<7 for p in spots(raw(r.frame),xy(r),10,2))
                      for r in following.itertuples())
            if valid<4:continue
            proposals.append((tid,dest,f,int(following.frame.iloc[0]),source))
    out=points.copy();log=[]
    for tid,dest,f,first,source in proposals:
        if sum(1 for a,b,*_ in proposals if tid in (a,b) or dest in (a,b))!=1:continue
        bad=out.track_id.eq(tid)&(out.frame>=f)
        uncertain=out.track_id.eq(dest)&out.frame.between(f,first-1)&out.online_track_id.eq(source)
        out=out[~(bad|uncertain)].copy()
        mask=out.track_id.eq(dest)&(out.frame>=first)
        out.loc[mask,'track_id']=tid
        log.append((tid,dest,source,f,first,int(bad.sum()+uncertain.sum()),int(mask.sum())))
    return out,pd.DataFrame(log,columns=['incoming','old_exit','online_source','unresolved_from','measured_from','rejected_points','reassigned'])

