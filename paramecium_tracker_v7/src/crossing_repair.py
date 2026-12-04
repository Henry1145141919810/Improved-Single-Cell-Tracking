"""两条出路均有实测时，在交汇处联合比较两种归属。保留原始观测出处。"""
import numpy as np
import pandas as pd
from raw_candidate import appearance,unit_cos

def vector(g):
    return np.median(np.diff(g[['x','y']].to_numpy(float),axis=0)/np.diff(g.frame.to_numpy())[:,None],axis=0)

def xy(row):return np.array([row.x,row.y])

def crossing_repair(points,raw):
    out=points.copy()
    tracks={t:g.sort_values('frame') for t,g in points.groupby('track_id')}
    frames={f:g for f,g in points.groupby('frame')}
    proposed=[]
    for (_,source),right in points.groupby(['track_id','online_track_id']):
        right=right.sort_values('frame').iloc[:6]
        if len(right)<6 or right.match_stage.iloc[0]!='reverse_track' or not right.match_stage.str.contains('seed').any():continue
        if not np.all(np.diff(right.frame)==1):continue
        r=right.iloc[0];f=int(r.frame);dest=r.track_id
        if f-1 not in frames:continue
        vr=vector(right);near=frames[f]
        near=near[(abs(near.x-r.x)<39)&(abs(near.y-r.y)<25)&near.track_id.ne(dest)]
        for a in near.itertuples():
            ta=tracks[a.track_id];pre=ta[ta.frame<f].tail(5);post=ta[ta.frame>=f].head(6)
            if len(pre)<5 or len(post)<6 or not 2<=f-pre.frame.iloc[-1]<=5 or not np.all(np.diff(post.frame)==1):continue
            if pre.frame.iloc[-1]-pre.frame.iloc[0]>7:continue
            va=vector(pre);vl=vector(post)
            if min(np.linalg.norm(u) for u in (va,vl,vr))<1.5:continue
            if unit_cos(va,vr)<.65 or unit_cos(va,vl)>-.65:continue
            if np.linalg.norm(xy(r)-xy(pre.iloc[-1])-va*(f-pre.frame.iloc[-1]))>37:continue
            # Look for the other incoming track immediately behind the observed left exit.
            prior=frames[f-1]
            prior=prior[(abs(prior.x-a.x)<18)&(abs(prior.y-a.y)<18)&prior.track_id.ne(a.track_id)]
            for b in prior.itertuples():
                tb=tracks[b.track_id];prefix=tb[tb.frame<f].tail(5)
                if len(prefix)<5 or not np.all(np.diff(prefix.frame)==1):continue
                if b.track_id!=dest and (tb.frame>=f).any():continue
                if dest!=b.track_id and (tracks[dest].frame<f).any():continue
                vb=vector(prefix)
                if unit_cos(vb,vl)<.8 or unit_cos(vb,vr)>-.45:continue
                if np.linalg.norm(xy(b)+vb-xy(a))>10 or np.linalg.norm(xy(a)-xy(r))<12:continue
                before=appearance(raw(f-1),xy(b))
                continuity=unit_cos(before,appearance(raw(f),xy(a)))
                alternative=unit_cos(before,appearance(raw(f),xy(r)))
                if continuity<.65 or continuity<alternative:continue
                proposed.append((f,int(a.track_id),int(b.track_id),int(dest),continuity,alternative,int(source)))
    log=[]
    for f,a,b,d,c1,c0,source in proposed:
        # A subsequent proposal touching an already edited path needs a fresh joint evaluation.
        ids={a,b,d}
        if any(ids.intersection(z[1:4]) for z in proposed if z!=(f,a,b,d,c1,c0,source)):continue
        ma=(points.frame>=f)&points.track_id.eq(a);md=(points.frame>=f)&points.track_id.eq(d)
        out.loc[ma,'track_id']=b;out.loc[md,'track_id']=a
        log.append((f,a,b,d,source,c1,c0,int(ma.sum()),int(md.sum())))
    return out,pd.DataFrame(log,columns=['frame','right_in','left_in','right_old','right_online_source','left_raw_cos','alternative_raw_cos','left_suffix','right_suffix'])

