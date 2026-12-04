"""逐帧确认共骑。缺测和未确认帧终止计数，分离证据否决该次相遇。"""
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from duplicate_ride import raw_relation
from raw_spots import spots


def relation(image,a,b):
    xy=np.array([a.x,a.y]); uv=np.array([b.x,b.y])
    center=(xy+uv)/2
    peaks=spots(image,center,16)
    if not peaks:return 0
    ds=np.array([[np.linalg.norm(xy-p[0]),np.linalg.norm(uv-p[0])] for p in peaks])
    if len(peaks)>1:
        i,j=np.argmin(ds,axis=0)
        if i!=j and max(ds[i,0],ds[j,1])<6 and np.linalg.norm(peaks[i][0]-peaks[j][0])>=8:return -1
    # On a broad dim body a raw threshold may leave a hole. Confirm both locations
    # on its smoothed footprint, with the same centre and no independent second peak.
    direct=raw_relation(image,a,b,2.,8)
    if direct==1 and ds.max(axis=1).min()<15:return 1
    if direct<0:return -1
    p=min(peaks,key=lambda s:np.linalg.norm(s[0]-center))
    if max(np.linalg.norm(p[0]-xy),np.linalg.norm(p[0]-uv))>9:return 0
    patch=cvpatch(image,center)
    bg=np.median(patch)
    for pt in (xy,uv):
        local=cvpatch(image,pt,2)
        if np.mean(local)<bg+max(.7,.18*p[1]):return 0
    return 1


def cvpatch(im,p,r=16):
    x,y=np.rint(p).astype(int)
    return im[max(0,y-r):y+r+1,max(0,x-r):x+r+1]


def contiguous(frames):
    return np.split(frames,np.flatnonzero(np.diff(frames)!=1)+1)


def strict_rides(points,raw):
    points=points.reset_index(drop=True)
    rows=list(points.itertuples())
    by_pair=defaultdict(dict)
    tracks=defaultdict(dict)
    for r in rows:tracks[r.track_id][int(r.frame)]=r
    for f,g in points.groupby('frame'):
        near=cKDTree(g[['x','y']].to_numpy()).query_pairs(20,output_type='ndarray')
        ix=g.index.to_numpy()
        for i,j in near:
            a,b=sorted((rows[ix[i]],rows[ix[j]]),key=lambda r:r.track_id)
            by_pair[a.track_id,b.track_id][int(f)]=(a,b)
    proposals=[]
    passing=[]
    by_frame={f:g for f,g in points.groupby('frame')}
    def passing_owner(f, row, peer, pair):
        # A third body already on its own path can cross the pair. Require a hole
        # bracketed by two observed steps on each side, with the same velocity.
        previous=by_frame.get(f-1)
        if previous is None:return None
        nearby=previous[(abs(previous.x-row.x)<24)&(abs(previous.y-row.y)<24)]
        owners=[]
        for tid in nearby.track_id:
            tr=tracks[tid]
            if tid in pair or f in tr or not all(f+k in tr for k in (-2,-1,1,2)):continue
            coords=np.array([[tr[f+k].x,tr[f+k].y] for k in (-2,-1,1,2)])
            mid=(coords[1]+coords[2])/2
            if np.linalg.norm(mid-[row.x,row.y])>3.5 or np.linalg.norm(mid-[peer.x,peer.y])<12:continue
            vel=(coords[2]-coords[1])/2
            if np.linalg.norm(vel)<4 or max(np.linalg.norm(np.diff(coords,axis=0)[i]-vel) for i in (0,2))>6:continue
            other=tracks[peer.track_id].get(f-2)
            if other is None or np.linalg.norm(coords[0]-[other.x,other.y])<24:continue
            owners.append(tid)
        return owners[0] if len(owners)==1 else None
    for (a,b),pairs in by_pair.items():
        fs=sorted(pairs)
        for episode in np.split(fs,np.flatnonzero(np.diff(fs)>6)+1):
            if len(episode)<9:continue
            runs=contiguous(episode)
            if max(map(len,runs))<9:continue
            # Short gaps connect the separation review only. The consecutive count resets.
            first,last=int(episode[0]),int(episode[-1])
            evidence={}
            for f in range(first,last+7):
                ra=tracks[a].get(f);rb=tracks[b].get(f)
                if ra is None or rb is None:continue
                if f in pairs:evidence[f]=relation(raw(f),ra,rb)
                elif np.hypot(ra.x-rb.x,ra.y-rb.y)>20:
                    # Distinct supported bodies must actually be present at both observations.
                    if all(any(np.linalg.norm(p[0]-[r.x,r.y])<=7 for p in spots(raw(f),(r.x,r.y),9)) for r in (ra,rb)):
                        evidence[f]=-1
            for f,state in list(evidence.items()):
                if state!=-1 or not any(len(r)>=9 for r in contiguous([k for k,v in evidence.items() if v==1 and k<f])):continue
                ra,rb=tracks[a][f],tracks[b][f]
                found=[(r,passing_owner(f,r,o,(a,b))) for r,o in ((ra,rb),(rb,ra))]
                found=[(r,t) for r,t in found if t is not None]
                if len(found)==1:
                    r,t=found[0]
                    passing.append((r.Index,t,f,r.track_id));evidence[f]=0
            seen=[f for f,s in evidence.items() if s==1 and f<=last]
            if not seen:continue
            def score(t):
                tr=tracks[t]
                after=sum(last<f<=last+30 for f in tr)
                before=sum(first-30<=f<first for f in tr)
                return after,before,-t
            keep,lose=sorted((a,b),key=score,reverse=True)
            for run in contiguous(seen):
                if len(run)<9:continue
                s,e=int(run[0]),int(run[-1])
                separated=any(v<0 and f>e for f,v in evidence.items())
                proposals.append((keep,lose,s,e,separated))
    removed=set();protected=set();log=[]
    for keep,lose,s,e,separate in sorted(proposals,key=lambda r:-(r[3]-r[2])):
        kept={tracks[keep][f].Index for f in range(s,e+1)}
        lost={tracks[lose][f].Index for f in range(s,e+1)}
        status='保留_后续分离' if separate else '剪除'
        if not separate and (kept & removed or lost & (protected|removed)):status='保留_多轨冲突'
        if status=='剪除':
            removed.update(lost);protected.update(kept)
        log.append((keep,lose,s,e,e-s+1,status))
    out=points.drop(index=list(removed)).copy()
    for idx,tid,f,old in set(passing):
        claims={(i,t) for i,t,k,_ in passing if k==f and (i==idx or t==tid)}
        if len(claims)==1 and idx in out.index and not ((out.frame==f)&(out.track_id==tid)).any():
            out.at[idx,'track_id']=tid
            log.append((tid,old,f,f,1,'归还横穿邻虫'))
    return out,pd.DataFrame(log,columns=['kept_id','duplicate_id','first','last','consecutive','decision'])

