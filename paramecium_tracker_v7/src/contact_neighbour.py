"""从分开后的已占轨反向核实邻虫。只提交回到原方向的连续独立弱峰。"""
import numpy as np
import pandas as pd
from raw_spots import spots
from crossing_repair import xy,vector
from raw_candidate import unit_cos
from weak_event import frame_index,occupied

def follow_neighbour(points,events,raw):
    out=points.copy();index=frame_index(points);records=[]
    for event in events.itertuples():
        start=event.unresolved_from
        left=points[(points.track_id==event.incoming)&(points.frame<start)].sort_values('frame')
        if left.empty:continue
        center=xy(left.iloc[-1])
        nearby=points[points.frame.between(start-2,start+2)&(abs(points.x-center[0])<35)&(abs(points.y-center[1])<25)]
        for tid in nearby.track_id.unique():
            if tid in (event.incoming,event.old_exit):continue
            g=out[out.track_id==tid].sort_values('frame')
            before=g[g.frame<start-2].tail(5)
            if len(before)<4 or start-before.frame.iloc[-1]>7 or not np.all(np.diff(before.frame)==1):continue
            v=vector(before)
            if np.linalg.norm(v)<4 or unit_cos(v,vector(left.tail(5)))>-.65:continue
            after=g[g.frame>start].head(12)
            anchor=None
            for i in range(len(after)-2):
                win=after.iloc[i:i+3]
                if np.all(np.diff(win.frame)==1) and np.linalg.norm(xy(win.iloc[0])-center)>27:
                    anchor=win.iloc[0];break
            if anchor is None or anchor.frame-start>14:continue
            anchor_f=int(anchor.frame);last=xy(anchor)
            axis=v/np.linalg.norm(v);path=[]
            # Raw motion can bend slightly, so re-anchor at each actual peak.
            for f in range(anchor_f-1,int(before.frame.iloc[-1]),-1):
                expected=last-v;choices=[]
                for loc,strength,area,bright in spots(raw(f),expected,11,2.5):
                    step=last-loc;along=step@axis
                    normal=abs(step[0]*axis[1]-step[1]*axis[0])
                    if not 1.5<along<2*np.linalg.norm(v) or normal>4.5 or occupied(index,f,tid,loc,9):continue
                    choices.append((np.linalg.norm(loc-expected),loc,strength,area,bright))
                if not choices:break
                choices.sort(key=lambda p:p[0])
                if len(choices)>1 and choices[1][0]-choices[0][0]<2 and np.linalg.norm(choices[1][1]-choices[0][1])>8:break
                _,loc,strength,area,bright=choices[0];path.append((f,loc,area,bright));last=loc
            if len(path)<4 or path[-1][0]>start:continue
            for f,loc,area,bright in path:
                mask=(out.track_id==tid)&(out.frame==f)
                if mask.any() and np.linalg.norm(xy(out[mask].iloc[0])-loc)<3.5:continue
                out=out[~mask].copy()
                row=dict(anchor.to_dict(),frame=f,x=loc[0],y=loc[1],match_stage='raw_neighbour_recovery',
                         match_cost=np.nan,local_detection_area=area,local_detection_median_intensity=bright)
                out=pd.concat([out,pd.DataFrame([row])],ignore_index=True)
                records.append((tid,f,*loc))
    return out,pd.DataFrame(records,columns=['track_id','frame','x','y'])

