"""候选输出修正。帧号沿用当前窗口，坐标沿用裁剪后的原图。"""
from collections import defaultdict
import cv2
import numpy as np
import pandas as pd


def unit_cos(a, b):
    return float(a @ b / max(1e-8, np.linalg.norm(a) * np.linalg.norm(b)))


def appearance(raw, xy):
    patch = cv2.getRectSubPix(raw, (27, 27), tuple(map(float, xy))).astype(np.float32)
    patch = cv2.GaussianBlur(patch, (3, 3), 0.8)
    return np.maximum(patch - np.median(patch), 0).ravel()


def fast_links(points, read_raw):
    """只审相邻帧、带逆向实测首点的高速断口，任何占用或候选歧义均放弃。"""
    tracks = {tid: g.sort_values('frame') for tid, g in points.groupby('track_id')}
    starts = defaultdict(list)
    for tid, g in tracks.items():
        if len(g) >= 4 and g.iloc[0].match_stage == 'reverse_track':
            starts[int(g.frame.iloc[0])].append(tid)
    by_frame = {f: (g.track_id.to_numpy(), g[['x','y']].to_numpy()) for f,g in points.groupby('frame')}
    pairs = []
    for a, tail in tracks.items():
        f = int(tail.frame.iloc[-1])
        if not starts.get(f+1) or len(tail)<4 or not np.all(np.diff(tail.frame.iloc[-4:])==1):
            continue
        xy = tail[['x','y']].iloc[-4:].to_numpy()
        va = np.median(np.diff(xy, axis=0),axis=0)
        for b in starts[f+1]:
            head = tracks[b].iloc[:4]
            if not np.all(np.diff(head.frame)==1):
                continue
            uv = head[['x','y']].to_numpy()
            step = uv[0]-xy[-1]
            dist = np.linalg.norm(step)
            vb = np.median(np.diff(uv,axis=0),axis=0)
            if not 20 < dist <= 36 or min(np.linalg.norm(va),np.linalg.norm(vb))<5:
                continue
            if min(unit_cos(step,va),unit_cos(step,vb))<0.90:
                continue
            if max(np.linalg.norm(step-va),np.linalg.norm(step-vb))>25:
                continue
            # Both endpoints must have a clear neighbourhood in both source frames.
            if any(np.any(np.linalg.norm(pos[ids!=owner]-center,axis=1)<38)
                   for t,owner in ((f,a),(f+1,b)) for ids,pos in [by_frame[t]]
                   for center in (uv[0],xy[-1])):
                continue
            corr=unit_cos(appearance(read_raw(f),xy[-1]),appearance(read_raw(f+1),uv[0]))
            if corr>=0.70:
                pairs.append((a,b,f,dist,unit_cos(step,va),unit_cos(step,vb),corr))
    log=pd.DataFrame(pairs,columns=['from_id','to_id','last_frame','step','forward_cos','reverse_cos','centered_raw_cos'])
    unique=log[~log.from_id.duplicated(False) & ~log.to_id.duplicated(False)].sort_values('last_frame')
    mapping={}
    for row in unique.itertuples():
        mapping[row.to_id]=mapping.get(row.from_id,row.from_id)
    out=points.copy()
    out['track_id']=out.track_id.replace(mapping)
    return out,unique

