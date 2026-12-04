"""弱块先留作可认领观测，在旧轨回溯之后确认连续的实测段。"""
import math
from collections import defaultdict


def distance(a,b):
    return math.hypot(a.x-b.x,a.y-b.y)


class WeakTrials:
    def __init__(self):
        self.paths=[]
        self.audit=[]

    def advance(self,frame,blobs,ledger,cfg):
        # 历史观测可能刚被回溯领取。冲突时整段放弃，不重复输出前缀。
        def free(f,b):
            return all(math.hypot(b.x-x,b.y-y)>1 for x,y in ledger.owners[f])
        def log(path,action):
            f,b=path[-1]
            self.audit.append(dict(frame=frame,start=path[0][0],last=f,x=b.x,y=b.y,
                                   observations=len(path),decision=action))
        eligible=[]
        for path in self.paths:
            if all(free(f,b) for f,b in path):
                eligible.append(path)
            else:
                log(path,'旧轨已认领')
        pool=[]
        for b in blobs:
            if free(frame,b) and all(distance(b,c)>1 for c in pool):
                pool.append(b)
        by_track=defaultdict(list); by_blob=defaultdict(list)
        for i,path in enumerate(eligible):
            for j,b in enumerate(pool):
                if distance(path[-1][1],b)<=15:
                    by_track[i].append(j);by_blob[j].append(i)
        confirmed=[];pending=[];used=set()
        for i,path in enumerate(eligible):
            choices=by_track[i]
            if len(choices)!=1 or len(by_blob[choices[0]])!=1:
                log(path,'缺测' if not choices else '有竞争');continue
            j=choices[0];used.add(j)
            seq=path+[(frame,pool[j])]
            if len(seq)<cfg.weak_trial_frames:
                pending.append(seq);continue
            if distance(seq[0][1],seq[-1][1])<cfg.dim_move:
                log(seq,'位移不足');continue
            log(seq,'确认');confirmed.append(seq)
        pending.extend([[(frame,b)] for j,b in enumerate(pool) if j not in used])
        self.paths=pending
        return confirmed

