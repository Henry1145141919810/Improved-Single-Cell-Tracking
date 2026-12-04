"""默认关闭。跟踪入口及从已验收点表重放时复用同一处理函数。"""
from pathlib import Path
import pandas as pd
from raw_candidate import fast_links
from weak_event import recover_split, recover_variance
from strict_ride import strict_rides
from crossing_repair import crossing_repair
from sparse_tail import repair_sparse_tail
from contact_neighbour import follow_neighbour

def apply_candidate(points,online,segments,read_raw,out):
    points=points.copy().reset_index(drop=True)
    source=points.copy()
    if not points.point_type.eq('local_detection').all():raise ValueError('候选入口只接受真实观测')
    points,variance=recover_variance(points,online,segments,read_raw)
    points,weak=recover_split(points,read_raw)
    points,crossings=crossing_repair(points,read_raw)
    points,walls=repair_sparse_tail(points,read_raw)
    points,neighbours=follow_neighbour(points,walls,read_raw)
    points,rides=strict_rides(points,read_raw)
    points,links=fast_links(points,read_raw)
    for keys in (['frame','track_id'],['frame','x','y']):
        if points.duplicated(keys).any():raise ValueError(f'候选输出重复 {keys}')
    if not points.point_type.eq('local_detection').all():raise ValueError('输出含非观测行')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for tab,name in [(variance,'方差剪逐点复核'),(weak,'分开后原图测量'),(rides,'连续共骑判定'),(links,'快速续接'),(crossings,'交汇双向归属'),(walls,'纹理处原轨续接'),(neighbours,'纹理处邻虫实测')]:
        tab.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    identity=['frame','track_id','x','y']
    changes=source.merge(points,on=identity,how='outer',indicator=True,suffixes=('_旧','_候选'))
    changes.loc[changes._merge!='both'].to_csv(out/'逐点差异.csv',index=False,encoding='utf-8-sig')
    return points.sort_values(['track_id','frame']).reset_index(drop=True)

