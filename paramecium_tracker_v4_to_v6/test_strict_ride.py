import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from strict_ride import strict_rides

class RideBoundary(unittest.TestCase):
    def run_case(self,frames,separate=False):
        rows=[];images={}
        yy,xx=np.ogrid[:80,:100]
        for f in frames:
            x2=65 if separate and f==frames[-1] else 43
            img=30*np.exp(-((xx-40)**2+(yy-40)**2)/34)
            if x2==65:img+=30*np.exp(-((xx-65)**2+(yy-40)**2)/34)
            images[f]=img.astype(np.uint8)
            rows.extend([(f,1,39,40),(f,2,x2,40)])
        rows.extend([(-1,1,35,40),(frames[-1]+1,1,38,40)])
        d=pd.DataFrame(rows,columns=['frame','track_id','x','y'])
        return strict_rides(d,images.__getitem__)
    def test_eight(self):
        self.assertEqual(len(self.run_case(list(range(8)))[0]),18)
    def test_nine(self):
        d,log=self.run_case(list(range(9)))
        self.assertEqual(log.consecutive.tolist(),[9]);self.assertEqual(set(d.track_id),{1})
    def test_gap_resets_count(self):
        d,log=self.run_case([0,1,2,3,4,6,7,8,9,10])
        self.assertTrue(log.empty);self.assertEqual(len(d),22)
    def test_separation_preserved(self):
        d,log=self.run_case(list(range(11)),True)
        self.assertEqual(log.decision.tolist(),['保留_后续分离'])
        self.assertEqual(len(d),24)

if __name__=='__main__':unittest.main()

