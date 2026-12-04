import unittest
from types import SimpleNamespace
from test_event_recovery import blob,engine,tracker,hold,update,AccurateTrack
from seed_probation import WeakTrials


class SeedOwnership(unittest.TestCase):
    def setup_case(self,n=1):
        e=engine()
        active={i:tracker(i,10) for i in range(1,n+1)}
        for t in active.values():
            e.remember(1,t);hold(t,1)
        seed=AccurateTrack(20,1,blob(11),stage='new_free_seed')
        active[20]=seed
        e.finish_observations(1,active.values(),[seed.last_blob],{0})
        e.register_start(seed,1,seed.last_blob)
        return e,active

    def test_start_claimed_immediately(self):
        e,a=self.setup_case()
        e.handle(1,a,[(1,1,{})],lambda *args:[])
        self.assertEqual(list(a),[1])
        self.assertEqual(e.owners[1][(11,10)],{1})
        self.assertEqual(a[1].points[-1]['point_type'],'local_detection')

    def test_competing_claimants_leave_seed_alone(self):
        e,a=self.setup_case(2)
        e.handle(1,a,[(1,1,{}),(2,1,{})],lambda *args:[])
        self.assertEqual(e.owners[1][(11,10)],{20})
        self.assertEqual(set(a),{1,2,20})
        self.assertFalse(e.transfer_audit)

    def test_old_seed_only_releases_its_first_point(self):
        e,a=self.setup_case()
        hold(a[1],2);update(a[20],2,blob(18),.1)
        e.finish_observations(2,a.values(),[blob(12),blob(18)],{1})
        e.handle(2,a,[(1,2,{})],lambda *args:[{'frame':1}])
        self.assertEqual(e.owners[1][(11,10)],{1})
        self.assertEqual(e.owners[2][(18,10)],{20})
        self.assertEqual([p['frame'] for p in a[20].points],[2])
        self.assertEqual([p['frame'] for p in a[1].points],[0,1,2])

    def test_anomalies_available_at_the_next_break(self):
        e,a=self.setup_case()
        e.add_anomaly(1,1,'jump',11,10,speed=27)
        self.assertFalse(e.anomaly_events(1,1))
        self.assertEqual(e.anomaly_events(1,4)[0]['kind'],'jump')
        self.assertEqual(next(iter(e.anomalies[1].values()))['last_consulted'],4)


class TrialPeriod(unittest.TestCase):
    def simulate(self,frames,occupied=None):
        w=WeakTrials();ledger=SimpleNamespace(owners={});cfg=SimpleNamespace(weak_trial_frames=3,dim_move=2)
        result=[]
        for f,coords in enumerate(frames):
            ledger.owners[f]={}
            if occupied and f==occupied[0]:ledger.owners[occupied[1]][(occupied[2],10)]={99}
            result.extend(w.advance(f,[blob(x) for x in coords],ledger,cfg))
        return w,result

    def test_three_measurements_only(self):
        w,paths=self.simulate([[10],[11],[13]])
        self.assertEqual([[b.x for f,b in path] for path in paths],[[10,11,13]])
        self.assertEqual(w.audit[-1]['decision'],'确认')

    def test_gap_and_stationary_noise_expire(self):
        self.assertFalse(self.simulate([[10],[],[11],[13]])[1])
        self.assertFalse(self.simulate([[10],[10],[10]])[1])

    def test_old_track_can_claim_during_probation(self):
        w,paths=self.simulate([[10],[11],[12]],(2,1,11))
        self.assertFalse(paths)
        self.assertIn('旧轨已认领',[r['decision'] for r in w.audit])

    def test_two_weak_paths_cannot_confirm_the_same_point(self):
        w,paths=self.simulate([[0,25],[12],[13]])
        self.assertFalse(paths)
        self.assertIn('有竞争',[r['decision'] for r in w.audit])

