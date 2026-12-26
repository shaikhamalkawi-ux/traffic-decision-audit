import unittest,itertools
import numpy as np,pandas as pd
from tdr_bench import check_frame,check_common,calibration,run_frame,aggregate,reversals,KEY
def fixture():
    rows=[]
    for day,part in [('2026-01-01','calibration'),('2026-01-02','calibration'),('2026-01-03','test'),('2026-01-04','test')]:
        for o in range(2):
            for i in range(5):
                rows.append(dict(partition=part,day=day,origin_slot=o,node=str(i),horizon=60,eligible=(i!=4),truth=.5+.1*i,pred=.55+.07*i,ref_directed=.56+.08*i,ref_symmetric=.58+.07*i,ref_isolated=.57+.075*i))
    return pd.DataFrame(rows)
class Tests(unittest.TestCase):
    def test_key_validation(self):
        d=fixture();check_frame(d)
        with self.assertRaises(ValueError):check_frame(pd.concat([d,d]))
        with self.assertRaises(ValueError):check_frame(d.assign(day='same'))
        with self.assertRaises(ValueError):check_frame(d.assign(pred=np.nan))
    def test_common_support(self):
        d=check_frame(fixture());e=d.copy();e.loc[0,'truth']+=.01
        with self.assertRaises(ValueError):check_common(d,e)
        e=d.copy();e.loc[0,'pred']+=.01;check_common(d,e)
    def test_exact_quota_loss(self):
        d=fixture();r,e=run_frame(d,'A','toy')
        self.assertTrue((r.cost==r.ratio*r.fc+r.fa).all())
        self.assertTrue((r.scored_issued<=r.issued).all())
        self.assertTrue((r[r.quota==1].scored_issued==r[r.quota==1].eligible).all())
        m=r[(r['mode']=='issue_all')&(r.quota==.9)]
        self.assertTrue((m.issued==8).all())
        z=r[(r['mode']=='daily_eligible')&(r.quota==.9)]
        self.assertTrue((z.issued==7).all())
    def test_no_test_outcome_use_in_scores(self):
        d=check_frame(fixture());c=d[d.partition=='calibration'];t=d[d.partition=='test'].copy()
        s=calibration(c,t,.7);t['truth']=999;t['eligible']=~t.eligible
        for a,b in zip(s,calibration(c,t,.7)):np.testing.assert_array_equal(a,b)
    def test_row_order_invariance(self):
        d=fixture();x,_=run_frame(d,'A','toy');y,_=run_frame(d.sample(frac=1,random_state=7),'A','toy');pd.testing.assert_frame_equal(x,y)
    def test_rank_reversal(self):
        a=pd.DataFrame(dict(source=['toy']*3,horizon=[60]*3,mode=['issue_all']*3,method=['Minimax']*3,ratio=[5]*3,quota=[.9]*3,model=['a','b','c'],MAE=[.1,.2,.3],loss_1000=[3,2,1]))
        r=reversals(a);self.assertEqual(r.reversals.iloc[0],3);self.assertEqual(r.pairs.iloc[0],3)
    def test_aggregate(self):
        r,e=run_frame(fixture(),'A','toy');a=aggregate(r,e);self.assertTrue(np.allclose(a.loss_1000,1000*a.cost/a.eligible))
    def test_exact_selection_order(self):
        rng=np.random.default_rng(42)
        for _ in range(200):
            n=8;cost=rng.integers(0,6,n);slack=rng.integers(-2,3,n);q=int(rng.integers(1,n))
            idx=np.arange(n);sel=np.lexsort((idx,-slack,cost))[:q]
            optimum=min(sum(cost[list(c)]) for c in itertools.combinations(idx,q))
            self.assertEqual(sum(cost[sel]),optimum)
if __name__=='__main__':unittest.main()
