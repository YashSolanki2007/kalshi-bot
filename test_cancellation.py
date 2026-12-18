import unittest
import numpy as np
from cancellation_features import BTCFeed, GRID, S, NAMES, book_features
from cancellation_models import fill_features, FILL_NAMES, linear, mat
from replay_cancellation import simulate


class Timing(unittest.TestCase):
    def test_twap_and_spot_receipt(self):
        f=BTCFeed.__new__(BTCFeed)
        f.start=0
        start=10
        f.times=np.arange(320)
        f.receipt=f.times*S+S
        f.twap=(np.array([start]),np.array([(start+2)*S]),np.array([100.]))
        f.spot=np.full(320,100.)
        f.var=np.ones((320,6))
        def calc():
            f.cs=np.r_[0.,f.spot.cumsum()]
            f.logp=np.log(f.spot)*10000
            return f.features(start,start*S+GRID,np.full(1200,50.))
        x,valid=calc()
        self.assertFalse(valid[7])
        self.assertTrue(valid[8])
        self.assertAlmostEqual(x[0][8],0.)
        f.spot[280:]=101.
        y,_=calc()
        np.testing.assert_allclose(x[0][:1084],y[0][:1084],equal_nan=True)
        self.assertGreater(y[0][1084],0)

    def test_book_and_flow_receipts(self):
        now=GRID+S
        book=np.tile([490.,510.],(1200,1))
        arrival=np.array([S,S+1])
        bq=np.array([10.,20.]); aq=np.array([10.,5.])
        snap=(arrival,arrival-1,np.full(2,.49),np.full(2,.51),bq,aq,bq,aq)
        tape=(arrival,np.array([10.,10.]),np.array([10.,-10.]))
        metrics=book_features(now,book,np.zeros(1200),snap,tape)
        self.assertEqual(metrics[1][0],0.)
        self.assertGreater(metrics[1][1],0.)
        self.assertEqual(metrics[6][0],1.)
        self.assertEqual(metrics[6][1],0.)

    def test_fill_score_decomposition(self):
        rng=np.random.default_rng(3)
        x=rng.normal(size=(12,len(NAMES)))
        b=rng.normal(size=len(FILL_NAMES))
        edge=rng.normal(size=12)
        sign=rng.choice([-1,1],12)
        v=mat(fill_features(x,sign,np.zeros(12)),b)
        np.testing.assert_allclose(v+(b[-1]+b[-2])*edge,mat(fill_features(x,sign,edge),b))

    def test_linear_fit(self):
        x=np.arange(20.).reshape(-1,1)
        a,b=linear(x,3*x[:,0]-2,ridge=0)
        self.assertAlmostEqual(a,-2.)
        self.assertAlmostEqual(b[0],3.)

    def replay(self,t,side,mode,score,rest=0):
        mid=np.full(1200,500.)
        tick=np.full(1200,10.)
        obs=np.tile([490.,510.],(1200,1))
        tape=tuple(np.array([x]) for x in [t,500+30*side,5.,side,500.,500.])
        record=np.zeros((1,5))
        v=simulate(mid,tick,obs,obs,tick,np.zeros_like(obs),tape,1,50000,1,mode,score,-.5,0.,record,rest)
        return v,record[0]

    def test_minimum_age_and_queue_retention(self):
        score=np.zeros((1200,2))
        self.assertEqual(self.replay(149999,-1,0,score,100000)[0][1],0.)
        self.assertEqual(self.replay(150000,-1,0,score,100000)[0][1],5.)
        self.assertEqual(self.replay(300001,-1,0,score,250000)[0][1],5.)

    def test_cancel_race(self):
        score=np.zeros((1200,2))
        score[1:,0]=-1.
        v,r=self.replay(299999,-1,1,score)
        self.assertEqual(v[1],5.)
        self.assertEqual(v[-1],5.)
        self.assertEqual(r[0],0)
        self.assertEqual(r[4],1.)
        self.assertEqual(self.replay(300001,-1,1,score)[0][1],0.)
        self.assertEqual(self.replay(300001,1,1,score)[0][1],5.)
        self.assertEqual(self.replay(300001,-1,4,score)[0][1],5.)

    def test_block_or_pull(self):
        score=np.full((1200,2),-1.)
        self.assertEqual(self.replay(80000,1,4,score)[0][1],0.)
        self.assertEqual(self.replay(80000,1,3,score)[0][1],5.)
        self.assertEqual(self.replay(320000,1,3,score)[0][1],0.)


if __name__=='__main__':
    unittest.main()
