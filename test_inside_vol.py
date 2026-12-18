import unittest
import numpy as np
from analyze_inside_vol import Feed, SECOND, OUT, read
from replay_inside_vol import gates


class InsideVol(unittest.TestCase):
    def test_receipt_lag_and_stale(self):
        feed=Feed.__new__(Feed)
        feed.t=np.arange(1000,1010)
        feed.r=(feed.t+1)*SECOND
        feed.var=np.r_[0.,np.cumsum(np.arange(1.,10.)**2)]
        now=np.array([1003,1004,1005,1015])*SECOND
        np.testing.assert_allclose(feed.available(now,3),[np.nan,np.sqrt(14),np.sqrt(29),np.nan])

    def test_filter(self):
        bands=np.arange(6)
        for name,mask,join in gates(bands,bands==2):
            self.assertFalse(mask[0])
            self.assertEqual(join,name=='join_quiet')
            if name in ('skip_quiet','join_quiet'):
                np.testing.assert_equal(np.where(mask)[0],[1,2])

    def test_totals(self):
        for rest,pnl,fills in [(0,705.189582803,21870),(100,-65.068082652,14209)]:
            rows=[r for r in read(OUT/'round_summary.csv') if r['signal']=='realized_5m'
                      and r['period']=='all' and int(r['min_rest_ms'])==rest]
            self.assertEqual([int(r['windows']) for r in rows],[565]*5)
            self.assertEqual(sum(int(r['fills']) for r in rows),fills)
            self.assertAlmostEqual(sum(float(r['pnl']) for r in rows),pnl)
            rows=[r for r in read(OUT/'policy_summary.csv') if r['fill']=='queue' and r['period']=='all'
                        and int(r['min_rest_ms'])==rest]
            self.assertEqual(len(rows),7)
            self.assertAlmostEqual(float(next(r['pnl'] for r in rows if r['policy']=='original')),pnl)

    def test_coverage(self):
        rows=[r for r in read(OUT/'trailing_spread.csv') if r['period']=='all' and r['state']=='all']
        self.assertEqual(sum(float(r['n']) for r in rows),2745418)
        self.assertAlmostEqual(sum(float(r['n'])*float(r['room_pct'])/100 for r in rows),85803)


if __name__=='__main__':
    unittest.main()
