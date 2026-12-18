"""Small synthetic checks for maker replay. No data downloads."""
import unittest
import numpy as np
from replay_maker_quotes import SECOND, GRID, simulate, book_at, wallet_center
from prepare_maker_quotes import sweep


class QuoteTests(unittest.TestCase):
    def test_sweep_and_insufficient_liquidity(self):
        values=sweep(np.array([.5,.51,.5]),np.array([60.,60.,99.]),np.array([0,2,3]))
        self.assertAlmostEqual(values[0],.504)
        self.assertTrue(np.isnan(values[1]))

    def test_known_book_only(self):
        book=(np.array([1,3]),np.array([490.,480.]),np.array([510.,520.]),np.array([9900,29999]))
        a=book_at(book,np.array([9000,20000,30000,2000000]))
        self.assertTrue(np.isnan(a[[0,3]]).all())
        np.testing.assert_equal(a[1:3,0],[490,480])

    def test_wallet_delay_expiration_and_direction(self):
        group=(np.array([SECOND]),np.array(['w']),np.array([5.]),np.array([500.]),np.array([1]))
        base=np.full(len(GRID),500.)
        mid,valid=wallet_center(GRID,group,(['w'],np.full(10,2.)),base,SECOND)
        np.testing.assert_equal(np.where(valid)[0],np.arange(8,28))
        self.assertEqual(mid[8],502.5)
        self.assertEqual(mid[28],500.)

    def replay(self,events,mode=1,width=18.,tick=10.,end=None):
        base=np.full(len(GRID),500.)
        if end is not None:
            base[end:]=np.nan
        grid=np.full(len(GRID),tick)
        book=np.tile([490.,510.],(len(GRID),1))
        tape=tuple(np.array(x) for x in zip(*events))
        return simulate(base,np.full(len(GRID),width),grid,False,book,book,grid,
                        np.full_like(book,4.),tape,1,50000,mode)

    def test_rounding_and_queue(self):
        trades=[(60000,490.,3.,-1,500.),(75000,490.,3.,-1,500.)]
        for mode,shares in [(0,0.),(1,2.),(2,5.)]:
            v=self.replay(trades,mode)
            self.assertAlmostEqual(v[1],shares)
            self.assertAlmostEqual(v[0],shares*.51)
        no_fill=[(1,490.,5.,-1,500.)]
        for tick,width in [(10.,2.),(1.,1.8)]:
            v=self.replay(no_fill,tick=tick)
            self.assertAlmostEqual(v[7]/v[6],width)

    def test_old_order_at_risk_during_cancel(self):
        early=(40000,470.,5.,-1,500.)
        pending=(270000,470.,2.,-1,500.)
        late=(310000,470.,5.,-1,500.)
        self.assertEqual(self.replay([early,pending,late],end=1)[1],2.)

    def test_inventory_limit_and_sell_payoff(self):
        for side,px in [(-1,100.),(1,900.)]:
            v=self.replay([(t+70000,px,9.,side,500.) for t in GRID])
            self.assertEqual(v[-1],25.)
            self.assertEqual(v[1],25.)
            self.assertGreater(-side*v[0],0.)


if __name__=='__main__':
    unittest.main()
