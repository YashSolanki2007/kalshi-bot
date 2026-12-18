import unittest
import numpy as np
from study_position_risk import gate,update_cost,maker_flow,SECOND,movement


class Checks(unittest.TestCase):
    def test_basis(self):
        self.assertEqual(update_cost(5,490,5,510),500)
        self.assertEqual(update_cost(10,500,-2,440),500)
        self.assertEqual(update_cost(10,500,-10,440),0)
        self.assertEqual(update_cost(10,500,-12,440),440)
        self.assertEqual(update_cost(-2,440,-2,420),430)

    def test_both_sides(self):
        for sign in (1.,-1.):
            args=(sign*10,500,500-20*sign,-.5*sign,6,500-40*sign,.1)
            for rule in (2,3,5,6,7,8,9,11,12,13,14,16,17):
                self.assertEqual(gate(rule,*args),sign)
            for rule in (0,1,4,10,15):
                self.assertEqual(gate(rule,*args),0)
            self.assertEqual(gate(3,sign*9,500,490,-.8*sign,5,450,0),0)

    def test_observable_only(self):
        group=(np.array([0,SECOND]),np.array(['A','B']),np.array([10.,20.]),np.array([500.,520.]),np.array([-1.,1.]))
        f,p=maker_flow(np.array([0,1,2,31])*SECOND,group,['A'])
        np.testing.assert_equal(f,[0.,-1.,-1.,0.])
        np.testing.assert_equal(p,[np.nan,500.,500.,np.nan])

    def test_vol(self):
        mid=np.full(43,500.)
        mid[-1]=560.
        vol=movement(mid)
        self.assertTrue(np.isnan(vol[0]))
        self.assertEqual(vol[-2],0)
        self.assertEqual(vol[-1],6)


if __name__=='__main__':
    unittest.main()
