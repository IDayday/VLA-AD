import unittest
import numpy as np
from quality import paired


def toy():
    # Three training scenes and one held scene. First contains two low and two
    # high passing plans plus two failed plans. Second is a protected stop.
    scores = np.ones((14,7),float)
    scores[:,3] = [0,.1,.9,1.,.1,.2,0,.1,1.,0.,1.,0.,1.,0.]
    scores[[4,5],1] = 0
    scores[:,0] = scores[:,1]*scores[:,2]*(5*scores[:,3]+7)/12
    labels = np.array([3]*6+[0]*3+[5]*2+[4]*3,dtype=np.uint8)
    base = np.tile(np.array([[0,6,9],[2,6,9],[4,6,9],[1,6,9]],np.int32),(25,1))
    return (base,np.array([0,1,2]),np.array([0,6,9,11,14]),labels,scores,np.arange(4))


class Trial(unittest.TestCase):
    def test_matched(self):
        args = toy()
        old = args[0].copy()
        a,b,r = paired(*args,fraction=1.)
        np.testing.assert_array_equal(old,args[0])
        self.assertEqual(r["changed"],50)
        self.assertEqual(r["no_contrast"],100)
        self.assertGreater(r["distinct_treatments"],0)
        self.assertGreater(r["overall"]["quality_minus_random"]["S"],0)
        np.testing.assert_array_equal(a!=old,b!=old)
        for m in (a,b):
            np.testing.assert_array_equal(m[:,1:],old[:,1:])
            np.testing.assert_array_equal(m[1::4],old[1::4])
            np.testing.assert_array_equal(m[2::4],old[2::4])
        self.assertTrue(np.isin(b[b!=old],[2,3]).all())
        self.assertTrue(np.isin(a[a!=old],[0,1,2,3]).all())
        aa,bb,rr = paired(*args,fraction=1.)
        np.testing.assert_array_equal(aa,a)
        np.testing.assert_array_equal(bb,b)
        self.assertEqual(rr,r)

    def test_fail_and_no_contrast(self):
        args = toy()
        a,b,r = paired(*args,stratum="fail",fraction=1.)
        self.assertEqual(r["changed"],25)
        self.assertTrue(np.isin(b[b!=args[0]],np.arange(4)).all())
        self.assertGreater(r["overall"]["quality_minus_random"]["F"],0)
        args[3][:] = 0
        a,b,r = paired(*args)
        self.assertIsNone(r["on_edited"])
        self.assertEqual(r["eligible"],0)
        np.testing.assert_array_equal(a,b)

    def test_held_and_wrong_ids(self):
        args = toy()
        ref = paired(*args)[-1]
        args[4][11:] = np.nan
        self.assertEqual(ref,paired(*args)[-1])
        args[0][1,0] = 12
        with self.assertRaisesRegex(ValueError,"source ownership"):
            paired(*args)


if __name__=="__main__":
    unittest.main()
