import unittest
import numpy as np
from prepare_telemetry_ms2 import aggregate, NS

class TelemetryTests(unittest.TestCase):
    def test_future_and_old_values_excluded(self):
        times=np.arange(0,42,dtype=np.int64)*NS
        values=np.tile(np.arange(42,dtype=float)[:,None],(1,5))
        values[0:10]=1e6; values[41]=1e6
        agg,seq,quality,count=aggregate(times,values,np.array([40*NS]))
        self.assertTrue(quality[0]); self.assertEqual(count[0],30)
        self.assertAlmostEqual(agg[0,0],25.5); self.assertEqual(agg[0,1],40)
        np.testing.assert_array_equal(seq[0,:,0],np.arange(11,41))
    def test_stale_samples_masked(self):
        times=np.r_[np.arange(0,18),np.arange(25,41)].astype(np.int64)*NS
        values=np.ones((len(times),5))
        _,seq,quality,_=aggregate(times,values,np.array([40*NS]))
        self.assertTrue(quality[0]); self.assertTrue(np.isnan(seq[0,20-11+1,0])) # t=21, last=17
    def test_empty_window_rejected(self):
        t=np.arange(5,dtype=np.int64)*NS; v=np.ones((5,5))
        _,seq,quality,count=aggregate(t,v,np.array([100*NS]))
        self.assertFalse(quality[0]); self.assertEqual(count[0],0); self.assertTrue(np.isnan(seq).all())

if __name__=='__main__': unittest.main()
