import unittest
import numpy as np
from human_fly.impact import ImpactTrace


class ImpactTests(unittest.TestCase):
    def test_only_completed_force_intervals_activate_and_reset_clears_history(self):
        trace=ImpactTrace()
        self.assertEqual(trace.value,0.)
        for _ in range(100):self.assertEqual(trace.advance(np.zeros((3,3)),.02),0.)
        self.assertEqual(trace.advance([[0.,50.,0.]],.02),1.)
        self.assertAlmostEqual(trace.advance([[0.,0.,0.]],.02),np.exp(-.02/.5))
        trace.reset();self.assertEqual(trace.value,0.)
        self.assertAlmostEqual(trace.advance([[3.,4.,0.],[0.,0.,0.]],.02),.1)

    def test_bounded_decaying_trace_rejects_invalid_physical_intervals(self):
        trace=ImpactTrace();self.assertEqual(trace.advance([[500.,0.,0.]],.02),1.)
        for _ in range(400):trace.advance([[0.,0.,0.]],.02)
        self.assertEqual(trace.value,0.)
        for force,dt in (([[np.nan,0.,0.]],.02),([[0.,0.,0.]],0.),([[0.,0.]],.02)):
            with self.assertRaises(ValueError):trace.advance(force,dt)


if __name__=='__main__':unittest.main()
