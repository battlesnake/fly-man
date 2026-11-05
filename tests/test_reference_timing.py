import unittest
from types import SimpleNamespace
import numpy as np
from human_fly.reference_timing import ReferenceTiming


class ReferenceTimingTests(unittest.TestCase):
    def base(self,t):
        return SimpleNamespace(data=SimpleNamespace(time=t),dt=.02,init_time=.73,future_traj_steps=5)

    def test_identity_is_original_clock_including_reset(self):
        for t in (0.,.02,1.38,1.4,1.8,4.02,15.98):
            base=self.base(t)
            expected=base.init_time+t+(.02 if t>0 else 0.)+np.arange(6)*.02
            np.testing.assert_array_equal(ReferenceTiming().times(base),expected)

    def test_future_reference_does_not_anticipate_intervention(self):
        base=self.base(1.38)
        np.testing.assert_array_equal(ReferenceTiming(.75).times(base),ReferenceTiming(1.25).times(base))
        self.assertGreater(ReferenceTiming(1.25).times(base)[-1],base.init_time+1.4)

    def test_bounded_offset_and_consistent_future_spacing(self):
        for rate in (.75,1.25):
            clock=ReferenceTiming(rate)
            np.testing.assert_allclose(np.diff(clock.times(self.base(1.5))),.02*rate,atol=1e-15)
            for t in (1.8,16.):
                np.testing.assert_allclose(clock.times(self.base(t))-ReferenceTiming().times(self.base(t)),(rate-1)*.4,atol=2e-15)


if __name__=='__main__':unittest.main()
