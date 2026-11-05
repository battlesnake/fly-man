import unittest
import mujoco
import numpy as np
from human_fly.retarget import JointCoordinates
from human_fly.mocap_orientation import align_direction,constrain_dependent_limits


class OrientationTests(unittest.TestCase):
    def test_parallel_opposite_and_generic_axes(self):
        a=np.array([1.,0.,0.])
        for b in (a,-a,np.array([1.,2.,3.])):
            r=align_direction(a,b);np.testing.assert_allclose(r@a,b/np.linalg.norm(b),atol=1e-12)
            np.testing.assert_allclose(r.T@r,np.eye(3),atol=1e-12);self.assertAlmostEqual(np.linalg.det(r),1.)

    def test_quadratic_dependent_joint_hard_range(self):
        model=mujoco.MjModel.from_xml_string('''<mujoco><compiler angle="radian"/><worldbody><body><joint name="driver" limited="true" range="-2 2"/><geom size=".1"/><body pos="0 0 .3"><joint name="slave" limited="true" range="0 1"/><geom size=".1"/></body></body></worldbody><equality><joint joint1="slave" joint2="driver" polycoef="0 0 1 0 0"/></equality></mujoco>''')
        c=JointCoordinates(model);changes=constrain_dependent_limits(c)
        self.assertEqual(len(changes),1);np.testing.assert_allclose(c.low,[-1.]);np.testing.assert_allclose(c.high,[1.])
        for x in np.linspace(-1,1,101):
            q,_=c.expand([x]);self.assertLessEqual(q[1],1.+1e-12);self.assertGreaterEqual(q[1],0.)

    def test_nonzero_references_and_polynomial_chain(self):
        model=mujoco.MjModel.from_xml_string('''<mujoco><compiler angle="radian"/><worldbody><body><joint name="driver" ref=".2" limited="true" range="-2 2"/><geom size=".1"/><body pos="0 0 .3"><joint name="slave" ref=".3" limited="true" range=".3 1.3"/><geom size=".1"/><body pos="0 0 .3"><joint name="last" ref=".4" limited="true" range=".4 .9"/><geom size=".1"/></body></body></body></worldbody><equality><joint joint1="slave" joint2="driver" polycoef="0 0 1 0 0"/><joint joint1="last" joint2="slave" polycoef="0 2 0 0 0"/></equality></mujoco>''')
        c=JointCoordinates(model);constrain_dependent_limits(c)
        np.testing.assert_allclose(c.low,[-.3]);np.testing.assert_allclose(c.high,[.7])
        for x in np.linspace(-.3,.7,101):
            q,_=c.expand([x]);self.assertLessEqual(q[2],.9+1e-12)


if __name__=='__main__':unittest.main()
