import unittest
import mujoco
import numpy as np
from human_fly.retarget import JointCoordinates, MarkerIK


MODEL = '''<mujoco><worldbody><body name="root">
<joint name="x" type="slide" axis="1 0 0" range="-2 2"/>
<geom size=".1"/><body name="link" pos="0 0 1">
<joint name="a" axis="0 1 0" ref="10" range="-80 80"/>
<geom size=".1"/><body name="tip" pos="0 0 1">
<joint name="b" axis="1 0 0" ref="20" range="-80 80"/>
<geom size=".1"/><body name="end" pos="0 0 1"><geom size=".1"/></body>
</body></body></body></worldbody><equality>
<joint joint1="b" joint2="a" polycoef=".1 .3 .2 0 0"/>
</equality></mujoco>'''


class RetargetTests(unittest.TestCase):
    def test_equality_reference_offsets_and_derivative(self):
        model = mujoco.MjModel.from_xml_string(MODEL)
        c = JointCoordinates(model)
        x = np.array([.2, .4]); q, jac = c.expand(x)
        u = x[1] - model.qpos0[1]
        self.assertAlmostEqual(q[2], model.qpos0[2] + .1 + .3*u + .2*u*u)
        numerical = np.column_stack([(c.expand(x + np.eye(2)[i]*1e-6)[0] - c.expand(x - np.eye(2)[i]*1e-6)[0])/2e-6 for i in range(2)])
        np.testing.assert_allclose(jac, numerical, atol=1e-9)
        data = mujoco.MjData(model);data.qpos[:] = q;mujoco.mj_forward(model, data)
        eq = np.asarray(data.efc_pos)[np.asarray(data.efc_type) == mujoco.mjtConstraint.mjCNSTR_EQUALITY]
        np.testing.assert_allclose(eq, 0., atol=1e-12)

    def test_marker_jacobian_and_reachable_target(self):
        model = mujoco.MjModel.from_xml_string(MODEL)
        ik = MarkerIK(model, ['root', 'link', 'tip', 'end'])
        x = np.array([.2, .4]);q, _ = ik.coordinates.expand(x)
        targets = ik.positions(q)
        residual, jac = ik.residual_jacobian(x, targets, x)
        numerical = np.column_stack([(ik.residual_jacobian(x + np.eye(2)[i]*1e-6, targets, x)[0] -
                                      ik.residual_jacobian(x - np.eye(2)[i]*1e-6, targets, x)[0])/2e-6 for i in range(2)])
        np.testing.assert_allclose(jac, numerical, atol=1e-8)
        result, info = ik.solve(targets, model.qpos0)
        self.assertLess(info['marker_max_m'], 1e-3)
        np.testing.assert_allclose(result, q, atol=1e-3)


if __name__ == '__main__':
    unittest.main()
