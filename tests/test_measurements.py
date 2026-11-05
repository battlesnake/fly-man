import unittest
import mujoco
import numpy as np
from human_fly.measurements import convex_hull_xy, support_distance_xy, ground_contacts, measured_centroidal_targets
from human_fly.centroidal import centroidal_targets


class MeasurementTests(unittest.TestCase):
    def test_fallen_state_does_not_invent_pendulum_targets(self):
        args=([0.,0.,-.1],[1.,.2,0.],[2.,0.,0.],60.,-.1,[1.,0.],9.81)
        result=measured_centroidal_targets(*args)
        self.assertFalse(result['pendulum_approximation_valid'])
        self.assertIsNone(result['braking_cmp_world_xy_m'])
        self.assertEqual(result['horizontal_momentum_error_kg_m_s'],[0.,12.])
        self.assertEqual(result['height_m'],-.1)
        with self.assertRaises(ValueError):
            measured_centroidal_targets(*args[:4],float('nan'),*args[5:])
        positive=measured_centroidal_targets(*args[:4],1.,*args[5:])
        expected=centroidal_targets(*args[:4],1.,desired_velocity=args[5],gravity=args[6])
        self.assertTrue(positive.pop('pendulum_approximation_valid'))
        self.assertEqual(positive,expected)

    def test_support_hull_and_degenerate_support(self):
        hull=convex_hull_xy([[1,1],[0,0],[1,0],[0,1],[.5,.5],[0,0]])
        self.assertEqual(len(hull),4)
        self.assertEqual(support_distance_xy([.5,.5],hull),0.)
        self.assertAlmostEqual(support_distance_xy([2,2],hull),2**.5)
        self.assertIsNone(support_distance_xy([0,0],[]))
        self.assertEqual(support_distance_xy([0,1],[(0,0)]),1.)
        self.assertEqual(support_distance_xy([.5,1],[(0,0),(1,0)]),1.)

    def test_force_frame_and_cop_with_friction(self):
        m=mujoco.MjModel.from_xml_string('''<mujoco><option timestep="0.001" integrator="Euler"/>
        <worldbody><geom name="floor" type="plane" size="2 2 .1"/>
        <body name="foot" pos=".3 .2 .099"><freejoint/><geom type="box" size=".1 .1 .1" mass="2" friction="1 .01 .001"/></body>
        </worldbody></mujoco>''')
        d=mujoco.MjData(m);mujoco.mj_forward(m,d)
        for _ in range(1000):mujoco.mj_step(m,d)
        d.xfrc_applied[1,0]=2.
        for _ in range(100):mujoco.mj_step(m,d)
        mujoco.mj_subtreeVel(m,d)
        result=ground_contacts(m,d,d.subtree_com[1],{'r':{1},'l':set()},d.time-m.opt.timestep)
        f=np.asarray(result['ground_force_world_newtons'])
        self.assertAlmostEqual(f[2],2*9.81,delta=.03)
        self.assertAlmostEqual(f[0],-2.,delta=.03)
        self.assertGreater(result['feet_normal_force_newtons']['r'],19.)
        self.assertEqual(result['feet_normal_force_newtons']['l'],0.)
        cop=np.asarray(result['centre_of_pressure_world_m'])
        # Ground force at CoP has zero horizontal moment about that point.
        translated=np.asarray(result['ground_moment_about_com_newton_metres'])-np.cross(cop-d.subtree_com[1],f)
        np.testing.assert_allclose(translated[:2],0,atol=1e-10)
        self.assertEqual(support_distance_xy(cop[:2],result['support_hull_xy_m']),0.)

    def test_no_contact_is_explicit(self):
        m=mujoco.MjModel.from_xml_string('''<mujoco><worldbody><geom name="floor" type="plane" size="1 1 .1"/>
        <body pos="0 0 2"><freejoint/><geom size=".1" mass="1"/></body></worldbody></mujoco>''')
        d=mujoco.MjData(m);mujoco.mj_forward(m,d)
        result=ground_contacts(m,d,d.subtree_com[1],{'r':{1}},0.)
        self.assertIsNone(result['centre_of_pressure_world_m'])
        self.assertEqual(result['support_hull_xy_m'],[])
        self.assertEqual(result['ground_force_world_newtons'],[0.,0.,0.])

    def test_copied_contact_ignores_deprecated_geometry_fields(self):
        m=mujoco.MjModel.from_xml_string('''<mujoco><worldbody><geom name="floor" type="plane" size="1 1 .1"/>
        <body pos="0 0 .09"><freejoint/><geom size=".1" mass="1"/></body></worldbody></mujoco>''')
        d=mujoco.MjData(m);mujoco.mj_forward(m,d)
        expected=ground_contacts(m,d,d.subtree_com[1],{'r':{1}},0.)
        self.assertGreater(len(expected['contacts']),0)
        # Mirrors GPU conversion: canonical geom is correct, old IDs are stale.
        d.contact.geom1[:]=-1;d.contact.geom2[:]=-1
        self.assertEqual(ground_contacts(m,d,d.subtree_com[1],{'r':{1}},0.),expected)


if __name__=='__main__':unittest.main()
