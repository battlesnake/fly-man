import unittest
from types import SimpleNamespace

import mujoco
import numpy as np

from human_fly.disturbances import Disturbances, point_wrench, generate_sequence


class DisturbanceTests(unittest.TestCase):
    def base(self):
        m = mujoco.MjModel.from_xml_string('''<mujoco><option timestep="0.02" gravity="0 0 0"/>
          <worldbody><body name="pelvis"><freejoint/><geom type="sphere" size=".1" mass="2"/>
          <body name="thoracic1" pos="0 0 .5"><inertial pos=".02 .03 0" mass="1" diaginertia=".1 .1 .1"/></body>
          <body name="thoracic7" pos="0 0 .3"><inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/></body>
          <body name="thoracic5" pos="0 0 .4"><inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/></body>
          </body></worldbody></mujoco>''')
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        return SimpleNamespace(model=m, data=d, pelvis_id=m.body("pelvis").id, dt=.02)

    def test_offcentre_wrench_matches_native_point_force(self):
        b = self.base()
        force = np.array([0., 100., 0.])
        point = np.array([.2, -.2, .7])
        bid = b.model.body("thoracic1").id
        qforce = np.zeros(b.model.nv)
        mujoco.mj_applyFT(b.model, b.data, force, np.zeros(3), point, bid, qforce)
        wrench = point_wrench(force, point, b.data.xipos[bid])
        by_com = np.zeros_like(qforce)
        mujoco.mj_applyFT(b.model, b.data, wrench[:3], wrench[3:], b.data.xipos[bid], bid, by_com)
        np.testing.assert_allclose(qforce, by_com, atol=1e-12)
        self.assertGreater(np.linalg.norm(qforce[3:]), 10.)

    def test_short_and_long_equal_impulse_and_reproducible_wind(self):
        impulses = []
        for magnitude, duration in ((100., .1), (20., .5)):
            b = self.base()
            p = Disturbances(b, {"push": {"force_world_newtons": [0, magnitude, 0],
                                           "duration_seconds": duration, "location": "right_shoulder"}}, 9)
            samples = []
            for t in np.arange(0, 2, .02):
                b.data.time = t
                samples.append(p.apply()[0][1])
            impulses.append(np.sum(samples, axis=0) * .02)
        np.testing.assert_allclose(impulses, [[0, 10, 0], [0, 10, 0]], atol=1e-12)
        b1, b2 = self.base(), self.base()
        a, b = [Disturbances(base, {"wind": {"max_newtons": 5}}, 12) for base in (b1, b2)]
        history = []
        for t in np.arange(0, 4, .02):
            b1.data.time = b2.data.time = t
            x, y = a.apply()[0][0], b.apply()[0][0]
            np.testing.assert_array_equal(x, y)
            self.assertLessEqual(np.linalg.norm(x), 5 + 1e-12)
            self.assertEqual(x[2], 0.)
            history.append(x)
        self.assertGreater(np.std(history), .1)

    def test_reject_unrepresentable_pulses(self):
        with self.assertRaises(ValueError):
            Disturbances(self.base(), {"push": {"duration_seconds": .015}}, 0)

    def test_sequence_changes_application_body_and_preserves_impulses(self):
        b=self.base()
        pulses=[{'location':'right_shoulder','start_seconds':.2,'duration_seconds':.1,'force_world_newtons':[0,100,0]},
                {'location':'chest','start_seconds':.8,'duration_seconds':.2,'force_world_newtons':[-20,0,0]}]
        d=Disturbances(b,{'pushes':pulses},8); impulse=np.zeros(3); bodies=[]
        for time in np.arange(0,1.2,.02):
            b.data.time=time; force,points,wrenches=d.apply(); impulse+=force[1]*.02
            if np.any(force[1]):
                bodies.append(d.body_ids[1])
                np.testing.assert_array_equal(b.data.xfrc_applied[d.body_ids[1]],wrenches[1])
                np.testing.assert_allclose(wrenches[1],point_wrench(force[1],points[1],b.data.xipos[d.body_ids[1]]))
        np.testing.assert_allclose(impulse,[-4,10,0],atol=1e-12)
        self.assertEqual(set(bodies),{b.model.body('thoracic1').id,b.model.body('thoracic5').id})
        d.cancelled_at=.5; b.data.time=.8
        self.assertFalse(d.apply()[0][1].any())
        pulses[1]['start_seconds']=.28
        with self.assertRaises(ValueError): Disturbances(b,{'pushes':pulses},8)

    def test_seeded_sequence_is_independent_of_wind_and_has_grid_aligned_random_gaps(self):
        spec={'count':6,'locations':['chest','right_shoulder'], 'profiles':[
            {'name':'jab','force_newtons':[10,100],'duration_seconds':[.06,.2]}]}
        a=generate_sequence(spec,10,.02); self.assertEqual(a,generate_sequence(spec,10,.02))
        self.assertNotEqual(a,generate_sequence(spec,11,.02))
        for previous,pulse in zip(a,a[1:]):
            gap=pulse['start_seconds']-previous['start_seconds']-previous['duration_seconds']
            self.assertTrue(1-1e-9<=gap<=3+1e-9)
        d=Disturbances(self.base(),{'push_sequence':spec,'wind':{'max_newtons':5}},10)
        self.assertEqual(d.pulses,a)
        replay=Disturbances(self.base(),d.metadata()['config'],999)
        self.assertEqual(replay.pulses,a)
        self.assertNotIn('pushes',spec)


if __name__ == "__main__":
    unittest.main()
