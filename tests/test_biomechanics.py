import copy
import unittest
import numpy as np
from human_fly.biomechanics import centroidal_reward, critic_features, FEATURE_SIZE


def state():
    return {'com_world':[0,0,1.],'com_velocity_world':[1.,0,0],
        'whole_body_angular_momentum':[0.,0,0],'pelvis_angular_velocity_world':[0,0,0],
        'upright_cosine':1.,'pelvis_height':1.,'heading_radians':0.,
        'feet':{s:{'position_world':[0,y,0],'clearance_m':0.,'normal_force_newtons':300.} for s,y in [('r',-.1),('l',.1)]},
        'contact_solver':{'centre_of_pressure_world_m':[0,0,0]},
        'targets':{'mass_kg':60.,'braking_distance_to_last_contact_hull_m':0.,'braking_cmp_offset_from_com_xy_m':[0.,0.]},
        'angular_by_region_kg_m2_s':{'right-arm':[0,0,0],'left-arm':[0,0,0],'trunk-head-pelvis':[0,0,0]}}


class BiomechanicsTests(unittest.TestCase):
    def reward(self,s,fallen=False):return centroidal_reward(s,np.zeros(700),np.zeros(700),.1,fallen)[0]

    def test_speed_error_direction_and_large_error_gradient(self):
        s=state();good=self.reward(s)
        s['com_velocity_world']=[1.,1.,0];left=self.reward(s)
        s['com_velocity_world']=[1.,-1.,0];self.assertEqual(left,self.reward(s))
        s['com_velocity_world']=[1.,1.5,0];self.assertLess(self.reward(s),left)
        self.assertGreater(good,left)
        s['com_velocity_world']=[0.,0,0];self.assertLess(self.reward(s),good-.5)

    def test_counterrotation_allowed_net_momentum_excess_penalized(self):
        s=state();reference=self.reward(s)
        s['angular_by_region_kg_m2_s'].update({'right-arm':[20,0,0],'trunk-head-pelvis':[-20,0,0]})
        self.assertEqual(self.reward(s),reference)
        s['whole_body_angular_momentum']=[0,0,8.];self.assertEqual(self.reward(s),reference)
        s['whole_body_angular_momentum']=[0,0,20.];self.assertLess(self.reward(s),reference)
        self.assertLess(self.reward(state(),True),reference-10.)

    def test_critic_translation_invariance_and_flight_flag(self):
        s=state();x=critic_features(s);self.assertEqual(x.shape,(FEATURE_SIZE,))
        shifted=copy.deepcopy(s);offset=np.array([50.,-10.,0])
        shifted['com_world']=(np.asarray(s['com_world'])+offset).tolist()
        shifted['contact_solver']['centre_of_pressure_world_m']=(offset+np.array([0,0,0])).tolist()
        for side in ('r','l'):shifted['feet'][side]['position_world']=(np.asarray(s['feet'][side]['position_world'])+offset).tolist()
        np.testing.assert_allclose(critic_features(shifted),x,atol=1e-6)
        s['contact_solver']['centre_of_pressure_world_m']=None
        s['targets']['braking_distance_to_last_contact_hull_m']=None
        self.assertEqual(critic_features(s)[-2],0.)
        self.assertTrue(np.isfinite(critic_features(s)).all())
        s['targets']['braking_cmp_offset_from_com_xy_m']=None
        s['targets']['pendulum_approximation_valid']=False
        s['pelvis_height']=-.1
        self.assertTrue(np.isfinite(critic_features(s)).all())


if __name__=='__main__':unittest.main()
