import unittest
import numpy as np
from human_fly.centroidal import centroidal_targets, segment_momentum


class CentroidalTests(unittest.TestCase):
    def test_orbital_momentum_and_galilean_invariance(self):
        position=np.array([[-1.,0,0],[1.,0,0]])
        velocity=np.array([[0,-1.,0],[0,1.,0]])
        inertia=np.tile(np.eye(3)*.1,(2,1,1))
        a=segment_momentum([1,1],position,velocity,np.zeros((2,3)),inertia)
        b=segment_momentum([1,1],position+[9,8,7],velocity+[4,5,6],np.zeros((2,3)),inertia)
        np.testing.assert_allclose(a['spin_by_segment'],0.)
        np.testing.assert_allclose(a['angular_momentum'],[0,0,2])
        np.testing.assert_allclose(a['angular_momentum'],b['angular_momentum'])
        np.testing.assert_allclose(a['inertia_about_com'],b['inertia_about_com'])
        np.testing.assert_allclose(b['linear_momentum'],[8,10,12])

    def test_opposing_segment_rotation_does_not_require_each_segment_to_be_still(self):
        a=segment_momentum([1,1],[[0,0,0],[0,0,0]],np.zeros((2,3)),
            [[0,0,2],[0,0,-2]],np.tile(np.eye(3),(2,1,1)))
        np.testing.assert_allclose(a['angular_momentum'],0.)
        self.assertGreater(float(np.linalg.norm(a['angular_by_segment'])),0.)

    def test_support_moves_into_velocity_error_and_brakes_it(self):
        c=np.array([2.,3.,1.]);v=np.array([1.4,-.3,.1])
        result=centroidal_targets(c,v,[0,0,0],60.,1.)
        displacement=np.asarray(result['braking_cmp_world_xy_m'])-c[:2]
        error=v[:2]-[1.,0.]
        self.assertGreater(float(displacement@error),0.)
        acceleration=9.81*(c[:2]-np.asarray(result['braking_cmp_world_xy_m']))
        self.assertLess(float(acceleration@error),0.)
        np.testing.assert_allclose(acceleration,-np.sqrt(9.81)*error)
        np.testing.assert_allclose(result['horizontal_momentum_error_kg_m_s'],[24.,-18.])

    def test_command_tracking_is_distinct_from_stopping(self):
        result=centroidal_targets([0,0,1],[1,0,0],[0,0,0],60.,1.)
        np.testing.assert_allclose(result['braking_cmp_world_xy_m'],[0,0])
        self.assertGreater(result['stop_capture_world_xy_m'][0],.3)
        # Static COM lies within a hypothetical +/- 0.1 m support interval,
        # while the stationary capture estimate lies outside it.
        self.assertGreater(result['stop_capture_world_xy_m'][0],.1)

    def test_horizontal_rotation_and_translation_equivariance(self):
        rotation=np.array([[0.,-1.],[1.,0.]])
        c=np.array([2.,3.,1.]);v=np.array([1.4,-.3,.1]);target=np.array([1.,0.]);shift=np.array([7.,8.])
        a=centroidal_targets(c,v,[1,2,3],60,1,desired_velocity=target)
        b=centroidal_targets([*(rotation@c[:2]+shift),1],[*(rotation@v[:2]),.1],[-2,1,3],60,1,
                             desired_velocity=rotation@target)
        for key in ('braking_cmp_world_xy_m','stop_capture_world_xy_m'):
            np.testing.assert_allclose(b[key],rotation@np.asarray(a[key])+shift)
        np.testing.assert_allclose(b['horizontal_momentum_error_kg_m_s'],rotation@np.asarray(a['horizontal_momentum_error_kg_m_s']))

    def test_mass_changes_momentum_but_not_velocity_braking_geometry(self):
        a=centroidal_targets([0,0,1],[1.2,.2,0],[1,2,3],60,1)
        b=centroidal_targets([0,0,1],[1.2,.2,0],[2,4,6],120,1)
        np.testing.assert_allclose(b['horizontal_momentum_error_kg_m_s'],2*np.asarray(a['horizontal_momentum_error_kg_m_s']))
        np.testing.assert_allclose(b['braking_cmp_world_xy_m'],a['braking_cmp_world_xy_m'])
        np.testing.assert_allclose(b['angular_momentum_dimensionless'],a['angular_momentum_dimensionless'])

    def test_commanded_acceleration_and_invalid_inputs(self):
        result=centroidal_targets([0,0,1],[1,0,0],[0,0,0],60,1,desired_acceleration=[.5,0])
        self.assertLess(result['braking_cmp_world_xy_m'][0],0.)
        for kwargs in ({'height':0},{'mass':float('nan')},{'velocity_gain':-1},{'gravity':0}):
            args={'com':[0,0,1],'velocity':[1,0,0],'angular_momentum':[0,0,0],'mass':60,'height':1,**kwargs}
            with self.assertRaises(ValueError):centroidal_targets(**args)


if __name__=='__main__':unittest.main()
