import unittest
import numpy as np
from human_fly.steps import capsule_floor_clearance, qualify_touchdowns


class StepsTests(unittest.TestCase):
    def test_capsule_clearance_includes_axis_and_radius(self):
        self.assertAlmostEqual(capsule_floor_clearance([0,0,1],np.eye(3),.1,.3),.6)
        horizontal=np.array([[0,0,1],[0,1,0],[-1,0,0]])
        self.assertAlmostEqual(capsule_floor_clearance([0,0,1],horizontal,.1,.3,.2),.7)

    def test_scuff_short_impulse_and_sustained_load_are_distinct(self):
        def case(height,forces):
            rows=[];clearance=[]
            for i,force in enumerate([0.]*5+forces):
                foot={'normal_force_newtons':force,'contact':force>2.,'position_world':[.1,0,.05]}
                rows.append({'time':i*.02,'balance':{'feet':{'r':foot},'com_world':[0,0,1]}})
                clearance.append({'r':height if i<5 else 0.})
            return qualify_touchdowns(rows,clearance,60)['events'][0]
        scuff=case(.003,[100.]*7)
        brief=case(.03,[100.,100.,3.,3.,3.,0.])
        loaded=case(.03,[100.]*7)
        self.assertTrue(scuff['load_pass']);self.assertFalse(scuff['clearance_pass'])
        self.assertTrue(brief['clearance_pass']);self.assertFalse(brief['load_pass'])
        self.assertTrue(loaded['qualified_load_bearing_touchdown'])
        self.assertAlmostEqual(loaded['first_sustained_load_time'],.1)


if __name__=='__main__': unittest.main()
