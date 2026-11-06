import copy
import unittest
import numpy as np
from human_fly.task_objective import command, reward, boundaries


class TaskObjectiveTest(unittest.TestCase):
    def setUp(self):
        self.mechanics = dict(com_velocity=np.array([1.,0.,0.]), angular_momentum=np.zeros(3),
                              upright=1., pelvis_height=.9)
        self.controls = np.full(700, .1)

    def test_command_is_existing_physical_intent_layout(self):
        c = command((.7,.1))
        np.testing.assert_array_equal(c[:12], [1]+[0]*11)
        np.testing.assert_array_equal(c[12:14], np.array([.7,.1],np.float32))
        self.assertEqual(c[-1], 0.)

    def test_commanded_speed_has_correct_preference(self):
        matching = reward(self.mechanics,self.controls,(1.,0.),False)[0]
        wrong = reward(self.mechanics,self.controls,(.5,0.),False)[0]
        self.assertGreater(matching,wrong)
        self.assertGreater(wrong,reward(self.mechanics,self.controls,(-1.,0.),False)[0])

    def test_fall_is_adverse_and_no_teacher_terms(self):
        living, terms = reward(self.mechanics,self.controls,(1.,0.),False)
        dead, dead_terms = reward(self.mechanics,self.controls,(1.,0.),True)
        self.assertLess(dead, 0)
        self.assertAlmostEqual(living-dead,10.2)
        self.assertEqual(set(terms), {'alive','velocity','upright','height','effort','excess_net_angular_momentum'})
        self.assertEqual(terms['velocity'],dead_terms['velocity'])

    def test_temporary_net_momentum_inside_envelope_unpenalized(self):
        m = copy.deepcopy(self.mechanics);m['angular_momentum'][0] = 9.
        self.assertEqual(reward(m,self.controls,(1.,0.),False)[1]['excess_net_angular_momentum'],0)
        m['angular_momentum'][0] = 20.
        self.assertLess(reward(m,self.controls,(1.,0.),False)[1]['excess_net_angular_momentum'],0)

    def test_terminal_precedence_and_external_horizon(self):
        self.assertEqual(boundaries(False,1,8),(False,False))
        self.assertEqual(boundaries(False,8,8),(False,True))
        self.assertEqual(boundaries(True,8,8),(True,False))

    def test_nonfinite_or_unbounded_values_refused(self):
        for v in ([float('nan'),0], [3,0], [1]):
            with self.assertRaises(ValueError): command(v)
        m = copy.deepcopy(self.mechanics);m['com_velocity'][0] = float('nan')
        with self.assertRaises(ValueError): reward(m,self.controls,(1.,0.),False)
        with self.assertRaises(ValueError): reward(self.mechanics,np.full(700,1.01),(1.,0.),False)


if __name__ == '__main__': unittest.main()
