import unittest
from types import SimpleNamespace
import numpy as np
from human_fly.common_teacher_review import teacher_command,teacher_outcome
from human_fly.free_teacher import ScalarChartError

class TeacherRecording(unittest.TestCase):
    @staticmethod
    def failing():
        raise ScalarChartError('qualified chart refused')

    def test_chart_failure_before_fall_never_gets_a_held_action(self):
        world=SimpleNamespace(teacher_action=self.failing)
        action,event,held=teacher_command(world,np.ones(700),None,.24)
        self.assertIsNone(action);self.assertFalse(held)
        self.assertFalse(event['after_physical_fall'])
        self.assertEqual(teacher_outcome(None,None,event,.24,30.),
                         dict(time=.24,event=True,reason='teacher_chart'))

    def test_post_fall_hold_is_explicit_and_cannot_modify_last_command(self):
        world=SimpleNamespace(teacher_action=self.failing);last=np.linspace(-1,1,700)
        action,event,held=teacher_command(world,last,10,.24)
        self.assertTrue(held);self.assertTrue(event['after_physical_fall'])
        np.testing.assert_array_equal(action,last);action[:]=0
        self.assertNotEqual(float(last[0]),0.)
        self.assertEqual(teacher_outcome(.2,None,event,.3,30.)['reason'],'physical_fall')

    def test_earliest_fault_and_complete_horizon_are_not_successfully_hidden(self):
        self.assertEqual(teacher_outcome(None,dict(time=.1),dict(time=.2),.1,30.)['reason'],'invalid')
        self.assertEqual(teacher_outcome(None,dict(time=.2),dict(time=.1),.1,30.)['reason'],'teacher_chart')
        self.assertEqual(teacher_outcome(None,None,None,30.,30.),dict(time=30.,event=False,reason='horizon'))
        with self.assertRaises(ValueError):teacher_outcome(None,None,None,1.,30.)
