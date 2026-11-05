import types
import unittest
import numpy as np
from human_fly.correction import TimedTeacherCorrection


class Predictor:
    training_steps = 300000
    algorithm = 'balance-sensory-initializer'
    balance_feature_version = 'centroidal-actor-v1'
    policy = types.SimpleNamespace(base_observation_dim=3)

    def __init__(self, dimension, value):
        self.dimension, self.value, self.calls = dimension, value, 0

    def predict(self, observation, deterministic=True):
        assert observation.shape == (self.dimension,)
        self.calls += 1
        return np.array([self.value]), None


class CorrectionTest(unittest.TestCase):
    def test_timed_intervention_keeps_fly_prefix_and_original_teacher_observation(self):
        base = types.SimpleNamespace(data=types.SimpleNamespace(time=0.))
        student, teacher = Predictor(5, .2), Predictor(3, .7)
        controller = TimedTeacherCorrection(base, student, teacher, .04)
        x = np.arange(5.)
        actions = []
        for time in (0., .02, .04, .06):
            base.data.time = time
            actions.append(controller.predict(x)[0][0])
        np.testing.assert_array_equal(actions, [.2, .2, .7, .7])
        self.assertEqual(controller.teacher_selected, [False, False, True, True])
        self.assertEqual(controller.takeover_step, 2)
        self.assertEqual(controller.takeover_time, .04)
        self.assertEqual((student.calls, teacher.calls), (2, 4))
        self.assertEqual(controller.balance_feature_version, student.balance_feature_version)

    def test_baseline_only_queries_and_invalid_schedule_rejected(self):
        base = types.SimpleNamespace(data=types.SimpleNamespace(time=100.))
        student, teacher = Predictor(5, .2), Predictor(3, .7)
        controller = TimedTeacherCorrection(base, student, teacher)
        self.assertEqual(controller.predict(np.zeros(5))[0][0], .2)
        self.assertIsNone(controller.takeover_step)
        self.assertFalse(controller.teacher_selected[0])
        for time in (-1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                TimedTeacherCorrection(base, student, teacher, time)
