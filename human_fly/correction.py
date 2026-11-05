"""Explicit training-only teacher intervention; never a pure-fly evaluation."""
import numpy as np


class TimedTeacherCorrection:
    def __init__(self, base, student, teacher, takeover_time=None):
        if takeover_time is not None and (not np.isfinite(takeover_time) or takeover_time < 0):
            raise ValueError('A finite nonnegative intervention time is required')
        self.base, self.student, self.teacher = base, student, teacher
        self.scheduled_time = takeover_time
        self.balance_feature_version = getattr(student, 'balance_feature_version', None)
        self.controller_type = 'graph_teacher_timed_correction' if takeover_time is not None else 'graph'
        self.training_steps, self.algorithm = student.training_steps, student.algorithm
        self.targets, self.teacher_selected, self.query_times = [], [], []
        self.takeover_step = self.takeover_time = None

    def predict(self, observation, deterministic=True):
        if not deterministic:
            raise ValueError('Correction diagnostics are deterministic')
        original = observation[:self.student.policy.base_observation_dim]
        target, _ = self.teacher.predict(original, deterministic=True)
        target = np.asarray(target).copy()
        if not np.isfinite(target).all():
            raise ValueError('Nonfinite teacher query')
        time = float(self.base.data.time)
        selected = self.scheduled_time is not None and time >= self.scheduled_time - 1e-9
        if selected and self.takeover_step is None:
            self.takeover_step, self.takeover_time = len(self.targets), time
        self.targets.append(target)
        self.teacher_selected.append(selected)
        self.query_times.append(time)
        if selected:
            return target.copy(), None
        return self.student.predict(observation, deterministic=True)
