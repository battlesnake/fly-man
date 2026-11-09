"""Phase-resynchronised privileged teacher (training/label tool, never a graph bypass).

The released teacher tracks a clock-driven reference, including absolute pelvis
position. Under sustained force it falls behind and tries to catch up. This
variant estimates the gait phase from the body's own joint pose/velocity each
decision, presents the reference at that phase, and re-anchors the body's
horizontal position onto the reference, so the teacher never sees accumulated
position or timing error. Its output is a function of physical state only
(given the previous phase for continuity), which makes it a usable Markov
expert for DAgger with phase-free students.
"""
import numpy as np
import torch

from human_fly.common_teacher_review import TeacherReviewWorld

# Scalar-chart qpos: 0 lateral, 1 vertical, 2 forward translation; 3,4 pitch/roll; 5 yaw.
PHASE_DOF = np.r_[3, 4, np.arange(6, 85)]


def wrap(delta, period):
    return (delta + period/2) % period - period/2


class PhaseEstimator:
    def __init__(self, trajectory, dt, *, mode='hard', window=.2, gain=.3, velocity_weight=.005):
        if mode not in ('hard', 'pll'):
            raise ValueError(mode)
        self.q = trajectory['qpos_traj'][:, PHASE_DOF].astype(np.float64)
        self.qd = trajectory['qvel_traj'][:, PHASE_DOF].astype(np.float64)
        self.period = float(trajectory['terminate_time'])
        self.phases = np.arange(len(self.q))/float(trajectory['framerate'])
        self.dt, self.mode, self.window, self.gain, self.w = dt, mode, window, gain, velocity_weight
        self.phase = None

    def reset(self):
        self.phase = None

    def update(self, qpos, qvel):
        cost = ((self.q-qpos[PHASE_DOF])**2).sum(1) + self.w*((self.qd-qvel[PHASE_DOF])**2).sum(1)
        if self.phase is None:
            self.phase = float(self.phases[np.argmin(cost)])
            return self.phase, float(cost.min())
        predicted = (self.phase+self.dt) % self.period
        near = np.abs(wrap(self.phases-predicted, self.period)) <= self.window+1e-9
        masked = np.where(near, cost, np.inf)
        best = float(self.phases[np.argmin(masked)])
        if self.mode == 'hard':
            self.phase = best
        else:
            self.phase = (predicted+self.gain*wrap(best-predicted, self.period)) % self.period
        return self.phase, float(masked.min())


class ResyncTeacherWorld(TeacherReviewWorld):
    estimator_options = dict(mode='hard')
    anchor_position = True

    def set_case(self, case):
        super().set_case(case)
        traj = self.base.trajectory.trajectories[self.trajectory]
        self.estimator = PhaseEstimator(traj, self.base.dt, **self.estimator_options)
        self.phase_log = []

    def teacher_action(self):
        base = self.base
        self.adapter.coordinates(self.data.qpos, self.data.qvel, self.adapter.current)
        phase, cost = self.estimator.update(self.adapter.current.qpos.copy(), self.adapter.current.qvel.copy())
        period = self.estimator.period
        virtual = period + phase  # canonical second cycle keeps inputs in the training range
        times = virtual + base.dt + np.arange(6)*base.dt
        poses, positions, _ = base.trajectory.query_batch(times, self.trajectory)
        relative = positions[0, self.key_ids]-positions[0, base.pelvis_id]
        raw = self.adapter.observe(self.data, self.measurement, poses[0], poses[1:], relative)
        if self.anchor_position:
            here, _, _ = base.trajectory.query_batch(np.array([virtual]), self.trajectory)
            s = self.frame.slices['qpos']
            raw[s.start+0] = here[0, 0]
            raw[s.start+2] = here[0, 2]
        framed, _, _ = self.frame.transform(raw, base, reference_time=virtual+base.dt)
        with torch.inference_mode():
            action, _ = self.teacher.predict(self.normalization.normalize_obs(framed), deterministic=True)
        self.teacher_calls += 1
        self.phase_log.append((float(self.data.time-self.rollout_start), phase, cost))
        return action
