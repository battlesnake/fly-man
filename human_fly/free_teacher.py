"""Training-only released-teacher observation adapter; never a graph bypass."""
from dataclasses import dataclass
import warnings

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from human_fly.free_root import ROOT_NAMES, geometry, spatial_jacobian


class ScalarChartError(ValueError):
    pass


@dataclass
class Measurement:
    qpos: np.ndarray
    qvel: np.ndarray
    qacc: np.ndarray
    force: np.ndarray
    length: np.ndarray
    velocity: np.ndarray
    relative_positions: np.ndarray

    @classmethod
    def capture(cls, data, key_ids, pelvis, qpos=None, qvel=None):
        """Read native cached fields; callers supply the cache's pre-step state."""
        return cls((data.qpos if qpos is None else qpos).copy(),
                   (data.qvel if qvel is None else qvel).copy(), data.qacc.copy(),
                   data.actuator_force.copy(), data.actuator_length.copy(),
                   data.actuator_velocity.copy(),
                   (data.xpos[key_ids]-data.xpos[pelvis]).reshape(-1).copy())


class ScalarTeacherAdapter:
    def __init__(self, scalar_model, free_model):
        if (scalar_model.nq, free_model.nq, scalar_model.nv, free_model.nv)!=(85,86,85,85):
            raise ValueError('Wrong pinned coordinate layouts')
        if tuple(scalar_model.joint(i).name for i in range(6)) != ROOT_NAMES:
            raise ValueError('Unexpected scalar root joints')
        if not np.all(scalar_model.jnt_pos[:6] == 0):
            raise ValueError('Root joint origins must coincide')
        np.testing.assert_allclose(scalar_model.jnt_axis[:6],
                                   [[0,0,1],[0,1,0],[1,0,0],[0,0,1],[1,0,0],[0,1,0]], atol=0, rtol=0)
        self.old, self.new = scalar_model, free_model
        self.root = scalar_model.body('pelvis').id
        self.current, self.measured = mujoco.MjData(scalar_model), mujoco.MjData(scalar_model)
        initial = np.empty(9)
        mujoco.mju_quat2Mat(initial, scalar_model.body_quat[self.root])
        self.initial_rotation = initial.reshape(3,3)
        self.initial_position = scalar_model.body_pos[self.root].copy()
        self.maximum_condition = 0.

    def coordinates(self, qpos, qvel, out):
        if qpos.shape!=(86,) or qvel.shape!=(85,) or not np.isfinite(np.r_[qpos,qvel]).all():
            raise ScalarChartError('Invalid free state')
        rotation = Rotation.from_quat(qpos[[4,5,6,3]]).as_matrix()
        local = self.initial_rotation.T @ rotation
        with warnings.catch_warnings():
            warnings.simplefilter('error', UserWarning)
            try:
                angles = Rotation.from_matrix(local).as_euler('ZXY')
            except UserWarning as exc:
                raise ScalarChartError('Scalar root gimbal lock') from exc
        translation = self.initial_rotation.T @ (qpos[:3]-self.initial_position)
        out.qpos[:] = np.r_[translation[[2,1,0]], angles, qpos[7:]]
        geometry(self.old, out)
        jac = spatial_jacobian(self.old, out, self.root)[:,:6]
        condition = float(np.linalg.cond(jac))
        self.maximum_condition = max(self.maximum_condition, condition)
        if not np.isfinite(condition) or condition>100:
            raise ScalarChartError(f'Scalar root condition {condition}')
        out.qvel[:6] = np.linalg.solve(jac, np.r_[qvel[:3], rotation@qvel[3:6]])
        out.qvel[6:] = qvel[6:]
        return jac, rotation

    def acceleration(self, measurement):
        jac, rotation = self.coordinates(measurement.qpos, measurement.qvel, self.measured)
        axes = jac[3:,3:6]
        rates = self.measured.qvel[3:6]
        # d(E*qdot)/dt = E*qddot + Edot*qdot. Free-joint omega is local;
        # Rdot*omega = R*(omega cross omega) = 0.
        derivative = np.column_stack((np.zeros(3),
            np.cross(axes[:,0]*rates[0], axes[:,1]),
            np.cross(axes[:,0]*rates[0]+axes[:,1]*rates[1], axes[:,2])))
        acceleration = measurement.qacc.copy()
        spatial = np.r_[measurement.qacc[:3], rotation@measurement.qacc[3:6]]
        acceleration[:6] = np.linalg.solve(jac, spatial-np.r_[np.zeros(3), derivative@rates])
        return acceleration

    def observe(self, data, measurement, qpos_ref, future, relative_ref):
        self.coordinates(data.qpos, data.qvel, self.current)
        acc = self.acceleration(measurement)
        observation = np.r_[self.current.qpos, self.current.qvel, acc, data.act,
                            np.clip(measurement.force/1000.,-100,100), measurement.length,
                            np.clip(measurement.velocity,-100,100), measurement.relative_positions,
                            qpos_ref, future.reshape(-1), relative_ref.reshape(-1)].astype(np.float32)
        if observation.shape!=(3601,) or not np.isfinite(observation).all():
            raise ValueError(f'Invalid teacher observation {observation.shape}')
        return observation


def reference_fields(base, time, initial_reference_time, trajectory_index):
    """Match the released post-step reference update, for saved nonzero starts."""
    times = time + initial_reference_time + base.dt + np.arange(6)*base.dt
    poses, positions, _ = base.trajectory.query_batch(times, trajectory_index)
    relative = positions[0,base.key_body_ids]-positions[0,base.pelvis_id]
    return poses[0], poses[1:], relative


def step_with_measurement(model, data, control, key_ids, pelvis):
    """Ten unchanged native substeps; capture the final pre-integration pose."""
    if abs(float(model.opt.timestep)-.002)>1e-12:
        raise ValueError('Expected pinned 2 ms native timestep')
    data.ctrl[:] = control
    mujoco.mj_step(model, data, nstep=9)
    qpos, qvel = data.qpos.copy(), data.qvel.copy()
    mujoco.mj_step(model, data)
    return Measurement.capture(data, key_ids, pelvis, qpos, qvel)
