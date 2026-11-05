"""Native multi-motion pretraining; references never enter actor observations."""
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
import torch

from human_fly.disturbances import FallMonitor
from human_fly.repertoire import physical_state, normalize, command
from human_fly.retarget import JointCoordinates, LANDMARKS
from human_fly.stage0 import sha256
from scripts.retarget_mocap_curriculum import expanded_derivatives

VERSION = 'native-public-mocap-pretraining-v1'
MODEL = Path('/home/mark/tmp/human-fly/sources/msgym/msgym/MS-Human-700/MS-Human-700.xml')
LIBRARY = Path('artifacts/mocap/oriented-curriculum-20261104/report.json')
PREP = Path('artifacts/verification/repertoire-walk-v2-20261104')
TRAIN_IDS = ('walk', 'side_left', 'side_right', 'basketball', 'dance_steps', 'jab_right', 'stance')


def physical_scales(old_var):
    floor = np.r_[np.full(83, .25), np.full(85, 2.), np.full(700, .15),
                  np.full(700, .02), np.full(700, .2), np.full(18, .1)]
    assert floor.shape == (2286,)
    return np.maximum(old_var, floor**2)


def rate_command(skill, velocity, rate):
    if not np.isfinite(rate) or not .5 <= rate <= 1.5:
        raise ValueError('Invalid desired motion rate')
    return np.r_[command(skill, velocity), np.float32(rate-1.)].astype(np.float32)


def initializer():
    from human_fly.imitation import checkpoint_policy
    old = torch.load(PREP/'initializer.pt', map_location='cpu', weights_only=True)
    report = json.loads((PREP/'report.json').read_text())
    assert sha256(PREP/'initializer.pt') == report['initializer_sha256']
    old['config']['observation_dim'] += 1
    old['state_dict']['encoder.weight'] = torch.cat(
        [old['state_dict']['encoder.weight'], torch.zeros(old['config']['inputs'], 1)], dim=1)
    old.update(algorithm=VERSION, step=0, warmup_step=0)
    actor = checkpoint_policy(old, backend='compiled')
    for name, value in actor.named_parameters():
        value.requires_grad_(name.startswith(('encoder.', 'decoder.')))
    return old, actor


class Reference:
    def __init__(self, model, item):
        self.item = item
        if sha256(Path(item['reference'])) != item['reference_sha256']:
            raise ValueError('Changed motion reference')
        self.coords = JointCoordinates(model)
        with np.load(item['reference']) as archive:
            self.duration = float(archive['time'][-1])
            self.spline = PchipInterpolator(archive['time'], archive['qpos'][:, self.coords.independent], axis=0)
            self.velocity = (archive['model_markers'][-1, 0, :2]-archive['model_markers'][0, 0, :2])/self.duration

    def sample(self, phase, rate):
        phase = np.clip(phase, 0., self.duration)
        return expanded_derivatives(self.coords, self.spline(phase), rate*self.spline(phase, 1),
                                    rate**2*self.spline(phase, 2))


class MotionEnv:
    """Only reset writes poses. Step applies native muscle controls exclusively."""
    def __init__(self):
        manifest = json.loads(LIBRARY.read_text())
        assert manifest['complete'] and sha256(MODEL) == manifest['model_xml_sha256']
        self.model = mujoco.MjModel.from_xml_path(str(MODEL))
        assert self.model.nq == self.model.nv == 85 and self.model.nu == 700 and self.model.opt.timestep == .002
        self.data = mujoco.MjData(self.model)
        self.target = mujoco.MjData(self.model)
        self.references = {x['id']: Reference(self.model, x) for x in manifest['clips'] if x['kinematic_screen_passed']}
        assert all(self.references[x].item['split'] == 'train' for x in TRAIN_IDS)
        prep = json.loads((PREP/'report.json').read_text())
        self.key_ids = prep['key_body_ids']
        self.marker_ids = [self.model.body(n).id for n in LANDMARKS]
        self.pelvis_id = self.model.body('pelvis').id
        with np.load(PREP/'normalization.npz') as a:
            self.mean = a['mean'].copy()
            self.old_var = a['var'].copy()
            self.var = physical_scales(self.old_var)
        self.independent = JointCoordinates(self.model).independent
        self.joint_indices = np.asarray([x for x in self.independent if x not in (0, 1, 2)])
        self.state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.stats = {}

    def refresh(self, data):
        mujoco.mj_fwdPosition(self.model, data)
        mujoco.mj_fwdVelocity(self.model, data)

    def target_state(self):
        q, v, _ = self.reference.sample(self.phase, self.rate)
        self.target.qpos[:] = q
        self.target.qvel[:] = v
        self.refresh(self.target)
        return q, v

    def observe(self):
        raw = physical_state(self.model, self.data, self.key_ids)
        return np.r_[normalize(raw, self.mean, self.var), self.cmd].astype(np.float32)

    def critic_observe(self, observation):
        q, v = self.target_state()
        # Privileged target/phase belongs to the critic only, never actor input.
        target = np.r_[np.delete(q, [0, 2])/2., np.clip(v/10., -5., 5.),
                       self.phase/self.reference.duration, (self.reference.duration-self.phase)/self.rate]
        return np.r_[observation, target].astype(np.float32)

    def reset(self, clip, rate, phase=0.):
        self.reference = self.references[clip]
        if not 0 <= phase < self.reference.duration or not .9 <= rate <= 1.1:
            raise ValueError('Reset outside declared curriculum')
        self.rate = float(rate)
        self.phase = self.initial_phase = float(phase)
        self.cmd = rate_command(self.reference.item['skill'], self.reference.velocity*rate, rate)
        mujoco.mj_resetData(self.model, self.data)
        q, v, _ = self.reference.sample(phase, rate)
        self.data.qpos[:] = q
        self.data.qvel[:] = v
        self.data.act[:] = .15
        self.refresh(self.data)
        self.monitor = FallMonitor(SimpleNamespace(model=self.model, data=self.data, pelvis_id=self.pelvis_id))
        self.monitor.sample()
        self.stats = {'clip': clip, 'rate': self.rate, 'initial_phase': phase, 'steps': 0,
                      'actor_reference_queries': 0, 'step_pose_writes': 0, 'root_assistance': 0}
        self.last_terms = {}
        return self.observe()

    def snapshot(self):
        result = np.empty(mujoco.mj_stateSize(self.model, self.state_spec))
        mujoco.mj_getState(self.model, self.data, result, self.state_spec)
        return result

    def step(self, muscle_action, fall_tail=False):
        action = np.asarray(muscle_action)
        if action.shape != (700,) or not np.isfinite(action).all():
            raise ValueError('Invalid muscle action')
        before = self.snapshot()
        warning = self.data.warning.number.copy()
        old_time = float(self.data.time)
        self.data.ctrl[:] = 1./(1.+np.exp(-5.*(np.clip(action, -1., 1.)-.5)))
        mujoco.mj_step(self.model, self.data, nstep=10)
        valid = (abs(self.data.time-old_time-.02) < 1e-8 and np.isfinite(self.data.qpos).all()
                 and np.isfinite(self.data.qvel).all() and np.max(np.abs(self.data.qvel)) < 500)
        if not valid or np.any(self.data.warning.number > warning):
            bad = self.snapshot()
            differences = self.data.warning.number.copy()-warning
            mujoco.mj_setState(self.model, self.data, before, self.state_spec)
            self.refresh(self.data)
            raise InvalidPhysics(before, bad, differences)
        self.refresh(self.data)
        self.phase = min(self.reference.duration, self.initial_phase+self.data.time*self.rate)
        self.monitor.sample()
        self.stats['steps'] += 1
        q, v = self.target_state()
        relative = self.data.xpos[self.marker_ids]-self.data.xpos[self.pelvis_id]
        target = self.target.xpos[self.marker_ids]-self.target.xpos[self.pelvis_id]
        marker_mse = float(np.mean(np.sum((relative-target)**2, axis=1)))
        pose_mse = float(np.mean((self.data.qpos[self.joint_indices]-q[self.joint_indices])**2))
        vel_mse = float(np.mean((self.data.qvel[self.joint_indices]-v[self.joint_indices])**2))
        root_mse = float(np.sum((self.data.qvel[:3]-v[:3])**2))
        height_error = float(self.data.xpos[self.pelvis_id, 2]-self.target.xpos[self.pelvis_id, 2])
        self.last_terms = dict(marker_rms_m=np.sqrt(marker_mse), pose_mse=pose_mse, velocity_mse=vel_mse,
                               root_velocity_mse=root_mse, height_error_m=height_error)
        reward = (.3*np.exp(-2*pose_mse)+.15*np.exp(-.1*vel_mse)+.25*np.exp(-40*marker_mse)
                  +.15*np.exp(-2*root_mse)+.15*np.exp(-20*height_error**2)
                  -.005*np.mean(self.data.ctrl**2))
        collapsed = self.data.xpos[self.pelvis_id, 2] < .4
        terminated = bool(self.monitor.first is not None or collapsed)
        # A finite clip ending is a task terminal, not an infinite walking horizon.
        finished = self.phase >= self.reference.duration-1e-9
        if terminated:
            reward -= 2.
        return self.observe(), float(reward), terminated, bool(finished)


class InvalidPhysics(RuntimeError):
    def __init__(self, before, after, warnings):
        super().__init__('Numerical divergence, reset, excessive velocity or native solver warning')
        self.before, self.after, self.warnings = before, after, warnings
