"""Full-body straight-walk recovery task with physical termination and soft style.

The first task keeps the existing cyclic reference and a fixed world-X 1 m/s
command. Arbitrary heading/speed commands and visual input are not implemented.
"""
import json
from pathlib import Path
import mujoco
import numpy as np

from human_fly.balance import sample_balance, stable
from human_fly.disturbances import Disturbances, FallMonitor
from human_fly.observations import CycleFrame
from human_fly.stage0 import load_components


class NumericalDynamicsError(RuntimeError):
    """A rejected simulator reset or non-finite transition."""


def episode_disturbances(config, seed, calm_probability=0.):
    if not np.isfinite(calm_probability) or not 0 <= calm_probability <= 1:
        raise ValueError('Calm probability must be between zero and one')
    return {} if np.random.default_rng(int(seed)+90731).random()<calm_probability else config


def physical_reward(state, control, previous_control, pose_mae, fallen):
    xy = np.asarray(state['com_velocity_world'])[:2]
    velocity_error = np.linalg.norm(xy-[1.,0.])
    terms = {
        'alive':.2 if not fallen else -10.,
        'velocity':.8*float(np.exp(-4.*velocity_error**2)),
        'upright':.3*float(np.clip(state['upright_cosine'],0.,1.)),
        'height':.2*float(np.clip((state['pelvis_height']-.5)/.4,0.,1.)),
        'soft_pose':.05*float(np.exp(-(pose_mae/.3)**2)),
        'effort':-.02*float(np.mean(np.square(control))),
        'action_rate':-.02*float(np.mean(np.square(control-previous_control))),
        'angular_speed':-.01*float(min(25.,np.sum(np.square(state['pelvis_angular_velocity_world'])))),
    }
    return float(sum(terms.values())), terms


def numerical_failure_result(last_observation, info, detail):
    """Explicit absorbing failure; never expose the simulator's reset/invalid state."""
    if not np.isfinite(last_observation).all():
        raise ValueError('A numerical-failure terminal requires a finite last valid observation')
    penalty = -20.
    info = {**info,'invalid_transition':detail,'termination_kind':'numerical_failure',
            'physical_fall':None,'stable':False,'reward_terms':{'numerical_failure':penalty},
            'episode_return':info['episode_return']+penalty}
    return np.asarray(last_observation).copy(),penalty,True,False,info


class RecoveryEnv:
    def __init__(self, disturbances, horizon=6., fault_dir=None, invalid_mode='abort', speed_limit=None, calm_probability=0., biomechanical=False, actor_balance_version=None):
        if not 0.1 <= horizon <= 30:
            raise ValueError('Recovery horizon must be 0.1–30 seconds')
        self.env, self.normalizer, _, self.config = load_components('zero',False,30,'full')
        self.base = self.env.unwrapped
        self.biomechanical = biomechanical
        from human_fly.sensory import validate_balance_version
        self.actor_balance_version = validate_balance_version(actor_balance_version)
        from human_fly.sensory import uses_impact_cue
        from human_fly.impact import ImpactTrace
        self.impact=ImpactTrace() if uses_impact_cue(self.actor_balance_version) else None
        self.aligned_sampler = None
        if biomechanical or actor_balance_version:
            from human_fly.measurements import AlignedBalanceSampler
            self.aligned_sampler = AlignedBalanceSampler(self.base)
        from human_fly.sensory import MECHANICAL_READOUT_VERSION
        self.foot_sampler=None
        if actor_balance_version==MECHANICAL_READOUT_VERSION:
            from human_fly.foot_feedback import FootFeedbackSampler
            self.foot_sampler=FootFeedbackSampler(self.base.model)
        self.disturbance_config = disturbances
        episode_disturbances(disturbances,0,calm_probability)  # Validate before stepping.
        self.calm_probability = calm_probability
        self.horizon = horizon
        if invalid_mode not in ('abort','terminal'):
            raise ValueError('Unknown numerical-failure handling mode')
        self.invalid_mode = invalid_mode
        self.fault_dir = Path(fault_dir) if fault_dir is not None else None
        if speed_limit is not None and (not np.isfinite(speed_limit) or speed_limit<=0):
            raise ValueError('Numerical speed envelope must be positive and finite')
        self.speed_limit = speed_limit
        self.frame = CycleFrame(self.base,1)
        self.observation_size = self.env.observation_space.shape[0]
        if actor_balance_version:
            from human_fly.sensory import actor_feature_size
            self.observation_size += actor_feature_size(actor_balance_version)
        self.action_size = self.env.action_space.shape[0]
        self.expected_norm_count = float(self.normalizer.obs_rms.count)

    def normalize(self, observation):
        observation,_,_ = self.frame.transform(observation,self.base)
        normalized = self.normalizer.normalize_obs(observation).astype(np.float32)
        from human_fly.sensory import append_balance_observation
        mechanical=None
        if self.foot_sampler:
            from human_fly.foot_feedback import mechanical_features
            foot=self.foot_sampler.physical(self.aligned_sampler.data,expected_time=self.last_aligned_balance['time'])
            mechanical=mechanical_features(self.last_aligned_balance,foot)
        return append_balance_observation(normalized,getattr(self,'last_aligned_balance',None),self.actor_balance_version,
            impact_gate=self.impact.value if self.impact else None,mechanical_feedback=mechanical)

    def reset(self, seed):
        observation,_ = self.env.reset(seed=seed)
        if self.impact:self.impact.reset()
        # Environment reset already resets the MuJoCo state; force channel is explicit.
        self.base.data.xfrc_applied[:] = 0
        self.disturbance = Disturbances(self.base,episode_disturbances(self.disturbance_config,seed,self.calm_probability),seed)
        self.pulse_counts=np.zeros(len(self.disturbance.pulses),dtype=int)
        self.pulse_impulses=np.zeros((len(self.disturbance.pulses),3))
        self.fall = FallMonitor(self.base)
        self.previous_control = self.base.data.ctrl.copy()
        self.tracking_failure = None
        self.seed = seed
        self.episode_return = 0.
        self.step_count = 0
        self.needs_reset = False
        self.last_balance = sample_balance(self.base)
        if self.aligned_sampler:
            self.last_aligned_balance = self.aligned_sampler.sample()
        self.last_observation = self.normalize(observation)
        self.last_pose_mae = 0.
        return self.last_observation.copy()

    def critic_observation(self, observation):
        from human_fly.sensory import uses_impact_cue
        if uses_impact_cue(self.actor_balance_version):
            from human_fly.biomechanics import critic_features
            return np.concatenate([observation[:3601],critic_features(self.last_aligned_balance),
                np.asarray([self.impact.value],dtype=np.float32)])
        if not self.biomechanical or self.actor_balance_version:
            return observation
        from human_fly.biomechanics import critic_features
        return np.concatenate([observation,critic_features(self.last_aligned_balance)])

    def pulse_evidence(self):
        return [{'index':i,'valid_intervals':int(n),'applied_seconds':float(n*self.base.dt),
                 'impulse_world_newton_seconds':self.pulse_impulses[i].tolist()}
                for i,n in enumerate(self.pulse_counts) if n]

    def step(self, raw_action):
        if self.needs_reset:
            raise RuntimeError('Reset the recovery environment after a numerical-failure terminal')
        if np.asarray(raw_action).shape != (self.action_size,) or not np.isfinite(raw_action).all():
            raise ValueError('Invalid raw policy action')
        action = np.clip(raw_action,-1.,1.).astype(np.float32)
        forces,points,wrenches = self.disturbance.apply()
        reference = self.base.qpos_ref.copy()
        previous_time = float(self.base.data.time)
        state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        before = None
        if self.fault_dir is not None:
            before = np.empty(mujoco.mj_stateSize(self.base.model,state_spec))
            mujoco.mj_getState(self.base.model,self.base.data,before,state_spec)
            before_qvel = self.base.data.qvel.copy()
            before_qacc = self.base.data.qacc.copy()
        observation,original_reward,original_terminated,original_truncated,_ = self.env.step(action)
        clock_invalid=abs(self.base.data.time-previous_time-self.base.dt)>1e-9
        nonfinite=not np.isfinite(observation).all() or not np.isfinite(original_reward)
        excessive_speed=self.speed_limit is not None and np.abs(self.base.data.qvel).max()>self.speed_limit
        if clock_invalid or nonfinite or excessive_speed:
            detail = {'seed':self.seed,'last_valid_time':previous_time,
                      'expected_next_time':previous_time+self.base.dt,
                      'observed_simulator_time':float(self.base.data.time),
                      'valid_physical_steps':self.step_count,
                      'control_dt':self.base.dt,'physics_dt':self.base.model.opt.timestep,
                      'state_spec':int(state_spec),
                      'reason':'clock_reset' if clock_invalid else 'nonfinite' if nonfinite else 'generalized_speed_envelope',
                      'generalized_speed_limit':self.speed_limit,
                      'maximum_absolute_qvel_after':float(np.abs(self.base.data.qvel).max()),
                      'handling':self.invalid_mode,
                      'scope':'Rejected physical transition; optional explicitly synthetic absorbing failure terminal'}
            if before is not None:
                self.fault_dir.mkdir(parents=True,exist_ok=True)
                prefix=self.fault_dir/f'seed-{self.seed}-step-{self.step_count}'
                np.savez_compressed(prefix.with_suffix('.npz'),integration_state_before=before,
                                    action=action,excitation=self.env.action(action),
                                    last_valid_observation=self.last_observation,
                                    qvel_before=before_qvel,qacc_before=before_qacc)
                detail.update(state_file=str(prefix.with_suffix('.npz')),
                              maximum_absolute_qvel_before=float(np.abs(before_qvel).max()),
                              maximum_absolute_qacc_before=float(np.abs(before_qacc).max()))
                prefix.with_suffix('.json').write_text(json.dumps(detail,indent=2)+'\n')
            self.needs_reset = True
            if self.invalid_mode=='terminal':
                info={'time':previous_time,'balance':self.last_balance,'pose_mae':self.last_pose_mae,
                      'original_tracking_failure':self.tracking_failure,'seed':self.seed,
                      'steps':self.step_count,'attempted_steps':self.step_count+1,
                      'clipped_fraction':float(np.mean(action!=raw_action)),
                      'episode_return':self.episode_return,'disturbances':self.disturbance.metadata()}
                info['applied_pulses']=self.pulse_evidence()
                return numerical_failure_result(self.last_observation,info,detail)
            raise NumericalDynamicsError('Invalid dynamics: refusing a simulator reset/non-finite training transition')
        if self.impact:self.impact.advance(self.base.data.xfrc_applied[:,:3],self.base.dt)
        if np.any(forces[1]):
            index=self.disturbance.active_index if self.disturbance.multiple else 0
            self.pulse_counts[index]+=1
            self.pulse_impulses[index]+=forces[1]*self.base.dt
        pose_mae = float(np.abs(self.base.data.qpos[3:]-reference[3:]).mean())
        if pose_mae > self.base.qpos_diff_th and self.tracking_failure is None:
            self.tracking_failure = float(self.base.data.time)
        self.fall.sample()
        state = sample_balance(self.base)
        terminated = self.fall.first is not None
        truncated = bool(self.base.data.time >= self.horizon-1e-9 or original_truncated)
        control = self.base.data.ctrl.copy()
        reward,terms = physical_reward(state,control,self.previous_control,pose_mae,terminated)
        if self.aligned_sampler:
            self.last_aligned_balance = self.aligned_sampler.sample()
        if self.biomechanical:
            from human_fly.biomechanics import centroidal_reward
            reward,terms = centroidal_reward(self.last_aligned_balance,control,self.previous_control,pose_mae,terminated)
        self.previous_control = control
        self.episode_return += reward
        self.step_count += 1
        if float(self.normalizer.obs_rms.count) != self.expected_norm_count:
            raise AssertionError('Teacher observation normalization changed')
        info = {'time':float(self.base.data.time),'balance':state,'reward_terms':terms,
                'pose_mae':pose_mae,'original_tracking_failure':self.tracking_failure,
                'physical_fall':self.fall.first,'clipped_fraction':float(np.mean(action!=raw_action)),
                'stable':stable(state),'seed':self.seed,'steps':self.step_count,
                'episode_return':self.episode_return,'disturbances':self.disturbance.metadata(),
                'applied_pulses':self.pulse_evidence(),
                'invalid_transition':None,'termination_kind':'physical_fall' if terminated else 'time_limit' if truncated else None}
        self.last_observation = self.normalize(observation)
        self.last_balance = state
        self.last_pose_mae = pose_mae
        return self.last_observation.copy(),reward,terminated,truncated,info

    def close(self):
        self.normalizer.close()
