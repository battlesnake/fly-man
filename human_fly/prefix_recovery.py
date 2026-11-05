"""Opt-in native recovery resets; requires an independently qualified prefix bank."""
import json
from pathlib import Path
import time
import mujoco
import numpy as np
import torch
from human_fly.native_recovery import NativeRecovery
from human_fly.recovery_prefix import replay_prefix
from human_fly.sensory import STABILITY_READOUT_VERSION,COORDINATE_READOUT_VERSION
from human_fly.stage0 import sha256,source_manifest


class PrefixRecovery(NativeRecovery):
    """Half ordinary resets, half known recoverable intermediate training states.

    No plan is used in step(); inherited step() receives only the learner's motor
    commands. Prefix transitions never enter returned PPO transitions or rewards.
    This collector must pass separate bookkeeping/optimizer qualification before
    a declared learning endpoint. Existing collectors do not instantiate it.
    """
    def __init__(self,*args,prefix_bank,**kwargs):
        if kwargs.get('actor_version') not in (STABILITY_READOUT_VERSION,COORDINATE_READOUT_VERSION):
            raise ValueError('Prefix curriculum requires the always-active graph actor')
        horizon=kwargs.get('horizon',args[2] if len(args)>2 else 16.)
        if horizon<8.:raise ValueError('Recovery prefixes require at least an eight-second global horizon')
        bank=Path(prefix_bank);prepared=json.loads((bank/'report.json').read_text())
        assert prepared['passed'] and len(prepared['templates'])==12
        assert prepared['files']==source_manifest('full')['files']
        assert sha256(bank/'qualified-states.npz')==prepared['snapshot_sha256']
        self.prefix_bank_sha256=sha256(bank/'report.json')
        self.prefix_templates=prepared['templates']
        with np.load(bank/'qualified-states.npz') as archive:
            self.prefix_snapshots={k:archive[k] for k in archive.files}
        # Loading this fixed initialization policy must not consume PPO's global RNG.
        with torch.random.fork_rng(devices=[]):
            from scripts.local_recovery_search import inputs
            self.prefix_student,self.prefix_basis,pin=inputs()
        assert pin['checkpoint_sha256']==prepared['initializer']['checkpoint_sha256']
        restored=kwargs.get('resume') or {}
        self.prefix_initialization_decisions=restored.get('prefix_initialization_decisions',0)
        self.prefix_resets=restored.get('prefix_resets',0)
        self.prefix_initialization_seconds=restored.get('prefix_initialization_seconds',0.)
        super().__init__(*args,**kwargs)

    def counters(self):
        return {**super().counters(),'prefix_initialization_decisions':self.prefix_initialization_decisions,
            'prefix_resets':self.prefix_resets,'prefix_initialization_seconds':self.prefix_initialization_seconds}

    def reset_world(self,world,index):
        if self.rng.random()>=.5:
            super().reset_world(world,index)
            self.records[world].update(initialization_kind='nominal',policy_start_time=0.,initialization_decisions=0)
            return
        selected=int(self.rng.integers(len(self.prefix_templates)));template=self.prefix_templates[selected]
        seed=self.next_seed;self.next_seed+=1;env=self.envs[world];started=time.monotonic()
        obs,detail=replay_prefix(env,template,self.prefix_student,self.prefix_basis)
        critic=env.critic_observation(obs);key=template['id']
        state=np.empty(mujoco.mj_stateSize(env.base.model,mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(env.base.model,env.base.data,state,mujoco.mjtState.mjSTATE_INTEGRATION)
        for name,value in (('integration_state',state),('actor_observation',obs),
                           ('critic_observation',critic),('previous_control',env.previous_control)):
            np.testing.assert_array_equal(value,self.prefix_snapshots[key+'-'+name])
        self.prefix_initialization_decisions+=detail['initialization_decisions'];self.prefix_resets+=1
        self.prefix_initialization_seconds+=time.monotonic()-started
        past_pulses=env.pulse_evidence()
        # Maintain physical state, cue and previous control. Only learning-return
        # and exposure bookkeeping starts anew at the actor's takeover.
        env.episode_return=0.;env.step_count=0;env.seed=seed
        env.pulse_counts[:]=0;env.pulse_impulses[:]=0
        self.records[world]={'seed':seed,'phase_seed':template['seed'],'template_index':index,
            'prefix_index':selected,'prefix_id':key,'prefix_bank_sha256':self.prefix_bank_sha256,
            'disturbance':template['disturbances'],'initialization_kind':'planned-recovery-prefix',
            'prefix_applied_pulses':past_pulses,**detail,
            'initialization':'Exact qualified native replay for initialization; only learner actions after takeover.'}
        self.obs[world]=obs;self.critic_obs[world]=critic;self.needs_reset[world]=False
