"""Native float64 MuJoCo collection with independent threaded environments."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
from human_fly.disturbances import Disturbances
from human_fly.numerical_terminals import NumericalTerminals
from human_fly.recovery import RecoveryEnv
from human_fly.sensory import IMPACT_READOUT_VERSION,READOUT_VERSIONS
from human_fly.stage0 import source_manifest,sha256
from human_fly.training_collapse import training_collapse
from human_fly.warp_recovery import training_disturbances

MEASUREMENT_VERSION='aligned-centroidal-v1'


class NativePacer:
    def report(self):
        return {'enabled':False,'scope':'Native CPU physics and CPU inference; no GPU work or GPU pacing.'}


class NativeRecovery:
    def __init__(self,bank_path,worlds=4,horizon=16.,seed=2711,output=None,resume=None,
                 invalid_dynamics='abort',max_invalid_episodes=3,early_collapse=False,workers=2,
                 actor_version=IMPACT_READOUT_VERSION):
        if worlds!=4 or workers not in (0,2):raise ValueError('Native collector supports four worlds and zero/two workers')
        if not .1<=horizon<=16.:raise ValueError('Invalid native horizon')
        if output is None:raise ValueError('Native collection requires fault provenance')
        if actor_version not in READOUT_VERSIONS:raise ValueError('Unqualified native actor inputs')
        from human_fly.sensory import MECHANICAL_READOUT_VERSION
        if actor_version==MECHANICAL_READOUT_VERSION:
            raise ValueError('Mechanical collector reset/anchor/critic qualification is still pending')
        self.actor_version=actor_version
        self.n=worlds;self.output=Path(output);self.early_collapse=early_collapse
        self.rng=np.random.default_rng(seed);self.next_seed=seed+900000
        restored=resume or {}
        self.numerical=NumericalTerminals(invalid_dynamics,max_invalid_episodes,restored.get('numerical_terminals',0))
        self.returned_decisions=restored.get('returned_decisions',0)
        self.valid_transitions=restored.get('valid_physical_transitions',0)
        self.physical_falls=restored.get('physical_falls',0);self.training_collapses=restored.get('training_collapses',0)
        if resume:self.rng.bit_generator.state=resume['rng'];self.next_seed=resume['next_seed']
        bank=Path(bank_path);self.prepared=json.loads((bank/'report.json').read_text())
        assert self.prepared['passed'] and self.prepared['files']==source_manifest('full')['files']
        assert sha256(bank/'reset-bank.npz')==self.prepared['bank_sha256']
        # Only the declared training seeds are reused; float32 GPU reset arrays
        # are not loaded into native physics.
        self.templates=self.prepared['records'];self.records=[None]*worlds
        self.envs=[];self.pool=None;self.completed=[];self.needs_reset=np.zeros(worlds,dtype=bool)
        self.pacer=NativePacer();self.timing={'milliseconds':[]};self.step_wall_seconds=0.
        try:
            for i in range(worlds):
                self.envs.append(RecoveryEnv({},horizon=horizon,fault_dir=self.output/f'world-{i}',invalid_mode='terminal',
                    speed_limit=1000.,biomechanical=True,actor_balance_version=actor_version))
            if workers:self.pool=ThreadPoolExecutor(max_workers=workers)
            self.obs=np.zeros((worlds,3602),dtype=np.float32)
            self.critic_obs=np.zeros((worlds,3637),dtype=np.float32)
            for world,index in enumerate(self.rng.integers(len(self.templates),size=worlds)):
                self.reset_world(world,int(index))
        except BaseException:self.close();raise

    def counters(self):
        result={'returned_decisions':self.returned_decisions,'valid_physical_transitions':self.valid_transitions,
                'numerical_terminals':self.numerical.count,'physical_falls':self.physical_falls}
        if self.early_collapse:result['training_collapses']=self.training_collapses
        return result

    def resume_state(self):
        return {'rng':self.rng.bit_generator.state,'next_seed':self.next_seed,**self.counters()}

    def reset_world(self,world,index):
        source=self.templates[index];seed=self.next_seed;self.next_seed+=1
        env=self.envs[world];obs=env.reset(seed=int(source['seed']))
        config=training_disturbances(seed)
        env.disturbance=Disturbances(env.base,config,seed)
        env.pulse_counts=np.zeros(len(env.disturbance.pulses),dtype=int)
        env.pulse_impulses=np.zeros((len(env.disturbance.pulses),3))
        env.seed=seed
        self.records[world]={**source,'phase_seed':source['seed'],'seed':seed,'template_index':index,'disturbance':config,
            'initialization':'Native env.reset using phase_seed; no quantized GPU state conversion.'}
        assert float(env.base.init_time)==source['initial_reference_time']
        self.obs[world]=obs;self.critic_obs[world]=env.critic_observation(obs);self.needs_reset[world]=False

    def actor_observations(self,version=None):
        if version!=self.actor_version:raise ValueError('Native vector actor version differs from collector')
        return self.obs.copy()

    def critic_input(self,version=None):
        if version!=self.actor_version:raise ValueError('Native vector critic version differs from collector')
        return self.critic_obs.copy()

    def step(self,action):
        if self.needs_reset.any():raise RuntimeError('Reset ended worlds before stepping')
        if action.shape!=(self.n,700) or not np.isfinite(action).all():raise ValueError('Invalid native batch action')
        started=time.perf_counter()
        if self.pool:
            futures=[self.pool.submit(env.step,action[i]) for i,env in enumerate(self.envs)]
            rows=[future.result() for future in futures]
        else:rows=[env.step(action[i]) for i,env in enumerate(self.envs)]
        self.step_wall_seconds+=time.perf_counter()-started
        failures={}
        for i,(_,_,_,_,info) in enumerate(rows):
            detail=info.get('invalid_transition')
            if detail:
                reason={'generalized_speed_envelope':'excessive_speed','nonfinite':'nonfinite_qpos'}.get(detail['reason'],detail['reason'])
                failures[i]=[reason]
        invalid=self.numerical.accept(failures)
        rewards=[];terminals=[];truncations=[];details=[]
        for i,(obs,reward,terminal,truncated,info) in enumerate(rows):
            env=self.envs[i];collapse=None
            if i in invalid:
                assert reward==-20. and terminal and not truncated
                np.testing.assert_array_equal(obs,self.obs[i])
                env.episode_return=info['episode_return']
                # The native environment holds the last finite aligned state and
                # observations; never rebuild a critic from invalid live data.
            else:
                if self.early_collapse and not terminal:
                    collapse=training_collapse(env.last_aligned_balance)
                    if collapse is not None:
                        delta=-10.-info['reward_terms']['alive']
                        reward+=delta;env.episode_return+=delta;terminal=True
                        info['reward_terms']={**info['reward_terms'],'alive':-10.}
                        self.training_collapses+=1
                self.obs[i]=obs;self.critic_obs[i]=env.critic_observation(obs)
                self.physical_falls+=int(info['physical_fall'] is not None)
            pulses={str(p['index']):{'intervals':p['valid_intervals'],'impulse_Ns':p['impulse_world_newton_seconds']}
                for p in info['applied_pulses']}
            detail={'world':i,'time':info['time'],'steps':info['steps'],'record':self.records[i],
                'reward_terms':info['reward_terms'],'physical_fall':info['physical_fall'],'return':env.episode_return,
                'terminated':bool(terminal),'truncated':bool(truncated),'impact_gate_after_step':env.impact.value,
                'applied_pulses':pulses}
            if i in invalid:detail.update(numerical_failure=info['invalid_transition'],terminal_observation='last finite pre-transition observation')
            if self.early_collapse:detail['training_collapse']=collapse
            if terminal or truncated:self.completed.append(detail)
            rewards.append(reward);terminals.append(terminal);truncations.append(truncated);details.append(detail)
        self.needs_reset=np.asarray(terminals)|np.asarray(truncations)
        self.returned_decisions+=self.n;self.valid_transitions+=self.n-len(invalid)
        return self.obs.copy(),np.asarray(rewards,dtype=np.float32),np.asarray(terminals),np.asarray(truncations),details

    def reset_done(self,mask=None):
        mask=self.needs_reset.copy() if mask is None else np.asarray(mask,dtype=bool)
        if mask.shape!=(self.n,) or np.any(self.needs_reset&~mask):raise ValueError('All ended worlds must reset')
        untouched={i:(self.envs[i].base.data.qpos.copy(),self.envs[i].base.data.qvel.copy(),self.envs[i].base.data.act.copy(),
                      self.obs[i].copy(),self.critic_obs[i].copy()) for i in np.flatnonzero(~mask)}
        for i in np.flatnonzero(mask):self.reset_world(int(i),int(self.rng.integers(len(self.templates))))
        for i,expected in untouched.items():
            env=self.envs[i]
            for actual,old in zip((env.base.data.qpos,env.base.data.qvel,env.base.data.act,self.obs[i],self.critic_obs[i]),expected):
                np.testing.assert_array_equal(actual,old)

    def close(self):
        if self.pool:self.pool.shutdown(wait=True)
        for env in self.envs:env.close()
