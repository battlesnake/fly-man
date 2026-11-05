"""Independent native transition, reset and numerical-terminal qualification."""
import gc
import json
from pathlib import Path
import subprocess
import sys
import mujoco
import numpy as np
import torch
from human_fly.disturbances import Disturbances
from human_fly.imitation import checkpoint_policy
from human_fly.native_recovery import NativeRecovery
from human_fly.numerical_terminals import NumericalTerminals
from human_fly.recovery import RecoveryEnv
from human_fly.sensory import IMPACT_READOUT_VERSION


def main():
    root=Path('artifacts/verification/native-collector-20261103');root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    with (root/'tests.log').open('x') as log:
        subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],stdout=log,stderr=subprocess.STDOUT,check=True)
    pin=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    actor=checkpoint_policy(torch.load(pin['checkpoint'],map_location='cpu',weights_only=True),backend='compiled')
    bank='artifacts/verification/warp-vector-bank-20261102'
    env=NativeRecovery(bank,4,1.8,3101,root/'faults',invalid_dynamics='terminal',workers=2)
    refs=[RecoveryEnv({},horizon=1.8,biomechanical=True,actor_balance_version=IMPACT_READOUT_VERSION) for _ in range(4)]
    def reset_ref(i):
        record=env.records[i];reference=refs[i]
        obs=reference.reset(seed=record['phase_seed']);reference.seed=record['seed']
        reference.disturbance=Disturbances(reference.base,record['disturbance'],record['seed'])
        reference.pulse_counts=np.zeros(len(reference.disturbance.pulses),dtype=int)
        reference.pulse_impulses=np.zeros((len(reference.disturbance.pulses),3))
        np.testing.assert_array_equal(obs,env.obs[i])
    def action():
        with torch.no_grad():return actor(torch.from_numpy(env.actor_observations(IMPACT_READOUT_VERSION))).numpy()
    resets=0;pulse_seen=False
    try:
        for i in range(4):reset_ref(i)
        for step in range(200):
            actions=action();obs,rewards,terminal,truncated,infos=env.step(actions)
            for i,reference in enumerate(refs):
                expected,r,t,tr,detail=reference.step(actions[i])
                np.testing.assert_array_equal(obs[i],expected)
                np.testing.assert_array_equal(env.critic_obs[i],reference.critic_observation(expected))
                assert rewards[i]==np.float32(r) and terminal[i]==t and truncated[i]==tr
                for key in ('qpos','qvel','act'):
                    np.testing.assert_array_equal(getattr(env.envs[i].base.data,key),getattr(reference.base.data,key))
                assert infos[i]['time']==detail['time']
                pulse_seen=pulse_seen or bool(infos[i]['applied_pulses'])
            mask=terminal|truncated
            if step==7:mask[1]=True
            resets+=int(mask.sum());env.reset_done(mask)
            for i in np.flatnonzero(mask):reset_ref(int(i))
        assert resets>=8 and pulse_seen
        for ref in refs:ref.close()
        refs=[]
        # Real native steps with a deliberately tiny test-only speed envelope.
        # These finite states exercise held terminal wiring, not natural faults.
        for event in range(3):
            before_obs=env.obs[0].copy();before_critic=env.critic_obs[0].copy();cue=env.envs[0].impact.value
            env.envs[0].speed_limit=.001
            _,reward,terminal,truncated,info=env.step(action())
            assert terminal[0] and not truncated[0] and reward[0]==-20.
            np.testing.assert_array_equal(env.obs[0],before_obs);np.testing.assert_array_equal(env.critic_obs[0],before_critic)
            assert env.envs[0].impact.value==cue and env.numerical.count==event+1
            assert info[0]['numerical_failure']['reason']=='generalized_speed_envelope'
            env.envs[0].speed_limit=1000.;env.reset_done()
        saved=env.resume_state();assert saved['numerical_terminals']==3
        env.envs[0].speed_limit=.001
        try:env.step(action())
        except RuntimeError as error:assert '3/3' in str(error)
        else:raise AssertionError('Fourth numerical terminal accepted')
        env.reset_done(np.ones(4,dtype=bool));env.numerical=NumericalTerminals('abort')
        try:env.step(action())
        except RuntimeError as error:assert 'mode=abort' in str(error)
        else:raise AssertionError('Default abort was bypassed')
    finally:
        for ref in refs:ref.close()
        env.close()
    del env;gc.collect()
    env=NativeRecovery(bank,4,2.,3101,root/'resumed-faults',resume=saved,invalid_dynamics='terminal',early_collapse=True)
    try:
        assert env.numerical.count==3
        # Explicit native pose injection before a real physical interval.
        target=env.envs[0];data=target.base.data;model=target.base.model
        data.qpos[model.joint('pelvis_ty').qposadr[0]]=-.65
        data.qpos[model.joint('pelvis_list').qposadr[0]]=1.2;data.qvel[:]=0.
        mujoco.mj_forward(model,data)
        target.last_aligned_balance=target.aligned_sampler.sample()
        raw,_=target.base._get_obs();target.last_observation=target.normalize(raw)
        env.obs[0]=target.last_observation;env.critic_obs[0]=target.critic_observation(target.last_observation)
        _,_,terminal,_,info=env.step(action())
        assert terminal[0] and info[0]['training_collapse'] is not None and info[0]['physical_fall'] is None
        assert env.training_collapses==1 and env.physical_falls==saved['physical_falls']
        collapse=info[0]['training_collapse'];env.reset_done()
        env.step(action());env.reset_done()
        restored=env.resume_state();assert restored['training_collapses']==1 and restored['numerical_terminals']==3
    finally:env.close()
    report={'passed':True,'independent_native_decisions_verified':800,'exact_actor_critic_states_rewards':True,
        'resets_verified':resets,'applied_pulses_seen':pulse_seen,'held_numerical_terminals_verified':3,
        'fourth_fault_and_default_abort_refused':True,'resume_count_verified':3,'native_injected_collapse':collapse,
        'scope':'Engineering qualification; test-only speed envelope and injected pose are not learned recovery or natural numerical failures.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
