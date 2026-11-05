"""Actual isolated GPU numerical faults, bounded accounting and terminal inputs."""
import gc
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import numpy as np
import torch
from human_fly.imitation import checkpoint_policy
from human_fly.numerical_terminals import NumericalTerminals
from human_fly.sensory import IMPACT_ACTOR_VERSION
from human_fly.warp_recovery import WarpRecovery,measured_world
from human_fly.disturbances import Disturbances


def main():
    root=Path('artifacts/verification/vector-terminals-20261102');root.mkdir(parents=True,exist_ok=False)
    with (root/'tests.log').open('x') as log:
        subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],stdout=log,stderr=subprocess.STDOUT,check=True)
    cpu=json.loads(Path('artifacts/verification/impact-actor-20261102/report.json').read_text())
    torch.set_num_threads(2)
    actor=checkpoint_policy(torch.load(cpu['initializer'],map_location='cpu',weights_only=True),backend='compiled')
    env=WarpRecovery('artifacts/verification/warp-vector-bank-20261102',4,4.8,2961,root/'faults',invalid_dynamics='terminal')
    def action():
        with torch.no_grad():return actor(torch.from_numpy(env.actor_observations(IMPACT_ACTOR_VERSION))).numpy()
    def inject():
        with env.pacer.block():
            qpos=env.wd.qpos.numpy();qpos[0,:]=np.nan;env.wd.qpos.assign(qpos)
    checks=[]
    try:
        for event in range(3):
            # A real current force makes the invalid-interval cue/impulse test nontrivial.
            record=env.host.records[0]
            record['disturbance']={'push':{'location':'right_upper_arm','start_seconds':0.,
                'duration_seconds':.2,'force_world_newtons':[0.,50.,0.]}}
            env.host.disturbances[0]=Disturbances(env.base,record['disturbance'],record['seed'])
            env.step(action());assert env.impacts[0].value>0.
            old_actor=env.actor_observations(IMPACT_ACTOR_VERSION).copy();old_critic=env.critic_input(IMPACT_ACTOR_VERSION).copy()
            old_gate=env.impacts[0].value;old_impulses={k:v['impulse_Ns'].copy() for k,v in env.applied[0].items()}
            inject();measured=[]
            def measure(*args):
                world=args[3];assert world!=0,'Invalid row entered mechanics measurements'
                measured.append(world);return measured_world(*args)
            original_activate=env.host.activate
            def activate(world,values):
                assert np.isfinite(values['qpos'][world]).all(),'Invalid row entered observation construction'
                return original_activate(world,values)
            with patch('human_fly.warp_recovery.measured_world',side_effect=measure),patch.object(env.host,'activate',side_effect=activate):
                _,reward,terminal,truncated,info=env.step(action())
            assert measured==[1,2,3] and terminal[0] and not truncated[0] and reward[0]==-20.
            assert np.isfinite(env.values['qpos'][1:]).all() and not np.isfinite(env.values['qpos'][0]).all()
            np.testing.assert_array_equal(env.actor_observations(IMPACT_ACTOR_VERSION)[0],old_actor[0])
            np.testing.assert_array_equal(env.critic_input(IMPACT_ACTOR_VERSION)[0],old_critic[0])
            assert env.impacts[0].value==old_gate and np.any(info[0]['attempted_force_world_newtons'])
            for key,value in old_impulses.items():np.testing.assert_array_equal(env.applied[0][key]['impulse_Ns'],value)
            assert info[0]['physical_fall'] is None and info[0]['numerical_failure']
            saved=env.resume_state();assert saved['numerical_terminals']==event+1
            restored=NumericalTerminals('terminal',count=saved['numerical_terminals']);assert restored.count==event+1
            before=env.values['qpos'][1:].copy();env.reset_done()
            np.testing.assert_array_equal(env.values['qpos'][1:],before)
            assert env.impacts[0].value==0. and np.isfinite(env.actor_observations(IMPACT_ACTOR_VERSION)).all()
            env.step(action());env.reset_done()
            checks.append({'event':event+1,'exact_held_actor_critic':True,'invalid_row_never_measured':True,
                'isolated_reset_and_next_transition_valid':True,'cue_and_measured_impulse_not_advanced':True})
        inject()
        try:env.step(action())
        except RuntimeError as error:assert '3/3' in str(error)
        else:raise AssertionError('Fourth numerical failure was accepted')
        assert env.numerical.count==3
        assert env.returned_decisions==36 and env.valid_transitions==33
        pacing=env.pacer.report();max_step=max(env.timing['milliseconds'])
        assert len(list((root/'faults').glob('event-*/pre-invalid-state.npz')))==4
    finally:env.close()
    del env;gc.collect()
    # Default mode still fails closed on a real divergent world.
    env=WarpRecovery('artifacts/verification/warp-vector-bank-20261102',4,4.8,2961,root/'default-abort')
    try:
        inject()
        try:env.step(action())
        except RuntimeError as error:assert 'mode=abort' in str(error)
        else:raise AssertionError('Default mode silently accepted a numerical failure')
        assert env.numerical.count==0 and env.returned_decisions==0
    finally:env.close()
    report={'passed':True,'checks':checks,'default_abort_actual_gpu_verified':True,'fourth_fault_aborted':True,
        'returned_control_decisions':36,'valid_physical_transitions':33,'modeled_numerical_terminals':3,
        'pacing':pacing,'gpu_step_ms_max':max_step,
        'scope':'Injected numerical faults only; no simulator fix or recovery improvement.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
