"""Qualify explicit training collapse without changing native evaluation."""
import gc
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import numpy as np
import torch
from human_fly.imitation import checkpoint_policy
from human_fly.measurements import AlignedBalanceSampler
from human_fly.ppo import advantages
from human_fly.sensory import IMPACT_READOUT_VERSION
from human_fly.stage0 import sha256
from human_fly.training_collapse import training_collapse,TRAINING_COLLAPSE_VERSION
from human_fly.warp_recovery import WarpRecovery
from human_fly.warp_pacing import advance


def main():
    root=Path('artifacts/verification/training-collapse-v2-20261102')
    root.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    with (root/'tests.log').open('x') as log:
        subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],stdout=log,stderr=subprocess.STDOUT,check=True)
    pin=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    assert sha256(Path(pin['checkpoint']))==pin['checkpoint_sha256']
    actor=checkpoint_policy(torch.load(pin['checkpoint'],map_location='cpu',weights_only=True),backend='compiled')
    histories=[];checks=[]
    for enabled in (False,True):
        env=WarpRecovery('artifacts/verification/warp-vector-bank-20261102',4,4.,3010,root/('faults-'+str(enabled)),early_collapse=enabled)
        try:
            # Use four known reset phases, no loads, and deterministic graph commands.
            from human_fly.disturbances import Disturbances
            for i in range(4):
                env.host.records[i]['disturbance']={}
                env.host.disturbances[i]=Disturbances(env.base,{},env.host.records[i]['seed'])
            history=[]
            for _ in range(100):
                with torch.no_grad():action=actor(torch.from_numpy(env.actor_observations(IMPACT_READOUT_VERSION))).numpy()
                _,_,terminal,truncated,_=env.step(action)
                assert not terminal.any() and not truncated.any()
                for state in env.states:
                    before=json.dumps(state,sort_keys=True)
                    assert training_collapse(state) is None
                    assert json.dumps(state,sort_keys=True)==before
                history.append(np.concatenate([env.values[k].reshape(4,-1) for k in ('qpos','qvel','act')],axis=1))
            histories.append(np.asarray(history))
            if enabled:
                # Independent CUDA runs need not be bitwise deterministic.
                # Compare rule decisions on the same immutable sampled states;
                # retain repeat-run divergence as a diagnostic, not a pass gate.
                repeat_difference=float(np.max(np.abs(histories[0]-histories[1])))
                np.savez_compressed(root/'independent-live-trajectories.npz',disabled=histories[0],enabled=histories[1])
                # Reconstruct aligned measurements at both saved finite pre-fault states.
                pre_fault=[]
                for folder in sorted(Path('artifacts/recovery/readout-correlated-20261102/training/faults').glob('event-*')):
                    ctx=json.loads((folder/'failure-context.json').read_text())
                    with np.load(folder/'pre-invalid-state.npz') as z:
                        for world in map(int,ctx['world_failures']):
                            for name in ('qpos','qvel','act','xpos','xipos','ximat','cvel','subtree_com'):
                                getattr(env.base.data,name)[:]=z[name][world].reshape(getattr(env.base.data,name).shape)
                            env.base.data.time=float(z['time'][world])
                            state=AlignedBalanceSampler(env.base).sample(include_contacts=False)
                            collapsed=training_collapse(state);assert collapsed is not None
                            pre_fault.append({'event':folder.name,'time':state['time'],**collapsed})
                # Real GPU post-step pose injection tests terminal wiring, not a
                # naturally occurring fall or an exact replay of either fault.
                def injected(*args,**kwargs):
                    advance(*args,**kwargs)
                    with env.pacer.block():
                        qpos=env.wd.qpos.numpy();qvel=env.wd.qvel.numpy()
                        before=(qpos[1:].copy(),qvel[1:].copy(),env.wd.act.numpy()[1:].copy())
                        qpos[0,env.base.model.joint('pelvis_ty').qposadr[0]]=-.65
                        qpos[0,env.base.model.joint('pelvis_list').qposadr[0]]=1.2
                        qvel[0]=0.
                        env.wd.qpos.assign(qpos);env.wd.qvel.assign(qvel)
                        env.mjw.forward(env.wm,env.wd)
                        for actual,expected in zip((env.wd.qpos.numpy()[1:],env.wd.qvel.numpy()[1:],env.wd.act.numpy()[1:]),before):
                            np.testing.assert_array_equal(actual,expected)
                with torch.no_grad():action=actor(torch.from_numpy(env.actor_observations(IMPACT_READOUT_VERSION))).numpy()
                with patch('human_fly.warp_recovery.advance',side_effect=injected):
                    _,reward,terminal,truncated,info=env.step(action)
                assert terminal.tolist()==[True,False,False,False] and not truncated.any()
                assert info[0]['training_collapse'] is not None and info[0]['physical_fall'] is None
                assert info[0]['reward_terms']['alive']==-10.
                assert env.counters()['training_collapses']==1 and env.counters()['physical_falls']==0
                adv,ret=advantages(reward[None],np.zeros((1,4)),np.full((1,4),100.),terminal[None],terminal[None],.995,.98)
                assert ret[0,0]==reward[0] and ret[0,1]>reward[1]
                saved=env.resume_state();before=env.values['qpos'][1:].copy()
                env.reset_done();np.testing.assert_array_equal(env.values['qpos'][1:],before)
                with torch.no_grad():action=actor(torch.from_numpy(env.actor_observations(IMPACT_READOUT_VERSION))).numpy()
                env.step(action);env.reset_done()
                checks.append({'injected_gpu_collapse_terminal':info[0]['training_collapse'],
                    'no_bootstrap':True,'other_world_integrated_states_unchanged_by_injection':True,
                    'isolated_reset_verified':True,'pre_fault_states_classified':pre_fault})
            pacing=env.pacer.report();max_step=max(env.timing['milliseconds'])
        finally:env.close()
        del env;gc.collect()
    env=WarpRecovery('artifacts/verification/warp-vector-bank-20261102',4,4.,3010,root/'resumed-faults',resume=saved,early_collapse=True)
    try:assert env.counters()['training_collapses']==1
    finally:env.close()
    # Exclusion audit on immutable teacher train/label-validation recordings.
    source=Path('artifacts/imitation/impact-corrections-v2-20261102-data/manifest.json')
    rows=[]
    for entry in json.loads(source.read_text())['episodes']:
        path=Path(entry['source_episode'])/'telemetry.json'
        assert sha256(path)==entry['source_telemetry_sha256']
        frames=json.loads(path.read_text());count=sum(training_collapse(row['aligned_balance']) is not None for row in frames)
        rows.append({'path':str(path),'split':entry['split'],'frames':len(frames),'collapse_frames':count})
    assert sum(r['collapse_frames'] for r in rows)==0
    report={'passed':True,'version':TRAINING_COLLAPSE_VERSION,'ordinary_live_gpu_decisions':800,
        'inactive_rule_leaves_sampled_state_and_terminal_decision_unchanged':True,
        'independent_gpu_trajectories_exact':bool(np.array_equal(histories[0],histories[1])),
        'independent_gpu_repeat_max_difference_mixed_units':repeat_difference,
        'checks':checks,'restored_collapse_counter':1,
        'teacher_exclusion_audit':rows,'pacing':pacing,'gpu_step_ms_max':max_step,
        'scope':'Engineering qualification and teacher exclusion audit only; no recovery improvement or exact fault replay.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
