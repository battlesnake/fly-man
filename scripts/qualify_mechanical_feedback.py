"""Native saved-state and graph checks for the experimental feedback interface."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import mujoco
import numpy as np
import torch
from human_fly.foot_feedback import FootFeedbackSampler,mechanical_features,fixed_projection,graph_feedback_features
from human_fly.imitation import Student
from human_fly.stage0 import load_components,sha256,source_manifest


def state(model,data):
    kind=mujoco.mjtState.mjSTATE_INTEGRATION
    x=np.empty(mujoco.mj_stateSize(model,kind));mujoco.mj_getState(model,data,x,kind)
    return x


def main():
    assert os.environ.get('HUMAN_FLY_DEVICE')=='cpu' and torch.version.cuda is None
    torch.set_num_threads(2);started=time.monotonic()
    root=Path('artifacts/verification/mechanical-feedback-interface-20261104');root.mkdir(exist_ok=False)
    source=root/'source';source.mkdir()
    for p in (Path(__file__),Path('human_fly/foot_feedback.py'),Path('tests/test_foot_feedback.py'),Path('ops/mechanical-feedback-interface-20261104.md')):shutil.copy2(p,source/p.name)
    env=norm=None
    try:
        with (root/'tests.log').open('x') as log:
            subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_foot_feedback.py','-v'],stdout=log,stderr=subprocess.STDOUT,check=True)
        prior=Path('artifacts/verification/coordinate-authority-20261104')
        audit=json.loads((prior/'report.json').read_text());assert audit['completed']
        env,norm,_,config=load_components('zero',False,30,'full');m=env.unwrapped.model
        live_before=state(m,env.unwrapped.data);private=mujoco.MjData(m);sampler=FootFeedbackSampler(m)
        checks=[]
        for row in audit['rows']:
            if row['variant']!='zero':continue
            p=Path(row['path']);assert sha256(p/'traces.npz')==row['trace_sha256']
            with np.load(p/'traces.npz') as trace:
                for sample in (0,5,10,20):
                    recorded=row['samples'][str(sample)]
                    mujoco.mj_setState(m,private,trace['integration_state'][sample],mujoco.mjtState.mjSTATE_INTEGRATION)
                    mujoco.mj_kinematics(m,private);mujoco.mj_comPos(m,private);mujoco.mj_comVel(m,private)
                    before=state(m,private);actual=sampler.physical(private,expected_time=recorded['time'])
                    expected=[]
                    for side in ('r','l'):
                        foot=recorded['feet'][side]
                        expected.extend([foot['toe_clearance_m'],foot['heel_clearance_m'],foot['toe_velocity_world_mps'][0],foot['toe_velocity_world_mps'][2]])
                    np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=0)
                    np.testing.assert_array_equal(state(m,private),before)
                    encoded=mechanical_features(recorded['aligned_balance'],actual)
                    assert encoded.shape==(43,) and encoded.dtype==np.float32 and np.max(np.abs(encoded))<=5
                    try:sampler.physical(private,expected_time=private.time+.02)
                    except ValueError:pass
                    else:raise AssertionError('Stale timestamp accepted')
                    checks.append({'template':row['template'],'sample':sample,'maximum_physical_error':float(np.max(np.abs(actual-expected))), 'integration_state_unchanged':True})
        assert len(checks)==48
        np.testing.assert_array_equal(live_before,state(m,env.unwrapped.data))
        norm.close();norm=None
        transmission=Path('artifacts/verification/dedicated-feedback-transmission-20261104')
        result=json.loads((transmission/'report.json').read_text());assert result['completed']
        projection=fixed_projection();np.testing.assert_array_equal(projection,np.load(transmission/'fixed-projection.npy'))
        pin=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
        assert sha256(Path(pin['checkpoint']))==pin['checkpoint_sha256']==result['checkpoint_sha256']
        policy=Student(pin['checkpoint'],backend='compiled').policy
        frozen={k:v.clone() for k,v in policy.state_dict().items()}; projection=torch.from_numpy(projection)
        old_root=Path('artifacts/verification/foot-features-20261104-v3')
        old=json.loads((old_root/'report.json').read_text());graph_checks=[]
        with np.load(old_root/'diagnostic-predictions.npz') as targets,torch.no_grad():
            for row in old['recordings']:
                p=Path(row['path']);label=row['label'];assert sha256(p/'traces.npz')==row['trace_sha256']
                assert sha256(p/'telemetry.json')==row['telemetry_sha256']
                telemetry=json.loads((p/'telemetry.json').read_text());i=int(round(targets[label+'_time'][0]/.02))
                features=torch.from_numpy(mechanical_features(telemetry[i]['aligned_balance'],targets[label+'_actual'][0]))[None]
                with np.load(p/'traces.npz') as trace:x=torch.from_numpy(trace['policy_observation'][i:i+1].copy())
                baseline=policy(x).clone()
                handle=policy.encoder.register_forward_hook(lambda module,args,out:features@projection.T)
                try:expected=policy.graph_features(x)
                finally:handle.remove()
                actual=graph_feedback_features(policy,features,projection)
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                torch.testing.assert_close(policy(x),baseline,rtol=0,atol=0)
                assert torch.count_nonzero(graph_feedback_features(policy,features,projection,silence=True))==0
                graph_checks.append({'recording':label,'hook_and_explicit_exact':True,'baseline_exact':True})
        assert all(torch.equal(v,policy.state_dict()[k]) for k,v in frozen.items())
        report={'passed':True,**source_manifest('full'),'native_saved_states':checks,'graph_checks':graph_checks,
            'live_environment_unchanged':True,'frozen_policy_exact':True,'projection_exact':True,
            'physical_steps':0,'learned_updates':0,'elapsed_seconds':time.monotonic()-started,
            'scope':'Experimental sensing/shared-graph computation only. No actor, motor checkpoint, optimizer or recovery qualification.'}
        (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k not in ('native_saved_states','graph_checks','experiment_source_sha256','files','versions')}),flush=True)
    except BaseException as e:
        (root/'failure.json').write_text(json.dumps({'error':repr(e)})+'\n');raise
    finally:
        if norm is not None:norm.close()


if __name__=='__main__':main()
