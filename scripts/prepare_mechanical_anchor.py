"""Reuse verified calm recordings to attach real mechanical actor features."""
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import time
import mujoco
import numpy as np
import torch
from human_fly.balance import stable
from human_fly.behavior_anchor import load_behavior_anchor
from human_fly.foot_feedback import FootFeedbackSampler,mechanical_features
from human_fly.imitation import Student
from human_fly.ppo import command_anchor_targets
from human_fly.runtime import ZONE
from human_fly.sensory import MECHANICAL_READOUT_VERSION
from human_fly.stage0 import load_components,sha256,source_manifest


def get_state(model,data):
    kind=mujoco.mjtState.mjSTATE_INTEGRATION
    x=np.empty(mujoco.mj_stateSize(model,kind));mujoco.mj_getState(model,data,x,kind)
    return x


def main():
    assert os.environ.get('HUMAN_FLY_DEVICE')=='cpu' and torch.version.cuda is None
    torch.set_num_threads(2);started=time.monotonic()
    root=Path('artifacts/verification/mechanical-anchor-20261104');root.mkdir(exist_ok=False)
    shutil.copy2(__file__,root/'source.py');shutil.copy2('ops/mechanical-anchor-20261104.md',root/'spec.md')
    qualification=Path('artifacts/verification/mechanical-actor-20261104/report.json')
    actor=json.loads(qualification.read_text());assert actor['passed']
    initializer=Path(actor['initializer']);assert sha256(initializer)==actor['initializer_sha256']
    source=Path('artifacts/fullbody/balance-actor-behavior-20261102/behavior-anchor.npz')
    old_x,old_y,metadata=load_behavior_anchor(source,3636,700)
    assert len(old_x)==4006 and len(metadata['episodes'])==16
    env=norm=None;offset=0;xs=[];ys=[];provenance=[];row_indices=[]
    try:
        env,norm,_,_=load_components('zero',False,30,'full');m=env.unwrapped.model
        before_live=get_state(m,env.unwrapped.data);d=mujoco.MjData(m);sampler=FootFeedbackSampler(m)
        for episode in metadata['episodes']:
            p=Path(episode['trace']);assert sha256(p)==episode['sha256']
            rows=json.loads((p.parent/'telemetry.json').read_text())
            metrics=json.loads((p.parent/'metrics.json').read_text());assert 600<=metrics['seed']<=615
            fall=metrics['physical_fall']['time'] if metrics['physical_fall'] else float('inf')
            inputs=[]
            with np.load(p) as trace:
                assert np.count_nonzero(trace['external_wrench'])==0
                indices=[i for i,t in enumerate(trace['observation_time']) if i%3==0 and t<fall-.5 and stable(rows[i]['balance'])]
                assert len(indices)==episode['rows']
                np.testing.assert_array_equal(trace['policy_observation'][indices],old_x[offset:offset+len(indices)].numpy())
                np.testing.assert_array_equal(trace['policy_action'][indices],old_y[offset:offset+len(indices)].numpy())
                for i in indices:
                    state=rows[i]['aligned_balance'];t=trace['observation_time'][i]
                    assert abs(state['time']-t)<1e-12
                    mujoco.mj_setState(m,d,trace['integration_state'][i],mujoco.mjtState.mjSTATE_INTEGRATION)
                    mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d);mujoco.mj_comVel(m,d)
                    before=get_state(m,d)
                    foot=sampler.physical(d,expected_time=t);features=mechanical_features(state,foot)
                    np.testing.assert_array_equal(before,get_state(m,d))
                    inputs.append(np.concatenate([trace['policy_observation'][i,:3601],np.zeros(1,dtype=np.float32),features]))
                xs.append(np.asarray(inputs,dtype=np.float32));ys.append(trace['policy_action'][indices].copy())
            provenance.append({**episode,'telemetry_sha256':sha256(p.parent/'telemetry.json'),'source_row_indices':indices})
            row_indices.extend([[episode['seed'],i] for i in indices]);offset+=len(indices)
            print(json.dumps({'seed':episode['seed'],'rows':len(indices),'total':offset}),flush=True)
        np.testing.assert_array_equal(before_live,get_state(m,env.unwrapped.data));norm.close();norm=None
        x=np.concatenate(xs);y=np.concatenate(ys);assert x.shape==(4006,3645)
        np.testing.assert_array_equal(x[:,:3601],old_x[:,:3601]);np.testing.assert_array_equal(y,old_y)
        assert np.count_nonzero(x[:,3601])==0 and np.count_nonzero(x[:,3602:])>0
        student=Student(initializer,backend='compiled');policy=student.policy;frozen={k:v.clone() for k,v in policy.state_dict().items()}
        target=command_anchor_targets(torch.from_numpy(y),policy.config['muscle_groups']);errors=[]
        with torch.no_grad():
            for i in range(0,len(x),64):errors.append(policy.latent_actions(torch.from_numpy(x[i:i+64]))-target[i:i+64])
        errors=torch.cat(errors);maximum=float(errors.abs().max());assert maximum<1e-5
        assert all(torch.equal(v,policy.state_dict()[k]) for k,v in frozen.items())
        path=root/'behavior-anchor.npz';np.savez_compressed(path,observations=x,actions=y,source_rows=np.asarray(row_indices))
        result={'format':'initializer-behavior-v1','created_at':datetime.now(ZONE).isoformat(),
            'balance_feature_version':MECHANICAL_READOUT_VERSION,'mechanical_feature_version':'foot-centroidal-input-v1',
            'checkpoint':str(initializer),'checkpoint_sha256':sha256(initializer),'data_sha256':sha256(path),
            'rows':len(x),'episodes':provenance,'selection':metadata['selection'],
            'source_archive':str(source),'source_archive_sha256':sha256(source),
            'scope':'Existing calm training states/actions with actual current mechanical measurements; no new dynamics, zero-filled foot features or teacher relabelling.'}
        path.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
        load_behavior_anchor(path,3645,700)
        report={'passed':True,**source_manifest('full'),'initializer_sha256':sha256(initializer),
            'actor_qualification_sha256':sha256(qualification),'archive':str(path),'archive_sha256':sha256(path),
            'rows':len(x),'original_actions_exact':True,'original_observation_prefix_exact':True,'live_environment_unchanged':True,
            'frozen_policy_exact':True,'mean_command_mse':float(errors.square().mean()),'maximum_command_error':maximum,
            'maximum_state_rms':float(errors.square().mean(1).sqrt().max()),'physical_steps':0,'learned_updates':0,
            'elapsed_seconds':time.monotonic()-started,'scope':result['scope']}
        (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k not in ('experiment_source_sha256','files','versions')}),flush=True)
    except BaseException as e:
        (root/'failure.json').write_text(json.dumps({'error':repr(e),'completed_rows':offset})+'\n');raise
    finally:
        if norm is not None:norm.close()


if __name__=='__main__':main()
