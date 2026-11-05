"""Convert the retained actor and prove zero-initialized native trajectory parity."""
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from human_fly.behavior_anchor import actor_parameters
from human_fly.biomechanics import critic_features
from human_fly.imitation import Student, checkpoint_policy, make_policy
from human_fly.recovery import RecoveryEnv
from human_fly.runtime import ZONE
from human_fly.sensory import BALANCE_ACTOR_VERSION, FEATURE_SIZE
from human_fly.stage0 import load_components, record_episode, sha256, source_manifest


def main():
    root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);started=time.perf_counter()
    retained=json.loads(Path('configs/retained-controller.json').read_text())
    parent=Path(retained['checkpoint']);assert sha256(parent)==retained['checkpoint_sha256']
    saved=torch.load(parent,map_location='cpu',weights_only=True)
    assert saved['kind']=='graph' and saved['config']['observation_dim']==3601
    original=checkpoint_policy(saved,backend='compiled')
    config={**original.config,'observation_dim':3601+FEATURE_SIZE,'balance_feature_version':BALANCE_ACTOR_VERSION}
    added=make_policy('graph',{**config,'input_nodes':original.input_nodes.numpy(),'output_nodes':original.output_nodes.numpy()},backend='compiled')
    missing=added.load_state_dict(original.state_dict(),strict=False)
    assert missing.missing_keys==['balance_encoder.weight'] and not missing.unexpected_keys
    assert torch.count_nonzero(added.balance_encoder.weight)==0
    for name,value in original.state_dict().items():assert torch.equal(value,added.state_dict()[name])
    trainable=actor_parameters(added,'balance_encoder')
    checkpoint=root/'initializer.pt'
    torch.save({'kind':'graph','config':added.config,'state_dict':added.state_dict(),
        'graph_sha256':saved['graph_sha256'],'step':saved['step'],'algorithm':'balance-sensory-initializer',
        'parent_checkpoint':str(parent),'parent_sha256':sha256(parent),
        'scope':'Zero-initialized additional measured sensory input through the unchanged fly graph; not a learned improvement.'},checkpoint)
    initializer_hash=sha256(checkpoint)
    manifest=source_manifest('full');manifest.update(created_at=datetime.now(ZONE).isoformat(),
        parent=retained,converted_checkpoint=str(checkpoint),converted_sha256=initializer_hash,
        balance_feature_version=BALANCE_ACTOR_VERSION,trainable_parameters=sum(p.numel() for p in trainable),
        config=added.config)
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    snapshot=root/'source_snapshot';snapshot.mkdir()
    for p in [*Path('human_fly').glob('*.py'),Path(__file__)]:shutil.copy2(p,snapshot/p.name)
    del original,added,saved
    students={'parent':Student(parent,backend='compiled'),'converted':Student(checkpoint,backend='compiled')}
    env,norm,_,environment_config=load_components('zero',False,30,'full')
    gentle=json.loads(Path('configs/fullbody-sequence-training.json').read_text())
    comparisons=[]
    try:
        for scenario,forces in [('calm',{}),('gentle',gentle)]:
            for branch,student in students.items():
                folder=root/branch/scenario;folder.mkdir(parents=True)
                (folder/'manifest.json').write_text(json.dumps({**source_manifest('full'),'config':environment_config,
                    'checkpoint':student.checkpoint,'checkpoint_sha256':sha256(Path(student.checkpoint)),
                    'disturbances':forces,'seeds':[600,601],'max_steps':800,'scope':'Training-only exact initializer parity'},indent=2)+'\n')
                for seed in (600,601):
                    m=record_episode(env,norm,student,'student',seed,folder/f'seed-{seed}',800,0,False,
                        cycle_frame=1,disturbance_config=forces,continue_after_failure=True)
                    print(json.dumps({'branch':branch,'scenario':scenario,'seed':seed,'seconds':m['simulation_seconds'],
                        'fall':m['physical_fall'],'invalid':m['invalid_transition']}),flush=True)
            for seed in (600,601):
                a,b=[root/branch/scenario/f'seed-{seed}' for branch in ('parent','converted')]
                with np.load(a/'traces.npz') as old,np.load(b/'traces.npz') as new:
                    for key in ('qpos','qvel','act','policy_action','reference_target','state_time'):
                        np.testing.assert_array_equal(old[key],new[key],err_msg=f'{scenario} {seed} {key}')
                    np.testing.assert_array_equal(old['policy_observation'],new['policy_observation'][:,:3601])
                    rows=json.loads((b/'telemetry.json').read_text())
                    features=np.asarray([critic_features(r['aligned_balance']) for r in rows[:-1]])
                    np.testing.assert_array_equal(new['policy_observation'][:,3601:],features)
                    np.testing.assert_allclose(new['observation_time'],[r['time'] for r in rows[:-1]],atol=1e-9,rtol=0)
                    comparisons.append({'scenario':scenario,'seed':seed,'frames':len(old['policy_action']),
                        'native_state_and_actions_bit_identical':True,'preaction_features_verified':True,
                        'parent_trace_sha256':sha256(a/'traces.npz'),'converted_trace_sha256':sha256(b/'traces.npz')})
    finally:norm.close()
    # The learning environment must consume exactly the observation/action sequence
    # used by the recorder, before any training or changed reward can be interpreted.
    learning=RecoveryEnv(gentle,horizon=16.,biomechanical=True,actor_balance_version=BALANCE_ACTOR_VERSION)
    count=0
    try:
        for seed in (600,601):
            with np.load(root/'converted/gentle'/f'seed-{seed}/traces.npz') as recorded:
                obs=learning.reset(seed)
                for i in range(len(recorded['policy_action'])):
                    np.testing.assert_array_equal(obs,recorded['policy_observation'][i])
                    assert learning.critic_observation(obs).shape==(3636,)
                    action,_=students['converted'].predict(obs)
                    np.testing.assert_array_equal(action,recorded['policy_action'][i])
                    obs,_,ended,limited,info=learning.step(action)
                    for key in ('qpos','qvel','act'):
                        np.testing.assert_array_equal(getattr(learning.base.data,key),recorded[key][i+1])
                    count+=1
                    if ended or limited:break
    finally:learning.close()
    report={'checkpoint':str(checkpoint),'checkpoint_sha256':initializer_hash,
        'parent_sha256':sha256(parent),'comparisons':comparisons,'learning_recorder_parity_frames':count,
        'actor_observation_dimension':3636,'critic_observation_dimension':3636,
        'trainable_parameters':manifest['trainable_parameters'],'elapsed_seconds':time.perf_counter()-started,
        'scope':'Zero-initializer native parity only; no optimizer training or recovery improvement claim. Training seeds 600 and 601.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
