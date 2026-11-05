"""Native parity and force-cue qualification before any impact-adapter training."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import torch
from human_fly.behavior_anchor import load_behavior_anchor,actor_parameters
from human_fly.biomechanics import critic_features
from human_fly.imitation import Student,checkpoint_policy,make_policy
from human_fly.impact import IMPACT_CUE_VERSION
from human_fly.recovery import RecoveryEnv
from human_fly.sensory import IMPACT_ACTOR_VERSION,IMPACT_READOUT_VERSION,actor_feature_size
from human_fly.stage0 import load_components,record_episode,source_manifest,sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--readout',action='store_true',help='Qualify the separate graph-output adapter, not the sensory adapter')
    args=parser.parse_args()
    version=IMPACT_READOUT_VERSION if args.readout else IMPACT_ACTOR_VERSION
    extra=actor_feature_size(version);scope='impact_decoder' if args.readout else 'balance_encoder'
    root=Path('artifacts/verification/impact-readout-actor-20261102' if args.readout else 'artifacts/verification/impact-actor-20261102')
    root.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    with (root/'tests.log').open('x') as log:
        subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],stdout=log,stderr=subprocess.STDOUT,check=True)
    torch.set_num_threads(2)
    selected=json.loads(Path('configs/retained-controller.json').read_text())
    parent=Path(selected['checkpoint']);assert sha256(parent)==selected['checkpoint_sha256']
    saved=torch.load(parent,map_location='cpu',weights_only=True);original=checkpoint_policy(saved,backend='compiled')
    config={**original.config,'observation_dim':3601+extra,'balance_feature_version':version}
    added=make_policy('graph',{**config,'input_nodes':original.input_nodes.numpy(),'output_nodes':original.output_nodes.numpy()},backend='compiled')
    result=added.load_state_dict(original.state_dict(),strict=False)
    assert result.missing_keys==[scope+'.weight'] and not result.unexpected_keys
    assert torch.count_nonzero(getattr(added,scope).weight)==0
    for name,value in original.state_dict().items():assert torch.equal(value,added.state_dict()[name]),name
    count=sum(p.numel() for p in actor_parameters(added,scope))
    def save(name,scope):
        path=root/name
        torch.save({'kind':'graph','config':added.config,'state_dict':added.state_dict(),'graph_sha256':saved['graph_sha256'],
            'step':saved['step'],'algorithm':'impact-readout-initializer' if args.readout else 'impact-sensory-initializer','parent_checkpoint':str(parent),
            'parent_sha256':sha256(parent),'external_force_cue_version':IMPACT_CUE_VERSION,'scope':scope},path)
        return path
    initializer=save('initializer.pt','Zero-initialized actual-force-cued '+scope+' through the original graph; no learned improvement.')
    x,_,anchor=load_behavior_anchor(Path(selected['behavior_anchor']['path']),3601,700)
    augmented=torch.cat([x,torch.zeros(len(x),extra)],dim=1)
    # Any new weights must leave zero-cue actions unchanged, for several batch layouts.
    torch.manual_seed(2790)
    with torch.no_grad():getattr(added,scope).weight.normal_(0,.05)
    for batch in (1,2,3,4,16,64):
        with torch.no_grad():torch.testing.assert_close(added(augmented[:batch]),original(x[:batch]),rtol=0,atol=0)
    random_path=save('random-diagnostic.pt','Arbitrary nonzero '+scope+' only to verify unforced identity; never a learning candidate.')
    manifest={**source_manifest('full'),'parent':selected,'initializer':str(initializer),'initializer_sha256':sha256(initializer),
        'external_force_cue_version':IMPACT_CUE_VERSION,'actor_feature_version':version,
        'trainable_parameters':count,'behavior_archive':anchor,'scope':'Native engineering qualification, not recovery improvement.'}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    source=root/'source';source.mkdir()
    spec='ops/gated-readout-hypothesis-20261102.md' if args.readout else 'ops/impact-recovery-20261102.md'
    for path in [*Path('human_fly').glob('*.py'),Path(__file__),Path(spec)]:shutil.copy2(path,source/path.name)
    del original,added,saved,x,augmented
    students={name:Student(path,backend='compiled') for name,path in
        [('parent',parent),('zero',initializer),('random',random_path)]}
    env,norm,_,configuration=load_components('zero',False,20,'full')
    jab={'push':{'location':'right_upper_arm','start_seconds':1.4,'duration_seconds':.1,'force_world_newtons':[0.,100.,0.]}}
    cases=[('calm',780,{}),('calm',781,{}),('jab',790,jab)]
    comparisons=[]
    try:
        for scenario,seed,forces in cases:
            branches=('parent','zero','random') if scenario=='calm' else ('parent','zero')
            for branch in branches:
                folder=root/branch/scenario;folder.mkdir(parents=True,exist_ok=True)
                (folder/'manifest.json').write_text(json.dumps({**manifest,'config':configuration,
                    'checkpoint':students[branch].checkpoint,'checkpoint_sha256':sha256(Path(students[branch].checkpoint)),
                    'disturbances':forces,'seeds':[780,781] if scenario=='calm' else [790]},indent=2)+'\n')
                m=record_episode(env,norm,students[branch],'student',seed,folder/f'seed-{seed}',800,0,False,
                    cycle_frame=1,disturbance_config=forces,continue_after_failure=True,aligned_balance=True)
                print(json.dumps({'branch':branch,'scenario':scenario,'seed':seed,'fall':m['physical_fall'],'invalid':m['invalid_transition']}),flush=True)
            for branch in branches[1:]:
                path=root/branch/scenario/f'seed-{seed}'
                with np.load(root/'parent'/scenario/f'seed-{seed}'/'traces.npz') as old,np.load(path/'traces.npz') as new:
                    for key in ('qpos','qvel','act','policy_action','state_time','external_wrench'):
                        np.testing.assert_array_equal(old[key],new[key],err_msg=f'{branch} {scenario} {key}')
                    np.testing.assert_array_equal(old['policy_observation'],new['policy_observation'][:,:3601])
                    rows=json.loads((path/'telemetry.json').read_text());expected=0.
                    for i,g in enumerate(new['impact_gate']):
                        assert abs(g-expected)<1e-12
                        features=np.asarray([g],dtype=np.float32) if args.readout else critic_features(rows[i]['aligned_balance'])*np.float32(g)
                        np.testing.assert_array_equal(new['policy_observation'][i,3601:],features)
                        expected=max(expected*np.exp(-.02/.5),min(1.,float(np.linalg.norm(new['external_wrench'][i,:,:3],axis=1).max())/50.))
                        if expected<1e-6:expected=0.
                    if scenario=='calm':assert not np.any(new['impact_gate'])
                    else:
                        first=np.flatnonzero(new['impact_gate']>0)[0]
                        assert abs(float(new['observation_time'][first])-1.42)<1e-9
                    comparisons.append({'branch':branch,'scenario':scenario,'seed':seed,'frames':len(new['policy_action']),
                        'physical_states_actions_exact':True,'causal_features_verified':True})
    finally:norm.close()
    learning=RecoveryEnv(jab,horizon=16.,biomechanical=True,actor_balance_version=version)
    frames=0
    try:
        recorded=root/'zero'/'jab'/'seed-790'
        rows=json.loads((recorded/'telemetry.json').read_text())
        with np.load(recorded/'traces.npz') as a:
            obs=learning.reset(790)
            for i in range(len(a['policy_action'])):
                np.testing.assert_array_equal(obs,a['policy_observation'][i])
                np.testing.assert_array_equal(learning.critic_observation(obs)[3601:3636],critic_features(rows[i]['aligned_balance']))
                assert abs(float(learning.critic_observation(obs)[-1])-a['impact_gate'][i])<1e-7
                action,_=students['zero'].predict(obs);np.testing.assert_array_equal(action,a['policy_action'][i])
                obs,_,ended,truncated,_=learning.step(action)
                for key in ('qpos','qvel','act'):np.testing.assert_array_equal(getattr(learning.base.data,key),a[key][i+1])
                frames+=1
                if ended or truncated:break
    finally:learning.close()
    report={'passed':True,'initializer':str(initializer),'initializer_sha256':sha256(initializer),
        'parent_sha256':sha256(parent),'comparisons':comparisons,'learning_recorder_parity_frames':frames,
        'arbitrary_adapter_zero_cue_batch_actions_exact':True,'original_weights_exact':True,
        'trainable_parameters':count,'elapsed_seconds':time.monotonic()-started,'scope':manifest['scope']}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
