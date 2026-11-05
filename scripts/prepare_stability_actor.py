"""Qualify an always-active graph correction before task-focused native RL."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from human_fly.behavior_anchor import actor_parameters,load_behavior_anchor
from human_fly.imitation import Student,checkpoint_policy,make_policy
from human_fly.stage0 import load_components,record_episode,source_manifest,sha256
from human_fly.sensory import STABILITY_READOUT_VERSION


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    root=Path('artifacts/verification/stability-actor-20261103');root.mkdir(parents=True,exist_ok=args.resume)
    started=time.monotonic();torch.set_num_threads(2)
    assert json.loads(Path('artifacts/verification/native-ppo-20261103/report.json').read_text())['passed']
    if not args.resume:
        with (root/'tests.log').open('x') as log:
            subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],stdout=log,stderr=subprocess.STDOUT,check=True)
    else:assert (root/'tests.log').read_text().rstrip().endswith('OK') and not (root/'report.json').exists()
    pin=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    retained=json.loads(Path('configs/retained-controller.json').read_text())
    parent=Path(pin['checkpoint']);assert sha256(parent)==pin['checkpoint_sha256']
    saved=torch.load(parent,map_location='cpu',weights_only=True);original=checkpoint_policy(saved,backend='compiled')
    added=make_policy('graph',{**original.config,'balance_feature_version':STABILITY_READOUT_VERSION,
        'input_nodes':original.input_nodes.numpy(),'output_nodes':original.output_nodes.numpy()},backend='compiled')
    result=added.load_state_dict(original.state_dict(),strict=False)
    assert result.missing_keys==['stability_decoder.weight'] and not result.unexpected_keys
    assert torch.count_nonzero(added.stability_decoder.weight)==0
    for name,value in original.state_dict().items():assert torch.equal(value,added.state_dict()[name]),name
    count=sum(p.numel() for p in actor_parameters(added,'stability_decoder'));assert count==70656
    initializer=root/'initializer.pt'
    if args.resume:
        prior=torch.load(initializer,map_location='cpu',weights_only=True)
        assert prior['config']==added.config and prior['parent_sha256']==sha256(parent)
        for name,value in added.state_dict().items():assert torch.equal(value,prior['state_dict'][name])
    else:
        torch.save({'kind':'graph','config':added.config,'state_dict':added.state_dict(),'graph_sha256':saved['graph_sha256'],
            'step':saved['step'],'algorithm':'zero-stability-readout-initializer','parent_checkpoint':str(parent),
            'parent_sha256':sha256(parent),'scope':'Zero always-active graph correction; no learned improvement.'},initializer)
    x,_,_=load_behavior_anchor(Path(retained['behavior_anchor']['path']),3601,700)
    generator=torch.Generator().manual_seed(3021)
    x=torch.cat([x,torch.rand((len(x),1),generator=generator)],1)
    for batch in (1,2,3,4,16,64,128):
        with torch.no_grad():torch.testing.assert_close(added(x[:batch]),original(x[:batch]),rtol=0,atol=0)
    x[:,-1]=0.
    with torch.no_grad():
        added.stability_decoder.weight.normal_(0,.002,generator=generator)
        assert not torch.equal(added(x[:16]),original(x[:16]))
        torch.testing.assert_close(added(x[:16],True),original(x[:16],True),rtol=0,atol=0)
    manifest={**source_manifest('full'),'parent':pin,'initializer':str(initializer),'initializer_sha256':sha256(initializer),
        'actor_version':STABILITY_READOUT_VERSION,'trainable_parameters':count,
        'scope':'Engineering parity only; nonzero weights may intentionally alter calm behavior.'}
    if args.resume:assert json.loads((root/'manifest.json').read_text())==manifest
    else:(root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    del original,added,saved,x
    students={name:Student(path,backend='compiled') for name,path in (('parent',parent),('zero',initializer))}
    env,norm,_,configuration=load_components('zero',False,20,'full')
    jab={'push':{'location':'right_upper_arm','start_seconds':1.4,'duration_seconds':.1,'force_world_newtons':[0.,100.,0.]}}
    back={'push':{'location':'upper_back','start_seconds':1.4,'duration_seconds':.5,'force_world_newtons':[20.,0.,0.]}}
    from human_fly.disturbances import POINTS
    assert all(force['push']['location'] in POINTS for force in (jab,back))
    comparisons=[]
    try:
        for scenario,seed,forces in [('calm',780,{}),('calm',781,{}),('jab',790,jab),('back',791,back)]:
            for branch in ('parent','zero'):
                folder=root/branch/scenario;folder.mkdir(parents=True,exist_ok=True)
                case_manifest={**manifest,'config':configuration,
                    'checkpoint':students[branch].checkpoint,'checkpoint_sha256':sha256(Path(students[branch].checkpoint)),
                    'disturbances':forces,'seeds':[780,781] if scenario=='calm' else [seed]}
                if (folder/'manifest.json').exists():assert json.loads((folder/'manifest.json').read_text())==case_manifest
                else:(folder/'manifest.json').write_text(json.dumps(case_manifest,indent=2)+'\n')
                metrics=folder/f'seed-{seed}'/'metrics.json'
                if args.resume and metrics.exists():m=json.loads(metrics.read_text())
                else:m=record_episode(env,norm,students[branch],'student',seed,folder/f'seed-{seed}',800,0,False,
                    cycle_frame=1,disturbance_config=forces,continue_after_failure=True,aligned_balance=True)
                assert m['invalid_transition'] is None
                print(json.dumps({'branch':branch,'scenario':scenario,'seed':seed,'fall':m['physical_fall']}),flush=True)
            with np.load(root/'parent'/scenario/f'seed-{seed}'/'traces.npz') as a,np.load(root/'zero'/scenario/f'seed-{seed}'/'traces.npz') as b:
                for key in ('qpos','qvel','act','policy_action','state_time','external_wrench','impact_gate','policy_observation'):
                    np.testing.assert_array_equal(a[key],b[key],err_msg=f'{scenario} {seed} {key}')
                comparisons.append({'scenario':scenario,'seed':seed,'decisions':len(b['policy_action']),'exact':True})
    finally:norm.close()
    report={'passed':True,**manifest,'parent_sha256':sha256(parent),'comparisons':comparisons,
        'zero_conversion_actions_exact':True,'new_unforced_actions_possible':True,
        'original_weights_exact':True,'graph_silencing_removes_corrections':True,'elapsed_seconds':time.monotonic()-started}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
