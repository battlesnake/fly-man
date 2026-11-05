"""Fixed supervised fit of admitted teaching trajectories through the fly graph."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import time
import numpy as np
import torch
from human_fly.behavior_anchor import actor_parameters
from human_fly.imitation import checkpoint_policy
from human_fly.ppo import atomic_save
from human_fly.stage0 import sha256
from scripts.prepare_planner_distillation import OUTPUT as DATA

ALGORITHM='supervised_planned_stability_readout'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,choices=(10,20,4096),required=True)
    p.add_argument('--resume',type=Path);args=p.parse_args()
    assert os.environ.get('HUMAN_FLY_DEVICE')=='cpu' and torch.version.cuda is None
    torch.set_num_threads(2);torch.manual_seed(2711034);rng=torch.Generator().manual_seed(2711035)
    data_manifest=json.loads((DATA/'manifest.json').read_text());assert data_manifest['passed'] and data_manifest['admission']['passed']
    assert sha256(DATA/'dataset.npz')==data_manifest['dataset_sha256']
    for path,digest in data_manifest['sources'].items():assert sha256(Path(path))==digest
    initializer=Path('artifacts/verification/stability-actor-20261103/initializer.pt')
    assert sha256(initializer)=='c666d941117e0392bc22216900f81b82dd0a70694be67fb34ab3e06bedfc5d43'
    if args.steps>20:assert json.loads(Path('artifacts/verification/planner-distillation-20261103/report.json').read_text())['passed']
    retained=json.loads(Path('configs/retained-controller.json').read_text())
    for rejected in retained['rejected_branches']:
        assert str(args.output.parent)!=rejected and (not args.resume or rejected not in str(args.resume))
    original=torch.load(initializer,map_location='cpu',weights_only=True)
    resumed=torch.load(args.resume,map_location='cpu',weights_only=True) if args.resume else None
    if args.resume and (args.resume.parent/'failure.json').exists():raise ValueError('Cannot resume a failed fit')
    policy=checkpoint_policy(resumed or original,backend='compiled');assert policy.config==original['config']
    parameters=actor_parameters(policy,'stability_decoder');assert sum(v.numel() for v in parameters)==70656
    optimizer=torch.optim.Adam(parameters,lr=1e-5)
    configuration={'seed':2711034,'sampling_seed':2711035,'learning_rate':1e-5,'gradient_clip':1.,
        'batch_per_source':16,'command_error_scale':.05,'case_balanced':True,
        'dataset_sha256':data_manifest['dataset_sha256'],'actor_version':'graph-stability-readout-v1',
        'graph_execution':'full compiled graph at every update; no feature cache'}
    sets={};case_indices={}
    with np.load(DATA/'dataset.npz') as archive:
        for family in ('intervention','coast','calm','prior'):
            sets[family]=(torch.from_numpy(archive[family+'_observations'].copy()),torch.from_numpy(archive[family+'_commands'].copy()))
            ids=archive[family+'_case'];case_indices[family]={int(i):torch.from_numpy(np.flatnonzero(ids==i)) for i in np.unique(ids)}
    start=0
    if resumed:
        assert resumed['algorithm']==ALGORITHM and resumed['training_configuration']==configuration
        assert resumed['initializer_sha256']==sha256(initializer) and 0<resumed['step']<args.steps
        optimizer.load_state_dict(resumed['optimizer']);rng.set_state(resumed['sampling_rng']);torch.set_rng_state(resumed['torch_rng'])
        for key,state in resumed['optimizer']['state'].items():
            for name,value in state.items():assert torch.equal(optimizer.state_dict()['state'][key][name],value)
        assert torch.equal(rng.get_state(),resumed['sampling_rng']) and torch.equal(torch.get_rng_state(),resumed['torch_rng'])
        start=resumed['step']
    else:assert torch.count_nonzero(policy.stability_decoder.weight)==0
    def verify_frozen():
        for key,value in original['state_dict'].items():
            if key!='stability_decoder.weight':assert torch.equal(policy.state_dict()[key],value),key
    @torch.no_grad()
    def measure():
        result={}
        for family,(x,y) in sets.items():
            error=torch.cat([policy.latent_actions(x[i:i+64])-y[i:i+64] for i in range(0,len(x),64)])
            result[family]={'command_mse':float(error.square().mean()),'max_state_rms':float(error.square().mean(1).sqrt().max())}
        return result
    args.output.mkdir(parents=True,exist_ok=False)
    manifest={'configuration':configuration,'initializer':str(initializer),'initializer_sha256':sha256(initializer),
        'data_manifest_sha256':sha256(DATA/'manifest.json'),'dataset':data_manifest,'steps_requested':args.steps,
        'resume':str(args.resume) if args.resume else None,'device':'cpu','actor_scope':'stability_decoder',
        'scope':'Fit only; learned recovery requires independent native physical gates.'}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    source=args.output/'source';source.mkdir()
    for path in [*Path('human_fly').glob('*.py'),Path(__file__),Path('ops/planner-distillation-20261103.md')]:shutil.copy2(path,source/path.name)
    step=start;started=time.monotonic();initial=policy.stability_decoder.weight.detach().clone();history=[];stopped=False
    def stop(_signal,_frame):
        nonlocal stopped
        stopped=True
    for number in (signal.SIGTERM,signal.SIGINT):signal.signal(number,stop)
    def save():
        verify_frozen();path=args.output/f'checkpoint-{step:06}.pt'
        atomic_save({'kind':'graph','config':policy.config,'state_dict':policy.state_dict(),'graph_sha256':original['graph_sha256'],
            'step':step,'algorithm':ALGORITHM,'parent_imitation_updates':300000,
            'initializer_sha256':sha256(initializer),'training_configuration':configuration,
            'optimizer':optimizer.state_dict(),'sampling_rng':rng.get_state(),'torch_rng':torch.get_rng_state()},path)
        return path
    try:
        with (args.output/'history.jsonl').open('x') as log:
            def report():
                verify_frozen();row={'step':step,'elapsed_seconds':time.monotonic()-started,'errors':measure(),
                    'adaptive_weight_norm':float(policy.stability_decoder.weight.detach().norm())}
                history.append(row);log.write(json.dumps(row)+'\n');log.flush();print(json.dumps(row),flush=True);save()
            report()
            while step<args.steps:
                if stopped or time.time()>float(os.environ['HUMAN_FLY_JOB_DEADLINE_EPOCH'])-30.:break
                xs=[];ys=[]
                for family,(x,y) in sets.items():
                    if family in ('intervention','coast'):
                        choices=sorted(case_indices[family]);selected=torch.randint(len(choices),(16,),generator=rng)
                        indices=torch.stack([case_indices[family][choices[int(c)]][torch.randint(len(case_indices[family][choices[int(c)]]),(1,),generator=rng)[0]] for c in selected])
                    else:indices=torch.randint(len(x),(16,),generator=rng)
                    xs.append(x[indices]);ys.append(y[indices])
                optimizer.zero_grad(set_to_none=True)
                loss=((policy.latent_actions(torch.cat(xs))-torch.cat(ys))/.05).square().mean()
                assert torch.isfinite(loss);loss.backward()
                assert torch.isfinite(torch.nn.utils.clip_grad_norm_(parameters,1.));optimizer.step();step+=1
                if step%512==0 or step==args.steps:report()
            final=save()
        restored=checkpoint_policy(torch.load(final,map_location='cpu',weights_only=True),backend='compiled')
        for key,value in policy.state_dict().items():assert torch.equal(value,restored.state_dict()[key])
        with torch.no_grad():
            for x,_ in sets.values():
                for n in (1,4,16,64):torch.testing.assert_close(policy(x[:n]),restored(x[:n]),rtol=0,atol=0)
        change=float((policy.stability_decoder.weight.detach()-initial).abs().max())
        if step>start:assert change>0
        result={'steps':step,'updates_this_segment':step-start,'completed_endpoint':step==args.steps,'checkpoint':str(final),
            'stop_reason':'completed' if step==args.steps else 'signal' if stopped else 'deadline',
            'checkpoint_sha256':sha256(final),'algorithm':ALGORITHM,'frozen_parameters_exact':True,
            'checkpoint_reload_actions_exact':True,'checkpoint_reload_active_balance_actions_exact':True,
            'adaptive_parameter_max_change_this_segment':change,'resume_optimizer_and_rng_exact':True if resumed else None,
            'elapsed_seconds':time.monotonic()-started,'scope':manifest['scope']}
        (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    except BaseException as error:
        (args.output/'failure.json').write_text(json.dumps({'last_completed_update':step,'error':repr(error),'scope':'Do not resume failed fit; existing checkpoints are evidence only.'},indent=2)+'\n')
        raise


if __name__=='__main__':main()
