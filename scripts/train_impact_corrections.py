"""Fixed-endpoint CPU teacher fit through a qualified force-cued fly interface."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time
import torch
import numpy as np
from human_fly.behavior_anchor import actor_parameters,load_behavior_anchor
from human_fly.imitation import checkpoint_policy
from human_fly.ppo import atomic_save
from human_fly.sensory import IMPACT_ACTOR_VERSION,IMPACT_READOUT_VERSION,actor_feature_size
from human_fly.stage0 import sha256
from scripts.prepare_impact_corrections import OUTPUT as DATA
from scripts.train_balance_corrections import loss


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,choices=(10,20,4096),required=True)
    p.add_argument('--resume',type=Path)
    p.add_argument('--readout',action='store_true',help='Fit only the separately qualified graph-output adapter')
    args=p.parse_args()
    version=IMPACT_READOUT_VERSION if args.readout else IMPACT_ACTOR_VERSION
    scope='impact_decoder' if args.readout else 'balance_encoder';extra=actor_feature_size(version)
    algorithm='supervised_impact_readout' if args.readout else 'supervised_impact_input'
    assert os.environ.get('HUMAN_FLY_DEVICE')=='cpu'
    torch.set_num_threads(2);torch.manual_seed(2914);rng=torch.Generator().manual_seed(2915)
    parent=json.loads(Path('configs/retained-controller.json').read_text())
    assert sha256(Path(parent['checkpoint']))==parent['checkpoint_sha256']
    qualification_path=Path('artifacts/verification/impact-readout-actor-20261102/report.json' if args.readout else 'artifacts/verification/impact-actor-20261102/report.json')
    qualification=json.loads(qualification_path.read_text())
    assert qualification['passed'] and qualification['parent_sha256']==parent['checkpoint_sha256']
    initializer=Path(qualification['initializer']);assert sha256(initializer)==qualification['initializer_sha256']
    saved=torch.load(initializer,map_location='cpu',weights_only=True)
    dataset=json.loads((DATA/'manifest.json').read_text());assert dataset['passed']
    assert dataset['actor_version']==IMPACT_ACTOR_VERSION and sha256(DATA/'dataset.npz')==dataset['dataset_sha256']
    with np.load(DATA/'dataset.npz') as a:
        sets={}
        for key in dataset['counts']:
            x=a[key+'_observations']
            if args.readout:
                gate=a[key+'_impact_gate'].astype(np.float32)
                assert gate.shape==(len(x),) and np.isfinite(gate).all() and np.all((gate>0)&(gate<=1))
                x=np.concatenate([x[:,:3601],gate[:,None]],axis=1)
            sets[key]=(torch.from_numpy(x),torch.from_numpy(a[key+'_commands']))
    resumed=torch.load(args.resume,map_location='cpu',weights_only=True) if args.resume else None
    policy=checkpoint_policy(resumed or saved,backend='compiled')
    assert policy.config==saved['config']
    parameters=actor_parameters(policy,scope);assert sum(x.numel() for x in parameters)==(70656 if args.readout else 35840)
    adaptive=getattr(policy,scope)
    if not resumed:assert torch.count_nonzero(adaptive.weight)==0
    optimizer=torch.optim.Adam(parameters,lr=1e-5)
    configuration={'seed':2914,'learning_rate':1e-5,'gradient_clip':1.,'batch_per_source':16,
        'dataset_sha256':dataset['dataset_sha256'],'actor_balance_version':version}
    # Model constructors initialize temporary weights before loading saved ones.
    # Finish constructing diagnostic models before restoring global RNG state.
    original=checkpoint_policy(torch.load(parent['checkpoint'],map_location='cpu',weights_only=True),backend='compiled')
    start=0
    if resumed:
        assert resumed['algorithm']==algorithm and resumed['training_configuration']==configuration
        assert resumed['initializer_sha256']==sha256(initializer) and resumed['retained_parent_sha256']==parent['checkpoint_sha256']
        assert 0<resumed['step']<args.steps
        optimizer.load_state_dict(resumed['optimizer']);rng.set_state(resumed['sampling_rng']);torch.set_rng_state(resumed['torch_rng'])
        for key,row in resumed['optimizer']['state'].items():
            for name,value in row.items():assert torch.equal(optimizer.state_dict()['state'][key][name],value)
        assert torch.equal(rng.get_state(),resumed['sampling_rng']) and torch.equal(torch.get_rng_state(),resumed['torch_rng'])
        start=resumed['step']
    bx,_,_=load_behavior_anchor(Path(parent['behavior_anchor']['path']),3601,700)
    zero=torch.cat([bx,torch.zeros(len(bx),extra)],1)
    def verify_frozen():
        for key,value in saved['state_dict'].items():
            if key!=scope+'.weight':assert torch.equal(policy.state_dict()[key],value),key
    @torch.no_grad()
    def calm_parity():
        for n in (1,2,3,4,16,64):torch.testing.assert_close(policy(zero[:n]),original(bx[:n]),rtol=0,atol=0)
        for i in range(0,len(bx),128):torch.testing.assert_close(policy(zero[i:i+128]),original(bx[i:i+128]),rtol=0,atol=0)
    verify_frozen();calm_parity()
    args.output.mkdir(parents=True,exist_ok=False)
    manifest={'configuration':configuration,'parent':parent,'initializer':str(initializer),'initializer_sha256':sha256(initializer),
        'dataset_manifest_sha256':sha256(DATA/'manifest.json'),'dataset':dataset,'steps_requested':args.steps,
        'resume':str(args.resume) if args.resume else None,'device':'cpu',
        'actor_scope':scope,'scope':'Independent supervised force-cued experiment; exact zero-cue calm commands, not recovery evidence.'}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    snapshot=args.output/'source';snapshot.mkdir()
    spec='ops/gated-readout-supervised-20261102.md' if args.readout else 'ops/impact-supervised-20261102.md'
    for source in [*Path('human_fly').glob('*.py'),Path(__file__),Path(spec)]:shutil.copy2(source,snapshot/source.name)
    started=time.monotonic();history=[];step=start
    initial_weight=adaptive.weight.detach().clone()
    def save():
        verify_frozen();path=args.output/f'checkpoint-{step:06}.pt'
        atomic_save({'kind':'graph','config':policy.config,'state_dict':policy.state_dict(),'graph_sha256':saved['graph_sha256'],
            'step':step,'algorithm':algorithm,'parent_imitation_updates':300000,
            'initializer_sha256':sha256(initializer),'retained_parent_sha256':parent['checkpoint_sha256'],
            'training_configuration':configuration,'optimizer':optimizer.state_dict(),
            'sampling_rng':rng.get_state(),'torch_rng':torch.get_rng_state()},path)
        return path
    @torch.no_grad()
    def measure():
        result={}
        for key,(x,y) in sets.items():
            errors=torch.cat([policy.latent_actions(x[i:i+32])-y[i:i+32] for i in range(0,len(x),32)])
            result[key]={'command_mse':float(errors.square().mean()),'max_state_rms':float(errors.square().mean(1).sqrt().max())}
        return result
    try:
        with (args.output/'history.jsonl').open('x') as log:
            for step in range(start,args.steps+1):
                if time.time()>float(os.environ['HUMAN_FLY_JOB_DEADLINE_EPOCH'])-15:raise TimeoutError('CPU fit shutdown margin')
                if step>start:
                    xs=[];ys=[]
                    for family in ('correction','impulse'):
                        x,y=sets['train_'+family];ids=torch.randint(len(x),(16,),generator=rng);xs.append(x[ids]);ys.append(y[ids])
                    optimizer.zero_grad(set_to_none=True)
                    objective=loss(policy.latent_actions(torch.cat(xs)),torch.cat(ys))
                    assert torch.isfinite(objective)
                    objective.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(parameters,1.))
                    optimizer.step()
                if step in (start,args.steps) or step%512==0:
                    verify_frozen();row={'step':step,'elapsed_seconds':time.monotonic()-started,'errors':measure(),
                        'adaptive_weight_norm':float(adaptive.weight.detach().norm())}
                    history.append(row);log.write(json.dumps(row)+'\n');log.flush();print(json.dumps(row),flush=True);save()
        final=save();calm_parity()
        restored=checkpoint_policy(torch.load(final,map_location='cpu',weights_only=True),backend='compiled')
        for key,value in policy.state_dict().items():assert torch.equal(value,restored.state_dict()[key])
        with torch.no_grad():
            for x,_ in sets.values():torch.testing.assert_close(policy(x[:16]),restored(x[:16]),rtol=0,atol=0)
        change=float((adaptive.weight.detach()-initial_weight).abs().max());assert change>0
        result={'steps':step,'completed_endpoint':step==args.steps,'checkpoint':str(final),'checkpoint_sha256':sha256(final),
            'frozen_parameters_exact':True,'checkpoint_reload_actions_exact':True,'checkpoint_reload_active_balance_actions_exact':True,
            'zero_cue_archive_actions_exact':True,'adaptive_parameter_max_change_this_segment':change,
            'resume_optimizer_and_rng_exact':True if resumed else None,'elapsed_seconds':time.monotonic()-started,
            'history':history,'scope':manifest['scope']}
        (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k!='history'}),flush=True)
    except BaseException as error:
        # Preserve the last completed checkpoint; a failed update is not resumable.
        (args.output/'failure.json').write_text(json.dumps({'attempted_step':step,'error':repr(error),
            'scope':'Only existing periodic checkpoints contain completed updates; no endpoint selection.'},indent=2)+'\n')
        raise


if __name__=='__main__':main()
