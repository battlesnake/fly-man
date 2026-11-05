"""One fixed supervised reference-free walking initialization endpoint."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time
import numpy as np
import torch
from human_fly.imitation import checkpoint_policy,losses
from human_fly.repertoire import VERSION
from human_fly.stage0 import sha256 as file_sha256
from human_fly.runtime import ZONE


def sha256(path):return file_sha256(Path(path))


def fit_step(actor,optimizer,generator,x,y,encoded):
    indices=torch.randint(len(x),(32,),generator=generator)
    prediction=actor(x[indices]);weights=torch.full((700,),700/(2*600));weights[:100]=700/(2*100)
    a,b=losses(prediction,y[indices],weights)
    c=(torch.tanh(actor.encoder(x[indices]))-encoded[indices]).square().mean()
    loss=a+b+.01*c;optimizer.zero_grad(set_to_none=True);loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in actor.parameters() if p.requires_grad],1.)
    optimizer.step();return float(loss.detach())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--resume',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--seconds',type=float,default=1000);args=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(411);started=time.monotonic()
    root=Path('artifacts/verification/repertoire-walk-v2-20261104');report=json.loads((root/'report.json').read_text());assert report['passed']
    for path,digest in report['source_sha256'].items():assert sha256(path)==digest,path
    assert sha256(root/'initializer.pt')==report['initializer_sha256']
    args.output.mkdir(parents=True,exist_ok=False)
    saved=torch.load(args.resume or root/'initializer.pt',map_location='cpu',weights_only=True)
    assert saved['algorithm']==VERSION and saved['step']<4096
    if args.resume:assert saved['qualification_sha256']==sha256(root/'report.json')
    actor=checkpoint_policy(saved,backend='compiled')
    for name,v in actor.named_parameters():v.requires_grad_(name.startswith(('encoder.','decoder.')))
    optimizer=torch.optim.Adam([v for v in actor.parameters() if v.requires_grad],lr=3e-5)
    generator=torch.Generator().manual_seed(412)
    if args.resume:optimizer.load_state_dict(saved['optimizer']);generator.set_state(saved['generator']);torch.set_rng_state(saved['torch_rng'])
    arrays={}
    for split in ('train','validation'):
        assert sha256(root/(split+'.npz'))==report['splits'][split]['sha256']
        with np.load(root/(split+'.npz')) as archive:arrays[split]=[torch.from_numpy(archive[k].copy()) for k in ('x','y')]
    encoded=torch.from_numpy(np.load(root/'encoded-training-targets.npy'))
    step=saved['step'];history=[]
    try:
        while step<4096 and time.monotonic()-started<args.seconds:
            value=fit_step(actor,optimizer,generator,*arrays['train'],encoded);step+=1
            if not np.isfinite(value):raise ValueError('Nonfinite learning objective')
            if step%128==0:print(json.dumps({'step':step,'loss':value,'elapsed_seconds':time.monotonic()-started}),flush=True)
            if step%512==0 or step==4096:
                history.append({'step':step,'loss':value})
                payload={**saved,'state_dict':actor.state_dict(),'optimizer':optimizer.state_dict(),'generator':generator.get_state(),
                    'torch_rng':torch.get_rng_state(),'step':step,'qualification_sha256':sha256(root/'report.json')}
                torch.save(payload,args.output/f'checkpoint-{step:06}.pt')
        payload={**saved,'state_dict':actor.state_dict(),'optimizer':optimizer.state_dict(),'generator':generator.get_state(),
                 'torch_rng':torch.get_rng_state(),'step':step,'qualification_sha256':sha256(root/'report.json')}
        checkpoint=args.output/f'checkpoint-{step:06}.pt'
        if not checkpoint.exists():torch.save(payload,checkpoint)
        validation=[]
        with torch.no_grad():
            x,y=arrays['validation']
            for i in range(0,len(x),32):validation.append((len(x[i:i+32]),tuple(float(v) for v in losses(actor(x[i:i+32]),y[i:i+32]))))
        result={'completed_endpoint':step==4096,'steps':step,'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
            'created_at':datetime.now(ZONE).isoformat(),'elapsed_seconds':time.monotonic()-started,'history':history,
            'validation_action_mse':sum(n*v[0] for n,v in validation)/sum(n for n,_ in validation),
            'validation_activation_mse':sum(n*v[1] for n,v in validation)/sum(n for n,_ in validation),
            'scope':'Supervised walking initialization only. No physical qualification or other learned skill.'}
        (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    except BaseException as exc:
        (args.output/'failure.json').write_text(json.dumps({'step':step,'error':repr(exc)})+'\n');raise


if __name__=='__main__':main()
