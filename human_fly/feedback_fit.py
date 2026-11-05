"""Bounded graph-only action distillation; no teacher encoder or phase target."""
import copy
import json
from pathlib import Path

import numpy as np
import torch

from human_fly.imitation import checkpoint_policy,losses
from human_fly.stage0 import sha256
from human_fly.teacher_distillation import ROOT

VERSION='free-body-feedback-distillation-v1'
INITIAL=Path('artifacts/verification/free-mocap-data-20261104/initializer.pt')
INITIAL_SHA='7d09e39d4ccd568f295bfa7b6fd28e4f25722e16cba5df48882fc1b82250365d'
QUAL=Path('artifacts/verification/feedback-fit-20261105')


def load_teacher_bank():
    report=json.loads((ROOT/'teacher-bank.json').read_text())
    assert report['completed'] and report['admission_passed'] and not (ROOT/'failure.json').exists()
    xs=[];ys=[];provenance=[]
    for item in report['cases']:
        if not item['admitted']:continue
        p=Path(item['path'])/'traces.npz'
        with np.load(p) as a:
            x,y=a['x'].astype(np.float32),a['y'].astype(np.float32)
            assert x.shape==(300,2304) and y.shape==(300,700)
            assert np.isfinite(x).all() and np.isfinite(y).all() and np.abs(y).max()<=1.000001
            assert not a['tail_held'].any()
        xs.append(x);ys.append(y);provenance.append(dict(seed=item['seed'],path=str(p),sha256=sha256(p),rows=len(x)))
    return tuple(torch.from_numpy(np.concatenate(arrays)) for arrays in (xs,ys)),provenance


class FeedbackFit:
    def __init__(self,bank,corrections=None,seed=52026,corrections_sha256=None):
        assert sha256(INITIAL)==INITIAL_SHA
        self.initial=torch.load(INITIAL,map_location='cpu',weights_only=True)
        assert self.initial['step']==self.initial['warmup_step']==0
        torch.manual_seed(seed)
        self.actor=checkpoint_policy(self.initial,backend='compiled')
        for name,p in self.actor.named_parameters():p.requires_grad_(name.startswith(('encoder.','decoder.')))
        self.optimizer=torch.optim.Adam([p for p in self.actor.parameters() if p.requires_grad],lr=3e-5)
        self.generator=torch.Generator().manual_seed(seed+1)
        self.bank=bank;self.corrections=corrections;self.updates=0
        self.corrections_sha256=corrections_sha256
        self.weights=torch.full((700,),700/(2*600));self.weights[:100]=700/(2*100)

    def update(self):
        if self.updates>=4096:raise ValueError('Fixed endpoint already complete')
        if self.updates>=2048 and self.corrections is None:raise ValueError('Qualified learner-state corrections required')
        count=128 if self.updates<2048 else 64
        index=torch.randint(len(self.bank[0]),(count,),generator=self.generator)
        x,y=self.bank[0][index],self.bank[1][index]
        if count==64:
            index=torch.randint(len(self.corrections[0]),(64,),generator=self.generator)
            x=torch.cat((x,self.corrections[0][index]));y=torch.cat((y,self.corrections[1][index]))
        predicted=self.actor(x);action,activation=losses(predicted,y,self.weights)
        loss=action+activation
        if not torch.isfinite(loss):raise ValueError('Nonfinite supervised objective')
        self.optimizer.zero_grad(set_to_none=True);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_([p for p in self.actor.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
        self.optimizer.step();self.updates+=1
        return dict(update=self.updates,action_mse=float(action.detach()),excitation_mse=float(activation.detach()),gradient_norm=float(norm))

    def checkpoint(self):
        return {**self.initial,'algorithm':VERSION,'initial_sha256':INITIAL_SHA,
                'config':self.actor.config,'state_dict':copy.deepcopy(self.actor.state_dict()),
                'optimizer':copy.deepcopy(self.optimizer.state_dict()),'generator':self.generator.get_state().clone(),
                'torch_rng':torch.get_rng_state().clone(),'supervised_updates':self.updates,
                'bank_report_sha256':sha256(ROOT/'teacher-bank.json'),
                'corrections_sha256':self.corrections_sha256,
                'scope':'Fixed 4096-update graph feedback distillation; intermediate is data-collection-only.'}

    def restore(self,saved):
        if saved['algorithm']!=VERSION or saved['initial_sha256']!=INITIAL_SHA:raise ValueError('Wrong method initializer')
        if saved['bank_report_sha256']!=sha256(ROOT/'teacher-bank.json'):raise ValueError('Changed teacher bank')
        updates=int(saved['supervised_updates'])
        if not 0<=updates<=4096:raise ValueError('Invalid update counter')
        if saved.get('corrections_sha256')!=self.corrections_sha256 and not (updates==2048 and saved.get('corrections_sha256') is None):
            raise ValueError('Changed correction bank')
        self.actor.load_state_dict(saved['state_dict']);self.optimizer.load_state_dict(saved['optimizer'])
        self.generator.set_state(saved['generator']);torch.set_rng_state(saved['torch_rng'])
        self.updates=int(saved['supervised_updates'])


def load_corrections():
    folder=ROOT/'corrections';report=json.loads((folder/'report.json').read_text())
    assert report['completed'] and report['admission_passed'] and not (folder/'failure.json').exists()
    path=folder/'admitted.npz';assert sha256(path)==report['data_sha256']
    with np.load(path) as a:x,y=a['x'].copy(),a['y'].copy()
    assert x.shape==(report['admitted_rows'],2304) and y.shape==(len(x),700)
    assert len(x)>0 and np.isfinite(x).all() and np.isfinite(y).all() and np.abs(y).max()<=1.000001
    return (torch.from_numpy(x.astype(np.float32)),torch.from_numpy(y.astype(np.float32))),sha256(folder/'report.json')
