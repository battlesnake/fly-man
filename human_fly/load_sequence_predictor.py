"""Auxiliary measured foot-loading supervision; analysis only, never an actor."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from human_fly.sequence_predictor import SequenceModel,SequencePredictor,feature,dataset as previous_dataset
from human_fly.short_predictor import ShortPredictor,VERSION as BASE_VERSION,TARGET,digest

ROOT=Path('artifacts/dynamics/load-sequence-predictor-20261105')
QUAL=Path('artifacts/verification/load-sequence-predictor-20261105')
DATA=Path('artifacts/dynamics/load-sequence-data-20261105')
VERSION='causal-load-supervised-predictor-v1'
SAMPLER='recorded32-intervention32-equal-mixture-normalization-v1'
AUX_WEIGHT=.1


def dataset():
    rows,norms,meta=previous_dataset();r=json.loads((DATA/'report.json').read_text())
    assert r['passed'] and not (DATA/'failure.json').exists() and r['prior_metadata']==meta
    assert digest(DATA/'labels.npz')==r['data_sha256']
    for p,h in r['source_sha256'].items():assert digest(p)==h,p
    for p,h in r['source_reports'].items():assert digest(p)==h,p
    with np.load(DATA/'labels.npz') as z:
        rows['fit']['load']=z['labels'].copy();rows['fit']['load_mask']=z['mask'].copy()
    n=meta['original_fit_windows'];y=rows['fit']['load'];mask=rows['fit']['load_mask']
    assert y.shape==(len(rows['fit']['x']),10,2) and mask.shape==y.shape
    assert np.isnan(y[:n]).all() and not mask[:n].any() and mask[n:].all() and np.isfinite(y[n:]).all()
    meta={**meta,'load_report_sha256':digest(DATA/'report.json'),'load_data_sha256':r['data_sha256'],
          'load_threshold_newtons':r['threshold_newtons'],'load_loss_weight':AUX_WEIGHT,'load_timestamp_lag_seconds':.002}
    return rows,norms,meta


def masked_load_loss(logits,labels,mask):
    assert logits.shape==labels.shape==mask.shape and mask.dtype==torch.bool
    if not mask.any():return logits.sum()*0
    selected=labels[mask]
    if not torch.isfinite(selected).all() or not ((selected==0)|(selected==1)).all():raise ValueError('Invalid labelled load state')
    return F.binary_cross_entropy_with_logits(logits[mask],selected)


class LoadSequenceModel(SequenceModel):
    def __init__(self):
        super().__init__();self.load_head=nn.Linear(128,2)
        nn.init.zeros_(self.load_head.weight);nn.init.zeros_(self.load_head.bias)

    def both(self,x):
        initial,action=self.inputs(x);hidden,_=self.transition(action,initial)
        return self.head(hidden).reshape(-1,90),self.load_head(hidden)

    def forward(self,x):return self.both(x)[0]


class LoadSequencePredictor(SequencePredictor):
    def __init__(self,rows,norms,metadata):
        assert torch.__version__=='2.10.0+cpu' and torch.version.cuda is None
        self.rows=rows;self.norms=norms;self.metadata=metadata;self.updates=0
        self.models=[];self.optimizers=[];self.generators=[]
        for seed in (56001,56002,56003):
            torch.manual_seed(seed);model=LoadSequenceModel();self.models.append(model)
            self.optimizers.append(torch.optim.Adam(model.parameters(),lr=3e-4));self.generators.append(torch.Generator().manual_seed(seed+100))
        self.x=torch.from_numpy(rows['fit']['x']);self.y=torch.from_numpy(rows['fit']['y'])
        self.load=torch.from_numpy(rows['fit']['load']);self.load_mask=torch.from_numpy(rows['fit']['load_mask'])

    def update(self):
        if self.updates>=TARGET:raise ValueError('Fixed endpoint complete')
        physical_losses=[];contact_losses=[];boundary=self.metadata['original_fit_windows']
        for model,optimizer,generator in zip(self.models,self.optimizers,self.generators):
            idx=torch.cat([torch.randint(boundary,(32,),generator=generator),boundary+torch.randint(len(self.x)-boundary,(32,),generator=generator)])
            prediction,logits=model.both(self.x[idx]);physical=(prediction-self.y[idx]).square().mean()
            contact=masked_load_loss(logits,self.load[idx],self.load_mask[idx]);loss=physical+AUX_WEIGHT*contact
            if not torch.isfinite(loss):raise ValueError('Nonfinite prediction loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            physical_losses.append(float(physical.detach()));contact_losses.append(float(contact.detach()))
        self.updates+=1
        return dict(iteration=self.updates,member_updates=3*self.updates,member_mse=physical_losses,member_load_bce=contact_losses,mixture_counts=[32,32])

    def checkpoint(self):return {**super().checkpoint(),'algorithm':VERSION}

    def restore(self,saved):
        if saved.get('algorithm')!=VERSION or saved.get('sampler')!=SAMPLER:raise ValueError('Changed load-supervised method')
        ShortPredictor.restore(self,{**saved,'algorithm':BASE_VERSION})
