"""Causal analysis dynamics with shared temporal state; never a motor actor."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from human_fly.direction_predictor import dataset as previous_dataset
from human_fly.foot_predictor import feature
from human_fly.intervention_predictor import InterventionPredictor
from human_fly.short_predictor import ShortPredictor,VERSION as BASE_VERSION,digest

ROOT=Path('artifacts/dynamics/sequence-predictor-20261105')
QUAL=Path('artifacts/verification/sequence-predictor-20261105')
DATA=Path('artifacts/dynamics/sequence-data-20261105')
VERSION='causal-sequence-physical-predictor-v1'
SAMPLER='recorded32-intervention32-equal-mixture-normalization-v1'


def weighted_moments(a,b):
    a,b=a.astype(np.float64),b.astype(np.float64);ma,mb=a.mean(0),b.mean(0)
    return ((ma+mb)/2).astype(np.float32),np.maximum(np.sqrt((a.var(0)+b.var(0))/2+(ma-mb)**2/4),.01).astype(np.float32)


def dataset():
    rows,_,meta=previous_dataset();r=json.loads((DATA/'report.json').read_text())
    assert r['passed'] and r['all_endpoint_labels_exact'] and not (DATA/'failure.json').exists()
    assert digest(DATA/'targets.npz')==r['data_sha256'] and r['prior_metadata']==meta
    for p,h in r['source_sha256'].items():assert digest(p)==h,p
    for p,h in r['source_reports'].items():assert digest(p)==h,p
    with np.load(DATA/'targets.npz') as a:temporal={s:a[s].copy() for s in a.files}
    n=meta['original_fit_windows'];raw=rows['fit']['raw_x']
    state=np.c_[raw[:,:871],raw[:,2341:]]
    actions=np.concatenate([raw[:,871:2251].reshape(-1,10,138),raw[:,2251:2341].reshape(-1,10,9)],axis=-1)
    sm,ss=weighted_moments(state[:n],state[n:]);am,ass=weighted_moments(actions[:n].reshape(-1,147),actions[n:].reshape(-1,147))
    ym,ys=weighted_moments(temporal['fit'][:n].reshape(-1,9),temporal['fit'][n:].reshape(-1,9))
    norms=dict(x_mean=np.r_[sm[:871],np.tile(am[:138],10),np.tile(am[138:],10),sm[871:]],
               x_std=np.r_[ss[:871],np.tile(ass[:138],10),np.tile(ass[138:],10),ss[871:]],
               y_mean=np.tile(ym,10),y_std=np.tile(ys,10))
    for split in rows:
        np.testing.assert_array_equal(rows[split]['raw_y'],temporal[split][:,-1])
        rows[split]['raw_y']=temporal[split].reshape(-1,90)
        for key in ('x','y'):rows[split][key]=((rows[split]['raw_'+key]-norms[key+'_mean'])/norms[key+'_std']).astype(np.float32)
    meta={**meta,'sequence_report_sha256':digest(DATA/'report.json'),'sequence_data_sha256':r['data_sha256'],'temporal_targets':10,'architecture':'899-128-128-gru147x128-head9-v1'}
    return rows,norms,meta


class SequenceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(899,128),nn.SiLU(),nn.Linear(128,128),nn.Tanh())
        self.transition=nn.GRU(147,128,batch_first=True)
        self.head=nn.Linear(128,9)

    def inputs(self,x):
        state=torch.cat([x[:,:871],x[:,2341:]],dim=-1)
        action=torch.cat([x[:,871:2251].reshape(-1,10,138),x[:,2251:2341].reshape(-1,10,9)],dim=-1)
        return self.encoder(state).unsqueeze(0),action

    def forward(self,x):
        initial,action=self.inputs(x)
        hidden,_=self.transition(action,initial)
        return self.head(hidden).reshape(-1,90)


class SequencePredictor(InterventionPredictor):
    def __init__(self,rows,norms,metadata):
        assert torch.__version__=='2.10.0+cpu' and torch.version.cuda is None
        self.rows=rows;self.norms=norms;self.metadata=metadata;self.updates=0
        self.models=[];self.optimizers=[];self.generators=[]
        for seed in (56001,56002,56003):
            torch.manual_seed(seed);model=SequenceModel()
            self.models.append(model);self.optimizers.append(torch.optim.Adam(model.parameters(),lr=3e-4))
            self.generators.append(torch.Generator().manual_seed(seed+100))
        self.x=torch.from_numpy(rows['fit']['x']);self.y=torch.from_numpy(rows['fit']['y'])

    def checkpoint(self):return {**super().checkpoint(),'algorithm':VERSION}

    def restore(self,saved):
        if saved.get('algorithm')!=VERSION or saved.get('sampler')!=SAMPLER:raise ValueError('Changed causal sequence method')
        ShortPredictor.restore(self,{**saved,'algorithm':BASE_VERSION})
