"""Fresh analysis ensemble with an equal mixture of recorded/native intervention rows."""
import json
from pathlib import Path

import numpy as np
import torch

from human_fly.short_predictor import ShortPredictor,VERSION as BASE_VERSION,TARGET,dataset as old_dataset,digest

ROOT=Path('artifacts/dynamics/intervention-predictor-20261105')
QUAL=Path('artifacts/verification/intervention-predictor-20261105')
COLLECTION=Path('artifacts/dynamics/intervention-data-20261105')
VERSION='intervention-physical-predictor-v1'
SAMPLER='recorded32-intervention32-equal-mixture-normalization-v1'


def dataset():
    rows,_,meta=old_dataset();report=json.loads((COLLECTION/'report.json').read_text())
    assert report['completed'] and report['admitted'] and report['numerical_invalids']==0 and not (COLLECTION/'failure.json').exists()
    assert digest(COLLECTION/'data.npz')==report['data_sha256']
    assert digest('scripts/collect_predictor_interventions.py')==report['source_sha256']
    assert digest('ops/intervention-predictor-20261105.md')==report['spec_sha256']
    with np.load(COLLECTION/'data.npz') as a:new={k:a[k].copy() for k in a.files}
    assert new['x'].shape==(report['examples'],2341) and new['y'].shape==(report['examples'],9)
    assert not np.isin(new['seed'],[24,25,32]).any() and np.isfinite(new['x']).all() and np.isfinite(new['y']).all()
    original=len(rows['fit']['raw_x']);norms={};fit={}
    for key in ('x','y'):
        a=rows['fit']['raw_'+key].astype(np.float64);b=new[key].astype(np.float64)
        ma,mb=a.mean(0),b.mean(0);mean=(ma+mb)/2
        variance=(a.var(0)+b.var(0))/2+(ma-mb)**2/4
        norms[key+'_mean']=mean.astype(np.float32);norms[key+'_std']=np.maximum(np.sqrt(variance),.01).astype(np.float32)
        fit['raw_'+key]=np.concatenate([a,b]).astype(np.float32)
        fit[key]=((fit['raw_'+key]-norms[key+'_mean'])/norms[key+'_std']).astype(np.float32)
        rows['validation'][key]=((rows['validation']['raw_'+key]-norms[key+'_mean'])/norms[key+'_std']).astype(np.float32)
    fit['seed']=np.r_[rows['fit']['seed'],new['seed']]
    rows['fit']=fit
    meta={**meta,'original_fit_windows':original,'intervention_windows':len(new['x']),
        'intervention_report_sha256':digest(COLLECTION/'report.json'),'intervention_data_sha256':report['data_sha256'],'sampler':SAMPLER}
    return rows,norms,meta


class InterventionPredictor(ShortPredictor):
    def update(self):
        if self.updates>=TARGET:raise ValueError('Fixed endpoint complete')
        losses=[];boundary=self.metadata['original_fit_windows']
        for model,optimizer,generator in zip(self.models,self.optimizers,self.generators):
            indices=torch.cat([torch.randint(boundary,(32,),generator=generator),
                boundary+torch.randint(len(self.x)-boundary,(32,),generator=generator)])
            loss=(model(self.x[indices])-self.y[indices]).square().mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite prediction loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step();losses.append(float(loss.detach()))
        self.updates+=1
        return dict(iteration=self.updates,member_updates=3*self.updates,member_mse=losses,mixture_counts=[32,32])

    def checkpoint(self):
        return {**super().checkpoint(),'algorithm':VERSION,'sampler':SAMPLER}

    def restore(self,saved):
        if saved.get('algorithm')!=VERSION or saved.get('sampler')!=SAMPLER:raise ValueError('Changed intervention method/sampler')
        super().restore({**saved,'algorithm':BASE_VERSION})
