"""Analysis ensemble with qualified extra kinematics; not a motor controller."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from human_fly.intervention_predictor import InterventionPredictor,dataset as previous_dataset
from human_fly.short_predictor import ShortPredictor,VERSION as BASE_VERSION,digest,feature as old_feature
from human_fly.predictor_feet import PredictorFeet,FEATURE_VERSION

ROOT=Path('artifacts/dynamics/foot-predictor-20261105')
QUAL=Path('artifacts/verification/foot-predictor-20261105')
FEATURES=Path('artifacts/dynamics/foot-features-20261105')
VERSION='foot-physical-predictor-v1'
SAMPLER='recorded32-intervention32-equal-mixture-normalization-v1'
_feet=None


def feature(qpos,qvel,act,controls,force,force_body,representatives,body_ids):
    global _feet
    if _feet is None:_feet=PredictorFeet()
    return np.r_[old_feature(qpos,qvel,act,controls,force,force_body,representatives,body_ids),_feet(qpos,qvel)].astype(np.float32)


def dataset():
    rows,norms,meta=previous_dataset();r=json.loads((FEATURES/'report.json').read_text())
    assert r['passed'] and not (FEATURES/'failure.json').exists() and r['feature_version']==FEATURE_VERSION
    assert digest(FEATURES/'features.npz')==r['data_sha256']
    assert r['source_report_sha256']==meta['report_sha256'] and r['collection_report_sha256']==meta['intervention_report_sha256']
    assert r['collection_data_sha256']==meta['intervention_data_sha256']
    for p,h in r['source_sha256'].items():assert digest(p)==h,p
    with np.load(FEATURES/'features.npz') as a:extras={k:a[k].copy() for k in a.files}
    n=meta['original_fit_windows'];a=extras['fit'][:n].astype(np.float64);b=extras['fit'][n:].astype(np.float64)
    ma,mb=a.mean(0),b.mean(0);mean=((ma+mb)/2).astype(np.float32)
    std=np.maximum(np.sqrt((a.var(0)+b.var(0))/2+(ma-mb)**2/4),.01).astype(np.float32)
    norms['x_mean']=np.r_[norms['x_mean'],mean];norms['x_std']=np.r_[norms['x_std'],std]
    for split in rows:
        assert len(rows[split]['raw_x'])==len(extras[split])
        rows[split]['raw_x']=np.concatenate([rows[split]['raw_x'],extras[split]],axis=1)
        rows[split]['x']=((rows[split]['raw_x']-norms['x_mean'])/norms['x_std']).astype(np.float32)
    meta={**meta,'feature_report_sha256':digest(FEATURES/'report.json'),'feature_data_sha256':r['data_sha256'],'feature_version':FEATURE_VERSION}
    return rows,norms,meta


class FootPredictor(InterventionPredictor):
    def __init__(self,rows,norms,metadata):
        super().__init__(rows,norms,metadata)
        for i,model in enumerate(self.models):
            original=model[0];layer=nn.Linear(2369,256)
            with torch.no_grad():
                layer.weight.zero_();layer.weight[:,:2341].copy_(original.weight);layer.bias.copy_(original.bias)
            model[0]=layer;self.optimizers[i]=torch.optim.Adam(model.parameters(),lr=3e-4)

    def checkpoint(self):
        return {**super().checkpoint(),'algorithm':VERSION}

    def restore(self,saved):
        if saved.get('algorithm')!=VERSION or saved.get('sampler')!=SAMPLER:raise ValueError('Changed foot predictor method')
        ShortPredictor.restore(self,{**saved,'algorithm':BASE_VERSION})
