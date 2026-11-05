"""Fresh analysis predictor with more native command directions; no motor output."""
import json
from pathlib import Path

import numpy as np

from human_fly.foot_predictor import FootPredictor,dataset as previous_dataset,feature
from human_fly.short_predictor import ShortPredictor,VERSION as BASE_VERSION,digest

ROOT=Path('artifacts/dynamics/direction-predictor-20261105')
QUAL=Path('artifacts/verification/direction-predictor-20261105')
COLLECTION=Path('artifacts/dynamics/direction-data-20261105')
VERSION='direction-physical-predictor-v1'
SAMPLER='recorded32-intervention32-equal-mixture-normalization-v1'


def dataset():
    rows,_,meta=previous_dataset();r=json.loads((COLLECTION/'report.json').read_text())
    assert r['completed'] and r['admitted'] and r['numerical_invalids']==0 and not (COLLECTION/'failure.json').exists()
    assert r['examples']==2286 and r['physical_decisions']==22860 and r['reused_baseline_checks']==4
    assert digest(COLLECTION/'data.npz')==r['data_sha256']
    assert digest('scripts/collect_predictor_directions.py')==r['source_sha256']
    assert digest('ops/direction-predictor-20261105.md')==r['spec_sha256']
    assert r['reused_baseline_report_sha256']==meta['intervention_report_sha256']
    assert r['source_report_sha256']==meta['report_sha256'] and r['group_sha256']==meta['group_sha256']
    with np.load(COLLECTION/'data.npz') as z:new={k:z[k].copy() for k in z.files}
    assert new['x'].shape==(2286,2369) and new['y'].shape==(2286,9)
    assert not np.isin(new['seed'],[24,25,32]).any()
    n=meta['original_fit_windows'];norms={}
    for key in ('x','y'):
        original=rows['fit']['raw_'+key]
        raw=np.concatenate([original,new[key]]).astype(np.float32)
        assert np.isfinite(raw).all()
        np.testing.assert_array_equal(original,raw[:len(original)])
        a,b=raw[:n].astype(np.float64),raw[n:].astype(np.float64)
        ma,mb=a.mean(0),b.mean(0)
        norms[key+'_mean']=((ma+mb)/2).astype(np.float32)
        norms[key+'_std']=np.maximum(np.sqrt((a.var(0)+b.var(0))/2+(ma-mb)**2/4),.01).astype(np.float32)
        rows['fit']['raw_'+key]=raw
        for split in rows:rows[split][key]=((rows[split]['raw_'+key]-norms[key+'_mean'])/norms[key+'_std']).astype(np.float32)
    rows['fit']['seed']=np.r_[rows['fit']['seed'],new['seed']]
    meta={**meta,'prior_intervention_windows':meta['intervention_windows'],'intervention_windows':3048,
          'direction_report_sha256':digest(COLLECTION/'report.json'),'direction_data_sha256':r['data_sha256']}
    return rows,norms,meta


class DirectionPredictor(FootPredictor):
    def checkpoint(self):return {**super().checkpoint(),'algorithm':VERSION}

    def restore(self,saved):
        if saved.get('algorithm')!=VERSION or saved.get('sampler')!=SAMPLER:raise ValueError('Changed direction predictor method')
        ShortPredictor.restore(self,{**saved,'algorithm':BASE_VERSION})
