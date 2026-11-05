"""Same analysis model with additional fitting-state coverage; never a motor actor."""
import json
from pathlib import Path
import numpy as np
from human_fly.load_sequence_predictor import LoadSequencePredictor,dataset as previous_dataset,feature
from human_fly.sequence_predictor import weighted_moments
from human_fly.short_predictor import ShortPredictor,VERSION as BASE_VERSION,digest

ROOT=Path('artifacts/dynamics/state-sequence-predictor-20261105')
QUAL=Path('artifacts/verification/state-sequence-predictor-20261105')
DATA=Path('artifacts/dynamics/state-sequence-data-20261105')
VERSION='state-coverage-load-sequence-predictor-v1'
SAMPLER='recorded32-intervention32-equal-mixture-normalization-v1'


def dataset():
    rows,_,meta=previous_dataset();r=json.loads((DATA/'report.json').read_text())
    assert r['passed'] and r['endpoint_labels_exact'] and r['all_load_timestamps_verified'] and not (DATA/'failure.json').exists()
    assert digest(DATA/'targets.npz')==r['data_sha256'] and r['threshold_newtons']==meta['load_threshold_newtons']
    for p,h in {**r['source_sha256'],**r['source_reports']}.items():assert digest(p)==h,p
    with np.load(DATA/'targets.npz') as z:new={k:z[k].copy() for k in z.files}
    assert new['x'].shape==(1536,2369) and new['y'].shape==(1536,10,9) and new['load'].shape==(1536,10,2)
    assert not np.isin(new['seed'],[24,25,32]).any()
    rows['fit']['raw_x']=np.concatenate([rows['fit']['raw_x'],new['x']])
    rows['fit']['raw_y']=np.concatenate([rows['fit']['raw_y'],new['y'].reshape(-1,90)])
    rows['fit']['load']=np.concatenate([rows['fit']['load'],new['load']])
    rows['fit']['load_mask']=np.concatenate([rows['fit']['load_mask'],np.ones_like(new['load'],bool)])
    rows['fit']['seed']=np.r_[rows['fit']['seed'],new['seed']]
    n=meta['original_fit_windows'];raw=rows['fit']['raw_x'];temporal=rows['fit']['raw_y'].reshape(-1,10,9)
    assert len(raw)==11853 and n==7269
    state=np.c_[raw[:,:871],raw[:,2341:]]
    actions=np.concatenate([raw[:,871:2251].reshape(-1,10,138),raw[:,2251:2341].reshape(-1,10,9)],axis=-1)
    sm,ss=weighted_moments(state[:n],state[n:]);am,ass=weighted_moments(actions[:n].reshape(-1,147),actions[n:].reshape(-1,147))
    ym,ys=weighted_moments(temporal[:n].reshape(-1,9),temporal[n:].reshape(-1,9))
    norms=dict(x_mean=np.r_[sm[:871],np.tile(am[:138],10),np.tile(am[138:],10),sm[871:]],
               x_std=np.r_[ss[:871],np.tile(ass[:138],10),np.tile(ass[138:],10),ss[871:]],y_mean=np.tile(ym,10),y_std=np.tile(ys,10))
    for split in rows:
        for key in ('x','y'):
            assert np.isfinite(rows[split]['raw_'+key]).all()
            rows[split][key]=((rows[split]['raw_'+key]-norms[key+'_mean'])/norms[key+'_std']).astype(np.float32)
    assert np.isnan(rows['fit']['load'][:n]).all() and not rows['fit']['load_mask'][:n].any() and rows['fit']['load_mask'][n:].all()
    meta={**meta,'prior_state_coverage_interventions':meta['intervention_windows'],'intervention_windows':4584,
          'state_report_sha256':digest(DATA/'report.json'),'state_data_sha256':r['data_sha256'],
          'state_collection_report_sha256':r['collection_report_sha256']}
    return rows,norms,meta


class StateSequencePredictor(LoadSequencePredictor):
    def checkpoint(self):return {**super().checkpoint(),'algorithm':VERSION}

    def restore(self,saved):
        if saved.get('algorithm')!=VERSION or saved.get('sampler')!=SAMPLER:raise ValueError('Changed state-coverage method')
        ShortPredictor.restore(self,{**saved,'algorithm':BASE_VERSION})
