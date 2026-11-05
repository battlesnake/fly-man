"""Actual CPU predictor continuation and data-boundary qualification; weights discarded."""
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from human_fly.short_predictor import QUAL,DATA,ShortPredictor,dataset,digest,feature


def equal(a,b):
    assert type(a)==type(b),(type(a),type(b))
    if isinstance(a,torch.Tensor):assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:equal(a[key],b[key])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b


def main():
    torch.set_num_threads(1);QUAL.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    report=dict(passed=False,actual_ensemble_iterations=0,member_updates=0,physical_decisions=0,actor_updates=0,production_weights=False)
    try:
        rows,norms,metadata=dataset()
        assert metadata['validation_seeds']==[24,25,32]
        assert metadata['translation_checks']==40
        assert set(rows['fit']['episode']).isdisjoint(rows['validation']['episode'])
        for key in ('x','y'):
            expected=rows['fit']['raw_'+key].astype(np.float64)
            np.testing.assert_array_equal(norms[key+'_mean'],expected.mean(0).astype(np.float32))
            np.testing.assert_array_equal(norms[key+'_std'],np.maximum(expected.std(0),.01).astype(np.float32))
        source=json.loads((DATA/'report.json').read_text())
        for split in rows:
            for name in ('calm','motor-noise','post-pulse'):
                mask=rows[split]['stratum']==name;baseline=rows[split]['baseline'][mask];target=rows[split]['raw_y'][mask]
                old=source['baseline'][f'{split}/{name}/10']
                assert int(mask.sum())==old['intervals']
                heel=np.linalg.norm((baseline[:,:6]-target[:,:6]).reshape(-1,2,3),axis=2).mean(1)
                vel=np.linalg.norm(baseline[:,6:]-target[:,6:],axis=1)
                np.testing.assert_allclose(np.median(heel),old['constant_qvel_heel_error_m']['median'],rtol=1e-6,atol=1e-7)
                np.testing.assert_allclose(np.median(vel),old['constant_root_velocity_error_mps']['median'],rtol=1e-6,atol=1e-7)
        learner=ShortPredictor(rows,norms,metadata);fresh=learner.checkpoint()
        assert all(not o['state'] for o in fresh['optimizers'])
        def update(item):
            row=item.update();report['actual_ensemble_iterations']+=1;report['member_updates']+=3
            return row
        for _ in range(16):update(learner)
        split=learner.checkpoint();torch.save(split,QUAL/'engineering-16.pt')
        expected_rows=[update(learner) for _ in range(16)];expected=learner.checkpoint()
        restored=ShortPredictor(rows,norms,metadata);restored.restore(torch.load(QUAL/'engineering-16.pt',map_location='cpu',weights_only=True))
        equal(split,restored.checkpoint())
        actual_rows=[update(restored) for _ in range(16)];equal(expected_rows,actual_rows);equal(expected,restored.checkpoint())
        for optimizer in expected['optimizers']:
            assert optimizer['state'] and all(float(state['step'])==32 for state in optimizer['state'].values())
        for patch in (dict(algorithm='wrong'),dict(target=20001),dict(metadata={}),dict(fit_device='cuda'),dict(models=[]),dict(updates=-1)):
            try:restored.restore({**expected,**patch})
            except ValueError:pass
            else:raise AssertionError('Changed method/data/device/ensemble accepted')
        changed=copy.deepcopy(expected);changed['norms']['x_mean'][0]+=1
        try:restored.restore(changed)
        except ValueError:pass
        else:raise AssertionError('Changed normalization accepted')
        pin_hashes={}
        for path in ('configs/retained-controller.json','configs/readout-recovery-candidate.json'):
            pin=json.loads(Path(path).read_text());assert digest(pin['checkpoint'])==pin['checkpoint_sha256'];pin_hashes[path]=digest(path)
        paths=['human_fly/short_predictor.py','scripts/train_short_predictor.py','scripts/review_short_predictor.py',
               'scripts/qualify_short_predictor.py','scripts/check_short_predictor_launcher.py','human_fly/runtime.py',
               'configs/fullbody-muscle-groups.json','ops/short-dynamics-predictor-20261105.md']
        report.update(passed=True,metadata=metadata,normalization_fit_only=True,baseline_reproduction=True,
            exact_optimizer_rng_continuation=True,changed_method_data_norm_refused=True,engineering_weights_excluded=True,
            torch_version=torch.__version__,source_sha256={p:digest(p) for p in paths},
            data_report_sha256=digest(DATA/'report.json'),retained_pin_sha256=pin_hashes,elapsed_seconds=time.monotonic()-start)
    except BaseException as exc:
        report['error']=repr(exc);(QUAL/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:(QUAL/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
