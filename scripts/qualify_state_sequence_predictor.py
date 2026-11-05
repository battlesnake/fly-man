"""Qualify changed fitting coverage; reuse completed load/causality checks."""
import copy
import json
from pathlib import Path
import time
import mujoco
import numpy as np
import torch
from human_fly.state_sequence_predictor import QUAL,DATA,ROOT,StateSequencePredictor,dataset,feature
from human_fly.load_sequence_predictor import LoadSequencePredictor,dataset as previous_dataset
from human_fly.short_predictor import digest
from scripts.qualify_short_predictor import equal


def moments(a,b):
    # Independent weighted first/second moments, rather than pooled variances.
    a,b=a.astype(np.float64),b.astype(np.float64)
    mean=.5*a.mean(0)+.5*b.mean(0)
    variance=.5*np.square(a).mean(0)+.5*np.square(b).mean(0)-mean**2
    return mean.astype(np.float32),np.maximum(np.sqrt(np.maximum(variance,0)),.01).astype(np.float32)


def main():
    torch.set_num_threads(1);QUAL.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(passed=False,actual_ensemble_iterations=0,member_updates=0,physical_decisions=0,actor_updates=0,production_weights=False)
    try:
        prior=Path('artifacts/verification/load-sequence-predictor-20261105/report.json');base=json.loads(prior.read_text());assert base['passed']
        for p,h in base['source_sha256'].items():assert digest(p)==h,p
        rows,norms,meta=dataset();old_rows,_,old_meta=previous_dataset();n=meta['original_fit_windows']
        assert len(rows['fit']['x'])==11853 and len(rows['validation']['x'])==1791 and n==7269
        for key in ('raw_x','raw_y','seed','load','load_mask'):
            np.testing.assert_array_equal(rows['fit'][key][:10317],old_rows['fit'][key])
        for key in ('raw_x','raw_y','seed','baseline','stratum'):np.testing.assert_array_equal(rows['validation'][key],old_rows['validation'][key])
        assert not np.isin(rows['fit']['seed'],[24,25,32]).any()
        raw=rows['fit']['raw_x'];state=np.c_[raw[:,:871],raw[:,2341:]]
        action=np.concatenate([raw[:,871:2251].reshape(-1,10,138),raw[:,2251:2341].reshape(-1,10,9)],axis=-1)
        temporal=rows['fit']['raw_y'].reshape(-1,10,9)
        sm,ss=moments(state[:n],state[n:]);am,ass=moments(action[:n].reshape(-1,147),action[n:].reshape(-1,147));ym,ys=moments(temporal[:n].reshape(-1,9),temporal[n:].reshape(-1,9))
        independent=dict(x_mean=np.r_[sm[:871],np.tile(am[:138],10),np.tile(am[138:],10),sm[871:]],x_std=np.r_[ss[:871],np.tile(ass[:138],10),np.tile(ass[138:],10),ss[871:]],y_mean=np.tile(ym,10),y_std=np.tile(ys,10))
        for key in norms:np.testing.assert_allclose(norms[key],independent[key],rtol=1e-6,atol=1e-6)
        collection=json.loads(Path('artifacts/dynamics/state-data-20261105/report.json').read_text())
        model=mujoco.MjModel.from_binary_path('artifacts/verification/free-root-20261104/model.mjb')
        groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups'];reps=np.array([g[0] for g in groups]);bodies=[model.body(k).id for k in ('humerus_r','humerus_l','thoracic1')]
        for index in np.rint(np.linspace(0,1535,12)).astype(int):
            r=collection['rows'][index];p=Path(r['path'])/'traces.npz';assert digest(p)==r['trace_sha256']
            with np.load(p) as a:
                x=feature(a['qpos'][0],a['qvel'][0],a['act'][0],a['controls'],a['force'],a['force_body'],reps,bodies)
                np.testing.assert_array_equal(x,rows['fit']['raw_x'][10317+index])
                for k in range(1,11):
                    y=np.r_[(a['heel'][k]-a['heel'][0]).reshape(6),a['qvel'][k,:3]-a['qvel'][0,:3]].astype(np.float32)
                    np.testing.assert_array_equal(y,temporal[10317+index,k-1])
                np.testing.assert_array_equal(rows['fit']['load'][10317+index],a['foot_load']>=meta['load_threshold_newtons'])
        del old_rows,model
        learner=StateSequencePredictor(rows,norms,meta);fresh=learner.checkpoint();old=LoadSequencePredictor(rows,norms,meta)
        equal(fresh['models'],old.checkpoint()['models']);equal(fresh['optimizers'],old.checkpoint()['optimizers']);del old
        reference=StateSequencePredictor(rows,norms,meta);equal(fresh,reference.checkpoint());del reference
        begin=time.monotonic()
        def update(item):
            r=item.update();report['actual_ensemble_iterations']+=1;report['member_updates']+=3;assert r['mixture_counts']==[32,32];return r
        for _ in range(16):update(learner)
        split=learner.checkpoint();torch.save(split,QUAL/'engineering-16.pt')
        expected_rows=[update(learner) for _ in range(16)];expected=learner.checkpoint()
        restored=StateSequencePredictor(rows,norms,meta);restored.restore(torch.load(QUAL/'engineering-16.pt',map_location='cpu',weights_only=True));equal(split,restored.checkpoint())
        actual_rows=[update(restored) for _ in range(16)];equal(expected_rows,actual_rows);equal(expected,restored.checkpoint())
        elapsed=time.monotonic()-begin
        for optimizer in expected['optimizers']:assert all(float(s['step'])==32 for s in optimizer['state'].values())
        for patch in (dict(algorithm='wrong'),dict(sampler='wrong'),dict(metadata=old_meta),dict(fit_device='cuda'),dict(models=[]),dict(updates=-1)):
            try:restored.restore({**expected,**patch})
            except ValueError:pass
            else:raise AssertionError('Changed method/data accepted')
        bad=copy.deepcopy(expected);bad['norms']['x_std'][0]+=1
        try:restored.restore(bad)
        except ValueError:pass
        else:raise AssertionError('Changed normalization accepted')
        from scripts import review_state_sequence_predictor as review
        assert review.ROOT==ROOT and review.StateSequencePredictor is StateSequencePredictor and review.dataset is dataset
        assert review.qualification.__module__=='scripts.train_state_sequence_predictor'
        pins={}
        for p,h in base['retained_pin_sha256'].items():
            pin=json.loads(Path(p).read_text());assert digest(p)==h and digest(pin['checkpoint'])==pin['checkpoint_sha256'];pins[p]=h
        paths=list(base['source_sha256'])+['human_fly/state_sequence_predictor.py','scripts/collect_predictor_states.py',
            'scripts/prepare_state_sequence_targets.py','scripts/train_state_sequence_predictor.py','scripts/review_state_sequence_predictor.py',
            'scripts/qualify_state_sequence_predictor.py','scripts/check_state_sequence_predictor_launcher.py',
            'scripts/start_state_sequence_predictor.py','scripts/state_sequence_predictor_review_alarm.py','ops/state-sequence-predictor-20261105.md']
        report.update(passed=True,base_qualification_sha256=digest(prior),state_report_sha256=digest(DATA/'report.json'),metadata=meta,
            source_sha256={p:digest(p) for p in paths},retained_pin_sha256=pins,initial_model_weights_exact=True,
            prior_rows_preserved_exact=True,independent_equal_mixture_moments_verified=True,new_trace_prefix_checks=12,
            reused_prior_causal_and_load_metrics=True,review_route_verified=True,exact_optimizer_rng_continuation=True,engineering_weights_excluded=True,
            engineering_optimizer_seconds=elapsed,estimated_20000_iteration_seconds=elapsed/48*20000,elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        report['error']=repr(exc);(QUAL/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:(QUAL/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
