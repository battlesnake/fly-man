"""Actual new sampler/data/resume checks; all engineering weights excluded."""
import copy
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from human_fly.sequence_predictor import QUAL,DATA,SequencePredictor,dataset,feature
from human_fly.direction_predictor import COLLECTION,dataset as previous_dataset
from human_fly.short_predictor import ShortPredictor,digest
from scripts.qualify_short_predictor import equal
from scripts.review_intervention_predictor import native_metrics,NATIVE


def main():
    torch.set_num_threads(1);QUAL.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(passed=False,actual_ensemble_iterations=0,member_updates=0,physical_decisions=0,actor_updates=0,production_weights=False)
    try:
        rows,norms,meta=dataset();source=json.loads((COLLECTION/'report.json').read_text());n=meta['original_fit_windows'];offset=n+meta['prior_intervention_windows']
        old_rows,_,_=previous_dataset()
        for split in rows:
            np.testing.assert_array_equal(rows[split]['raw_x'],old_rows[split]['raw_x'])
            np.testing.assert_array_equal(rows[split]['raw_y'][:,-9:],old_rows[split]['raw_y'])
        del old_rows
        assert meta['validation_seeds']==[24,25,32] and not np.isin(rows['fit']['seed'],[24,25,32]).any()
        def moments(a,b):
            a,b=a.astype(np.float64),b.astype(np.float64);mean=(a.mean(0)+b.mean(0))/2
            second=((a*a).mean(0)+(b*b).mean(0))/2
            return mean,np.maximum(np.sqrt(np.maximum(second-mean*mean,0)),.01)
        raw=rows['fit']['raw_x'];state=np.c_[raw[:,:871],raw[:,2341:]]
        actions=np.concatenate([raw[:,871:2251].reshape(-1,10,138),raw[:,2251:2341].reshape(-1,10,9)],axis=-1)
        target=rows['fit']['raw_y'].reshape(-1,10,9)
        sm,ss=moments(state[:n],state[n:]);am,ass=moments(actions[:n].reshape(-1,147),actions[n:].reshape(-1,147))
        ym,ys=moments(target[:n].reshape(-1,9),target[n:].reshape(-1,9))
        expected_norms=dict(x_mean=np.r_[sm[:871],np.tile(am[:138],10),np.tile(am[138:],10),sm[871:]],
            x_std=np.r_[ss[:871],np.tile(ass[:138],10),np.tile(ass[138:],10),ss[871:]],y_mean=np.tile(ym,10),y_std=np.tile(ys,10))
        for key,value in expected_norms.items():np.testing.assert_allclose(norms[key],value,rtol=1e-6,atol=1e-7)
        model=mujoco.MjModel.from_binary_path('artifacts/verification/free-root-20261104/model.mjb')
        groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups'];reps=np.array([g[0] for g in groups]);bodies=[model.body(s).id for s in ('humerus_r','humerus_l','thoracic1')]
        indices=np.linspace(0,len(source['rows'])-1,12,dtype=int)
        for index in indices:
            row=source['rows'][int(index)];p=Path(row['path'])/'traces.npz';assert digest(p)==row['trace_sha256']
            with np.load(p) as a:
                actual=feature(a['qpos'][0],a['qvel'][0],a['act'][0],a['controls'],a['force'],a['force_body'],reps,bodies)
                np.testing.assert_allclose(np.diff(a['time']),.02,rtol=0,atol=1e-9)
                target=np.c_[(a['heel'][1:]-a['heel'][0]).reshape(10,6),a['qvel'][1:,:3]-a['qvel'][0,:3]].astype(np.float32).reshape(-1)
            np.testing.assert_array_equal(actual,rows['fit']['raw_x'][offset+index]);np.testing.assert_allclose(target,rows['fit']['raw_y'][offset+index],atol=1e-7,rtol=0)
        learner=SequencePredictor(rows,norms,meta);fresh=learner.checkpoint();reference=SequencePredictor(rows,norms,meta)
        equal(fresh,reference.checkpoint());assert all(not o['state'] for o in fresh['optimizers']);del reference
        maximum_batch_difference=0.;causal_checks=0
        with torch.inference_mode():
            x=torch.from_numpy(rows['fit']['x'][:8])
            for model in learner.models:
                baseline=model(x).reshape(-1,10,9)
                for cut in (1,5,9):
                    changed=x.clone();controls=changed[:,871:2251].reshape(-1,10,138).clone();forces=changed[:,2251:2341].reshape(-1,10,9).clone()
                    controls[:,cut:]+=.37;forces[:,cut:]-=.23
                    changed[:,871:2251]=controls.reshape(-1,1380);changed[:,2251:2341]=forces.reshape(-1,90)
                    altered=model(changed).reshape(-1,10,9)
                    assert torch.equal(baseline[:,:cut],altered[:,:cut])
                    assert not torch.equal(baseline[:,cut:],altered[:,cut:]);causal_checks+=1
                h,commands=model.inputs(x);steps=[]
                for k in range(10):
                    z,h=model.transition(commands[:,k:k+1],h);steps.append(model.head(z))
                sequential=torch.cat(steps,dim=1)
                torch.testing.assert_close(baseline,sequential,rtol=1e-6,atol=1e-6)
                single=model(x[:1]).reshape(1,10,9);torch.testing.assert_close(single,baseline[:1],rtol=1e-6,atol=1e-6)
                maximum_batch_difference=max(maximum_batch_difference,float((single-baseline[:1]).abs().max()))
                model(x[1:]);assert torch.equal(model(x).reshape(-1,10,9),baseline)
        def update(item):
            row=item.update();report['actual_ensemble_iterations']+=1;report['member_updates']+=3;assert row['mixture_counts']==[32,32];return row
        optimization_started=time.monotonic()
        for _ in range(16):update(learner)
        split=learner.checkpoint();torch.save(split,QUAL/'engineering-16.pt')
        expected_rows=[update(learner) for _ in range(16)];expected=learner.checkpoint()
        restored=SequencePredictor(rows,norms,meta);restored.restore(torch.load(QUAL/'engineering-16.pt',map_location='cpu',weights_only=True));equal(split,restored.checkpoint())
        actual_rows=[update(restored) for _ in range(16)];equal(expected_rows,actual_rows);equal(expected,restored.checkpoint())
        optimizer_seconds=time.monotonic()-optimization_started
        for optimizer in expected['optimizers']:assert all(float(s['step'])==32 for s in optimizer['state'].values())
        for patch in (dict(algorithm='wrong'),dict(sampler='wrong'),dict(metadata={}),dict(fit_device='cuda'),dict(models=[]),dict(updates=-1)):
            try:restored.restore({**expected,**patch})
            except ValueError:pass
            else:raise AssertionError('Wrong method/data accepted')
        changed=copy.deepcopy(expected);changed['norms']['x_std'][0]+=1
        try:restored.restore(changed)
        except ValueError:pass
        else:raise AssertionError('Changed normalizers accepted')
        previous=json.loads((NATIVE/'report.json').read_text())
        from scripts.review_sequence_predictor import native_sequence_targets
        native_shape=native_sequence_targets(previous['cases'][:1]).shape;assert native_shape==(1,4,10,9)
        with np.load(NATIVE/'comparison.npz') as a:
            result,_=native_metrics(a['prediction'],a['actual'],np.array([c['initial_velocity'] for c in previous['cases']]),a['stratum'],previous['physical_falls'])
        for key in ('passed','accuracy_passed','predicted_improvers','confirmed_improvers','tiny_effect_count'):assert result[key]==previous[key],key
        for key in ('effect_error_ratio_median','effect_error_ratio_p90','improvement_spearman','confirmed_fraction'):np.testing.assert_allclose(result[key],previous[key],rtol=0,atol=1e-12)
        pins={}
        for p in ('configs/retained-controller.json','configs/readout-recovery-candidate.json'):
            pin=json.loads(Path(p).read_text());assert digest(pin['checkpoint'])==pin['checkpoint_sha256'];pins[p]=digest(p)
        paths=['human_fly/sequence_predictor.py','scripts/prepare_sequence_targets.py','scripts/train_sequence_predictor.py',
            'scripts/review_sequence_predictor.py','scripts/qualify_sequence_predictor.py','scripts/check_sequence_predictor_launcher.py',
            'scripts/start_sequence_predictor.py','scripts/sequence_predictor_review_alarm.py','ops/sequence-predictor-20261105.md','human_fly/direction_predictor.py','scripts/collect_predictor_directions.py','scripts/train_direction_predictor.py',
            'scripts/review_direction_predictor.py','scripts/qualify_direction_predictor.py','scripts/check_direction_predictor_launcher.py',
            'scripts/start_direction_predictor.py','scripts/direction_predictor_review_alarm.py','ops/direction-predictor-20261105.md','scripts/start_foot_predictor.py','scripts/foot_predictor_review_alarm.py','human_fly/foot_predictor.py','human_fly/predictor_feet.py','human_fly/foot_feedback.py','human_fly/steps.py',
            'scripts/train_foot_predictor.py','scripts/review_foot_predictor.py','scripts/qualify_foot_predictor.py',
            'scripts/check_foot_predictor_launcher.py','ops/foot-predictor-20261105.md','human_fly/intervention_predictor.py','human_fly/short_predictor.py','scripts/train_intervention_predictor.py',
            'scripts/review_intervention_predictor.py','scripts/qualify_intervention_predictor.py','scripts/check_intervention_predictor_launcher.py',
            'scripts/collect_predictor_interventions.py','scripts/qualify_short_predictor.py','human_fly/runtime.py','ops/intervention-predictor-20261105.md']
        report.update(passed=True,metadata=meta,mixture=[32,32],weighted_fit_normalization=True,actual_trace_rows_checked=12,
            exact_optimizer_rng_continuation=True,fresh_initializer_exact=True,causal_checks=causal_checks,native_sequence_routing_checked=True,independent_batch_maximum_difference=maximum_batch_difference,old_native_gate_metrics_reproduced=True,
            engineering_optimizer_seconds=optimizer_seconds,estimated_20000_iteration_seconds=optimizer_seconds/48*20000,engineering_weights_excluded=True,source_sha256={p:digest(p) for p in paths},sequence_report_sha256=digest(DATA/'report.json'),
            retained_pin_sha256=pins,elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        report['error']=repr(exc);(QUAL/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:(QUAL/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
