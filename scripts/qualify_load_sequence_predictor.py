"""Changed auxiliary supervision: actual optimizer/RNG and masking qualification."""
import copy
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from human_fly.load_sequence_predictor import QUAL,DATA,LoadSequencePredictor,masked_load_loss,dataset
from human_fly.sequence_predictor import SequencePredictor
from human_fly.short_predictor import digest
from human_fly.predictor_load_review import native_load_targets,load_metrics,match_onsets
from scripts.qualify_short_predictor import equal


def main():
    torch.set_num_threads(1);QUAL.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(passed=False,actual_ensemble_iterations=0,member_updates=0,physical_decisions=0,actor_updates=0,production_weights=False)
    try:
        prior=Path('artifacts/verification/sequence-predictor-20261105/report.json');base=json.loads(prior.read_text());assert base['passed']
        for p,h in base['source_sha256'].items():assert digest(p)==h,p
        rows,norms,meta=dataset();n=meta['original_fit_windows'];learner=LoadSequencePredictor(rows,norms,meta)
        fresh=learner.checkpoint();old=SequencePredictor(rows,norms,meta)
        x=torch.from_numpy(rows['fit']['x'][[0,102,n,n+20]])
        with torch.inference_mode():
            for new,reference in zip(learner.models,old.models):
                assert torch.equal(new(x),reference(x))
                assert torch.count_nonzero(new.both(x)[1])==0
                for k,v in reference.state_dict().items():assert torch.equal(v,new.state_dict()[k])
        del old
        reference=LoadSequencePredictor(rows,norms,meta);equal(fresh,reference.checkpoint());del reference
        # Missing NaNs cannot enter BCE or gradients; changing masked labels has no effect.
        logits=torch.tensor([[[.2,-.3]],[[.8,.1]]],requires_grad=True)
        labels=torch.tensor([[[float('nan'),float('nan')]],[[1.,0.]]]);mask=torch.isfinite(labels)
        loss=masked_load_loss(logits,labels,mask);expected=F.binary_cross_entropy_with_logits(logits[1:],labels[1:]);assert torch.equal(loss,expected)
        loss.backward();assert torch.count_nonzero(logits.grad[:1])==0 and torch.isfinite(logits.grad).all()
        changed=labels.clone();changed[~mask]=999.;assert torch.equal(masked_load_loss(logits,changed,mask),loss)
        empty=masked_load_loss(logits,labels,torch.zeros_like(mask));assert float(empty.detach())==0
        try:masked_load_loss(logits,labels,torch.ones_like(mask))
        except ValueError:pass
        else:raise AssertionError('Missing load treated as real label')
        # Counterexamples, boundary tolerance, and censoring, independent of model fitting.
        a=np.array([0,0,0,0,1,1,1,1,1,1],bool)
        checks=[(a,a,1,0,0), (np.r_[np.zeros(6),np.ones(4)],a,1,0,0),
                (np.r_[np.zeros(7),np.ones(3)],a,0,1,1), (np.zeros(10),a,0,1,0),
                (a,np.zeros(10),0,0,1), (np.ones(10),np.ones(10),0,0,0)]
        for p,t,matched,missing,spurious in checks:
            r=match_onsets(p,t);assert (r['matched'],r['missing'],r['spurious'])==(matched,missing,spurious)
        assert match_onsets(np.ones(10),np.ones(10))['observed_left_censored']
        native=json.loads(Path('artifacts/dynamics/short-predictor-native-20261105/report.json').read_text())
        target=native_load_targets(native['cases'],meta['load_threshold_newtons']);strata=np.array([c['stratum'] for c in native['cases']])
        perfect=load_metrics(target.astype(float),target,strata);assert perfect['passed'] and perfect['onsets']['f1']==1
        inverted=load_metrics(1-target.astype(float),target,strata);assert not inverted['passed']
        begin=time.monotonic()
        def update(item):
            r=item.update();report['actual_ensemble_iterations']+=1;report['member_updates']+=3;assert r['mixture_counts']==[32,32];return r
        for _ in range(16):update(learner)
        split=learner.checkpoint();torch.save(split,QUAL/'engineering-16.pt')
        expected_rows=[update(learner) for _ in range(16)];expected=learner.checkpoint()
        restored=LoadSequencePredictor(rows,norms,meta);restored.restore(torch.load(QUAL/'engineering-16.pt',map_location='cpu',weights_only=True));equal(split,restored.checkpoint())
        actual_rows=[update(restored) for _ in range(16)];equal(expected_rows,actual_rows);equal(expected,restored.checkpoint())
        elapsed=time.monotonic()-begin
        for optimizer in expected['optimizers']:assert all(float(s['step'])==32 for s in optimizer['state'].values())
        for model in restored.models:assert torch.count_nonzero(model.load_head.weight)>0
        for patch in (dict(algorithm='wrong'),dict(sampler='wrong'),dict(metadata={}),dict(fit_device='cuda'),dict(models=[]),dict(updates=-1)):
            try:restored.restore({**expected,**patch})
            except ValueError:pass
            else:raise AssertionError('Wrong method accepted')
        bad=copy.deepcopy(expected);bad['norms']['x_std'][0]+=1
        try:restored.restore(bad)
        except ValueError:pass
        else:raise AssertionError('Changed normalization accepted')
        # Both physical and load outputs remain causal after actual learning.
        with torch.inference_mode():
            for model in restored.models:
                original=model.both(x);changed=x.clone();controls=changed[:,871:2251].reshape(-1,10,138).clone();controls[:,5:]+=.3;changed[:,871:2251]=controls.reshape(-1,1380)
                altered=model.both(changed)
                assert torch.equal(original[0].reshape(-1,10,9)[:,:5],altered[0].reshape(-1,10,9)[:,:5])
                assert torch.equal(original[1][:,:5],altered[1][:,:5])
        from scripts.review_load_sequence_predictor import native_sequence_targets
        assert native_sequence_targets(native['cases'][:1]).shape==(1,4,10,9)
        pins={}
        for p in base['retained_pin_sha256']:
            pin=json.loads(Path(p).read_text());assert digest(pin['checkpoint'])==pin['checkpoint_sha256'];pins[p]=digest(p)
        paths=list(base['source_sha256'])+['human_fly/load_sequence_predictor.py','human_fly/predictor_load_review.py',
            'scripts/prepare_load_sequence_targets.py','scripts/train_load_sequence_predictor.py','scripts/review_load_sequence_predictor.py',
            'scripts/qualify_load_sequence_predictor.py','scripts/check_load_sequence_predictor_launcher.py',
            'scripts/start_load_sequence_predictor.py','scripts/load_sequence_predictor_review_alarm.py','ops/load-sequence-predictor-20261105.md']
        report.update(passed=True,base_qualification_sha256=digest(prior),load_report_sha256=digest(DATA/'report.json'),metadata=meta,
            source_sha256={p:digest(p) for p in paths},retained_pin_sha256=pins,initial_physical_parity_exact=True,
            masked_labels_and_gradients_verified=True,synthetic_event_checks=len(checks)+2,native_load_targets_verified=128,
            perfect_target_metrics_passed=perfect['passed'],observed_native_onsets=perfect['onsets']['observed'],
            exact_optimizer_rng_continuation=True,engineering_weights_excluded=True,trained_causal_checks=3,
            engineering_optimizer_seconds=elapsed,estimated_20000_iteration_seconds=elapsed/48*20000,elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        report['error']=repr(exc);(QUAL/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:(QUAL/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
