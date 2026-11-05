"""Qualify only the changed auxiliary loss; reuse sealed data/causality checks."""
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from human_fly.transition_sequence_predictor import QUAL,DATA,ROOT,TransitionSequencePredictor,dataset,transition_weights,transition_load_loss
from human_fly.state_sequence_predictor import StateSequencePredictor,dataset as previous_dataset
from human_fly.short_predictor import digest
from scripts.qualify_short_predictor import equal


def loss_checks():
    labels=torch.tensor([[[0.,1.],[1.,1.],[1.,0.],[float('nan'),1.],[0.,0.]]])
    mask=torch.isfinite(labels)
    wanted=torch.tensor([[[1.,1.],[4.,1.],[1.,4.],[0.,4.],[1.,4.]]])
    torch.testing.assert_close(transition_weights(labels,mask),wanted,rtol=0,atol=0)
    logits=torch.linspace(-1,1,10).reshape(1,5,2).requires_grad_()
    actual=transition_load_loss(logits,labels,mask)
    selected=labels[mask];values=logits[mask]
    expected=((torch.logaddexp(torch.zeros_like(values),values)-selected*values)*wanted[mask]).sum()/wanted.sum()
    torch.testing.assert_close(actual,expected)
    actual.backward();gradient=torch.zeros_like(logits)
    gradient[mask]=(logits.detach()[mask].sigmoid()-selected)*wanted[mask]/wanted.sum()
    torch.testing.assert_close(logits.grad,gradient)
    assert logits.grad[~mask].eq(0).all()
    missing=torch.full((2,10,2),float('nan'));none=torch.zeros_like(missing,dtype=torch.bool);signal=torch.randn_like(missing,requires_grad=True)
    loss=transition_load_loss(signal,missing,none);loss.backward();assert loss==0 and signal.grad.eq(0).all()
    constant=torch.zeros((1,10,2));valid=torch.ones_like(constant,dtype=torch.bool);signal=torch.randn_like(constant)
    torch.testing.assert_close(transition_load_loss(signal,constant,valid),F.binary_cross_entropy_with_logits(signal,constant))
    for value in (float('nan'),.5,-1.,2.):
        bad=constant.clone();bad[0,3,0]=value
        try:transition_load_loss(signal,bad,valid)
        except ValueError:pass
        else:raise AssertionError('Invalid present label accepted')
    return dict(hand_weights=True,hand_loss_and_gradient=True,both_transition_directions=True,first_frame_censored=True,
                missing_never_transition=True,all_missing_zero_gradient=True,constant_equals_original=True,invalid_labels_refused=True)


def main():
    torch.set_num_threads(1)
    audit=Path('artifacts/verification/transition-load-20261105/report.json');support=json.loads(audit.read_text())
    assert support['completed'] and support['loss_hypothesis_supported'] and not (audit.parent/'failure.json').exists()
    assert digest('ops/transition-load-audit-20261105.md')==support['spec_sha256'] and digest('scripts/audit_transition_load_errors.py')==support['source_sha256']
    QUAL.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(passed=False,actual_ensemble_iterations=0,member_updates=0,physical_decisions=0,actor_updates=0,production_weights=False)
    try:
        prior=Path('artifacts/verification/state-sequence-predictor-20261105/report.json');base=json.loads(prior.read_text());assert base['passed']
        for p,h in base['source_sha256'].items():assert digest(p)==h,p
        checks=loss_checks();rows,norms,meta=dataset();old_rows,old_norms,old_meta=previous_dataset()
        for split in rows:
            for key in rows[split]:np.testing.assert_array_equal(rows[split][key],old_rows[split][key])
        for key in norms:np.testing.assert_array_equal(norms[key],old_norms[key])
        assert {k:v for k,v in meta.items() if k not in ('load_transition_weight','load_transition_rule')}==old_meta
        del old_rows
        learner=TransitionSequencePredictor(rows,norms,meta);fresh=learner.checkpoint()
        old=StateSequencePredictor(rows,norms,old_meta);equal(fresh['models'],old.checkpoint()['models']);equal(fresh['optimizers'],old.checkpoint()['optimizers'])
        with torch.inference_mode():
            for new_model,old_model in zip(learner.models,old.models):
                x=torch.from_numpy(rows['validation']['x'][:12]);a,b=new_model.both(x);c,d=old_model.both(x)
                assert torch.equal(a,c) and torch.equal(b,d)
        del old
        begin=time.monotonic()
        def update(item):
            r=item.update();report['actual_ensemble_iterations']+=1;report['member_updates']+=3;assert r['mixture_counts']==[32,32];return r
        for _ in range(16):update(learner)
        split=learner.checkpoint();torch.save(split,QUAL/'engineering-16.pt')
        expected_rows=[update(learner) for _ in range(16)];expected=learner.checkpoint()
        restored=TransitionSequencePredictor(rows,norms,meta);restored.restore(torch.load(QUAL/'engineering-16.pt',map_location='cpu',weights_only=True));equal(split,restored.checkpoint())
        actual_rows=[update(restored) for _ in range(16)];equal(expected_rows,actual_rows);equal(expected,restored.checkpoint());elapsed=time.monotonic()-begin
        for optimizer in expected['optimizers']:assert all(float(s['step'])==32 for s in optimizer['state'].values())
        for patch in (dict(algorithm='wrong'),dict(sampler='wrong'),dict(metadata=old_meta),dict(metadata={**meta,'load_transition_weight':2.}),dict(fit_device='cuda'),dict(models=[]),dict(updates=-1)):
            try:restored.restore({**expected,**patch})
            except ValueError:pass
            else:raise AssertionError('Changed method/data accepted')
        bad=copy.deepcopy(expected);bad['norms']['x_std'][0]+=1
        try:restored.restore(bad)
        except ValueError:pass
        else:raise AssertionError('Changed normalization accepted')
        from scripts import review_transition_sequence_predictor as review
        assert review.ROOT==ROOT and review.TransitionSequencePredictor is TransitionSequencePredictor and review.dataset is dataset
        assert review.qualification.__module__=='scripts.train_transition_sequence_predictor'
        pins={}
        for p,h in base['retained_pin_sha256'].items():
            pin=json.loads(Path(p).read_text());assert digest(p)==h and digest(pin['checkpoint'])==pin['checkpoint_sha256'];pins[p]=h
        paths=list(base['source_sha256'])+['human_fly/transition_sequence_predictor.py','scripts/train_transition_sequence_predictor.py',
            'scripts/review_transition_sequence_predictor.py','scripts/qualify_transition_sequence_predictor.py',
            'scripts/check_transition_sequence_predictor_launcher.py','scripts/start_transition_sequence_predictor.py',
            'scripts/transition_sequence_predictor_review_alarm.py','ops/transition-sequence-predictor-20261105.md']
        report.update(passed=True,base_qualification_sha256=digest(prior),transition_audit_sha256=digest(audit),state_report_sha256=digest(DATA/'report.json'),metadata=meta,
            source_sha256={p:digest(p) for p in paths},retained_pin_sha256=pins,initial_model_weights_and_predictions_exact=True,
            prior_rows_norms_preserved_exact=True,loss_checks=checks,reused_prior_causal_and_data_checks=True,review_route_verified=True,
            exact_optimizer_rng_continuation=True,engineering_weights_excluded=True,engineering_optimizer_seconds=elapsed,
            estimated_20000_iteration_seconds=elapsed/48*20000,elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        report['error']=repr(exc);(QUAL/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:(QUAL/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
