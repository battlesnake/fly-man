"""Qualify the analytic output shortcut and actual optimizer/RNG continuation."""
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from human_fly.residual_sequence_predictor import QUAL, DATA, ROOT, ResidualSequencePredictor, dataset, RULE
from human_fly.transition_sequence_predictor import TransitionSequencePredictor, dataset as previous_dataset
from human_fly.short_predictor import digest
from scripts.qualify_short_predictor import equal


def reconstruction_checks(learner, old, rows, norms):
    # Fitting rows only; the old model is fresh, never a rejected checkpoint.
    indices=np.r_[np.arange(16),7269+np.arange(16)]
    x=torch.from_numpy(rows['fit']['x'][indices].copy())
    raw=rows['fit']['raw_x'][indices].astype(np.float64)
    feet=raw[:,-28:]
    velocity=np.concatenate([feet[:,6:9],feet[:,20:23]],axis=1)
    baseline=np.arange(1,11)[None,:,None]*.02*velocity[:,None,:]
    mean=norms['y_mean'].reshape(10,9);scale=norms['y_std'].reshape(10,9)
    expected_offset=np.zeros((len(x),10,9))
    expected_offset[:,:,:6]=(baseline-mean[None,:,:6])/scale[None,:,:6]
    max_error=0.
    with torch.inference_mode():
        for model,prior in zip(learner.models,old.models):
            equal(dict(model.named_parameters()),dict(prior.named_parameters()))
            original,old_load=prior.both(x);changed,new_load=model.both(x)
            assert torch.equal(old_load,new_load)
            assert torch.equal(original.reshape(-1,10,9)[:,:,6:],changed.reshape(-1,10,9)[:,:,6:])
            np.testing.assert_allclose(model.offset(x).numpy().reshape(-1,10,9),expected_offset,atol=3e-6,rtol=2e-6)
            actual=changed.numpy().reshape(-1,10,9)*scale+mean
            wanted=original.numpy().reshape(-1,10,9)*scale+mean
            wanted[:,:,:6]=baseline+original.numpy().reshape(-1,10,9)[:,:,:6]*scale[None,:,:6]
            error=float(np.max(np.abs(actual-wanted)));assert error<2e-7;max_error=max(max_error,error)
            assert torch.equal(model(x),changed)
            # Future controls/forces cannot affect an earlier forecast.
            altered=x.clone()
            altered[:,871:2251].reshape(-1,10,138)[:,5:]+=2.
            altered[:,2251:2341].reshape(-1,10,9)[:,5:]-=3.
            physical,loads=model.both(altered)
            assert torch.equal(physical.reshape(-1,10,9)[:,:5],changed.reshape(-1,10,9)[:,:5])
            assert torch.equal(loads[:,:5],new_load[:,:5])
        zero=copy.deepcopy(learner.models[0]);zero.head.weight.zero_();zero.head.bias.zero_()
        predicted=zero(x).numpy().reshape(-1,10,9)*scale+mean
        np.testing.assert_allclose(predicted[:,:,:6],baseline,atol=1e-7,rtol=1e-6)
        np.testing.assert_array_equal(predicted[:,:,6:],np.broadcast_to(mean[None,:,6:],predicted[:,:,6:].shape))
    # Two independent expressions of the SAME original normalized MSE and gradient.
    model=learner.models[0];head=torch.linspace(-.2,.3,len(x)*90).reshape(len(x),90).requires_grad_()
    target=torch.from_numpy(rows['fit']['y'][indices].copy())
    offset=model.offset(x).detach()
    full=(head+offset-target).square().mean()
    residual_target=torch.from_numpy(((rows['fit']['raw_y'][indices].reshape(-1,10,9).astype(np.float64)-np.concatenate([baseline,np.zeros((len(x),10,3))],axis=-1))/scale[None]).astype(np.float32))
    residual_target[:,:,6:]=target.reshape(-1,10,9)[:,:,6:]
    independent=(head.reshape(-1,10,9)-residual_target).square().mean()
    torch.testing.assert_close(full,independent,rtol=2e-6,atol=1e-6)
    a=torch.autograd.grad(full,head,retain_graph=True)[0];b=torch.autograd.grad(independent,head)[0]
    torch.testing.assert_close(a,b,rtol=2e-5,atol=1e-8)
    return dict(raw_unit_max_error=max_error,zero_head_velocity_baseline=True,root_and_load_initial_exact=True,
                fresh_parameters_exact=True,original_loss_scale_and_gradient=True,future_command_force_prefix_exact=True,
                forward_and_both_exact=True,fitting_cases=len(x),new_physical_decisions=0)


def main():
    torch.set_num_threads(1)
    audit=Path('artifacts/verification/velocity-residual-20261106/report.json');support=json.loads(audit.read_text())
    assert support['completed'] and support['residual_hypothesis_supported'] and not (audit.parent/'failure.json').exists()
    assert digest('ops/velocity-residual-audit-20261106.md')==support['spec_sha256']
    assert digest('scripts/audit_velocity_residual.py')==support['source_sha256']
    QUAL.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(passed=False,actual_ensemble_iterations=0,member_updates=0,physical_decisions=0,actor_updates=0,production_weights=False)
    try:
        prior=Path('artifacts/verification/transition-sequence-predictor-20261105/report.json');base=json.loads(prior.read_text());assert base['passed']
        for p,h in base['source_sha256'].items():assert digest(p)==h,p
        rows,norms,meta=dataset();old_rows,old_norms,old_meta=previous_dataset()
        for split in rows:
            for key in rows[split]:np.testing.assert_array_equal(rows[split][key],old_rows[split][key])
        for key in norms:np.testing.assert_array_equal(norms[key],old_norms[key])
        assert {k:v for k,v in meta.items() if k!='heel_output_rule'}==old_meta and meta['heel_output_rule']==RULE
        del old_rows
        learner=ResidualSequencePredictor(rows,norms,meta);old=TransitionSequencePredictor(rows,norms,old_meta)
        checks=reconstruction_checks(learner,old,rows,norms)
        equal(learner.checkpoint()['optimizers'],old.checkpoint()['optimizers']);del old
        begin=time.monotonic()
        def update(item):
            r=item.update();report['actual_ensemble_iterations']+=1;report['member_updates']+=3;assert r['mixture_counts']==[32,32];return r
        for _ in range(16):update(learner)
        split=learner.checkpoint();torch.save(split,QUAL/'engineering-16.pt')
        expected_rows=[update(learner) for _ in range(16)];expected=learner.checkpoint()
        restored=ResidualSequencePredictor(rows,norms,meta)
        restored.restore(torch.load(QUAL/'engineering-16.pt',map_location='cpu',weights_only=True));equal(split,restored.checkpoint())
        actual_rows=[update(restored) for _ in range(16)];equal(expected_rows,actual_rows);equal(expected,restored.checkpoint());elapsed=time.monotonic()-begin
        for optimizer in expected['optimizers']:assert all(float(s['step'])==32 for s in optimizer['state'].values())
        for patch in (dict(algorithm='wrong'),dict(sampler='wrong'),dict(metadata=old_meta),dict(metadata={**meta,'heel_output_rule':'wrong'}),dict(fit_device='cuda'),dict(models=[]),dict(updates=-1)):
            try:restored.restore({**expected,**patch})
            except ValueError:pass
            else:raise AssertionError('Changed method/data accepted')
        for name in dict(restored.models[0].named_buffers()):
            bad=copy.deepcopy(expected);bad['models'][0][name].reshape(-1)[0]+=.01
            try:restored.restore(bad)
            except ValueError:pass
            else:raise AssertionError('Changed fixed reconstruction accepted')
        bad=copy.deepcopy(expected);bad['norms']['x_std'][0]+=1
        try:restored.restore(bad)
        except ValueError:pass
        else:raise AssertionError('Changed normalization accepted')
        from scripts import review_residual_sequence_predictor as review
        assert review.ROOT==ROOT and review.ResidualSequencePredictor is ResidualSequencePredictor and review.dataset is dataset
        assert review.qualification.__module__=='scripts.train_residual_sequence_predictor'
        pins={}
        for p,h in base['retained_pin_sha256'].items():
            pin=json.loads(Path(p).read_text());assert digest(p)==h and digest(pin['checkpoint'])==pin['checkpoint_sha256'];pins[p]=h
        paths=list(base['source_sha256'])+['human_fly/residual_sequence_predictor.py','scripts/train_residual_sequence_predictor.py',
            'scripts/review_residual_sequence_predictor.py','scripts/qualify_residual_sequence_predictor.py',
            'scripts/check_residual_sequence_predictor_launcher.py','scripts/start_residual_sequence_predictor.py',
            'scripts/residual_sequence_predictor_review_alarm.py','ops/residual-sequence-predictor-20261106.md']
        report.update(passed=True,base_qualification_sha256=digest(prior),velocity_audit_sha256=digest(audit),state_report_sha256=digest(DATA/'report.json'),metadata=meta,
            source_sha256={p:digest(p) for p in paths},retained_pin_sha256=pins,prior_rows_norms_preserved_exact=True,
            reconstruction_checks=checks,reused_prior_causal_data_and_weighted_loss_checks=True,review_route_verified=True,
            exact_optimizer_rng_continuation=True,fixed_buffers_refused=True,engineering_weights_excluded=True,engineering_optimizer_seconds=elapsed,
            estimated_20000_iteration_seconds=elapsed/48*20000,elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        report['error']=repr(exc);(QUAL/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:(QUAL/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
