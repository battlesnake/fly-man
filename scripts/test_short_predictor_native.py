"""Frozen model versus actual fixed native interventions; never policy training."""
from datetime import datetime
import json
from pathlib import Path
import time
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.stats import spearmanr
import torch

from human_fly.disturbances import FallMonitor
from human_fly.measurements import AlignedBalanceSampler
from human_fly.short_predictor import ROOT as PREDICTOR,DATA,ShortPredictor,dataset,feature,digest
from human_fly.runtime import ZONE
from scripts.train_short_predictor import qualification,verify_runtime

ROOT=Path('artifacts/dynamics/short-predictor-native-20261105')
SPEC=Path('ops/short-predictor-native-test-20261105.md')
BODY=Path('artifacts/verification/free-root-20261104/model.mjb')


def state(model,data):
    value=np.empty(mujoco.mj_stateSize(model,mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(model,data,value,mujoco.mjtState.mjSTATE_INTEGRATION);return value


def main():
    torch.set_num_threads(1);started=time.monotonic();qualified=qualification()
    trained=json.loads((PREDICTOR/'training/result.json').read_text());review=json.loads((PREDICTOR/'review/report.json').read_text())
    assert trained['completed_endpoint'] and trained['iterations']==20000 and review['prediction_gate_passed']
    assert trained['checkpoint_sha256']==review['checkpoint_sha256']==digest(trained['checkpoint'])
    verify_runtime(trained,PREDICTOR/'training')
    rows,norms,metadata=dataset();learner=ShortPredictor(rows,norms,metadata)
    learner.restore(torch.load(trained['checkpoint'],map_location='cpu',weights_only=True))
    for model in learner.models:model.eval();model.requires_grad_(False)
    model=mujoco.MjModel.from_binary_path(str(BODY));data=mujoco.MjData(model);view=mujoco.MjData(model)
    assert (model.nq,model.nv,model.nu)==(86,85,700) and abs(model.opt.timestep-.002)<1e-12
    root=model.body('pelvis').id;feet=[model.body('calcn_'+s).id for s in ('r','l')]
    bodies=[model.body(n).id for n in ('humerus_r','humerus_l','thoracic1')]
    sampler=AlignedBalanceSampler(SimpleNamespace(model=model,data=data,pelvis_id=root))
    groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups'];reps=np.array([g[0] for g in groups]);mapping=np.empty(700,dtype=int)
    for i,g in enumerate(groups):mapping[g]=i
    report=json.loads((DATA/'report.json').read_text());episodes=[e for e in report['episodes'] if e['split']=='validation'];assert len(episodes)==8
    directions=np.random.default_rng(56105).choice([-1.,1.],size=(2,138));envelope=np.sin(np.pi*(np.arange(10)+.5)/10)
    lower=1/(1+np.exp(7.5));upper=1/(1+np.exp(-2.5));cases=[]
    ROOT.mkdir(parents=True,exist_ok=False)
    output=dict(completed=False,passed=False,physical_decisions=0,actor_calls=0,teacher_calls=0,optimizer_updates=0,
        qualification_sha256=qualified,predictor_sha256=trained['checkpoint_sha256'],review_sha256=digest(PREDICTOR/'review/report.json'),
        data_sha256=digest(DATA/'report.json'),source_sha256=digest(__file__),spec_sha256=digest(SPEC),cases=[])
    output['native_source_sha256']={p:digest(p) for p in ('human_fly/measurements.py','human_fly/centroidal.py',
        'human_fly/steps.py','human_fly/balance.py','human_fly/disturbances.py')}
    output['body_sha256']=digest(BODY)
    (ROOT/'declaration.json').write_text(json.dumps(output,indent=2)+'\n')
    try:
        # Prepare every proposed sequence and frozen prediction before new physics.
        for e in episodes:
            with np.load(e['archive']) as archive:a={k:archive[k].copy() for k in archive.files}
            with np.load(e['source']) as source:states=source['integration_state'].copy()
            for begin in (25,65,85,140):
                assert a['prefall'][begin+10]
                controls=a['controls'][begin:begin+10].copy();sequences=[controls]
                for direction in (directions[0],-directions[0],directions[1]):
                    changed=np.clip(controls[:,reps]+.05*envelope[:,None]*direction[None],lower,upper)[:,mapping]
                    sequences.append(changed)
                force=a['force'][begin:begin+10];force_body=a['force_body'][begin:begin+10]
                x=np.asarray([feature(a['qpos'][begin],a['qvel'][begin],a['act'][begin],control,force,force_body,reps,bodies) for control in sequences])
                x=torch.from_numpy((x-norms['x_mean'])/norms['x_std'])
                with torch.inference_mode():pred=np.asarray([m(x).numpy()*norms['y_std']+norms['y_mean'] for m in learner.models])
                assert np.isfinite(pred).all()
                case=dict(id=f"{e['family']}-{e['seed']}-{begin}",family=e['family'],seed=e['seed'],index=begin,stratum=str(a['stratum'][begin]),
                    source=e,initial_state=states[begin],initial_heel=a['heel_positions'][begin],initial_velocity=a['qvel'][begin,:3],
                    expected={key:a[key][begin:begin+11] for key in ('qpos','qvel','act')},sequences=np.asarray(sequences),
                    force=force,force_body=force_body,predictions=pred,branches=[])
                cases.append(case)
        assert len(cases)==32
        np.savez_compressed(ROOT/'frozen-proposals.npz',case_id=[c['id'] for c in cases],
            controls=[c['sequences'] for c in cases],force=[c['force'] for c in cases],force_body=[c['force_body'] for c in cases],
            predictions=[c['predictions'] for c in cases],initial_state=[c['initial_state'] for c in cases],directions=directions)
        output['proposals_sha256']=digest(ROOT/'frozen-proposals.npz')

        def run(case,variant,repeat=False):
            name=('repeat' if repeat else f'proposal-{variant}');folder=ROOT/case['id']/name;folder.mkdir(parents=True)
            mujoco.mj_resetData(model,data);mujoco.mj_setState(model,data,case['initial_state'],mujoco.mjtState.mjSTATE_INTEGRATION)
            np.testing.assert_array_equal(state(model,data),case['initial_state'])
            assert not np.any(data.qfrc_applied)
            def refresh():
                mujoco.mj_setState(model,view,state(model,data),mujoco.mjtState.mjSTATE_INTEGRATION)
                mujoco.mj_fwdPosition(model,view);mujoco.mj_fwdVelocity(model,view)
            refresh();monitor=FallMonitor(SimpleNamespace(model=model,data=view,pelvis_id=root));monitor.sample()
            assert monitor.first is None and view.xpos[root,2]>=.4
            t0=float(data.time);traces=dict(integration_state=[state(model,data)],qpos=[data.qpos.copy()],qvel=[data.qvel.copy()],act=[data.act.copy()],
                heel=[view.xpos[feet].copy()],time=[0.]);measurements=[];fall=None
            for k in range(10):
                before=state(model,data);warnings=data.warning.number.copy();t=float(data.time)
                data.ctrl[:]=case['sequences'][variant,k];data.xfrc_applied[:]=0
                data.xfrc_applied[case['force_body'][k],:3]=case['force'][k]
                mujoco.mj_step(model,data,nstep=10);output['physical_decisions']+=1
                changes=data.warning.number-warnings
                if (abs(float(data.time)-t-.02)>1e-8 or np.any(changes) or
                    not all(np.isfinite(getattr(data,key)).all() for key in ('qpos','qvel','act')) or np.abs(data.qvel).max()>500):
                    np.savez_compressed(folder/'invalid.npz',before=before,after=state(model,data),controls=data.ctrl.copy(),warnings=changes)
                    raise RuntimeError(f'Invalid native state: {case["id"]}/{name}/{k}')
                saved=state(model,data);measurements.append(sampler.sample())
                np.testing.assert_array_equal(state(model,data),saved)
                refresh();monitor.sample()
                if fall is None and (monitor.first is not None or view.xpos[root,2]<.4):fall=float(data.time-t0)
                for key in ('qpos','qvel','act'):traces[key].append(getattr(data,key).copy())
                traces['integration_state'].append(saved);traces['time'].append(float(data.time-t0));traces['heel'].append(view.xpos[feet].copy())
            traces={k:np.asarray(v) for k,v in traces.items()}
            np.savez_compressed(folder/'traces.npz',**traces,controls=case['sequences'][variant],force=case['force'],
                force_body=case['force_body'],force_time=traces['integration_state'][:-1,0])
            (folder/'measurements.json').write_text(json.dumps(measurements)+'\n')
            if variant==0:
                for key in ('qpos','qvel','act'):np.testing.assert_allclose(traces[key],case['expected'][key],rtol=0,atol=1e-10)
            target=np.r_[(traces['heel'][-1]-case['initial_heel']).reshape(-1),traces['qvel'][-1,:3]-case['initial_velocity']]
            result=dict(path=str(folder),variant=variant,repeat=repeat,target=target.tolist(),fall_time=fall,
                trace_sha256=digest(folder/'traces.npz'),measurements_sha256=digest(folder/'measurements.json'),
                root_velocity_objective=float(np.sum((traces['qvel'][-1,:3]-[1,0,0])**2)))
            (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n')
            return result,traces

        # Baseline reproduction is an engineering prerequisite, never model selection.
        repeated=set()
        for case in cases:
            base,traces=run(case,0);case['branches'].append(base)
            if case['index']==65 and case['family'] not in repeated:
                result,again=run(case,0,repeat=True)
                for key in traces:np.testing.assert_array_equal(traces[key],again[key])
                repeated.add(case['family'])
        assert len(repeated)==4 and output['physical_decisions']==360
        output.update(baseline_checks=32,exact_repeat_checks=4,baseline_parity_passed=True)
        (ROOT/'baseline-qualification.json').write_text(json.dumps(output,indent=2)+'\n')
        for case in cases:
            for variant in (1,2,3):case['branches'].append(run(case,variant)[0])
            output['cases'].append({k:case[k] for k in ('id','family','seed','index','stratum','branches')}|
                dict(predictions=case['predictions'].tolist(),initial_velocity=case['initial_velocity'].tolist()))
            (ROOT/'report.json').write_text(json.dumps(output,indent=2)+'\n')
        assert output['physical_decisions']==1320
        predicted=np.asarray([c['predictions'].mean(0) for c in cases]);actual=np.asarray([[b['target'] for b in c['branches']] for c in cases])
        delta=predicted-actual;heel=np.linalg.norm(delta[:,:,:6].reshape(32,4,2,3),axis=3).mean(2);vel=np.linalg.norm(delta[:,:,6:],axis=2)
        strata={};accuracy=True
        for name in sorted(set(c['stratum'] for c in cases)):
            mask=np.array([c['stratum']==name for c in cases]);h=heel[mask].ravel();v=vel[mask].ravel()
            ok=bool(np.median(h)<=.02 and np.quantile(h,.9)<=.06 and np.median(v)<=.2 and np.quantile(v,.9)<=.5)
            accuracy=accuracy and ok;strata[name]=dict(proposals=len(h),median_heel_m=float(np.median(h)),p90_heel_m=float(np.quantile(h,.9)),
                median_velocity_mps=float(np.median(v)),p90_velocity_mps=float(np.quantile(v,.9)),passed=ok)
        scale=np.array([.02]*6+[.2]*3);p_effect=(predicted[:,1:]-predicted[:,:1])/scale;a_effect=(actual[:,1:]-actual[:,:1])/scale
        strength=np.linalg.norm(a_effect,axis=2);ratio=np.linalg.norm(p_effect-a_effect,axis=2)/np.maximum(strength,1e-8)
        initial=np.asarray([c['initial_velocity'] for c in cases])[:,None,:]
        pred_j=np.sum((initial+predicted[:,:,6:]-[1,0,0])**2,axis=2);actual_j=np.sum((initial+actual[:,:,6:]-[1,0,0])**2,axis=2)
        pred_gain=(pred_j[:,:1]-pred_j[:,1:]).ravel();actual_gain=(actual_j[:,:1]-actual_j[:,1:]).ravel()
        correlation=float(spearmanr(pred_gain,actual_gain).statistic);assert np.isfinite(correlation)
        improving=pred_gain>1e-4;count=int(improving.sum());confirmed=int(np.sum(actual_gain[improving]>1e-4));fraction=confirmed/count if count else 0.
        falls=sum(b['fall_time'] is not None for c in cases for b in c['branches'])
        passed=bool(accuracy and not falls and np.median(ratio)<=.8 and correlation>=.6 and count>=10 and fraction>=.7)
        np.savez_compressed(ROOT/'comparison.npz',prediction=predicted,actual=actual,predicted_gain=pred_gain,actual_gain=actual_gain,
            effect_error_ratio=ratio,effect_strength=strength,heel_error=heel,velocity_error=vel,stratum=[c['stratum'] for c in cases],case_id=[c['id'] for c in cases])
        output.update(completed=True,passed=passed,created_at=datetime.now(ZONE).isoformat(),elapsed_seconds=time.monotonic()-started,
            accuracy_passed=accuracy,strata=strata,physical_falls=falls,numerical_invalids=0,
            effect_error_ratio_median=float(np.median(ratio)),effect_error_ratio_p90=float(np.quantile(ratio,.9)),
            tiny_effect_count=int(np.sum(strength<1e-3)),effect_strength_median=float(np.median(strength)),
            improvement_spearman=correlation,predicted_improvers=count,confirmed_improvers=confirmed,confirmed_fraction=fraction,
            scope='Fixed200ms native intervention prediction only, not learned recovery, policy optimization or long-run balance. Contact forecasts not tested.')
    except BaseException as exc:
        output['error']=repr(exc);(ROOT/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:(ROOT/'report.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps({k:v for k,v in output.items() if k!='cases'}),flush=True)


if __name__=='__main__':main()
