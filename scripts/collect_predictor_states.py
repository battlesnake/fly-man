"""Native intervention data from fitting seeds only; no teacher/actor/optimizer."""
from datetime import datetime
import json
from pathlib import Path
import time
from types import SimpleNamespace

import mujoco
import numpy as np

from human_fly.disturbances import FallMonitor
from human_fly.measurements import AlignedBalanceSampler
from human_fly.runtime import ZONE
from human_fly.short_predictor import DATA,digest
from human_fly.foot_predictor import feature
from scripts.test_short_predictor_native import state,BODY

ROOT=Path('artifacts/dynamics/state-data-20261105')
PREVIOUS=Path('artifacts/dynamics/intervention-data-20261105')
SPEC=Path('ops/state-sequence-predictor-20261105.md')


def main():
    started=time.monotonic();source=json.loads((DATA/'report.json').read_text())
    assert source['passed'] and digest(BODY)==source['body_sha256']
    native=Path('artifacts/dynamics/short-predictor-native-20261105/report.json');old=json.loads(native.read_text())
    assert old['completed'] and old['baseline_parity_passed'] and old['physical_decisions']==1320
    episodes=[e for e in source['episodes'] if e['split']=='fit'];assert len(episodes)==32
    assert all(e['seed'] not in (24,25,32) for e in episodes)
    model=mujoco.MjModel.from_binary_path(str(BODY));data=mujoco.MjData(model);view=mujoco.MjData(model)
    root=model.body('pelvis').id;feet=[model.body('calcn_'+s).id for s in ('r','l')]
    bodies=[model.body(n).id for n in ('humerus_r','humerus_l','thoracic1')]
    sampler=AlignedBalanceSampler(SimpleNamespace(model=model,data=data,pelvis_id=root))
    groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups'];reps=np.array([g[0] for g in groups]);mapping=np.empty(700,dtype=int)
    for i,g in enumerate(groups):mapping[g]=i
    rng=np.random.default_rng(56108);envelope=np.sin(np.pi*(np.arange(10)+.5)/10)
    lower=1/(1+np.exp(7.5));upper=1/(1+np.exp(-2.5));cases=[]
    ROOT.mkdir(parents=True,exist_ok=False)
    report=dict(completed=False,admitted=False,physical_decisions=0,baseline_decisions=0,intervention_decisions=0,
        actor_calls=0,teacher_calls=0,optimizer_updates=0,baseline_checks=0,rows=[],physical_falls=0,
        source_report_sha256=digest(DATA/'report.json'),native_review_sha256=digest(native),body_sha256=digest(BODY),
        source_sha256=digest(__file__),spec_sha256=digest(SPEC),group_sha256=digest('configs/fullbody-muscle-groups.json'))
    def refresh():
        mujoco.mj_setState(model,view,state(model,data),mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_fwdPosition(model,view);mujoco.mj_fwdVelocity(model,view)
    try:
        for episode,e in enumerate(episodes):
            assert digest(e['source'])==e['source_sha256'] and digest(e['archive'])==e['archive_sha256']
            with np.load(e['archive']) as z:a={k:z[k].copy() for k in z.files}
            with np.load(e['source']) as z:states=z['integration_state'].copy()
            eligible=[i for i in range(len(a['prefall'])-20) if a['prefall'][i+20] and a['qpos'][i,2]>=.65 and i not in (25,65,85,140)]
            assert len(eligible)>=8
            selected=np.asarray(eligible)[np.rint(np.linspace(0,len(eligible)-1,8)).astype(int)];assert len(set(selected))==8
            for begin in selected:
                begin=int(begin)
                controls=a['controls'][begin:begin+10].copy();directions=rng.choice([-1.,1.],size=(3,138));proposals=[]
                for direction,amplitude in zip(directions,(.01,.025,.05)):
                    for sign in (1,-1):proposals.append(np.clip(controls[:,reps]+sign*amplitude*envelope[:,None]*direction,lower,upper)[:,mapping])
                case=dict(id=f"{e['family']}-{e['seed']}-{begin}",source=e,episode=episode,index=begin,initial=states[begin],
                    qpos=a['qpos'][begin],qvel=a['qvel'][begin],act=a['act'][begin],heel=a['heel_positions'][begin],
                    expected={k:a[k][begin:begin+11] for k in ('qpos','qvel','act')},base=controls,proposals=np.asarray(proposals),
                    force=a['force'][begin:begin+10],force_body=a['force_body'][begin:begin+10])
                cases.append(case)
        assert len(cases)==256
        old=json.loads((PREVIOUS/'report.json').read_text());assert old['completed'] and old['admitted'] and old['baseline_checks']==4 and old['numerical_invalids']==0
        assert digest('scripts/collect_predictor_interventions.py')==old['source_sha256']
        previous_plan=json.loads((PREVIOUS/'plan.json').read_text());assert digest(PREVIOUS/'plan.json')==old['plan_sha256']
        assert len(cases)==256
        report['reused_baseline_report_sha256']=digest(PREVIOUS/'report.json')
        report['reused_baseline_checks']=4
        plan=dict(starts=len(cases),proposals=6*len(cases),maximum_decisions=60*len(cases),
            cases=[dict(id=c['id'],seed=c['source']['seed'],index=c['index'],source_sha256=c['source']['source_sha256']) for c in cases])
        assert not {c['id'] for c in plan['cases']} & {c['id'] for c in previous_plan['cases']}
        assert all(c['index'] not in (25,65,85,140) for c in plan['cases'])
        np.savez_compressed(ROOT/'proposals.npz',controls=np.array([c['proposals'] for c in cases]),case_id=np.array([c['id'] for c in cases]))
        report['proposals_sha256']=digest(ROOT/'proposals.npz')
        (ROOT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');report['plan_sha256']=digest(ROOT/'plan.json')
        def run(case,control,name,baseline=False):
            folder=ROOT/case['id']/name;folder.mkdir(parents=True)
            mujoco.mj_resetData(model,data);mujoco.mj_setState(model,data,case['initial'],mujoco.mjtState.mjSTATE_INTEGRATION)
            np.testing.assert_array_equal(state(model,data),case['initial']);assert not np.any(data.qfrc_applied)
            refresh();monitor=FallMonitor(SimpleNamespace(model=model,data=view,pelvis_id=root));monitor.sample();assert monitor.first is None
            t0=float(data.time);fall=None
            arrays={k:[getattr(data,k).copy()] for k in ('qpos','qvel','act')};arrays.update(integration_state=[state(model,data)],heel=[view.xpos[feet].copy()],time=[t0])
            balance={k:[] for k in ('com','com_velocity','angular_momentum','foot_load','foot_clearance','contact_time')}
            for k in range(10):
                before=state(model,data);warnings=data.warning.number.copy();t=float(data.time)
                data.ctrl[:]=control[k];data.xfrc_applied[:]=0;data.xfrc_applied[case['force_body'][k],:3]=case['force'][k]
                mujoco.mj_step(model,data,nstep=10);report['physical_decisions']+=1
                report['baseline_decisions' if baseline else 'intervention_decisions']+=1
                changes=data.warning.number-warnings
                if (abs(float(data.time)-t-.02)>1e-8 or np.any(changes) or not all(np.isfinite(getattr(data,key)).all() for key in ('qpos','qvel','act')) or np.abs(data.qvel).max()>500):
                    np.savez_compressed(folder/'invalid.npz',before=before,after=state(model,data),controls=data.ctrl.copy(),warnings=changes)
                    raise RuntimeError(f'Invalid intervention physics: {case["id"]}/{name}/{k}')
                saved=state(model,data);measured=sampler.sample();np.testing.assert_array_equal(state(model,data),saved)
                refresh();monitor.sample()
                if fall is None and (monitor.first is not None or view.xpos[root,2]<.4):fall=float(data.time-t0)
                for key in ('qpos','qvel','act'):arrays[key].append(getattr(data,key).copy())
                arrays['integration_state'].append(saved);arrays['heel'].append(view.xpos[feet].copy());arrays['time'].append(float(data.time))
                for key,mkey in (('com','com_world'),('com_velocity','com_velocity_world'),('angular_momentum','whole_body_angular_momentum')):balance[key].append(measured[mkey])
                balance['foot_load'].append([measured['feet'][s]['normal_force_newtons'] for s in ('r','l')])
                balance['foot_clearance'].append([measured['feet'][s]['clearance_m'] for s in ('r','l')]);balance['contact_time'].append(measured['contact_solver']['time'])
            arrays={k:np.asarray(v) for k,v in arrays.items()};balance={k:np.asarray(v) for k,v in balance.items()}
            np.savez_compressed(folder/'traces.npz',**arrays,**balance,controls=control,force=case['force'],force_body=case['force_body'],force_time=arrays['time'][:-1])
            if baseline:
                for key in ('qpos','qvel','act'):np.testing.assert_allclose(arrays[key],case['expected'][key],rtol=0,atol=1e-10)
            target=np.r_[(arrays['heel'][-1]-case['heel']).reshape(-1),arrays['qvel'][-1,:3]-case['qvel'][:3]].astype(np.float32)
            return target,dict(path=str(folder),trace_sha256=digest(folder/'traces.npz'),fall_time=fall)
        assert report['baseline_decisions']==0
        x=[];y=[]
        for case in cases:
            for variant,control in enumerate(case['proposals']):
                raw=feature(case['qpos'],case['qvel'],case['act'],control,case['force'],case['force_body'],reps,bodies)
                target,result=run(case,control,f'variant-{variant}')
                x.append(raw);y.append(target);report['physical_falls']+=int(result['fall_time'] is not None)
                report['rows'].append(dict(case_id=case['id'],seed=case['source']['seed'],family=case['source']['family'],index=case['index'],variant=variant,
                    amplitude=(.01,.025,.05)[variant//2],sign=1 if variant%2==0 else -1,**result))
            print(json.dumps(dict(completed_starts=len(x)//6,total_starts=len(cases),physical_decisions=report['physical_decisions'])),flush=True)
        assert report['physical_decisions']==60*len(cases)==15360
        arrays=dict(x=np.asarray(x),y=np.asarray(y),seed=np.array([r['seed'] for r in report['rows']]))
        assert arrays['x'].shape==(6*len(cases),2369) and arrays['y'].shape==(6*len(cases),9)
        assert np.isfinite(arrays['x']).all() and np.isfinite(arrays['y']).all()
        assert not np.isin(arrays['seed'],[24,25,32]).any()
        np.savez_compressed(ROOT/'data.npz',**arrays)
        assert report['physical_falls']==0
        report.update(completed=True,admitted=True,starts=len(cases),examples=len(x),data_sha256=digest(ROOT/'data.npz'),numerical_invalids=0,
            created_at=datetime.now(ZONE).isoformat(),elapsed_seconds=time.monotonic()-started,
            scope='Native dynamics observations only, no imitation labels, learned controller or recovery claim.')
    except BaseException as exc:
        report['error']=repr(exc);(ROOT/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:(ROOT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)


if __name__=='__main__':main()
