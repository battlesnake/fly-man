"""Matched native feedback sensitivity with explicit root-velocity interventions."""
import json
from pathlib import Path
import time
import mujoco
import numpy as np
import torch
from human_fly.balance import stable
from human_fly.imitation import Student
from human_fly.recovery import RecoveryEnv,NumericalDynamicsError
from human_fly.stage0 import load_components,source_manifest,sha256


def main():
    root=Path('artifacts/verification/native-stability-20261103');root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    pin=json.loads(Path('configs/retained-controller.json').read_text())
    fit=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    for p in (pin,fit):assert sha256(Path(p['checkpoint']))==p['checkpoint_sha256']
    student=Student(Path(pin['checkpoint']),backend='compiled')
    readout=Student(Path(fit['checkpoint']),backend='compiled')
    teacher_env,teacher_norm,teacher,_=load_components('teacher',False,30,'full')
    env=RecoveryEnv({},horizon=18.,fault_dir=root/'faults',speed_limit=1000.,biomechanical=True)
    model=env.base.model;spec=mujoco.mjtState.mjSTATE_INTEGRATION
    size=mujoco.mj_stateSize(model,spec);index=int(model.joint('pelvis_tz').dofadr[0])
    cases={'sham':0.,'repeat':0.,'tiny':1e-6,'left':.05,'right':-.05}
    reports=[];plots={};started=time.monotonic();max_action_difference=0.
    def integration():
        state=np.empty(size);mujoco.mj_getState(model,env.base.data,state,spec);return state
    try:
        for who,controller in (('graph',student),('teacher',teacher)):
            for seed in (700,701):
                reference=None
                for label,delta in cases.items():
                    out=root/who/str(seed)/label;out.mkdir(parents=True)
                    obs=env.reset(seed);history=[];states=[];actions=[];measurements=[]
                    first_fall=None;invalid=None;injection=None
                    def save():
                        d=env.base.data;s=env.last_aligned_balance
                        history.append(np.concatenate([d.qpos.copy(),d.qvel.copy(),d.act.copy()]))
                        states.append(integration())
                        measurements.append({'time':float(d.time),'com_velocity_world':s['com_velocity_world'],
                            'com_world':s['com_world'],'whole_body_angular_momentum':s['whole_body_angular_momentum'],
                            'upright_cosine':s['upright_cosine'],'pelvis_height':s['pelvis_height'],
                            'stable':bool(stable(s))})
                    save()
                    for step in range(875):
                        if step>=800 and first_fall is None:break
                        if time.monotonic()-started>800:raise TimeoutError('Native stability probe budget')
                        action,_=controller.predict(obs,deterministic=True)
                        if who=='graph':
                            protected,_=readout.predict(np.r_[obs,np.float32(0)].astype(np.float32),deterministic=True)
                            difference=float(np.max(np.abs(action-protected)))
                            max_action_difference=max(max_action_difference,difference)
                            np.testing.assert_array_equal(action,protected)
                        if injection is None and env.base.data.time>=1.4-1e-9:
                            before=env.aligned_sampler.sample(include_contacts=False);a=integration()
                            env.base.data.qvel[index]-=delta
                            after=env.aligned_sampler.sample(include_contacts=False);b=integration()
                            dv=np.asarray(after['com_velocity_world'])-before['com_velocity_world']
                            dl=np.asarray(after['whole_body_angular_momentum'])-before['whole_body_angular_momentum']
                            np.testing.assert_allclose(dv,[0.,delta,0.],rtol=0,atol=1e-12)
                            np.testing.assert_allclose(dl,0.,rtol=0,atol=1e-11)
                            np.savez_compressed(out/'injection.npz',before=a,after=b)
                            injection={'time':float(env.base.data.time),'step':step,'world_y_velocity_change_mps':delta,
                                'measured_com_velocity_change_mps':dv.tolist(),'measured_net_angular_momentum_change':dl.tolist(),
                                'root_joint':'pelvis_tz','generalized_velocity_change':-delta,
                                'feedback_delay_seconds':.02,'scope':'Explicit velocity-state intervention; no applied-force cue.'}
                        try:obs,reward,terminal,truncated,info=env.step(action)
                        except NumericalDynamicsError as error:
                            invalid=repr(error);break
                        actions.append(action.copy());save()
                        if info['physical_fall'] and first_fall is None:first_fall=info['physical_fall']
                        if first_fall and env.base.data.time>=first_fall['time']+1.5-1e-9:break
                        if truncated:break
                    arrays={'state':np.asarray(history),'integration_state':np.asarray(states),'policy_action':np.asarray(actions)}
                    np.savez_compressed(out/'traces.npz',**arrays)
                    (out/'telemetry.json').write_text(json.dumps(measurements)+'\n')
                    cutoff=first_fall['time'] if first_fall else measurements[-1]['time']
                    valid=[r for r in measurements if r['time']<cutoff+1e-9]
                    tail=0.
                    for r in reversed(valid):
                        if not r['stable']:break
                        tail+=.02
                    report={'controller':who,'seed':seed,'condition':label,'injection':injection,'physical_fall':first_fall,
                        'invalid':invalid,'prefall_seconds':cutoff,'recorded_seconds':measurements[-1]['time'],
                        'mean_velocity_error_mps':float(np.mean([np.linalg.norm(np.asarray(r['com_velocity_world'])[:2]-[1.,0.]) for r in valid])),
                        'stable_fraction':float(np.mean([r['stable'] for r in valid])),
                        'final_stable_dwell_seconds':min(tail,cutoff),'state_spec':int(spec),'path':str(out)}
                    if label=='sham':reference=arrays
                    elif label=='repeat':
                        for key in arrays:np.testing.assert_array_equal(arrays[key],reference[key])
                    else:
                        for key in arrays:np.testing.assert_array_equal(arrays[key][:injection['step']],reference[key][:injection['step']])
                    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
                    reports.append(report);plots[who,seed,label]=valid
                    print(json.dumps(report),flush=True)
    finally:env.close();teacher_norm.close()
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True,layout='constrained')
    for row,who in enumerate(('graph','teacher')):
        for column,seed in enumerate((700,701)):
            ax=axes[row,column]
            for label in ('sham','tiny','left','right'):
                rows=plots[who,seed,label]
                ax.plot([r['time'] for r in rows],[np.linalg.norm(np.asarray(r['com_velocity_world'])[:2]-[1,0]) for r in rows],label=label)
            ax.axvline(1.4,color='gray',linestyle=':');ax.set(title=f'{who}, training start {seed}',xlabel='Seconds',ylabel='Horizontal velocity error (m/s)');ax.legend()
    fig.savefig(root/'velocity-errors.png',dpi=160);fig.savefig(root/'velocity-errors.svg');plt.close(fig)
    report={'passed_engineering_checks':True,'manifest':source_manifest('full'),'rows':reports,
        'native_sham_repeats_exact':True,'pre_intervention_prefixes_exact':True,
        'unforced_readout_vs_parent_max_action_difference':max_action_difference,
        'elapsed_seconds':time.monotonic()-started,'scope':'Native sensitivity diagnostic on two training starts; not fitting, an acceptance gate, or proof of general stability.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
