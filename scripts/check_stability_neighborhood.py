"""Matched nearby-state development diagnostic, with explicit velocity kicks."""
import argparse
import json
from pathlib import Path
import time
import mujoco
import numpy as np
import torch
from human_fly.balance import stable
from human_fly.imitation import Student
from human_fly.recovery import RecoveryEnv,NumericalDynamicsError
from human_fly.stage0 import source_manifest,sha256


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    root=args.output;root.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    pin=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    assert sha256(Path(pin['checkpoint']))==pin['checkpoint_sha256']
    cases={'sham':0.,'tiny':1e-6,'left':.05,'right':-.05};reports=[];started=time.monotonic()
    for who,path in (('initializer',Path(pin['checkpoint'])),('candidate',args.checkpoint)):
        student=Student(path,backend='compiled')
        env=RecoveryEnv({},horizon=18.,fault_dir=root/'faults'/who,speed_limit=1000.,biomechanical=True,
            actor_balance_version=student.balance_feature_version)
        model=env.base.model;spec=mujoco.mjtState.mjSTATE_INTEGRATION
        size=mujoco.mj_stateSize(model,spec);index=int(model.joint('pelvis_tz').dofadr[0])
        def integration():
            state=np.empty(size);mujoco.mj_getState(model,env.base.data,state,spec);return state
        try:
            for seed in range(120,126):
                reference=None
                for label,delta in cases.items():
                    out=root/who/str(seed)/label;out.mkdir(parents=True)
                    obs=env.reset(seed);states=[];actions=[];measurements=[];initial=integration()
                    first_fall=invalid=injection=None
                    def save():
                        d=env.base.data;s=env.last_aligned_balance
                        states.append(integration())
                        measurements.append({'time':float(d.time),'com_velocity_world':s['com_velocity_world'],
                            'com_world':s['com_world'],'whole_body_angular_momentum':s['whole_body_angular_momentum'],
                            'upright_cosine':s['upright_cosine'],'pelvis_height':s['pelvis_height'],'stable':bool(stable(s))})
                    save()
                    for step in range(875):
                        if step>=800 and first_fall is None:break
                        action,_=student.predict(obs,deterministic=True)
                        if injection is None and env.base.data.time>=1.4-1e-9:
                            before=env.aligned_sampler.sample(include_contacts=False);a=integration()
                            env.base.data.qvel[index]-=delta
                            after=env.aligned_sampler.sample(include_contacts=False);b=integration()
                            dv=np.asarray(after['com_velocity_world'])-before['com_velocity_world']
                            dl=np.asarray(after['whole_body_angular_momentum'])-before['whole_body_angular_momentum']
                            np.testing.assert_allclose(dv,[0.,delta,0.],rtol=0,atol=1e-12)
                            np.testing.assert_allclose(dl,0.,rtol=0,atol=1e-11)
                            assert env.impact.value==0.
                            np.savez_compressed(out/'injection.npz',before=a,after=b)
                            injection={'time':float(env.base.data.time),'step':step,'world_y_velocity_change_mps':delta,
                                'measured_com_velocity_change_mps':dv.tolist(),'net_angular_momentum_change':dl.tolist(),
                                'feedback_delay_seconds':.02,'scope':'Explicit velocity-state intervention, no applied-force cue.'}
                        try:obs,_,_,truncated,info=env.step(action)
                        except NumericalDynamicsError as error:invalid=repr(error);break
                        actions.append(action.copy());save()
                        if info['physical_fall'] and first_fall is None:first_fall=info['physical_fall']
                        if first_fall and env.base.data.time>=first_fall['time']+1.5-1e-9:break
                        if truncated:break
                    arrays={'integration_state':np.asarray(states),'policy_action':np.asarray(actions)}
                    np.savez_compressed(out/'traces.npz',**arrays)
                    (out/'telemetry.json').write_text(json.dumps(measurements)+'\n')
                    cutoff=first_fall['time'] if first_fall else measurements[-1]['time']
                    valid=[r for r in measurements if r['time']<cutoff+1e-9]
                    report={'controller':who,'seed':seed,'condition':label,'injection':injection,'physical_fall':first_fall,
                        'invalid':invalid,'survived':first_fall is None and invalid is None and cutoff>=16.-1e-9,
                        'prefall_seconds':cutoff,'recorded_seconds':measurements[-1]['time'],
                        'mean_velocity_error_mps':float(np.mean([np.linalg.norm(np.asarray(r['com_velocity_world'])[:2]-[1.,0.]) for r in valid])),
                        'stable_fraction':float(np.mean([r['stable'] for r in valid])),'state_spec':int(spec),'path':str(out)}
                    if label=='sham':reference=arrays
                    elif injection:
                        for key in arrays:np.testing.assert_array_equal(arrays[key][:injection['step']],reference[key][:injection['step']])
                    if who=='candidate':
                        with np.load(root/'initializer'/str(seed)/label/'traces.npz') as prior:
                            np.testing.assert_array_equal(initial,prior['integration_state'][0])
                    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
                    reports.append(report);print(json.dumps(report),flush=True)
        finally:env.close()
    indexed={(r['controller'],r['seed'],r['condition']):r for r in reports}
    conditions={label:{who:sum(indexed[who,s,label]['survived'] for s in range(120,126)) for who in ('initializer','candidate')} for label in cases}
    overall={who:{key:float(np.mean([r[key] for r in reports if r['controller']==who])) for key in ('prefall_seconds','stable_fraction','mean_velocity_error_mps')} for who in ('initializer','candidate')}
    gates={'valid':all(r['invalid'] is None for r in reports),
        'survival_per_condition':all(row['candidate']>=row['initializer'] for row in conditions.values()),
        'duration':overall['candidate']['prefall_seconds']>=.95*overall['initializer']['prefall_seconds'],
        'stable_fraction':overall['candidate']['stable_fraction']>=overall['initializer']['stable_fraction']-.05}
    report={'passed':all(gates.values()),'gates':gates,'manifest':source_manifest('full'),'rows':reports,
        'checkpoint_sha256':sha256(args.checkpoint),'initializer_sha256':pin['checkpoint_sha256'],
        'conditions':conditions,'overall':overall,'elapsed_seconds':time.monotonic()-started,
        'scope':'Declared nearby-state development starts; no final test or proof of global stability.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
