"""Saved-state COM/segment momentum and clearance; no simulation or inference."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import mujoco
import numpy as np

from human_fly.centroidal import segment_momentum
from human_fly.steps import capsule_floor_clearance

ROOT=Path('artifacts/repertoire/student-coverage-fit-20261105')
OUTPUT=Path('artifacts/verification/student-feedback-mechanics-20261105')
BODY=Path('artifacts/verification/free-root-20261104/model.mjb')
BODY_SHA='66068bdc0ef98c2cd774b307ff3c124c78d40ca18b16b5597c5223b568fcb106'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    started=time.monotonic();source=ROOT/'development/report.json'
    review=json.loads(source.read_text())
    assert review['completed'] and not review['admission_passed'] and len(review['trials'])==16
    assert digest(BODY)==BODY_SHA
    OUTPUT.mkdir(parents=True,exist_ok=False)
    model=mujoco.MjModel.from_binary_path(str(BODY));data=mujoco.MjData(model)
    pelvis=model.body('pelvis').id;floor=model.geom('floor').id
    bodies=np.flatnonzero(model.body_mass>0);mass=float(model.body_mass[bodies].sum())
    assert np.isclose(mass,model.body_subtreemass[pelvis])
    def descendants(root):
        result=set()
        for body in bodies:
            ancestor=int(body)
            while ancestor:
                if ancestor==root:result.add(int(body));break
                ancestor=int(model.body_parentid[ancestor])
        return result
    regions={name:descendants(model.body(body).id) for name,body in
             [('right-arm','clavicle_r'),('left-arm','clavicle_l'),('right-leg','femur_r'),('left-leg','femur_l')]}
    regions['trunk-head-pelvis']=set(bodies)-set().union(*regions.values())
    indices={name:[i for i,body in enumerate(bodies) if body in group] for name,group in regions.items()}
    assert sorted(i for group in indices.values() for i in group)==list(range(len(bodies)))
    feet={side:{model.body(f'{name}_{side}').id for name in ('talus','calcn','toes')} for side in ('r','l')}
    geoms={side:[i for i in range(model.ngeom) if model.geom_bodyid[i] in ids and
                 ((model.geom_contype[i]&model.geom_conaffinity[floor]) or
                  (model.geom_contype[floor]&model.geom_conaffinity[i]))] for side,ids in feet.items()}
    assert all(ids and all(model.geom_type[i]==mujoco.mjtGeom.mjGEOM_CAPSULE for i in ids) for ids in geoms.values())
    jacp=np.zeros((3,model.nv));jacr=np.zeros_like(jacp)
    worst=dict(com=0.,linear_momentum=0.,angular_momentum=0.);records={};summaries=[]
    for trial in review['trials']:
        assert trial['invalid'] is None
        path=Path(trial['path']);condition='mild' if trial['pulse'] else 'calm'
        key=f"{condition}-{trial['seed']}";rows=[];end=trial['first_failure_time']
        if end is None:end=trial['recorded_seconds']+1e-8
        with np.load(path/'traces.npz') as trace:
            for index,t in enumerate(trace['time']):
                if t>=end-1e-9:break
                mujoco.mj_setState(model,data,trace['integration_state'][index],mujoco.mjtState.mjSTATE_INTEGRATION)
                for field in ('qpos','qvel','act'):np.testing.assert_array_equal(getattr(data,field),trace[field][index])
                mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
                mujoco.mj_comVel(model,data);mujoco.mj_subtreeVel(model,data)
                linear=[];angular=[];inertia=[]
                for body in bodies:
                    mujoco.mj_jacBodyCom(model,data,jacp,jacr,int(body))
                    linear.append(jacp@data.qvel);angular.append(jacr@data.qvel)
                    rotation=data.ximat[body].reshape(3,3)
                    inertia.append((rotation*model.body_inertia[body])@rotation.T)
                value=segment_momentum(model.body_mass[bodies],data.xipos[bodies],linear,angular,inertia)
                for name,native in [('com',data.subtree_com[pelvis]),('linear_momentum',mass*data.subtree_linvel[pelvis]),
                                    ('angular_momentum',data.subtree_angmom[pelvis])]:
                    worst[name]=max(worst[name],float(np.max(np.abs(value[name]-native))))
                    np.testing.assert_allclose(value[name],native,rtol=1e-8,atol=1e-8)
                np.testing.assert_allclose(data.geom_xmat[floor].reshape(3,3)[:,2],[0,0,1],rtol=0,atol=1e-10)
                regions_L={name:value['angular_by_segment'][ids].sum(axis=0).tolist() for name,ids in indices.items()}
                np.testing.assert_allclose(np.sum(list(regions_L.values()),axis=0),value['angular_momentum'],atol=1e-8)
                rows.append(dict(time=float(t),com=value['com'].tolist(),velocity=value['velocity'].tolist(),
                    momentum_error_xy=(mass*(value['velocity'][:2]-[1.,0.])).tolist(),angular_momentum=value['angular_momentum'].tolist(),
                    angular_by_region=regions_L,clearance_m={side:min(capsule_floor_clearance(data.geom_xpos[g],data.geom_xmat[g],
                        model.geom_size[g,0],model.geom_size[g,1],data.geom_xpos[floor,2]) for g in ids) for side,ids in geoms.items()}))
        records[key]=rows
        summaries.append(dict(seed=trial['seed'],condition=condition,passed=trial['passed'],fall_time=trial['first_failure_time'],
            frames=len(rows),last_observed_time=rows[-1]['time'],trace_sha256=digest(path/'traces.npz'),
            peak_horizontal_momentum_error_kg_m_s=max(float(np.linalg.norm(r['momentum_error_xy'])) for r in rows),
            peak_angular_momentum_kg_m2_s=max(float(np.linalg.norm(r['angular_momentum'])) for r in rows)))
    comparisons=[]
    for seed in range(40,48):
        calm=next(t for t in review['trials'] if t['seed']==seed and not t['pulse'])
        mild=next(t for t in review['trials'] if t['seed']==seed and t['pulse'])
        with np.load(Path(calm['path'])/'traces.npz') as a,np.load(Path(mild['path'])/'traces.npz') as b:
            prefix=b['time']<=mild['pulse']['start']+1e-8
            np.testing.assert_array_equal(a['integration_state'][:sum(prefix)],b['integration_state'][prefix])
            end=min(records[f'calm-{seed}'][-1]['time'],records[f'mild-{seed}'][-1]['time'])
            mask=(b['time'][:-1]>=mild['pulse']['start']-1e-8)&(b['time'][:-1]<=end+1e-8)
            n=min(len(a['y']),len(b['y']));mask=mask[:n];change=b['y'][:n][mask]-a['y'][:n][mask]
            comparisons.append(dict(seed=seed,identical_initial_state_through_pulse_start=True,common_prefall_end_seconds=end,
                post_pulse_action_rows=len(change),post_pulse_action_rms=float(np.sqrt(np.mean(change**2))) if len(change) else None))
    (OUTPUT/'series.json').write_text(json.dumps(records)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for field,label,filename in [('momentum_error_xy','Horizontal momentum error (kg m/s)','linear-momentum.png'),
                                 ('angular_momentum','Angular momentum about COM (kg m²/s)','angular-momentum.png')]:
        fig,axes=plt.subplots(2,4,figsize=(15,7),sharex=True,layout='constrained')
        for seed,ax in zip(range(40,48),axes.flat):
            pulse=next(t['pulse'] for t in review['trials'] if t['seed']==seed and t['pulse'])
            for kind in ('calm','mild'):
                rows=records[f'{kind}-{seed}'];ax.plot([r['time'] for r in rows],[np.linalg.norm(r[field]) for r in rows],label=kind)
            ax.axvspan(pulse['start'],pulse['start']+pulse['duration'],color='gold',alpha=.3)
            ax.set(title=f'Seed {seed}',xlabel='Time (s)',ylabel=label);ax.grid(alpha=.2);ax.legend()
        fig.suptitle('Recorded calm and mild-push trials · curves end before falls\nGold = applied pulse; surviving the screen is not established recovery')
        fig.savefig(OUTPUT/filename,dpi=130);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex='col',layout='constrained')
    for col,seed in enumerate((42,46)):
        rows=records[f'mild-{seed}'];times=[r['time'] for r in rows]
        for label,names in [('arms',['right-arm','left-arm']),('legs',['right-leg','left-leg']),('trunk/head/pelvis',['trunk-head-pelvis'])]:
            axes[0,col].plot(times,[sum(r['angular_by_region'][n][1] for n in names) for r in rows],label=label)
        axes[0,col].plot(times,[r['angular_momentum'][1] for r in rows],label='total',color='black')
        axes[0,col].set(title=f'Seed {seed}: '+('fall' if seed==42 else 'short survivor'),ylabel='Pitch angular momentum (kg m²/s)')
        for side in ('r','l'):axes[1,col].plot(times,[r['clearance_m'][side] for r in rows],label=side+' foot capsule minimum')
        axes[1,col].axhline(0,color='black',lw=.5);axes[1,col].set(xlabel='Time (s)',ylabel='Floor clearance (m)')
        pulse=next(t['pulse'] for t in review['trials'] if t['seed']==seed and t['pulse'])
        for ax in axes[:,col]:ax.axvspan(pulse['start'],pulse['start']+pulse['duration'],color='gold',alpha=.3);ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Additive segment momentum about whole-body COM and collision clearance\nClearance alone is not contact force or a qualified recovery step')
    fig.savefig(OUTPUT/'arms-clearance.png',dpi=140);plt.close(fig)
    report=dict(completed=True,created_at=datetime.now(ZoneInfo('Europe/Tallinn')).isoformat(),source_report_sha256=digest(source),
        body_sha256=BODY_SHA,script_sha256=digest(__file__),mass_kg=mass,source_module_sha256={p:digest(p) for p in ('human_fly/centroidal.py','human_fly/steps.py')},
        native_identity_max_error=worst,runs=summaries,comparisons=comparisons,new_physical_decisions=0,new_actor_calls=0,new_teacher_calls=0,
        elapsed_seconds=time.monotonic()-started,scope='Saved-state kinematics, not a recovery gate or causal attribution. No contact forces recomputed.')
    (OUTPUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
