"""Restore recorded states to inspect centroidal momentum and arm counter-rotation."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import time
import mujoco
import numpy as np

from human_fly.centroidal import centroidal_targets,segment_momentum
from human_fly.runtime import ZONE
from human_fly.stage0 import load_components,sha256,source_manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    for file in [Path(__file__),Path('human_fly/centroidal.py'),Path('tests/test_centroidal.py')]:
        shutil.copy2(file,args.output/file.name)
    parent=Path('artifacts/recovery/qualified-imitation-20261031/300k/expanded-development/candidate')
    diagnostics=Path('artifacts/fullbody/qualified-diagnostics-20261031')
    paths={'calm':parent/'calm/seed-111','full-feedback':parent/'sequence-1.0/seed-111',
        'upper-replayed':diagnostics/'upper-replay/sequence-1.0/seed-111',
        'arms-replayed':diagnostics/'arms-replay/sequence-1.0/seed-111',
        'very-strong':diagnostics/'stress/sequence-very-strong/seed-111'}
    env,norm,_,_=load_components('zero',False,30,'full');base=env.unwrapped;m,d=base.model,base.data
    def descendants(body):
        result=set()
        for i in range(1,m.nbody):
            j=i
            while j:
                if j==body:result.add(i);break
                j=int(m.body_parentid[j])
        return result
    try:
        bodies=np.flatnonzero(m.body_mass>0);mass=float(m.body_mass[bodies].sum())
        assert set(bodies)<=descendants(base.pelvis_id)
        np.testing.assert_allclose(mass,m.body_subtreemass[base.pelvis_id],atol=1e-10)
        regions={name:descendants(m.body(body).id) for name,body in
            [('right-arm','clavicle_r'),('left-arm','clavicle_l'),('right-leg','femur_r'),('left-leg','femur_l')]}
        assigned=set().union(*regions.values());regions['trunk-head-pelvis']=set(bodies)-assigned
        indices={name:[j for j,b in enumerate(bodies) if b in ids] for name,ids in regions.items()}
        assert sorted(j for ids in indices.values() for j in ids)==list(range(len(bodies)))
        jacp=np.zeros((3,m.nv));jacr=np.zeros((3,m.nv));records={};summaries={}
        worst={'com_m':0.,'linear_momentum_kg_m_s':0.,'angular_momentum_kg_m2_s':0.}
        legacy_worst={'com_m':0.,'velocity_m_s':0.,'angular_momentum_kg_m2_s':0.}
        model_source=source_manifest('full')
        for name,path in paths.items():
            manifest=json.loads((path.parent/'manifest.json').read_text())
            for key in ('msgym_commit','body_commit','files','versions'):
                assert manifest[key]==model_source[key],key
            metrics=json.loads((path/'metrics.json').read_text());assert metrics['invalid_transition'] is None
            telemetry=json.loads((path/'telemetry.json').read_text())
            end=metrics['physical_fall']['time'] if metrics['physical_fall'] else metrics['simulation_seconds']
            rows=[]
            with np.load(path/'traces.npz') as trace:
                states=trace['integration_state'];times=trace['state_time']
                np.testing.assert_allclose(times,[r['time'] for r in telemetry],atol=1e-10)
                for i,t in enumerate(times):
                    if t>=end-1e-9:break  # Exclude fall impact and aftermath.
                    mujoco.mj_setState(m,d,states[i],metrics['state_spec'])
                    mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d)
                    mujoco.mj_comVel(m,d);mujoco.mj_subtreeVel(m,d)
                    linear=[];angular=[];inertia=[]
                    for body in bodies:
                        mujoco.mj_jacBodyCom(m,d,jacp,jacr,int(body))
                        linear.append(jacp@d.qvel);angular.append(jacr@d.qvel)
                        rotation=d.ximat[body].reshape(3,3)
                        inertia.append((rotation*m.body_inertia[body])@rotation.T)
                    values=segment_momentum(m.body_mass[bodies],d.xipos[bodies],linear,angular,inertia)
                    for key,a,b in [('com_m',values['com'],d.subtree_com[base.pelvis_id]),
                        ('linear_momentum_kg_m_s',values['linear_momentum'],mass*d.subtree_linvel[base.pelvis_id]),
                        ('angular_momentum_kg_m2_s',values['angular_momentum'],d.subtree_angmom[base.pelvis_id])]:
                        error=float(np.max(np.abs(a-b)));worst[key]=max(worst[key],error)
                        np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-8)
                    old=telemetry[i]['balance']
                    for key,a,b in [('com_m',values['com'],old['com_world']),
                        ('velocity_m_s',values['velocity'],old['com_velocity_world']),
                        ('angular_momentum_kg_m2_s',values['angular_momentum'],old['whole_body_angular_momentum'])]:
                        legacy_worst[key]=max(legacy_worst[key],float(np.max(np.abs(a-b))))
                    height=float(values['com'][2]-d.geom_xpos[m.geom('floor').id,2])
                    row={'time':float(t),'com_world_m':values['com'].tolist(),
                        'velocity_world_m_s':values['velocity'].tolist(),
                        'angular_by_region_kg_m2_s':{key:values['angular_by_segment'][ids].sum(axis=0).tolist() for key,ids in indices.items()},
                        'inertia_about_com_kg_m2':values['inertia_about_com'].tolist(),
                        'hand_relative_com_m':{side:(d.xpos[m.body(f'hand_{side}').id]-values['com']).tolist() for side in ('r','l')},
                        'foot_origins_relative_com_m':{side:(d.xpos[m.body(f'calcn_{side}').id]-values['com']).tolist() for side in ('r','l')},
                        'recorded_normal_loads_N':{side:old['feet'][side]['normal_force_newtons'] for side in ('r','l')},
                        'reduced_model_validity':'heuristic only; support geometry, friction and centroidal Ldot not included',
                        **centroidal_targets(values['com'],values['velocity'],values['angular_momentum'],mass,height)}
                    rows.append(row)
            records[name]=rows
            arms=np.asarray([np.asarray(r['angular_by_region_kg_m2_s']['right-arm'])+r['angular_by_region_kg_m2_s']['left-arm'] for r in rows])
            total=np.asarray([r['angular_momentum_com_kg_m2_s'] for r in rows]);rest=total-arms
            opposing=np.sum(arms*rest,axis=1)<0
            summaries[name]={'source':str(path),'trace_sha256':sha256(path/'traces.npz'),
                'telemetry_sha256':sha256(path/'telemetry.json'),'frames_before_fall':len(rows),
                'physical_fall':metrics['physical_fall'],'observation_end_seconds':end,
                'peak_horizontal_momentum_error_kg_m_s':float(max(np.linalg.norm(r['horizontal_momentum_error_kg_m_s']) for r in rows)),
                'peak_whole_body_angular_momentum_kg_m2_s':float(np.linalg.norm(total,axis=1).max()),
                'fraction_sampled_frames_arm_and_rest_L_opposed':float(opposing.mean()),
                'scope':'Selected-case kinematics, not a success rate, reward validation or causal isolation of arm momentum.'}
            (args.output/f'{name}.json').write_text(json.dumps(rows)+'\n')
        report={'created_at':datetime.now(ZONE).isoformat(),'mass_kg':mass,
            'regions':{name:[m.body(int(bodies[j])).name for j in ids] for name,ids in indices.items()},
            'source_assets':{key:model_source[key] for key in ('msgym_commit','body_commit','files','versions')},
            'native_centroidal_identity_max_abs_error':worst,'legacy_telemetry_max_abs_difference':legacy_worst,
            'runs':summaries,'elapsed_seconds_before_plots':time.perf_counter()-started,
            'scope':'Offline saved-state kinematics at 20 ms. No physics stepping, contact-force recomputation, policy inference or training. Old telemetry is preserved. Foot origins are not support polygons. Instantaneous CMP targets are not reachable landing targets.'}
    finally:norm.close()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(11,10),sharex=True,layout='constrained')
    for name in ('calm','full-feedback','upper-replayed','arms-replayed'):
        rows=records[name];times=[r['time'] for r in rows]
        for ax,field in zip(axes,['horizontal_momentum_error_kg_m_s','angular_momentum_com_kg_m2_s','braking_cmp_offset_from_com_xy_m']):
            ax.plot(times,[np.linalg.norm(r[field]) for r in rows],label=name,lw=1.2)
    pulse=json.loads((paths['full-feedback']/'sequence-analysis.json').read_text())['pushes']
    for ax in axes:
        for event in pulse:
            p=event['pulse'];ax.axvspan(p['start_seconds'],p['start_seconds']+p['duration_seconds'],color='gold',alpha=.15)
        ax.grid(alpha=.2);ax.legend(ncol=2)
    axes[0].set_ylabel('Horizontal momentum error\n(kg m/s)')
    axes[1].set_ylabel('Whole-body angular momentum\nabout COM (kg m²/s)')
    axes[2].set(ylabel='Instantaneous braking CMP\noffset magnitude (m)',xlabel='Recorded time (s)')
    fig.suptitle('Same gentle-push start: full feedback and upper/arm calm-command replays\nCurves stop before falls; shaded pulses apply to disturbed runs. CMP is a heuristic, not a foot target.')
    fig.savefig(args.output/'matched-momentum.png',dpi=150);plt.close(fig)
    rows=records['full-feedback'];times=[r['time'] for r in rows]
    fig,axes=plt.subplots(4,1,figsize=(11,11),sharex=True,layout='constrained')
    for axis,ax in enumerate(axes[:3]):
        for label,names in [('arms',['right-arm','left-arm']),('legs',['right-leg','left-leg']),('trunk/head/pelvis',['trunk-head-pelvis'])]:
            ax.plot(times,[sum(r['angular_by_region_kg_m2_s'][name][axis] for name in names) for r in rows],label=label)
        ax.plot(times,[r['angular_momentum_com_kg_m2_s'][axis] for r in rows],color='black',lw=1.5,label='whole body')
        ax.set_ylabel(['World X','World Y','World Z'][axis]+' L\n(kg m²/s)');ax.legend(ncol=4,fontsize=8);ax.grid(alpha=.2)
    for side in ('r','l'):
        axes[3].plot(times,[r['foot_origins_relative_com_m'][side][1] for r in rows],label=side+' heel origin − COM')
    axes[3].plot(times,[r['braking_cmp_offset_from_com_xy_m'][1] for r in rows],label='braking CMP − COM',color='black')
    axes[3].set(ylabel='Lateral Y offset (m)',xlabel='Recorded time (s)');axes[3].legend();axes[3].grid(alpha=.2)
    fig.suptitle('Full-feedback seed 111: all angular contributions use the same whole-body COM\nHeel origins include swing feet and are NOT an active support polygon; CMP is an instantaneous heuristic.')
    fig.savefig(args.output/'segment-momentum.png',dpi=150);plt.close(fig)
    report['elapsed_seconds']=time.perf_counter()-started
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
