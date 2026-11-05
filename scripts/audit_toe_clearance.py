"""Read-only toe/contact and stepwise mechanics audit of saved native runs."""
import json
import html
import argparse
from pathlib import Path
import shutil
import time
import mujoco
import numpy as np
import torch
from human_fly.stage0 import load_components,sha256
from human_fly.steps import capsule_floor_clearance,qualify_touchdowns
from human_fly.balance import align_footfalls,stable

ROOT=Path('artifacts/verification/toe-clearance-20261103')
CURRENT=Path('artifacts/recovery/impact-readout-supervised-20261102/expanded-development/candidate')
OLD=Path('artifacts/recovery/qualified-imitation-20261031/300k/expanded-development/candidate')


def inspect(base,path):
    metrics=json.loads((path/'metrics.json').read_text())
    telemetry=json.loads((path/'telemetry.json').read_text())
    end=metrics['physical_fall']['time'] if metrics['physical_fall'] else metrics['simulation_seconds']
    rows=[r for r in telemetry if r['time']<=end+1e-9]
    m=base.model;d=mujoco.MjData(m);fd=mujoco.MjData(m);floor=m.geom('floor').id
    assert m.npair==0 and int(m.geom_type[floor])==int(mujoco.mjtGeom.mjGEOM_PLANE)
    ids={s:{'toes':[m.geom(f'toes_skin_{i}_{s}').id for i in (1,2)],
        'heel':[m.geom(f'calcn_skin_1_{s}').id],
        'midfoot':[m.geom(f'calcn_skin_{i}_{s}').id for i in (2,3)]} for s in ('r','l')}
    aligned=all('aligned_balance' in row for row in rows)
    assert aligned or all('aligned_balance' not in row for row in rows)
    frames=[];clearance=[];current=[];jac=np.empty((3,m.nv));jacr=np.empty((3,m.nv));max_velocity_error=0.
    with np.load(path/'traces.npz') as archive:
        states=archive['integration_state'][:len(rows)]
        np.testing.assert_allclose(archive['state_time'][:len(rows)],[r['time'] for r in rows],atol=1e-12)
        for i,(saved,row) in enumerate(zip(states,rows)):
            mujoco.mj_setState(m,d,saved,metrics['state_spec']);mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d)
            np.testing.assert_allclose(d.geom_xmat[floor].reshape(3,3)[:,2],[0,0,1],atol=1e-12)
            if aligned:
                b=row['aligned_balance'];solver=b['contact_solver']
            else:
                # Legacy files retained whole-foot loads, but not per-geometry
                # solver forces. Reconstruct only kinematics, never fake those forces.
                mujoco.mj_comVel(m,d);mujoco.mj_subtreeVel(m,d)
                axis=d.xpos[m.body('thoracic1').id]-d.xpos[base.pelvis_id]
                mujoco.mj_jacBody(m,d,None,jacr,base.pelvis_id)
                b={'com_world':d.subtree_com[base.pelvis_id].copy().tolist(),
                    'com_velocity_world':d.subtree_linvel[base.pelvis_id].copy().tolist(),
                    'whole_body_angular_momentum':d.subtree_angmom[base.pelvis_id].copy().tolist(),
                    'upright_cosine':float(axis[2]/np.linalg.norm(axis)),
                    'pelvis_height':float(d.xpos[base.pelvis_id,2]),
                    'pelvis_angular_velocity_world':(jacr@d.qvel).tolist(),'feet':{}}
                solver={'time':max(0.,row['time']-metrics['physics_dt']),'contacts':None}
            com=np.asarray(b['com_world'])
            np.testing.assert_allclose(solver['time'],max(0.,row['time']-metrics['physics_dt']),atol=1e-12)
            frame={'time':row['time'],'solver_time':solver['time'],'com_velocity_error_mps':(np.asarray(b['com_velocity_world'])-[1.,0.,0.]).tolist(),
                'net_angular_momentum':b['whole_body_angular_momentum'],'upright_cosine':b['upright_cosine'],
                'height_m':b['pelvis_height'],'stable':stable(b),'feet':{}}
            for s,groups in ids.items():
                allids=sum(groups.values(),[])
                assert all(int(m.geom_type[g])==int(mujoco.mjtGeom.mjGEOM_CAPSULE) for g in allids)
                assert all((m.geom_contype[g]&m.geom_conaffinity[floor]) or (m.geom_contype[floor]&m.geom_conaffinity[g]) for g in allids)
                gap={g:capsule_floor_clearance(d.geom_xpos[g],d.geom_xmat[g],m.geom_size[g,0],m.geom_size[g,1],d.geom_xpos[floor,2]) for g in allids}
                if aligned:
                    np.testing.assert_allclose(min(gap.values()),b['feet'][s]['clearance_m'],atol=1e-10,rtol=0.)
                    np.testing.assert_allclose(d.xpos[m.body('calcn_'+s).id],b['feet'][s]['position_world'],atol=1e-10,rtol=0.)
                else:
                    b['feet'][s]={**row['balance']['feet'][s],
                        'position_world':d.xpos[m.body('calcn_'+s).id].copy().tolist(),'clearance_m':min(gap.values())}
                toe=groups['toes'][1];point=d.geom_xpos[toe].copy()
                mujoco.mj_jacGeom(m,d,jac,None,toe);velocity=jac@d.qvel
                if i==2:
                    positions=[]
                    for sign in (-1.,1.):
                        mujoco.mj_setState(m,fd,saved,metrics['state_spec'])
                        mujoco.mj_integratePos(m,fd.qpos,fd.qvel,sign*1e-6);mujoco.mj_kinematics(m,fd)
                        positions.append(fd.geom_xpos[toe].copy())
                    numerical=(positions[1]-positions[0])/2e-6
                    max_velocity_error=max(max_velocity_error,float(np.max(np.abs(numerical-velocity))))
                    np.testing.assert_allclose(numerical,velocity,atol=1e-6,rtol=1e-5)
                if aligned:
                    forces={name:np.sum([c['force_world_newtons'] for c in solver['contacts'] if c['geom'] in gs],axis=0).tolist()
                        if any(c['geom'] in gs for c in solver['contacts']) else [0.,0.,0.] for name,gs in groups.items()}
                    loads={name:sum(c['normal_force_newtons'] for c in solver['contacts'] if c['geom'] in gs) for name,gs in groups.items()}
                    np.testing.assert_allclose(sum(loads.values()),b['feet'][s]['normal_force_newtons'],atol=1e-8,rtol=0.)
                else:
                    forces={name:None for name in groups};loads={name:None for name in groups}
                frame['feet'][s]={'toe_clearance_m':min(gap[g] for g in groups['toes']),
                    'heel_clearance_m':gap[groups['heel'][0]],'foot_clearance_m':min(gap.values()),
                    'toe_position_world_m':point.tolist(),'toe_relative_com_m':(point-com).tolist(),
                    'toe_velocity_world_mps':velocity.tolist(),'normal_load_newtons':loads,'force_world_newtons':forces}
            frames.append(frame);clearance.append({s:frame['feet'][s]['foot_clearance_m'] for s in ('r','l')})
            current.append({**row,'balance':b})
    times=np.asarray([r['time'] for r in frames]);events=[]
    for s in ('r','l'):
        if not aligned:continue
        toe_load=np.asarray([r['feet'][s]['normal_load_newtons']['toes'] for r in frames])
        vx=np.asarray([r['feet'][s]['toe_velocity_world_mps'][0] for r in frames])
        for i in np.flatnonzero((toe_load[1:]>2.)&(toe_load[:-1]<=2.))+1:
            t=times[i];before=(times>=t-.10-1e-9)&(times<t-1e-9);after=(times>t+1e-9)&(times<=t+.10+1e-9)
            pre=float(vx[before].mean()) if before.any() else None
            post=float(vx[after].mean()) if after.any() else None
            span=times[-1]>=t+.10-1e-9 and times[0]<=t-.10+1e-9
            events.append({'side':s,'time':float(t),'solver_time':frames[i]['solver_time'],
                'pre_mean_forward_toe_speed_mps':pre,'post_mean_forward_toe_speed_mps':post,
                'toe_clearance_m':frames[i]['feet'][s]['toe_clearance_m'],
                'heel_clearance_m':frames[i]['feet'][s]['heel_clearance_m'],
                'toe_load_newtons':float(toe_load[i]),'heel_load_newtons':frames[i]['feet'][s]['normal_load_newtons']['heel'],
                'toe_force_x_newtons':frames[i]['feet'][s]['force_world_newtons']['toes'][0],
                'complete_100ms_neighborhood':bool(span),
                'forward_motion_then_slowdown':bool(span and pre>.2 and pre-post>.2) if pre is not None and post is not None else False})
    touchdowns=qualify_touchdowns(current,clearance,float(m.body_mass.sum()),float(-m.opt.gravity[2]))
    for e in touchdowns['events']:
        i=int(np.argmin(abs(times-e['time'])));e['mechanics']=frames[i]
    spans=[];start=None
    for i,frame in enumerate(frames):
        if frame['stable'] and start is None:start=frame['time']
        if start is not None and (not frame['stable'] or i==len(frames)-1):
            stop=frames[i-1]['time'] if not frame['stable'] else frame['time']
            spans.append({'start':start,'end':stop,'sampled_duration':stop-start});start=None
    return {'path':str(path),'trace_sha256':sha256(path/'traces.npz'),'telemetry_sha256':sha256(path/'telemetry.json'),
        'fall':metrics['physical_fall'],'observation_end':end,'frames':frames,'toe_contact_onsets':events,
        'touchdowns':touchdowns,'stable_spans':spans,'per_geometry_contacts_available':aligned,
        'checks':{'current_clearance_positions_match_recorded':True if aligned else None,
            'recorded_contact_loads_match':True if aligned else None,'jacobian_velocity_finite_difference_max_error_mps':max_velocity_error},
        'scope':'Reconstructed current kinematics; recorded contact samples precede poses by 2 ms. Legacy original-controller files lack per-geometry forces: these remain null, while their recorded total foot loads qualify touchdowns. Toe-contact slowdown includes ordinary landings and does not prove catching, intended swing, or causality.'}


def main():
    global ROOT
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT)
    ROOT=p.parse_args().output
    assert torch.version.cuda is None;torch.set_num_threads(2);started=time.monotonic()
    ROOT.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,ROOT/'source.py')
    sources=[('114-calm',CURRENT/'calm/seed-114'),('114-jab',CURRENT/'shoulder-right-jab/seed-114'),
        ('114-original-jab',OLD/'shoulder-right-jab/seed-114'),('111-calm',CURRENT/'calm/seed-111'),
        ('111-shove',CURRENT/'back-shove/seed-111'),('111-original-shove',OLD/'back-shove/seed-111')]
    search=Path('artifacts/teaching/local-search-20261103/review-complete.json')
    assert json.loads(search.read_text())['completed']
    sources += [(f'search-{r["case"]}-{r["branch"]}',Path(r['path'])) for r in json.loads(search.read_text())['rows']]
    env,norm,_,_=load_components('zero',False,30,'full');reports={}
    try:
        for label,path in sources:
            print(label,flush=True);r=inspect(env.unwrapped,path);reports[label]=r
            (ROOT/(label+'.json')).write_text(json.dumps(r)+'\n')
    finally:norm.close()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    comparisons=[]
    for seed,scenario in ((114,'jab'),(111,'shove')):
        labels=[f'{seed}-calm',f'{seed}-{scenario}',f'{seed}-original-{scenario}']
        fig,axes=plt.subplots(6,2,figsize=(14,17),sharex=True,layout='constrained')
        for label in labels:
            r=reports[label];t=[f['time'] for f in r['frames']]
            for col,s in enumerate(('r','l')):
                feet=[f['feet'][s] for f in r['frames']]
                line,=axes[0,col].plot(t,[f['toe_clearance_m']*100 for f in feet],label=label+' toe')
                axes[0,col].plot(t,[f['heel_clearance_m']*100 for f in feet],ls='--',color=line.get_color(),alpha=.6,label=label+' heel')
                axes[1,col].plot(t,[f['toe_velocity_world_mps'][0] for f in feet],label=label)
                axes[2,col].plot(t,[f['toe_velocity_world_mps'][2] for f in feet],label=label)
                if r['per_geometry_contacts_available']:
                    axes[3,col].plot([f['solver_time'] for f in r['frames']],[f['force_world_newtons']['toes'][0] for f in feet],label=label)
                    axes[4,col].plot([f['solver_time'] for f in r['frames']],[f['normal_load_newtons']['toes'] for f in feet],label=label)
            axes[5,0].plot(t,[np.linalg.norm(f['com_velocity_error_mps'][:2]) for f in r['frames']],label=label)
            axes[5,1].plot(t,[np.linalg.norm(f['net_angular_momentum']) for f in r['frames']],label=label)
        for col,s in enumerate(('Right','Left')):
            axes[0,col].set_title(s+' toe collision geometry');axes[0,col].set_ylabel('Toe clearance (cm)')
            axes[0,col].axhline(0,color='k',alpha=.3);axes[1,col].set_ylabel('Toe forward speed (m/s)')
            axes[2,col].set_ylabel('Toe upward speed (m/s)');axes[3,col].set_ylabel('Toe fore/aft contact force (N)');axes[4,col].set_ylabel('Toe normal load (N)')
        axes[5,0].set_ylabel('Horizontal COM speed error (m/s)');axes[5,1].set_ylabel('Net angular momentum (kg·m²/s)')
        for ax in axes.flat:ax.grid(alpha=.2);ax.legend(fontsize=8);ax.set_xlim(0,max(reports[x]['observation_end'] for x in labels));ax.set_xlabel('Time (s)')
        fig.suptitle(f'{seed}: recorded toe contacts and delayed loss of balance\nLines stop at first fall; original-controller toe forces were not recorded and are omitted')
        for suffix in ('png','svg'):fig.savefig(ROOT/f'{seed}-mechanics.{suffix}',dpi=140)
        end=reports[labels[1]]['observation_end']
        for ax in axes.flat:ax.set_xlim(max(0.,end-3.),end)
        for suffix in ('png','svg'):fig.savefig(ROOT/f'{seed}-last-steps.{suffix}',dpi=140)
        plt.close(fig)
        calm=[e for e in reports[labels[0]]['touchdowns']['events'] if e['qualified_load_bearing_touchdown']]
        for label in labels[1:]:
            actual=[e for e in reports[label]['touchdowns']['events'] if e['qualified_load_bearing_touchdown']]
            comparisons.append({'label':label,'matched_steps':align_footfalls(actual,calm,reports[labels[0]]['observation_end'])})
    summary={'completed':True,'runs':{k:{'path':v['path'],'fall':v['fall'],'checks':v['checks'],
        'per_geometry_contacts_available':v['per_geometry_contacts_available'],
        'toe_contact_onsets':len(v['toe_contact_onsets']) if v['per_geometry_contacts_available'] else None,
        'contact_slowdown_screens':sum(e['forward_motion_then_slowdown'] for e in v['toe_contact_onsets']) if v['per_geometry_contacts_available'] else None} for k,v in reports.items()},
        'step_comparisons':comparisons,'elapsed_seconds':time.monotonic()-started,
        'scope':'Diagnostic only; no dynamics rerun, learned actor change, new final tests, causal toe-catch or teacher-overfitting conclusion.'}
    (ROOT/'report.json').write_text(json.dumps(summary,indent=2)+'\n')
    sections=[]
    for seed,scenario in ((114,'jab'),(111,'shove')):
        label=f'{seed}-{scenario}';r=reports[label]
        events=[e for e in r['toe_contact_onsets'] if e['time']>=1. and e['forward_motion_then_slowdown']]
        cells=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in (e['side'],round(e['time'],2),
            round(e['toe_clearance_m']*100,2),round(e['heel_clearance_m']*100,2),round(e['pre_mean_forward_toe_speed_mps'],2),
            round(e['post_mean_forward_toe_speed_mps'],2),round(e['toe_force_x_newtons'],1)))+'</tr>' for e in events)
        sections.append(f'<h2>{seed}: {scenario}, fall at {r["observation_end"]:.2f} s</h2>'
            '<p>Recorded toe-contact onsets following forward motion and subsequent slowdown. Ordinary landings can meet this screen; these are inspection times, not proven trips.</p>'
            '<table><tr><th>Foot</th><th>Time (s)</th><th>Toe gap (cm)</th><th>Heel gap (cm)</th><th>Speed before (m/s)</th><th>After (m/s)</th><th>Toe force X (N)</th></tr>'+cells+'</table>'
            f'<p><a href="{label}.json">Frame and step measurements</a> · <a href="{seed}-mechanics.svg">Full-run vector plot</a></p>'
            f'<img src="{seed}-last-steps.png" alt="Last three seconds: toe and heel clearance, speed, forces and body momentum">')
    (ROOT/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Human Fly: toe clearance and delayed falls</title>'
        '<style>body{font:17px/1.6 system-ui;max-width:1200px;margin:3rem auto;padding:0 1rem;background:#10191f;color:#e0edf4}a{color:#74ddce}td,th{padding:.5rem;text-align:left;border-bottom:1px solid #354650}table{border-collapse:collapse}img{width:100%}</style>'
        '<h1>Toe contacts and delayed falls</h1><p>Measured from saved states and recorded forces. No training or dynamics rerun. '
        'Lines stop at the first physical fall. Forces are sampled 2 ms before the corresponding pose; recordings have 20 ms spacing. '
        'Older original-controller files lack per-geometry forces; their toe-force lines are omitted, not estimated.</p>'
        '<p><a href="../../native-stability-review-20261103/index.html">Original comparison and interactive replays</a> · <a href="report.json">Complete audit</a></p>'
        ''.join(sections)+'</html>')
    print(json.dumps({'completed':True,'runs':len(reports),'elapsed_seconds':summary['elapsed_seconds']}),flush=True)


if __name__=='__main__':main()
