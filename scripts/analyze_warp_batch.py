"""CPU-only current-pose mechanics and actual GPU contact trace analysis."""
import json
from pathlib import Path
import shutil
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from human_fly.measurements import AlignedBalanceSampler,convex_hull_xy,support_distance_xy
from human_fly.stage0 import load_components,sha256


def contacts(trace,frame,world,model,feet,com):
    """Decode already recorded GPU forces; never call a native contact solver."""
    start,end=trace['contact_offsets'][frame-1:frame+1]
    ids=np.arange(start,end)[trace['contact_worldid'][start:end]==world]
    floor=model.geom('floor').id
    force=np.zeros(3);moment=np.zeros(3);plane_moment=np.zeros(3)
    loads={s:0. for s in feet};support=[];records=[]
    for i in ids:
        pair=trace['contact_geom'][i]
        if floor not in pair:continue
        other=int(pair[1] if pair[0]==floor else pair[0]);body=int(model.geom_bodyid[other])
        if body==0:continue
        sign=1. if pair[0]==floor else -1.
        wrench=sign*trace['contact_world_force_torque'][i].astype(float)
        p=trace['contact_position'][i].astype(float)
        f,torque=wrench[:3],wrench[3:]
        force+=f;moment+=np.cross(p-com,f)+torque;plane_moment+=np.cross(p,f)+torque
        side=next((s for s,bodies in feet.items() if body in bodies),None)
        normal=max(0.,float(trace['contact_local_force_torque'][i,0]))
        if side is not None:
            loads[side]+=normal
            if normal>2.:support.append(p[:2])
        records.append({'body':body,'geom':other,'foot':side,'position_world_m':p.tolist(),
            'force_world_newtons':f.tolist(),'torque_world_newton_metres':torque.tolist(),
            'normal_force_newtons':normal})
    return {'time':float(trace['time'][frame,world])-.002,'ground_force_world_newtons':force.tolist(),
        'ground_moment_about_com_newton_metres':moment.tolist(),'moment_origin_com_world_m':np.asarray(com).tolist(),
        'centre_of_pressure_world_m':[-float(plane_moment[1])/force[2],float(plane_moment[0])/force[2],0.] if force[2]>1e-6 else None,
        'feet_normal_force_newtons':loads,'support_hull_xy_m':convex_hull_xy(support),'contacts':records,
        'support_contact_threshold_newtons':2.,
        'scope':'Actual recorded GPU solver forces at the last physics substep; no native force solve. Foot contacts define support; all body contacts contribute to the resultant.'}


def main():
    root=Path('artifacts/biomechanics/warp-batch-v3-20261102');root.mkdir(parents=True,exist_ok=False)
    source=Path('artifacts/verification/warp-batch-sixteen-20261102')
    report=json.loads((source/'report.json').read_text());assert report['passed']
    final=json.loads(Path('artifacts/verification/warp-batch-mechanics-v2-20261102/measurements.json').read_text())
    final={r['world']:r['measurement'] for r in final if r['batch']=='sixteen'}
    started=time.perf_counter();env,norm,_,_=load_components('zero',False,20,'full')
    base=env.unwrapped;m=base.model;sampler=AlignedBalanceSampler(base)
    assert m.geom_pos[m.geom('floor').id,2]==0.
    rows=[];residuals=[];upright_residuals=[];errors=[];measurements=[]
    try:
        with np.load(source/'traces.npz') as archive:
            a={k:archive[k] for k in archive.files}
        for world,record in enumerate(report['records']):
            env.reset(seed=record['seed']);states=[]
            for frame,t in enumerate(a['logical_time'][:,world]):
                for field in ('qpos','qvel','act','xpos','xipos','ximat','cvel','subtree_com'):
                    target=getattr(base.data,field)
                    target[:]=a[field][frame,world].reshape(target.shape)
                base.data.time=float(a['time'][frame,world])
                state=sampler.sample(include_contacts=False)
                state['measurement_version']='gpu-state-cpu-kinematics-v1'
                state['physics_backend']='mujoco_warp-float32'
                state['logical_control_time']=float(t)
                if frame:
                    contact=contacts(a,frame,world,m,sampler.foot_bodies,state['solver_state']['com_world'])
                    state['contact_solver']=contact
                    applied=a['external_wrench'][frame-1,world,1:,:3].sum(axis=0)
                    force=applied+sampler.mass*m.opt.gravity+contact['ground_force_world_newtons']
                    residual=np.asarray(state['targets']['linear_momentum_world_kg_m_s'])-state['solver_state']['linear_momentum_kg_m_s']-.002*force
                    state['last_substep_momentum_residual_Ns']=residual.tolist()
                    residuals.append(residual)
                    if state['pelvis_height']>.65 and state['upright_cosine']>.8:upright_residuals.append(residual)
                    for side in sampler.foot_bodies:
                        state['feet'][side].update(normal_force_newtons=contact['feet_normal_force_newtons'][side],
                            normal_force_time=contact['time'],contact=contact['feet_normal_force_newtons'][side]>2.)
                    state['targets']['braking_distance_to_last_contact_hull_m']=(support_distance_xy(
                        state['targets']['braking_cmp_world_xy_m'],contact['support_hull_xy_m'])
                        if state['targets']['pendulum_approximation_valid'] else None)
                states.append(state)
            # Match a separate decoder of each complete saved final GPU state.
            expected=final[world];last=states[-1]
            checks={key:float(np.max(np.abs(np.asarray(last[key])-expected[key])))
                for key in ('com_world','com_velocity_world','whole_body_angular_momentum')}
            checks['ground_force_newtons']=float(np.max(np.abs(np.asarray(last['contact_solver']['ground_force_world_newtons'])-expected['contact_solver']['ground_force_world_newtons'])))
            checks['linear_impulse_residual_Ns']=float(np.max(np.abs(np.asarray(last['last_substep_momentum_residual_Ns'])-expected['last_substep_momentum_residual_Ns'])))
            assert max(checks.values())<.002,checks
            errors.append(checks);measurements.append(states)
            fall=report['falls'][world]
            rows.append({'world':world,'seed':record['seed'],'fall':fall,'recorded_seconds':float(a['logical_time'][-1,world]),
                'fall_aftermath_seconds':float(a['logical_time'][-1,world]-fall['time']) if fall else None,
                'maximum_momentum_error_kg_m_s':float(max(np.linalg.norm(s['targets']['horizontal_momentum_error_kg_m_s']) for s in states)),
                'final_independent_decode_errors':checks})
        (root/'measurements.json').write_text(json.dumps(measurements)+'\n')
        fig,axes=plt.subplots(3,2,figsize=(13,10),layout='constrained')
        for col,world in enumerate((1,2)):
            states=measurements[world];t=a['logical_time'][:,world];st=np.array([s['contact_solver']['time'] for s in states[1:]])
            for index,color,name in ((0,'#187ca0','Forward X'),(1,'#be6d16','Sideways Y')):
                axes[0,col].plot(t,[s['targets']['horizontal_momentum_error_kg_m_s'][index] for s in states],label=name,color=color)
            for region,color in (('arms','#c26b2b'),('trunk','#8563a9'),('legs','#228b70')):
                keys={'arms':('right-arm','left-arm'),'trunk':('trunk-head-pelvis',),'legs':('right-leg','left-leg')}[region]
                values=[sum(s['angular_by_region_kg_m2_s'][k][0 if col==0 else 1] for k in keys) for s in states]
                axes[1,col].plot(t,values,label=region,color=color)
            for side,color in (('r','#187ca0'),('l','#be6d16')):
                axes[2,col].plot(st,[s['feet'][side]['normal_force_newtons'] for s in states[1:]],label=side+' foot',color=color)
            pulse=report['records'][world]['disturbance']['push'];fall=report['falls'][world]
            for ax in axes[:,col]:
                ax.axvspan(pulse['start_seconds'],pulse['start_seconds']+pulse['duration_seconds'],color='orange',alpha=.15)
                if fall:ax.axvline(fall['time'],ls='--',color='#be2444',label='Recorded fall')
                ax.grid(alpha=.2);ax.legend(fontsize=8);ax.set_xlabel('Simulation time (s)')
            axes[0,col].set_title(f'Seed {report["records"][world]["seed"]} · '+('100 N lateral jab' if col==0 else '20 N forward shove'))
        for row,label in enumerate(('Horizontal momentum error (kg·m/s)','Signed regional angular momentum (kg·m²/s)','Actual GPU foot normal force (N)')):
            axes[row,0].set_ylabel(label)
        axes[1,0].set_title('Roll-axis momentum (X)');axes[1,1].set_title('Pitch-axis momentum (Y)')
        fig.suptitle('Retained fly controller in sixteen GPU worlds — no learning\nCurrent-pose momenta; actual recorded GPU contact forces, sampled 2 ms earlier. Short horizons do not establish recovery.')
        for ext in ('png','svg'):fig.savefig(root/f'mechanics.{ext}',dpi=150)
        plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        batch_reports=[json.loads(Path(f'artifacts/verification/warp-batch-{label}-20261102/report.json').read_text()) for label in ('four','sixteen')]
        axes[0].bar(['4 worlds','16 worlds'],[r['aggregate_control_decisions_per_second'] for r in batch_reports],color='#187ca0')
        axes[0].set_ylabel('Aggregate control decisions / wall second')
        for r,label in zip(batch_reports,('four','sixteen')):
            with np.load(f'artifacts/verification/warp-batch-{label}-20261102/traces.npz') as data:
                axes[1].hist(data['physics_gpu_event_ms'],bins=40,histtype='step',density=True,label=f'{r["worlds"]} worlds')
        axes[1].set(xlabel='One physics step, CUDA-event time (ms)',ylabel='Density');axes[1].legend()
        fig.suptitle('Daytime: 5 ms cooperative work / 10 ms synchronized pauses\nLive CPU graph inference, GPU physics, transfers and recording; no optimizer. Peak whole-device memory <0.8 GB.')
        for ext in ('png','svg'):fig.savefig(root/f'throughput.{ext}',dpi=150)
        plt.close(fig)
        def stats(values):
            v=np.abs(values)
            return {'samples':len(v),'median_abs_component':float(np.median(v)),
                    'p95_abs_component':float(np.percentile(v,95)),'max_abs_component':float(v.max())}
        result={'passed':True,'frames':sum(map(len,measurements)),'rows':rows,'source_trace_sha256':sha256(source/'traces.npz'),
            'last_substep_linear_impulse_residual_Ns':stats(residuals),
            'upright_only_linear_impulse_residual_Ns':stats(upright_residuals),
            'upright_filter':'Pelvis above 0.65 m and trunk upright cosine >0.8; descriptive only, not a recovery gate.',
            'max_final_independent_decode_errors':{k:max(r[k] for r in errors) for k in errors[0]},
            'elapsed_seconds':time.perf_counter()-started,
            'scope':'Saved GPU trajectories only. CPU kinematics without dynamics solve; actual GPU contacts. Last-substep residuals measured, not silently accepted as zero. No learning, capture/recovery qualification or extra-step claim.'}
        (root/'report.json').write_text(json.dumps(result,indent=2)+'\n');shutil.copy2(__file__,root/Path(__file__).name)
        print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)
    finally:norm.close()


if __name__=='__main__':main()
