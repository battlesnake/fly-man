"""Orientation-aware public BVH candidate library with measured retiming checks."""
from datetime import datetime
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from human_fly.mocap import read_bvh
from human_fly.retarget import anatomical_targets
from human_fly.mocap_orientation import orientation_targets,SegmentIK
from human_fly.runtime import ZONE


def digest(p):return sha256(Path(p).read_bytes()).hexdigest()


def expanded_derivatives(coords,values,velocity,acceleration):
    q,jac=coords.expand(values);v=jac@velocity;a=np.zeros_like(q);a[coords.independent]=acceleration
    known=set(coords.independent);remaining=list(coords.constraints)
    while remaining:
        progress=False
        for row in list(remaining):
            first,second,coefs=row
            if second is not None and second not in known:continue
            if second is not None:
                x=q[second]-coords.model.qpos0[second]
                first_der=np.polynomial.polynomial.polyval(x,np.arange(1,5)*coefs[1:])
                second_der=np.polynomial.polynomial.polyval(x,np.arange(2,5)*np.arange(1,4)*coefs[2:])
                a[first]=first_der*a[second]+second_der*v[second]**2
            known.add(first);remaining.remove(row);progress=True
        if not progress:raise ValueError('Unresolved acceleration dependency')
    return q,v,a


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('artifacts/mocap/oriented-bounded-20261104'))
    parser.add_argument('--ids',nargs='+');args=parser.parse_args()
    root=args.root;root.mkdir(exist_ok=False)
    started=time.monotonic();source='/home/mark/tmp/human-fly/sources/msgym/msgym/MS-Human-700/MS-Human-700.xml'
    model=mujoco.MjModel.from_xml_path(source)
    declaration=json.loads(Path('configs/mocap-curriculum-v1.json').read_text())
    assets=json.loads(Path('artifacts/mocap/source-manifest-20261104.json').read_text())
    inventory={f['name']:f for r in assets['records'] for f in r.get('bvh_files',[])}
    report={'complete':False,'created_at':datetime.now(ZONE).isoformat(),'clips':[],
        'config_sha256':digest('configs/mocap-curriculum-v1.json'),'model_xml_sha256':digest(source),
        'source_sha256':{p:digest(p) for p in ('human_fly/mocap_orientation.py','human_fly/retarget.py','human_fly/mocap.py',__file__)},
        'physical_steps':0,'learned_updates':0,'scope':'Kinematic candidate references only; physical learning and admission remain separate.'}
    try:
        for chosen in declaration['clips']:
            if args.ids and chosen['id'] not in args.ids:continue
            source=inventory[chosen['source']];assert digest(source['path'])==source['sha256']
            raw=read_bvh(source['path']);begin=min(.5,raw.duration/8);end=min(begin+3.,raw.duration)
            motion=raw.resample(dt=.04,start=begin,stop=end)
            names,targets,mapping=anatomical_targets(motion,model);rotation_names,rotations=orientation_targets(motion,model,mapping)
            ik=SegmentIK(model,names,rotation_names,[3. if n=='pelvis' else 1.5 if 'toes' in n else 1. for n in names])
            q=ik.coordinates.expand(model.key_qpos[0,ik.coordinates.independent])[0]
            ik.rotation_targets=rotations[0];x=q[ik.coordinates.independent];res,jac=ik.residual_jacobian(x,targets[0],x)
            for i in np.linspace(0,len(x)-1,8,dtype=int):
                delta=np.zeros_like(x);delta[i]=1e-6
                difference=(ik.residual_jacobian(x+delta,targets[0],x)[0]-ik.residual_jacobian(x-delta,targets[0],x)[0])/2e-6
                np.testing.assert_allclose(jac[-9*len(rotation_names):,i],difference[-9*len(rotation_names):],atol=2e-6,rtol=2e-5)
            poses=[];fits=[]
            for i,target in enumerate(targets):
                ik.rotation_targets=rotations[i];q,fit=ik.solve(target,q,max_evaluations=60 if i==0 else 25)
                poses.append(q);fits.append(fit)
            poses=np.asarray(poses)
            def floor(q):
                ik.positions(q)
                return min(ik.data.geom_xpos[g,2]-abs(ik.data.geom_xmat[g].reshape(3,3)[2,2])*model.geom_size[g,1]-model.geom_size[g,0] for g in ik.foot_geoms)
            before=np.asarray([floor(q) for q in poses])
            # One constant offset for the whole clip preserves vertical derivatives
            # and genuine flight. Never force a supporting contact on each frame.
            offset=float(np.quantile(before,.05)+.0005);poses[:,1]-=offset;targets[:,:,2]-=offset
            times=np.arange(len(poses))*.04;c=ik.coordinates;spline=PchipInterpolator(times,poses[:,c.independent],axis=0)
            qva=[expanded_derivatives(c,spline(t),spline(t,1),spline(t,2)) for t in times]
            qpos,qvel,qacc=(np.asarray([v[j] for v in qva]) for j in range(3))
            achieved=np.asarray([ik.positions(q) for q in qpos]);gaps=np.asarray([floor(q) for q in qpos])
            error=np.linalg.norm(achieved-targets,axis=-1);limited=max([max(0.,float((lo-qpos[:,a]).max()),float((qpos[:,a]-hi).max())) for a,lo,hi in c.limited] or [0.])
            # Compare actual sampled derivatives under constant time warp,
            # including polynomial equality curvature (not just finite qpos diff).
            checks=[]
            for speed in (.9,1.,1.1):
                t=.37*times[-1];q,v,a=expanded_derivatives(c,spline(t),speed*spline(t,1),speed**2*spline(t,2))
                h=1e-5;q0=c.expand(spline(t-speed*h))[0];q1=c.expand(spline(t+speed*h))[0]
                np.testing.assert_allclose(v,(q1-q0)/(2*h),atol=5e-5,rtol=1e-5)
                np.testing.assert_allclose(a,(q1-2*q+q0)/(h*h),atol=1e-4,rtol=1e-4)
                checks.append({'speed':speed,'velocity_acceleration_passed':True})
            output=root/chosen['id'];output.mkdir()
            np.savez_compressed(output/'reference.npz',qpos=qpos,qvel=qvel,qacc=qacc,time=times,
                target_markers=targets,model_markers=achieved,marker_names=names,floor_minimum=gaps)
            item={**chosen,'source':source,'reference':str(output/'reference.npz'),'reference_sha256':digest(output/'reference.npz'),
                'source_interval':[begin,end],'frame_dt':.04,'frames':len(poses),'coordinate_rms_m':float(np.sqrt(np.mean((achieved-targets)**2))),
                'maximum_marker_error_m':float(error.max()),'minimum_floor_gap_m':float(gaps.min()),'maximum_joint_limit_violation':limited,
                'constant_ground_offset_m':offset,'maximum_independent_speed':float(np.abs(qvel[:,c.independent]).max()),
                'orientation_jacobian_passed':True,'retiming_checks':checks,'kinematic_screen_passed':bool(np.sqrt(np.mean((achieved-targets)**2))<.06 and error.max()<.15 and gaps.min()>-.01 and limited<.001),
                'physically_qualified':False,'mapping':mapping,'solver_converged_frames':sum(f['solver_success'] for f in fits)}
            item['dependent_limit_restrictions']=ik.limit_restrictions
            (output/'report.json').write_text(json.dumps(item,indent=2)+'\n');report['clips'].append(item)
            (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps({k:item[k] for k in ('id','split','frames','kinematic_screen_passed','maximum_marker_error_m','minimum_floor_gap_m','maximum_independent_speed')}),flush=True)
        report.update(complete=True,elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        report['error']=repr(exc);(root/'failure.json').write_text(json.dumps({'error':repr(exc)})+'\n');raise
    finally:(root/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
