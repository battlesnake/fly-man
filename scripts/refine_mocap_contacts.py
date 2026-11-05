"""Provisional grounded reference smoothing/contact projection, never control."""
from hashlib import sha256
import json
from pathlib import Path
import time
import mujoco
import numpy as np
from scipy.signal import savgol_filter
from scipy.optimize import brentq
from human_fly.retarget import MarkerIK


def main():
    root=Path('artifacts/mocap/contact-projection-v2-20261104');root.mkdir(exist_ok=False)
    prior=json.loads(Path('artifacts/mocap/retarget-pilot-v2-20261104/report.json').read_text())
    model=mujoco.MjModel.from_xml_path('/home/mark/tmp/human-fly/sources/msgym/msgym/MS-Human-700/MS-Human-700.xml')
    data=mujoco.MjData(model);started=time.monotonic();results=[]
    try:
        for clip in prior['clips']:
            with np.load(clip['reference']) as source:
                original=source['qpos'].copy();targets=source['target_markers'].copy();names=source['marker_names'].tolist();times=source['time'].copy()
            ik=MarkerIK(model,names);c=ik.coordinates;dt=clip['frame_dt']
            # Five-frame quadratic filter on independent coordinates, then exact
            # polynomial expansion; no smoothing of dependent joints separately.
            independent=savgol_filter(original[:,c.independent],5,2,axis=0)
            independent=np.clip(independent,c.low+1e-9,c.high-1e-9)
            poses=np.stack([c.expand(v)[0] for v in independent]);unprojected=poses.copy();bracket_failures=0
            for sweep in range(3):
                velocity=np.gradient(poses,dt,axis=0);accel=np.gradient(velocity,dt,axis=0)
                for i in range(len(poses)):
                    q=poses[i].copy()
                    # This pilot explicitly assumes these four short segments
                    # are grounded; it is not valid for flight/jump retargeting.
                    def load(offset):
                        mujoco.mj_resetData(model,data);data.qpos[:]=q;data.qpos[1]+=offset
                        data.qvel[:]=velocity[i];data.qacc[:]=accel[i];mujoco.mj_inverse(model,data)
                        return float(data.qfrc_inverse[1])
                    low=max(-.03,float(unprojected[i,1]-.03-q[1]));high=min(.03,float(unprojected[i,1]+.03-q[1]))
                    a,b=load(low),load(high)
                    if a*b>0:bracket_failures+=1;continue
                    offset=brentq(load,low,high,xtol=2e-7,maxiter=64)
                    poses[i,1]+=offset
            velocity=np.gradient(poses,dt,axis=0);accel=np.gradient(velocity,dt,axis=0)
            achieved=[];gaps=[];root_force=[];root_torque=[];contacts=[]
            for i,q in enumerate(poses):
                achieved.append(ik.positions(q))
                foot=[]
                for geom in ik.foot_geoms:
                    r=ik.data.geom_xmat[geom].reshape(3,3)
                    foot.append(ik.data.geom_xpos[geom,2]-abs(r[2,2])*model.geom_size[geom,1]-model.geom_size[geom,0])
                gaps.append(min(foot));mujoco.mj_resetData(model,data);data.qpos[:]=q;data.qvel[:]=velocity[i];data.qacc[:]=accel[i]
                mujoco.mj_inverse(model,data);root_force.append(data.qfrc_inverse[:3].copy());root_torque.append(data.qfrc_inverse[3:6].copy());contacts.append(data.ncon)
            error=np.linalg.norm(np.asarray(achieved)-targets,axis=-1)
            folder=root/clip['category'];folder.mkdir()
            np.savez_compressed(folder/'reference.npz',qpos=poses,qvel=velocity,qacc=accel,time=times,
                model_markers=achieved,target_markers=targets,marker_names=names,floor_minimum=gaps,
                inverse_root_force=root_force,inverse_root_torque=root_torque,ncon=contacts)
            item={'category':clip['category'],'source':clip['source'],'reference':str(folder/'reference.npz'),
                'reference_sha256':sha256((folder/'reference.npz').read_bytes()).hexdigest(),
                'frame_dt':dt,'frames':len(poses),'coordinate_rms_m':float(np.sqrt(np.mean((np.asarray(achieved)-targets)**2))),
                'maximum_marker_error_m':float(error.max()),'minimum_floor_gap_m':float(min(gaps)),
                'max_root_vertical_change_m':float(np.abs(poses[:,1]-original[:,1]).max()),
                'maximum_root_force_N':float(np.linalg.norm(root_force,axis=1).max()),
                'mean_root_force_N':float(np.linalg.norm(root_force,axis=1).mean()),
                'maximum_root_torque_Nm':float(np.linalg.norm(root_torque,axis=1).max()),
                'frames_with_contacts':int(np.count_nonzero(contacts)),'root_solve_bracket_failures':bracket_failures,
                'kinematic_screen_passed':False,'physically_qualified':False,
                'scope':'Provisional contact projection. No physical execution or muscle label admission.'}
            (folder/'report.json').write_text(json.dumps(item,indent=2)+'\n');results.append(item);print(json.dumps(item),flush=True)
        (root/'report.json').write_text(json.dumps({'complete':True,'clips':results,'elapsed_seconds':time.monotonic()-started,
            'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'physical_steps':0,'learned_updates':0},indent=2)+'\n')
    except BaseException as exc:
        (root/'failure.json').write_text(json.dumps({'error':repr(exc),'completed':results},indent=2)+'\n');raise


if __name__=='__main__':main()
