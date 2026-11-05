"""Inverse-dynamics feasibility diagnostic, not a physical controller or labels."""
from hashlib import sha256
import json
from pathlib import Path
import time
import mujoco
import numpy as np
from scipy.optimize import lsq_linear
from human_fly.retarget import JointCoordinates


def main():
    root=Path('artifacts/mocap/dynamics-audit-20261104');root.mkdir(exist_ok=False)
    started=time.monotonic()
    source=Path('/home/mark/tmp/human-fly/sources/msgym/msgym/MS-Human-700/MS-Human-700.xml')
    model=mujoco.MjModel.from_xml_path(str(source));data=mujoco.MjData(model)
    coords=JointCoordinates(model)
    report=json.loads(Path('artifacts/mocap/retarget-pilot-v2-20261104/report.json').read_text())
    results=[]
    try:
        for clip in report['clips']:
            with np.load(clip['reference']) as r:
                poses=r['qpos'];velocity=r['qvel'];dt=float(clip['frame_dt']);accel=np.gradient(velocity,dt,axis=0)
                errors=np.linalg.norm(r['model_markers']-r['target_markers'],axis=2)
                worst=np.unravel_index(np.argmax(errors),errors.shape)
                item={'category':clip['category'],'reference_sha256':clip['reference_sha256'],
                      'worst_marker':str(r['marker_names'][worst[1]]),'worst_frame':int(worst[0]),
                      'max_independent_speed':float(np.abs(velocity[:,coords.independent]).max()),'samples':[]}
            for index in (10,len(poses)//2,len(poses)-10):
                for speed in (.9,1.,1.1):
                    mujoco.mj_resetData(model,data);data.qpos[:]=poses[index];data.qvel[:]=velocity[index]*speed
                    mujoco.mj_forward(model,data)
                    # Sparse transmission rows are stored per actuator.
                    moment=np.zeros((model.nu,model.nv))
                    for j in range(model.nu):
                        a=int(data.moment_rowadr[j]);b=a+int(data.moment_rownnz[j])
                        moment[j,data.moment_colind[a:b]]=data.actuator_moment[a:b]
                    data.act[:]=0.;mujoco.mj_fwdActuation(model,data);bias=data.actuator_force.copy()
                    data.act[:]=1.;mujoco.mj_fwdActuation(model,data);gain=data.actuator_force.copy()-bias
                    test=np.linspace(.05,.95,model.na);data.act[:]=test;mujoco.mj_fwdActuation(model,data)
                    np.testing.assert_allclose(moment.T@(bias+gain*test),data.qfrc_actuator,atol=1e-9,rtol=1e-10)
                    # Inverse contact solve gives required generalized applied force;
                    # any nonzero floating-root requirement cannot be a muscle command.
                    data.qacc[:]=accel[index]*speed**2;mujoco.mj_inverse(model,data)
                    required=data.qfrc_inverse.copy()
                    _,chain=coords.expand(data.qpos[coords.independent])
                    matrix=chain.T@(moment.T*gain);target=chain.T@(required-moment.T@bias)
                    # Diagnostic solve uses individual muscles (maximum authority),
                    # never actuator forces applied as external joint assistance.
                    weights=1./np.maximum(np.linalg.norm(matrix,axis=1),1.)
                    A=matrix*weights[:,None];b=target*weights
                    # Small effort regularizer; solve strictly within activation bounds.
                    result=lsq_linear(np.concatenate([A,np.eye(model.nu)*.001]),np.r_[b,np.zeros(model.nu)],bounds=(0,1),method='trf',lsq_solver='lsmr',max_iter=30,lsmr_tol=1e-5)
                    achieved=moment.T@(bias+gain*result.x)
                    item['samples'].append({'frame':index,'speed':speed,'contacts':int(data.ncon),
                        'required_root_force_N':float(np.linalg.norm(required[:3])),
                        'required_root_torque_Nm':float(np.linalg.norm(required[3:6])),
                        'muscle_root_force_N':float(np.linalg.norm(achieved[:3])),
                        'solver_success':bool(result.success),'scaled_residual_norm':float(np.linalg.norm(A@result.x-b)),
                        'activation_mean':float(result.x.mean())})
            results.append(item);print(json.dumps(item),flush=True)
        (root/'report.json').write_text(json.dumps({'complete':True,'clips':results,'elapsed_seconds':time.monotonic()-started,
            'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'physical_steps':0,'learned_updates':0,
            'scope':'Inverse-dynamics feasibility only. No action labels admitted, no physical execution.'},indent=2)+'\n')
    except BaseException as exc:
        (root/'failure.json').write_text(json.dumps({'error':repr(exc),'completed_clips':results},indent=2)+'\n');raise


if __name__=='__main__':main()
