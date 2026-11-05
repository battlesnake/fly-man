"""Convert sealed motion/teacher data to the qualified quaternion-root variant."""
from datetime import datetime
import json
from pathlib import Path
import time
import mujoco
import numpy as np
import torch

from human_fly.free_root import transfer
from human_fly.free_mocap import PREPARED, BODY, VERSION, physical_state, normalizer, normalize, Reference
from human_fly.mocap_learning import MODEL, PREP, rate_command
from human_fly.stage0 import sha256
from human_fly.runtime import ZONE


def main():
    PREPARED.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report={'passed':False,'version':VERSION,'created_at':datetime.now(ZONE).isoformat(),'clips':[],
            'source_sha256':{p:sha256(Path(p)) for p in ('human_fly/free_root.py','human_fly/free_mocap.py',__file__)}}
    try:
        conversion=json.loads((BODY.parent/'report.json').read_text());assert conversion['passed']
        assert sha256(BODY)==conversion['model_mjb_sha256']
        old=mujoco.MjModel.from_xml_path(str(MODEL));a=mujoco.MjData(old)
        new=mujoco.MjModel.from_binary_path(str(BODY));b=mujoco.MjData(new)
        previous=json.loads((PREP/'report.json').read_text());key_ids=previous['key_body_ids']
        with np.load(PREP/'normalization.npz') as n:mean,var=normalizer(n['mean'],n['var'])
        np.savez(PREPARED/'normalization.npz',mean=mean,var=var)
        library=Path('artifacts/mocap/oriented-curriculum-20261104/report.json')
        for item in json.loads(library.read_text())['clips']:
            if not item['kinematic_screen_passed']:continue
            source=Path(item['reference']);assert sha256(source)==item['reference_sha256']
            with np.load(source) as data:
                arrays={key:data[key].copy() for key in ('time','marker_names','model_markers','target_markers')}
                poses=[];velocities=[]
                for q,v in zip(data['qpos'],data['qvel']):
                    mujoco.mj_resetData(old,a);a.qpos[:]=q;a.qvel[:]=v;a.act[:]=.15
                    transfer(old,a,new,b);poses.append(b.qpos.copy());velocities.append(b.qvel.copy())
            folder=PREPARED/item['id'];folder.mkdir();path=folder/'reference.npz'
            np.savez_compressed(path,**arrays,qpos=np.asarray(poses),qvel=np.asarray(velocities))
            converted={**item,'scalar_reference':str(source),'scalar_reference_sha256':item['reference_sha256'],
                       'reference':str(path),'reference_sha256':sha256(path)}
            reference=Reference(new,converted)
            # Pose interpolation preserves converted source frames and coupled joints.
            for i,t in enumerate(arrays['time']):
                q,v=reference.sample(t,1.)
                np.testing.assert_allclose(q[:3],poses[i][:3],atol=2e-12,rtol=2e-12)
                np.testing.assert_allclose(q[7:],poses[i][7:],atol=2e-12,rtol=2e-12)
                assert abs(float(np.dot(q[3:7],poses[i][3:7])))>1-1e-12
            checks=[]
            for rate in (.9,1.,1.1):
                t=.371*reference.duration;q,v=reference.sample(t,rate);h=1e-6
                before,_=reference.sample(t-rate*h,rate);after,_=reference.sample(t+rate*h,rate)
                finite=np.zeros(new.nv);mujoco.mj_differentiatePos(new,finite,2*h,before,after)
                np.testing.assert_allclose(v,finite,atol=2e-6,rtol=2e-5)
                checks.append({'rate':rate,'native_quaternion_velocity_check':True})
            converted['derivative_checks']=checks;report['clips'].append(converted)
        inputs=[];targets=[]
        for source in previous['splits']['train']['sources']:
            path=Path(source['path']);assert sha256(path)==source['sha256']
            with np.load(path) as archive:
                states=archive['integration_state'];actions=archive['policy_action']
                for index in range(0,len(actions),4):
                    mujoco.mj_setState(old,a,states[index],mujoco.mjtState.mjSTATE_INTEGRATION)
                    transfer(old,a,new,b)
                    raw=physical_state(new,b,key_ids)
                    inputs.append(np.r_[normalize(raw,mean,var),rate_command('walk_forward',(1.,0.),1.)]);targets.append(actions[index].copy())
        encoded=np.load(PREP/'encoded-training-targets.npy')
        x=np.asarray(inputs,np.float32);y=np.asarray(targets,np.float32)
        assert x.shape==(4000,2304) and y.shape==(4000,700) and len(encoded)==4000
        np.savez_compressed(PREPARED/'anchors.npz',x=x,y=y,encoded=encoded)
        saved=torch.load('artifacts/verification/mocap-learning-20261104/initializer.pt',map_location='cpu',weights_only=True)
        old_weight=saved['state_dict']['encoder.weight'];assert old_weight.shape[1]==2301
        weight=torch.zeros((len(old_weight),2304),dtype=old_weight.dtype)
        weight[:,0]=old_weight[:,0]
        weight[:,7:86]=old_weight[:,4:83]
        weight[:,86]=old_weight[:,85];weight[:,87]=-old_weight[:,83];weight[:,88]=old_weight[:,84]
        weight[:,92:]=old_weight[:,89:]
        saved['config']['observation_dim']=2304;saved['state_dict']['encoder.weight']=weight
        saved.update(algorithm=VERSION,body_variant='quaternion-root-v1',body_sha256=sha256(BODY),
                     observation_version='world-rotation-columns-physical-2289-v1',step=0,warmup_step=0)
        torch.save(saved,PREPARED/'initializer.pt')
        report.update(passed=True,model_sha256=sha256(BODY),key_body_ids=key_ids,anchors=4000,
                      artifacts={name:sha256(PREPARED/name) for name in ('normalization.npz','anchors.npz','initializer.pt')},
                      old_library_sha256=sha256(library),old_teacher_report_sha256=sha256(PREP/'report.json'),
                      physical_steps=0,elapsed_seconds=time.monotonic()-started,
                      scope='Converted data/normalizer/initializer and native time-warp derivative checks only. No optimization or physical skill admission.')
        print(json.dumps({k:v for k,v in report.items() if k not in ('clips','source_sha256')}),flush=True)
    except BaseException as exc:
        report['error']=repr(exc);(PREPARED/'failure.json').write_text(json.dumps({'error':repr(exc)})+'\n');raise
    finally:(PREPARED/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
