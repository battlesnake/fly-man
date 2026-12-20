"""Quaternion-root motion references and physical observations, versioned apart."""
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from human_fly.disturbances import FallMonitor
from human_fly.free_root import spatial_jacobian
from human_fly.mocap_learning import InvalidPhysics, TRAIN_IDS, rate_command, physical_scales, PREP
from human_fly.retarget import LANDMARKS
from human_fly.stage0 import sha256

VERSION='free-root-public-mocap-v1'
PREPARED=Path('artifacts/verification/free-mocap-data-20261104')
BODY=Path('artifacts/verification/free-root-20261104/model.mjb')


def physical_state(model,data,key_ids):
    if model.nq<86 or model.nv<85 or model.nu!=700:raise ValueError('Wrong free-root rig')
    root=model.body('pelvis').id
    rotation=data.xmat[root].reshape(3,3)
    # Two rotation-matrix columns avoid Euler singularities and quaternion sign
    # ambiguity. Body root velocity is expressed in world Cartesian coordinates.
    spatial=spatial_jacobian(model,data,root)[:,:85]@data.qvel[:85]
    return np.r_[data.xpos[root,2],rotation[:,:2].reshape(-1),data.qpos[7:86],spatial,data.qvel[6:85],
                 data.act,data.actuator_length,np.clip(data.actuator_velocity,-100,100),
                 (data.xpos[key_ids]-data.xpos[root]).reshape(-1)].astype(np.float32)


def normalizer(old_mean,old_var):
    var=physical_scales(old_var)
    mean=np.r_[old_mean[0]+.95,np.zeros(6),old_mean[4:83],
               old_mean[85],-old_mean[83],old_mean[84],np.zeros(3),old_mean[89:]]
    variance=np.r_[var[0],np.ones(6),var[4:83],var[85],var[83],var[84],np.full(3,4.),var[89:]]
    assert mean.shape==variance.shape==(2289,)
    return mean,variance


def normalize(raw,mean,var):
    if raw.shape!=(2289,) or not np.isfinite(raw).all():raise ValueError('Invalid free-root physical observation')
    return np.clip((raw-mean)/np.sqrt(var+1e-8),-10,10).astype(np.float32)


class ChildCoordinates:
    def __init__(self,model):
        self.model=model;self.constraints=[]
        for i,kind in enumerate(model.eq_type):
            if int(kind)!=int(mujoco.mjtEq.mjEQ_JOINT):continue
            j1,j2=int(model.eq_obj1id[i]),int(model.eq_obj2id[i])
            a=int(model.jnt_qposadr[j1]);b=int(model.jnt_qposadr[j2]) if j2>=0 else None
            assert a>=7 and (b is None or b>=7)
            self.constraints.append((a,b,model.eq_data[i,:5].copy()))
        driven={a for a,_,_ in self.constraints}
        self.independent=np.array([i for i in range(7,model.nq) if i not in driven])

    def expand(self,values,derivatives):
        q=self.model.qpos0.copy();v=np.zeros(self.model.nv)
        q[self.independent]=values;v[self.independent-1]=derivatives
        known=set(self.independent);pending=list(self.constraints)
        while pending:
            progress=False
            for row in list(pending):
                a,b,coefs=row
                if b is not None and b not in known:continue
                x=q[b]-self.model.qpos0[b] if b is not None else 0.
                q[a]=self.model.qpos0[a]+np.polynomial.polynomial.polyval(x,coefs)
                if b is not None:v[a-1]=np.polynomial.polynomial.polyval(x,np.arange(1,5)*coefs[1:])*v[b-1]
                pending.remove(row);known.add(a);progress=True
            if not progress:raise ValueError('Unresolved child equality')
        return q,v


class Reference:
    def __init__(self,model,item):
        self.item=item;self.coords=ChildCoordinates(model)
        assert sha256(Path(item['reference']))==item['reference_sha256']
        with np.load(item['reference']) as a:
            self.times=a['time'].copy();self.duration=float(self.times[-1])
            self.position=PchipInterpolator(self.times,a['qpos'][:,:3],axis=0)
            self.joints=PchipInterpolator(self.times,a['qpos'][:,self.coords.independent],axis=0)
            rotations=Rotation.from_quat(a['qpos'][:,[4,5,6,3]])
            self.rotation=Slerp(self.times,rotations)
            self.local_omega=(rotations[:-1].inv()*rotations[1:]).as_rotvec()/np.diff(self.times)[:,None]
            self.velocity=(a['model_markers'][-1,0,:2]-a['model_markers'][0,0,:2])/self.duration

    def sample(self,phase,rate):
        t=float(np.clip(phase,0,self.duration));q,v=self.coords.expand(self.joints(t),rate*self.joints(t,1))
        q[:3]=self.position(t);q[3:7]=self.rotation(t).as_quat()[[3,0,1,2]]
        v[:3]=rate*self.position(t,1)
        interval=min(len(self.times)-2,max(0,int(np.searchsorted(self.times,t,side='right')-1)))
        v[3:6]=rate*self.local_omega[interval]
        return q,v


class MotionEnv:
    def __init__(self):
        report=json.loads((PREPARED/'report.json').read_text());assert report['passed']
        assert sha256(BODY)==report['model_sha256']
        self.model=mujoco.MjModel.from_binary_path(str(BODY));self.data=mujoco.MjData(self.model);self.target=mujoco.MjData(self.model)
        self.references={x['id']:Reference(self.model,x) for x in report['clips']}
        assert all(self.references[x].item['split']=='train' for x in TRAIN_IDS)
        self.key_ids=report['key_body_ids'];self.marker_ids=[self.model.body(n).id for n in LANDMARKS]
        self.pelvis_id=self.model.body('pelvis').id
        with np.load(PREPARED/'normalization.npz') as a:self.mean=a['mean'].copy();self.var=a['var'].copy()
        self.state_spec=mujoco.mjtState.mjSTATE_INTEGRATION
        self.joint_indices=ChildCoordinates(self.model).independent;self.stats={}

    def refresh(self,data):
        mujoco.mj_fwdPosition(self.model,data);mujoco.mj_fwdVelocity(self.model,data)

    def target_state(self):
        q,v=self.reference.sample(self.phase,self.rate);self.target.qpos[:]=q;self.target.qvel[:]=v;self.refresh(self.target)
        return q,v

    def observe(self):
        return np.r_[normalize(physical_state(self.model,self.data,self.key_ids),self.mean,self.var),self.cmd].astype(np.float32)

    def critic_observe(self,observation):
        q,v=self.target_state();r=self.target.xmat[self.pelvis_id].reshape(3,3)
        pose=np.r_[q[2],r[:,:2].reshape(-1),q[7:]]
        return np.r_[observation,pose/2.,np.clip(v/10.,-5,5),self.phase/self.reference.duration,
                     (self.reference.duration-self.phase)/self.rate].astype(np.float32)

    def reset(self,clip,rate,phase=0.):
        self.reference=self.references[clip]
        if not 0<=phase<self.reference.duration or not .9<=rate<=1.1:raise ValueError('Reset outside declared range')
        self.rate=float(rate);self.phase=self.initial_phase=float(phase)
        self.cmd=rate_command(self.reference.item['skill'],self.reference.velocity*rate,rate)
        mujoco.mj_resetData(self.model,self.data);q,v=self.reference.sample(phase,rate)
        self.data.qpos[:]=q;self.data.qvel[:]=v;self.data.act[:]=.15;self.refresh(self.data)
        self.monitor=FallMonitor(SimpleNamespace(model=self.model,data=self.data,pelvis_id=self.pelvis_id));self.monitor.sample()
        self.stats={'clip':clip,'rate':self.rate,'initial_phase':phase,'steps':0,'actor_reference_queries':0,'step_pose_writes':0,'root_assistance':0}
        self.last_terms={};return self.observe()

    def snapshot(self):
        state=np.empty(mujoco.mj_stateSize(self.model,self.state_spec));mujoco.mj_getState(self.model,self.data,state,self.state_spec);return state

    def step(self,action):
        action=np.asarray(action)
        if action.shape!=(700,) or not np.isfinite(action).all():raise ValueError('Invalid muscle control')
        before=self.snapshot();warning=self.data.warning.number.copy();old_time=float(self.data.time)
        self.data.ctrl[:]=1./(1.+np.exp(-5.*(np.clip(action,-1,1)-.5)))
        mujoco.mj_step(self.model,self.data,nstep=10)
        valid=(abs(self.data.time-old_time-.02)<1e-8 and np.isfinite(self.data.qpos).all() and
               np.isfinite(self.data.qvel).all() and np.max(np.abs(self.data.qvel))<500)
        differences=self.data.warning.number.copy()-warning
        if not valid or np.any(differences):
            bad=self.snapshot();mujoco.mj_setState(self.model,self.data,before,self.state_spec);self.refresh(self.data)
            raise InvalidPhysics(before,bad,differences)
        self.refresh(self.data);self.phase=min(self.reference.duration,self.initial_phase+self.data.time*self.rate)
        self.monitor.sample();self.stats['steps']+=1;q,v=self.target_state()
        relative=self.data.xpos[self.marker_ids]-self.data.xpos[self.pelvis_id]
        target=self.target.xpos[self.marker_ids]-self.target.xpos[self.pelvis_id]
        marker_mse=float(np.mean(np.sum((relative-target)**2,axis=1)))
        child_mse=np.mean((self.data.qpos[self.joint_indices]-q[self.joint_indices])**2)
        # Rotation discrepancy is chart-free; never subtract quaternion signs.
        relative_rotation=self.target.xmat[self.pelvis_id].reshape(3,3).T@self.data.xmat[self.pelvis_id].reshape(3,3)
        angle=np.arccos(np.clip((np.trace(relative_rotation)-1)/2,-1,1))
        pose_mse=float((child_mse*len(self.joint_indices)+angle**2)/(len(self.joint_indices)+3))
        vel_mse=float(np.mean((self.data.qvel[self.joint_indices-1]-v[self.joint_indices-1])**2))
        root_mse=float(np.sum((self.data.qvel[:3]-v[:3])**2))
        height_error=float(self.data.xpos[self.pelvis_id,2]-self.target.xpos[self.pelvis_id,2])
        self.last_terms={'marker_rms_m':np.sqrt(marker_mse),'pose_mse':pose_mse,'velocity_mse':vel_mse,
                         'root_velocity_mse':root_mse,'height_error_m':height_error}
        reward=(.3*np.exp(-2*pose_mse)+.15*np.exp(-.1*vel_mse)+.25*np.exp(-40*marker_mse)+
                .15*np.exp(-2*root_mse)+.15*np.exp(-20*height_error**2)-.005*np.mean(self.data.ctrl**2))
        failed=bool(self.monitor.first is not None or self.data.xpos[self.pelvis_id,2]<.4)
        if failed:reward-=2.
        return self.observe(),float(reward),failed,bool(self.phase>=self.reference.duration-1e-9)
