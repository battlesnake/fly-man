"""Native physical-only student interface and privileged training teacher."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from human_fly.disturbances import FallMonitor
from human_fly.free_mocap import BODY, PREPARED, physical_state, normalize
from human_fly.free_root import transfer
from human_fly.free_teacher import Measurement, ScalarTeacherAdapter, reference_fields, step_with_measurement
from human_fly.mocap_learning import rate_command, InvalidPhysics
from human_fly.observations import CycleFrame
from human_fly.retarget import LANDMARKS
from human_fly.stage0 import load_components,sha256
from scripts.qualify_free_teacher import OUTPUT as QUALIFICATION, state

ROOT=Path('artifacts/repertoire/feedback-distillation-20261105')


def pulse(seed):
    if seed%2==0:return None
    rng=np.random.default_rng(5200+seed)
    body=('humerus_r','humerus_l','thoracic1')[int(rng.integers(3))]
    angle=float(rng.uniform(-np.pi,np.pi));magnitude=float(rng.uniform(20.,40.))
    return dict(body=body,force=[magnitude*np.cos(angle),magnitude*np.sin(angle),0.],
                start=round(float(rng.uniform(1.,2.5))/.02)*.02,
                duration=round(float(rng.uniform(.10,.20))/.02)*.02)


class TeacherWorld:
    def __init__(self):
        qualification=json.loads((QUALIFICATION/'report.json').read_text())
        assert qualification['passed'] and qualification['actual_native_capture_parity']
        for p,h in qualification['code_sha256'].items():assert sha256(Path(p))==h,p
        assert sha256(BODY)==qualification['body_sha256']
        control=json.loads(Path('artifacts/verification/free-teacher-closed-loop-20261105/report.json').read_text())
        assert control['completed'] and control['admission_passed']
        for item in control['teacher_sources'].values():assert sha256(Path(item['path']))==item['sha256']
        self.env,self.normalization,self.teacher,_=load_components('teacher',False,cycles=20,variant='full')
        self.base=self.env.unwrapped;self.frame=CycleFrame(self.base,1)
        self.model=mujoco.MjModel.from_binary_path(str(BODY));self.data=mujoco.MjData(self.model)
        self.view=mujoco.MjData(self.model);self.source=mujoco.MjData(self.base.model)
        self.adapter=ScalarTeacherAdapter(self.base.model,self.model)
        self.pelvis_id=self.model.body('pelvis').id
        self.key_ids=self.base.key_body_ids;self.marker_ids=[self.model.body(n).id for n in LANDMARKS]
        prepared=json.loads((PREPARED/'report.json').read_text())
        assert sha256(PREPARED/'normalization.npz')==prepared['artifacts']['normalization.npz']
        with np.load(PREPARED/'normalization.npz') as a:self.mean=a['mean'].copy();self.var=a['var'].copy()
        previous=json.loads(Path('artifacts/verification/repertoire-walk-v2-20261104/report.json').read_text())
        self.sources={s['seed']:s for s in previous['splits']['train']['sources']}
        self.source_cache={};self.teacher_calls=0;self.decisions=0
        self.command=rate_command('walk_forward',(1.,0.),1.)

    def refresh(self):
        mujoco.mj_setState(self.model,self.view,state(self.model,self.data),mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_fwdPosition(self.model,self.view);mujoco.mj_fwdVelocity(self.model,self.view)

    def reset(self,seed,index=100,disturbance=None):
        key=(seed,index)
        if key not in self.source_cache:
            source=self.sources[seed];path=Path(source['path']);assert sha256(path)==source['sha256']
            with np.load(path) as a:saved=a['integration_state'][index].copy()
            self.source_cache[key]=(saved,json.loads((path.parent/'metrics.json').read_text()))
        saved,metadata=self.source_cache[key]
        mujoco.mj_resetData(self.base.model,self.source)
        mujoco.mj_setState(self.base.model,self.source,saved,mujoco.mjtState.mjSTATE_INTEGRATION)
        transfer(self.base.model,self.source,self.model,self.data)
        mujoco.mj_forward(self.model,self.data)
        self.measurement=Measurement.capture(self.data,self.key_ids,self.pelvis_id)
        self.initial_reference=metadata['initial_reference_time_seconds']
        self.trajectory=metadata['reference_trajectory_index']
        self.base.init_time=self.initial_reference;self.base.current_traj_index=self.trajectory
        self.origin_time=self.rollout_start=float(self.data.time)
        self.pulse=copy.deepcopy(disturbance);self.seed=seed;self.source_index=index
        self.restart_monitor();return self.observe()

    def restart_monitor(self):
        self.refresh()
        self.monitor=FallMonitor(SimpleNamespace(model=self.model,data=self.view,pelvis_id=self.pelvis_id))
        self.monitor.sample();self.first_failure=None
        self.initial_pelvis=self.view.xpos[self.pelvis_id].copy()

    def packet(self):
        return dict(integration_state=state(self.model,self.data),measurement=copy.deepcopy(self.measurement),
                    initial_reference=self.initial_reference,trajectory=self.trajectory,origin_time=self.origin_time,
                    pulse=copy.deepcopy(self.pulse),seed=self.seed,source_index=self.source_index)

    def restore(self,packet):
        mujoco.mj_resetData(self.model,self.data)
        mujoco.mj_setState(self.model,self.data,packet['integration_state'],mujoco.mjtState.mjSTATE_INTEGRATION)
        self.measurement=copy.deepcopy(packet['measurement'])
        for name in ('initial_reference','trajectory','origin_time','pulse','seed','source_index'):
            setattr(self,name,copy.deepcopy(packet[name]))
        self.base.init_time=self.initial_reference;self.base.current_traj_index=self.trajectory
        self.rollout_start=float(self.data.time);self.restart_monitor()

    def observe(self):
        # Refreshed shadow state only; no reference query, timestamp or teacher input.
        return np.r_[normalize(physical_state(self.model,self.view,self.key_ids),self.mean,self.var),self.command].astype(np.float32)

    def teacher_action(self):
        refs=reference_fields(self.base,self.data.time,self.initial_reference,self.trajectory)
        raw=self.adapter.observe(self.data,self.measurement,*refs)
        framed,_,_=self.frame.transform(raw,self.base,reference_time=float(self.data.time)+self.initial_reference+self.base.dt)
        with torch.inference_mode():action,_=self.teacher.predict(self.normalization.normalize_obs(framed),deterministic=True)
        self.teacher_calls+=1;return action

    def force(self):
        force=np.zeros(3);body=self.pelvis_id
        if self.pulse:
            body=self.model.body(self.pulse['body']).id
            elapsed=float(self.data.time-self.origin_time)
            if self.pulse['start']-1e-9<=elapsed<self.pulse['start']+self.pulse['duration']-1e-9:
                force[:]=self.pulse['force']
        return body,force

    def step(self,action):
        action=np.asarray(action)
        if action.shape!=(700,) or not np.isfinite(action).all() or np.abs(action).max()>1.000001:
            raise ValueError('Invalid muscle policy action')
        body,force=self.force();self.data.xfrc_applied[:]=0;self.data.xfrc_applied[body,:3]=force
        assert not np.any(self.data.qfrc_applied)
        before=state(self.model,self.data);previous=float(self.data.time);warnings=self.data.warning.number.copy()
        controls=self.env.action(action)
        self.measurement=step_with_measurement(self.model,self.data,controls,self.key_ids,self.pelvis_id)
        self.decisions+=1;changes=self.data.warning.number-warnings
        if (abs(self.data.time-previous-.02)>1e-8 or np.any(changes) or not np.isfinite(self.data.qpos).all()
            or not np.isfinite(self.data.qvel).all() or not np.isfinite(self.data.act).all() or np.abs(self.data.qvel).max()>500):
            raise InvalidPhysics(before,state(self.model,self.data),changes)
        self.refresh();self.monitor.sample()
        if self.first_failure is None and (self.monitor.first is not None or self.view.xpos[self.pelvis_id,2]<.4):
            self.first_failure=float(self.data.time-self.rollout_start)
        return self.observe(),dict(body=body,force=force.copy(),control=controls.copy(),time=previous,
                                   elapsed=float(self.data.time-self.rollout_start))

    def close(self):self.env.close()
