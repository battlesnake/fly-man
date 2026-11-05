"""Experimental read-only host bridge for auditing released controllers on Warp.

No native physics step is performed by this module. Copied host fields provide
the existing observation builder and anatomical force coordinates only.
"""
import numpy as np
from human_fly.observations import CycleFrame

FIELDS = ('qpos','qvel','qacc','act','ctrl','actuator_force','actuator_length',
          'actuator_velocity','xpos','xmat','xipos')
CAPACITIES = {'nconmax':128,'njmax':512}
JAB = {'push':{'location':'right_upper_arm','start_seconds':1.4,
              'duration_seconds':.1,'force_world_newtons':[0.,100.,0.]}}


def native_clock(steps, physics_dt=.002, substeps=10):
    times=[0.]; t=0.
    for _ in range(steps):
        for _ in range(substeps):t+=physics_dt
        times.append(t)
    return np.asarray(times)


def reference(base,logical_time):
    t=base.init_time+logical_time+(base.dt if logical_time>0 else 0.)
    q,x,_=base.trajectory.query_batch(t+np.arange(base.future_traj_steps+1)*base.dt,base.current_traj_index)
    return q[0],x[0],q[1:]


def set_reference(base,logical_time):
    q,x,future=reference(base,logical_time)
    base.data.time=float(logical_time)
    base.qpos_ref=q; base.xpos_ref=x; base.qpos_ref_future[:]=future


def mirror(base,wd):
    mirror_values(base,{name:getattr(wd,name).numpy() for name in FIELDS},0)


def mirror_values(base,values,world):
    """Reuse a single download for all worlds; never integrate the host mirror."""
    for name in FIELDS:
        target=getattr(base.data,name)
        value=values[name][world]
        assert value.size==target.size,name
        target[:]=value.reshape(target.shape)


def observation(base,normalizer,frame):
    raw,_=base._get_obs()
    transformed,_,_=frame.transform(raw,base)
    return raw,normalizer.normalize_obs(transformed).astype(np.float32)


class WarpFall:
    """The existing discrete fall criteria on explicit Warp cache/contact arrays."""
    def __init__(self,base):
        m=base.model
        self.pelvis=base.pelvis_id; self.upper=m.body('thoracic1').id
        self.floor=m.geom('floor').id
        self.fall_geoms={m.geom(n).id for n in ('r_pelvis','l_pelvis','sacrum','skull')}
        self.model=m; self.low_since=None; self.first=None

    def sample(self,t,xpos,pairs):
        axis=xpos[self.upper]-xpos[self.pelvis]
        upright=float(axis[2]/max(np.linalg.norm(axis),1e-12))
        contacts=[]
        for a,b in pairs:
            if self.floor in (a,b) and (a in self.fall_geoms or b in self.fall_geoms):
                contacts.append(self.model.geom(int(b if a==self.floor else a)).name)
        low=xpos[self.pelvis,2]<.55 and upright<.5
        self.low_since=t if low and self.low_since is None else self.low_since if low else None
        sustained=self.low_since is not None and t-self.low_since>=.24-1e-9
        if self.first is None and (contacts or sustained):
            self.first={'time':float(t),'criterion':'pelvis/sacrum/skull floor contact' if contacts else 'low pelvis and tilted trunk for 0.24 s',
                        'contact_geoms':contacts}
        return {'pelvis_height':float(xpos[self.pelvis,2]),'upright_cosine':upright,'fall_ground_contacts':contacts}
