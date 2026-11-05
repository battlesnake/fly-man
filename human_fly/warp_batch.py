"""Experimental batched feedback and explicit per-world reset templates.

The schema, rather than an array's coincidental length, identifies world axes.
Shared contacts are invalidated only for reset worlds and rebuilt by the next
physics step. No native host integration supplies a GPU transition.
"""
import dataclasses
import numpy as np
from human_fly.disturbances import Disturbances
from human_fly.observations import CycleFrame
from human_fly.warp_bridge import FIELDS,mirror_values,set_reference,observation


def world_arrays(data,wp,prefix=''):
    for field in dataclasses.fields(data):
        value=getattr(data,field.name);name=prefix+field.name
        if isinstance(value,wp.array):
            dimensions=getattr(field.type,'shape',())
            # Disabled compact/sleep features use zero-world placeholders even
            # though their schema is world-indexed. They contain no reset state.
            if dimensions and dimensions[0]=='nworld' and value.shape[0]>0:yield name,value
        elif dataclasses.is_dataclass(value):
            yield from world_arrays(value,wp,name+'.')


def scenario(index):
    mode=index%4
    if mode==0:return {}
    return {'push':{'location':'right_upper_arm' if mode==1 else 'upper_back' if mode==2 else 'left_upper_arm',
        'start_seconds':(1.4,1.4,1.0,1.8)[mode],
        'duration_seconds':.5 if mode==2 else .1,
        'force_world_newtons':([0.,100.,0.] if mode==1 else [20.,0.,0.] if mode==2 else [0.,-100.,0.])}}


class HostBatch:
    def __init__(self,base,normalizer,records):
        self.base=base;self.normalizer=normalizer;self.frame=CycleFrame(base,1)
        self.records=list(records);self.elapsed=np.zeros(len(records));self.steps=np.zeros(len(records),dtype=int)
        self.episodes=np.zeros(len(records),dtype=int);self.disturbances=[]
        for record in records:self.disturbances.append(Disturbances(base,record['disturbance'],record['seed']))

    def activate(self,world,values):
        record=self.records[world];self.base.init_time=record['initial_reference_time']
        self.base.current_traj_index=record['trajectory_index']
        mirror_values(self.base,values,world);set_reference(self.base,self.elapsed[world])

    def observations(self,values,held=None,previous=None):
        held=set() if held is None else set(held)
        if held and previous is None:raise ValueError('Held terminal rows require finite previous observations')
        raw=[];normalized=[]
        for i in range(len(self.records)):
            if i in held:
                r,o=previous[0][i],previous[1][i]
                if not np.isfinite(r).all() or not np.isfinite(o).all():raise ValueError('Nonfinite held observation')
                raw.append(r);normalized.append(o);continue
            self.activate(i,values);r,o=observation(self.base,self.normalizer,self.frame)
            raw.append(r);normalized.append(o)
        return np.asarray(raw),np.asarray(normalized)

    def forces(self,values):
        forces=[];points=[];wrenches=[]
        for i,disturbance in enumerate(self.disturbances):
            self.activate(i,values);f,p,_=disturbance.apply()
            forces.append(f);points.append(p);wrenches.append(self.base.data.xfrc_applied.copy())
        return np.asarray(forces),np.asarray(points),np.asarray(wrenches)

    def tick(self,physics_dt=.002,substeps=10):
        for _ in range(substeps):self.elapsed+=physics_dt
        self.steps+=1

    def reset(self,world,record):
        self.records[world]=record;self.elapsed[world]=0.;self.steps[world]=0;self.episodes[world]+=1
        self.disturbances[world]=Disturbances(self.base,record['disturbance'],record['seed'])


class ResetBank:
    def __init__(self,wp,templates,data,pacer):
        self.wp=wp;self.pacer=pacer;self.source={};self.dest=dict(world_arrays(data,wp))
        assert self.dest.keys()==templates.keys()
        for name,dest in self.dest.items():
            rows=templates[name]
            with pacer.block():
                assert rows.shape[1:]==dest.numpy().shape[1:],name
                self.source[name]=wp.array(rows,dtype=dest.dtype,device=dest.device)

    def copy_world(self,world,template):
        for name,dest in self.dest.items():
            count=dest.size//dest.shape[0]
            if not count:continue
            with self.pacer.block():
                self.wp.copy(dest.flatten(),self.source[name].flatten(),dest_offset=world*count,
                             src_offset=template*count,count=count)

    def initialize(self,data,indices):
        for world,template in enumerate(indices):self.copy_world(world,template)
        with self.pacer.block():
            data.nacon.zero_();data.contact.worldid.fill_(-1)

    def reset(self,mjw,model,data,indices):
        """Reset only specified worlds, preserving all other contact entries.

        Official reset clears shared nacon when world zero is included. Restore
        the occupied-prefix length, explicitly marking worldid=-1 holes until
        collision rebuild. Consumers must filter worldid, never count the holes.
        Initial reference caches come from the exact float32 conversion template.
        """
        mask=np.zeros(data.nworld,dtype=bool);mask[list(indices)]=True
        with self.pacer.block():
            old_count=data.nacon.numpy().copy()
            worldids=data.contact.worldid.numpy().copy()
            occupied=np.arange(len(worldids))<int(old_count[0])
            removed=occupied & np.isin(worldids,list(indices))
            reset_mask=self.wp.array(mask,dtype=self.wp.bool)
            mjw.reset_data(model,data,reset=reset_mask)
            data.nacon.assign(old_count)
            # The pinned upstream reset writes worldid=0, which would falsely
            # attribute cleared contacts to world zero if nacon is restored.
            worldids[removed]=-1
            data.contact.worldid.assign(worldids)
        for world,template in indices.items():self.copy_world(world,template)


def download(data,pacer):
    with pacer.block():
        values={name:getattr(data,name).numpy() for name in FIELDS}
        for name in ('cvel','ximat','subtree_com','qacc_warmstart','solver_niter'):values[name]=getattr(data,name).numpy()
        values.update(time=data.time.numpy(),overflow=data.overflow.numpy(),nefc=data.nefc.numpy())
        count=int(data.nacon.numpy()[0])
        values['contact_world']=data.contact.worldid.numpy()[:count]
        values['contact_geom']=data.contact.geom.numpy()[:count]
    return values


def state_failures(values,logical_times):
    """Locate invalid worlds without replacing, resetting or accepting any state."""
    times=np.asarray(values['time']);logical=np.asarray(logical_times)
    if times.ndim!=1 or logical.shape!=times.shape or not np.isfinite(logical).all():
        raise ValueError('Invalid logical clock batch')
    n=len(times);reasons={}
    checks={'overflow':np.asarray(values['overflow']).astype(bool),
        'nonfinite_clock':~np.isfinite(times),'clock_error':np.abs(times-logical)>.002}
    for name in ('qpos','qvel','qacc','act'):
        checks['nonfinite_'+name]=np.any(~np.isfinite(values[name]).reshape(n,-1),axis=1)
    checks['excessive_speed']=np.any(np.abs(values['qvel']).reshape(n,-1)>1000,axis=1)
    for name,mask in checks.items():
        if mask.shape!=(n,):raise ValueError('Invalid per-world failure mask: '+name)
        for i in np.flatnonzero(mask):reasons.setdefault(int(i),[]).append(name)
    return reasons


def verify_states(values,logical_times):
    bad=state_failures(values,logical_times)
    if bad:raise RuntimeError('Invalid batched transition: '+str(bad))
