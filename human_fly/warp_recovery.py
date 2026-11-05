"""Episodic GPU physics with CPU policy interfaces and explicit reset semantics."""
import json
from pathlib import Path
import numpy as np
from human_fly.biomechanics import centroidal_reward,critic_features
from human_fly.measurements import AlignedBalanceSampler,convex_hull_xy,support_distance_xy
from human_fly.stage0 import load_components,sha256,source_manifest
from human_fly.warp_batch import HostBatch,ResetBank,download,verify_states,state_failures
from human_fly.warp_bridge import WarpFall,reference
from human_fly.warp_contacts import WarpContacts
from human_fly.warp_pacing import warp_pacer,capture_step,advance

MEASUREMENT_VERSION='gpu-state-cpu-kinematics-v1'


def training_disturbances(seed):
    rng=np.random.default_rng(seed)
    if rng.random()<.5:return {}
    pulses=[];start=round(rng.uniform(1.,1.8)/.02)*.02
    for i in range(3):
        duration=float(rng.choice([.08,.12,.3,.6]));impulse=float(rng.uniform(2.,12.))
        magnitude=min(100.,impulse/duration);angle=float(rng.uniform(-np.pi,np.pi))
        pulses.append({'id':i,'location':str(rng.choice(['right_upper_arm','left_upper_arm','upper_back','chest'])),
            'start_seconds':start,'duration_seconds':duration,'nominal_impulse_Ns':impulse,
            'force_world_newtons':[magnitude*np.cos(angle),magnitude*np.sin(angle),0.]})
        start=round((start+duration+rng.uniform(1.2,2.5))/.02)*.02
    return {'pushes':pulses,'wind':{'max_newtons':3.,'correlation_seconds':.6}}


def decoded_ground(sample,world,model,foot_bodies,com,solver_time):
    """Genuine GPU force samples, or explicitly unsolved contacts after reset."""
    floor=model.geom('floor').id
    force=np.zeros(3);moment=np.zeros(3);plane_moment=np.zeros(3)
    loads={s:0. for s in foot_bodies};support=[];records=[]
    if sample is not None:
        for i in np.flatnonzero(sample['worldid']==world):
            pair=sample['geom'][i]
            if floor not in pair:continue
            other=int(pair[1] if pair[0]==floor else pair[0]);body=int(model.geom_bodyid[other])
            if body==0:continue
            sign=1. if pair[0]==floor else -1.
            wrench=sign*sample['world_force_torque'][i].astype(float)
            p=sample['position'][i].astype(float);f,torque=wrench[:3],wrench[3:]
            force+=f;moment+=np.cross(p-com,f)+torque;plane_moment+=np.cross(p,f)+torque
            side=next((s for s,bodies in foot_bodies.items() if body in bodies),None)
            normal=max(0.,float(sample['local_force_torque'][i,0]))
            if side is not None:
                loads[side]+=normal
                if normal>2.:support.append(p[:2])
            records.append({'body':body,'geom':other,'foot':side,'position_world_m':p.tolist(),
                'force_world_newtons':f.tolist(),'torque_world_newton_metres':torque.tolist(),'normal_force_newtons':normal})
    return {'time':float(solver_time),'available':sample is not None,
        'ground_force_world_newtons':force.tolist(),'ground_moment_about_com_newton_metres':moment.tolist(),
        'moment_origin_com_world_m':np.asarray(com).tolist(),
        'centre_of_pressure_world_m':[-plane_moment[1]/force[2],plane_moment[0]/force[2],0.] if force[2]>1e-6 else None,
        'feet_normal_force_newtons':loads,'support_hull_xy_m':convex_hull_xy(support),'contacts':records,
        'scope':'Actual last GPU solver forces; reset has no solved GPU contact and uses zero placeholders with available=false.'}


def measured_world(base,sampler,values,world,sample):
    for field in ('qpos','qvel','act','xpos','xipos','ximat','cvel','subtree_com'):
        target=getattr(base.data,field);target[:]=values[field][world].reshape(target.shape)
    base.data.time=float(values['time'][world])
    state=sampler.sample(include_contacts=False)
    state['measurement_version']=MEASUREMENT_VERSION
    contact=decoded_ground(sample,world,base.model,sampler.foot_bodies,
        state['solver_state']['com_world'],state['solver_state']['time'])
    state['contact_solver']=contact
    for side in sampler.foot_bodies:
        state['feet'][side].update(normal_force_newtons=contact['feet_normal_force_newtons'][side],
            normal_force_time=contact['time'],contact=contact['feet_normal_force_newtons'][side]>2.)
    targets=state['targets']
    targets['braking_distance_to_last_contact_hull_m']=(support_distance_xy(targets['braking_cmp_world_xy_m'],contact['support_hull_xy_m'])
        if targets['pendulum_approximation_valid'] else None)
    return state


class WarpRecovery:
    """step returns terminal observations; reset_done is explicit and separate."""
    def __init__(self,bank_path,worlds=16,horizon=16.,seed=2711,output=None,resume=None,
                 invalid_dynamics='abort',max_invalid_episodes=3,early_collapse=False):
        from scripts.mjwarp_tools import load_warp,put_pinned_model,array_bytes
        from human_fly.runtime import read_vram,own_cgroup
        if worlds not in (4,16) or not .1<=horizon<=16.:raise ValueError('Unsupported vector diagnostic size')
        self.output=Path(output) if output else None;self.n=worlds;self.horizon=horizon
        self.rng=np.random.default_rng(seed);self.next_seed=seed+900000;self.records=[];self.completed=[]
        from human_fly.numerical_terminals import NumericalTerminals
        restored=resume or {}
        self.numerical=NumericalTerminals(invalid_dynamics,max_invalid_episodes,restored.get('numerical_terminals',0))
        self.returned_decisions=restored.get('returned_decisions',0)
        self.valid_transitions=restored.get('valid_physical_transitions',0)
        self.physical_falls=restored.get('physical_falls',0)
        self.early_collapse=early_collapse
        self.training_collapses=restored.get('training_collapses',0)
        if invalid_dynamics=='terminal' and self.output is None:raise ValueError('Numerical terminals require fault provenance')
        if resume:
            self.rng.bit_generator.state=resume['rng'];self.next_seed=resume['next_seed']
        self.wp,self.mjw,_=load_warp('cuda:0');self.pacer=warp_pacer(self.wp)
        self.env,self.norm,_,config=load_components('zero',False,20,'full');self.base=self.env.unwrapped
        root=Path(bank_path);self.prepared=json.loads((root/'report.json').read_text())
        assert self.prepared['passed'] and self.prepared['config']==config
        assert self.prepared['files']==source_manifest('full')['files']
        assert sha256(root/'reset-bank.npz')==self.prepared['bank_sha256']
        assert read_vram(own_cgroup(),conservative_device=True)<3_000_000_000
        self.templates=dict(np.load(root/'reset-bank.npz'));self.template_records=self.prepared['records']
        self.env.reset(seed=self.template_records[0]['seed'])
        with self.pacer.block():
            self.wm,conversion=put_pinned_model(self.base.model,self.mjw,self.wp)
            warm=self.mjw.put_data(self.base.model,self.base.data,nworld=worlds,nconmax=128,njmax=512)
            self.mjw.step(self.wm,warm)
        assert conversion==self.prepared['conversion'];del warm
        with self.pacer.block():self.wd=self.mjw.put_data(self.base.model,self.base.data,nworld=worlds,nconmax=128,njmax=512)
        assert array_bytes(self.wm,self.wp)+array_bytes(self.wd,self.wp)<100_000_000
        self.bank=ResetBank(self.wp,self.templates,self.wd,self.pacer)
        choices=self.rng.integers(len(self.template_records),size=worlds).tolist()
        self.bank.initialize(self.wd,choices)
        records=[self.new_record(i) for i in choices]
        self.host=HostBatch(self.base,self.norm,records)
        self.graph=capture_step(self.wp,self.mjw,self.wm,self.wd,self.pacer)
        self.contact_sampler=WarpContacts(self.wp,self.mjw,self.wm,self.wd,self.pacer)
        self.sampler=AlignedBalanceSampler(self.base)
        self.falls=[WarpFall(self.base) for _ in range(worlds)]
        from human_fly.impact import ImpactTrace
        self.impacts=[ImpactTrace() for _ in range(worlds)]
        self.values=download(self.wd,self.pacer);self.raw,self.obs=self.host.observations(self.values)
        self.previous_control=self.values['ctrl'].copy();self.returns=np.zeros(worlds)
        self.needs_reset=np.zeros(worlds,dtype=bool);self.applied=[{} for _ in range(worlds)]
        self.norm_count=float(self.norm.obs_rms.count)
        with self.pacer.block():self.timing={'before':self.wp.Event('cuda:0',enable_timing=True),
            'after':self.wp.Event('cuda:0',enable_timing=True),'milliseconds':[]}
        self.states=[measured_world(self.base,self.sampler,self.values,i,None) for i in range(worlds)]
        self.critic_obs=self.critic_observations()

    def new_record(self,index):
        original=self.template_records[index];seed=self.next_seed;self.next_seed+=1
        return {**original,'phase_seed':original['seed'],'seed':seed,'template_index':int(index),'disturbance':training_disturbances(seed)}

    def counters(self):
        result={'returned_decisions':self.returned_decisions,'valid_physical_transitions':self.valid_transitions,
                'numerical_terminals':self.numerical.count,'physical_falls':self.physical_falls}
        if self.early_collapse:result['training_collapses']=self.training_collapses
        return result

    def resume_state(self):
        return {'rng':self.rng.bit_generator.state,'next_seed':self.next_seed,**self.counters()}

    def critic_observations(self):
        return np.concatenate([self.obs,np.asarray([critic_features(s) for s in self.states])],axis=1).astype(np.float32)

    def actor_observations(self,version=None):
        if version is None:return self.obs
        from human_fly.sensory import IMPACT_ACTOR_VERSION,IMPACT_READOUT_VERSION
        if version not in (IMPACT_ACTOR_VERSION,IMPACT_READOUT_VERSION):raise ValueError('Unqualified Warp actor feature version')
        # GPU measurements remain explicitly GPU-versioned; no native relabelling.
        gates=np.asarray([g.value for g in self.impacts],dtype=np.float32)
        if version==IMPACT_READOUT_VERSION:return np.concatenate([self.obs,gates[:,None]],axis=1)
        return np.concatenate([self.obs,self.critic_obs[:,3601:]*gates[:,None]],axis=1)

    def critic_input(self,version=None):
        if version is None:return self.critic_obs
        from human_fly.sensory import IMPACT_ACTOR_VERSION,IMPACT_READOUT_VERSION
        if version not in (IMPACT_ACTOR_VERSION,IMPACT_READOUT_VERSION):raise ValueError('Unqualified Warp actor feature version')
        gates=np.asarray([g.value for g in self.impacts],dtype=np.float32)
        return np.concatenate([self.critic_obs,gates[:,None]],axis=1)

    def step(self,action):
        if np.any(self.needs_reset):raise RuntimeError('Reset ended worlds before another vector step')
        if action.shape!=(self.n,700) or not np.isfinite(action).all():raise ValueError('Invalid action batch')
        forces,points,wrenches=self.host.forces(self.values)
        references=[]
        for i in range(self.n):
            self.host.activate(i,self.values);references.append(self.base.qpos_ref.copy())
        controls=np.asarray([self.env.action(a) for a in np.clip(action,-1.,1.)],dtype=np.float32)
        previous_values=self.values
        previous_logical_time=self.host.elapsed.copy()
        with self.pacer.block():self.wd.ctrl.assign(controls);self.wd.xfrc_applied.assign(wrenches.astype(np.float32))
        advance(self.wp,self.graph,self.pacer,10,timing=self.timing);self.host.tick()
        self.values=download(self.wd,self.pacer)
        failures=state_failures(self.values,self.host.elapsed)
        invalid=set()
        if failures:
            if self.output:
                fault=self.output if self.numerical.mode=='abort' else self.output/f'event-{self.numerical.count+1:03}'
                fault.mkdir(parents=True,exist_ok=False)
                np.savez_compressed(fault/'invalid-state.npz',**self.values)
                np.savez_compressed(fault/'pre-invalid-state.npz',**previous_values,
                    logical_time=previous_logical_time,policy_action=action,applied_control=controls,
                    external_wrench=wrenches,external_force=forces,external_point=points,
                    policy_body_observation=self.obs,critic_observation=self.critic_obs,
                    impact_gate=np.asarray([g.value for g in self.impacts]))
                (fault/'failure-context.json').write_text(json.dumps({
                    'world_failures':failures,'mode':self.numerical.mode,'counters_before':self.counters(),
                    'logical_time_before':previous_logical_time.tolist(),'logical_time_after':self.host.elapsed.tolist(),
                    'current_episode_records':self.host.records,'completed_episode_count':len(self.completed),
                    'collector_next_seed':self.next_seed,
                    'scope':'Downloaded pre/post state and attempted forces; invalid intervals are not measured valid impulse. Not a complete resumable GPU solver snapshot.'},indent=2)+'\n')
            invalid=self.numerical.accept(failures)
        sample=self.contact_sampler.sample();reward=[];terminated=[];truncated=[];info=[]
        previous_states=self.states;previous_critic=self.critic_obs
        self.states=[]
        for i in range(self.n):
            if i in invalid:
                self.states.append(previous_states[i]);self.returns[i]-=20.
                detail={'world':i,'time':float(self.host.elapsed[i]),'steps':int(self.host.steps[i]),'record':self.host.records[i],
                    'reward_terms':{'numerical_failure':-20.},'physical_fall':None,'return':float(self.returns[i]),
                    'terminated':True,'truncated':False,'numerical_failure':failures[i],
                    'impact_gate_after_step':self.impacts[i].value,'terminal_observation':'last finite pre-transition observation',
                    'attempted_force_world_newtons':forces[i].tolist(),
                    'applied_pulses':{k:{'intervals':v['intervals'],'impulse_Ns':v['impulse_Ns'].tolist()} for k,v in self.applied[i].items()}}
                self.completed.append(detail);reward.append(-20.);terminated.append(True);truncated.append(False);info.append(detail)
                continue
            self.impacts[i].advance(wrenches[i,:,:3].astype(np.float32),self.base.dt)
            ids=self.values['contact_world']==i
            self.falls[i].sample(self.host.elapsed[i],self.values['xpos'][i],self.values['contact_geom'][ids])
            state=measured_world(self.base,self.sampler,self.values,i,sample);self.states.append(state)
            fallen=self.falls[i].first is not None;limited=bool(self.host.elapsed[i]>=self.horizon-1e-9)
            collapse=None
            if self.early_collapse and not fallen:
                from human_fly.training_collapse import training_collapse
                collapse=training_collapse(state)
                if collapse is not None:self.training_collapses+=1
            ended=fallen or collapse is not None
            self.physical_falls+=int(fallen)
            error=float(np.mean(np.abs(self.values['qpos'][i,3:]-references[i][3:])))
            r,terms=centroidal_reward(state,controls[i],self.previous_control[i],error,ended)
            self.returns[i]+=r
            if np.any(forces[i,1]):
                index=self.host.disturbances[i].active_index
                item=self.applied[i].setdefault(str(index),{'intervals':0,'impulse_Ns':np.zeros(3)})
                item['intervals']+=1;item['impulse_Ns']+=forces[i,1]*self.base.dt
            detail={'world':i,'time':float(self.host.elapsed[i]),'steps':int(self.host.steps[i]),'record':self.host.records[i],
                'reward_terms':terms,'physical_fall':self.falls[i].first,'return':float(self.returns[i]),
                'terminated':ended,'truncated':limited,'impact_gate_after_step':self.impacts[i].value,
                'applied_pulses':{k:{'intervals':v['intervals'],'impulse_Ns':v['impulse_Ns'].tolist()} for k,v in self.applied[i].items()}}
            if self.early_collapse:detail['training_collapse']=collapse
            if ended or limited:self.completed.append(detail)
            reward.append(r);terminated.append(ended);truncated.append(limited);info.append(detail)
        self.raw,self.obs=self.host.observations(self.values,held=invalid,previous=(self.raw,self.obs))
        self.critic_obs=self.critic_observations()
        for i in invalid:self.critic_obs[i]=previous_critic[i]
        self.previous_control=controls.copy();self.needs_reset=np.array(terminated)|np.array(truncated)
        self.returned_decisions+=self.n;self.valid_transitions+=self.n-len(invalid)
        assert float(self.norm.obs_rms.count)==self.norm_count
        return self.obs.copy(),np.asarray(reward,dtype=np.float32),np.asarray(terminated),np.asarray(truncated),info

    def reset_done(self,mask=None):
        mask=self.needs_reset.copy() if mask is None else np.asarray(mask,dtype=bool)
        if mask.shape!=(self.n,) or np.any(self.needs_reset&~mask):raise ValueError('All ended worlds must reset')
        choices={int(i):int(self.rng.integers(len(self.template_records))) for i in np.flatnonzero(mask)}
        if not choices:return
        before={k:self.values[k].copy() for k in ('qpos','qvel','act')}
        self.bank.reset(self.mjw,self.wm,self.wd,choices)
        for world,index in choices.items():
            self.host.reset(world,self.new_record(index));self.falls[world]=WarpFall(self.base)
            self.impacts[world].reset()
            self.returns[world]=0.;self.applied[world]={};self.needs_reset[world]=False
        self.values=download(self.wd,self.pacer)
        for k,v in before.items():np.testing.assert_array_equal(self.values[k][~mask],v[~mask])
        verify_states(self.values,self.host.elapsed)
        self.raw,self.obs=self.host.observations(self.values)
        for i in choices:
            self.previous_control[i]=self.values['ctrl'][i]
            self.states[i]=measured_world(self.base,self.sampler,self.values,i,None)
        self.critic_obs=self.critic_observations()

    def close(self):self.norm.close()
