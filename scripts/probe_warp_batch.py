"""Paced independent-world feedback and physical reset-isolation diagnostic."""
import argparse
import copy
import dataclasses
import gc
import json
from pathlib import Path
import shutil
import signal
import time
import numpy as np
import torch
from human_fly.imitation import Student
from human_fly.stage0 import load_components,source_manifest,sha256
from human_fly.warp_bridge import WarpFall,FIELDS
from human_fly.warp_batch import HostBatch,ResetBank,world_arrays,download,verify_states
from human_fly.warp_pacing import warp_pacer,capture_step,advance
from human_fly.warp_contacts import WarpContacts,pack_contacts,verify_native_decoder
from human_fly.runtime import own_cgroup,read_vram
from scripts.mjwarp_tools import load_warp,put_pinned_model,array_bytes


def clone_data(value,wp,pacer):
    if isinstance(value,wp.array):
        with pacer.block():return wp.clone(value)
    if dataclasses.is_dataclass(value):
        return type(value)(**{f.name:clone_data(getattr(value,f.name),wp,pacer) for f in dataclasses.fields(value)})
    return value


def all_arrays(data,wp,prefix=''):
    for field in dataclasses.fields(data):
        value=getattr(data,field.name);name=prefix+field.name
        if isinstance(value,wp.array):yield name,value
        elif dataclasses.is_dataclass(value):yield from all_arrays(value,wp,name+'.')


def reset_audit(wp,mjw,wm,wd,bank,templates,base,env,actor,norm,records,falls,pacer,root,elapsed):
    """Compare one-step effects with paired same-batch repeats, never fitting."""
    source={};contacts={}
    for name,value in world_arrays(wd,wp):
        with pacer.block():source[name]=value.numpy()
    for f in dataclasses.fields(wd.contact):
        value=getattr(wd.contact,f.name)
        if isinstance(value,wp.array):
            with pacer.block():contacts[f.name]=value.numpy()
    with pacer.block():count=int(wd.nacon.numpy()[0])
    contact_world=contacts['worldid'][:count]
    # Repeated CUDA calculations establish the noise floor at this exact state.
    baseline=[]
    for repeat in range(2):
        d=clone_data(wd,wp,pacer);graph=capture_step(wp,mjw,wm,d,pacer)
        advance(wp,graph,pacer,1);baseline.append(download(d,pacer))
        del graph,d;gc.collect()
    repeats={k:float(np.max(np.abs(baseline[0][k]-baseline[1][k]))) for k in ('qpos','qvel','act')}
    tolerances={'qpos':3e-5,'qvel':1e-3,'act':1e-6}
    for k in tolerances:assert repeats[k]<=tolerances[k],(k,'repeat noise',repeats[k])
    fallen=next((i for i,f in enumerate(falls) if f.first),None)
    normal=next((i for i,f in enumerate(falls) if f.first is None),0)
    cases=[('horizon',normal,16),('invalid',wd.nworld-1,18)]
    if fallen is not None:cases.insert(1,('fallen',fallen,17))
    result=[]
    for reason,world,template in cases:
        d=clone_data(wd,wp,pacer)
        resetter=object.__new__(ResetBank);resetter.wp=wp;resetter.pacer=pacer
        resetter.source=bank.source;resetter.dest=dict(world_arrays(d,wp))
        if reason=='invalid':
            with pacer.block():
                corrupted=d.qpos.numpy();corrupted[world,0]=np.nan;d.qpos.assign(corrupted)
            with pacer.block():assert not np.isfinite(d.qpos.numpy()[world]).all()
        resetter.reset(mjw,wm,d,{world:template})
        others=np.arange(wd.nworld)!=world
        for name,value in world_arrays(d,wp):
            with pacer.block():actual=value.numpy()
            np.testing.assert_array_equal(actual[others],source[name][others],err_msg=name)
            np.testing.assert_array_equal(actual[world],templates[name][template],err_msg=name)
        with pacer.block():
            assert int(d.nacon.numpy()[0])==count
            preserved=(contact_world!=world)&(contact_world>=0)
            for name,before in contacts.items():
                if before.shape[0]==0:continue
                after=getattr(d.contact,name).numpy()
                np.testing.assert_array_equal(after[:count][preserved],before[:count][preserved],err_msg='contact.'+name)
            assert np.all(d.contact.worldid.numpy()[:count][contact_world==world]==-1)
        # First action after reset uses that world's new reference phase.
        host=HostBatch(base,norm,records[:wd.nworld])
        host.elapsed[:]=elapsed;host.steps[:]=np.rint(elapsed/base.dt).astype(int)
        host.reset(world,records[template])
        values=download(d,pacer);_,obs=host.observations(values)
        action=actor.predict(obs[world])[0];excitation=np.asarray(env.action(action),dtype=np.float32)
        with pacer.block():
            ctrl=d.ctrl.numpy();ctrl[world]=excitation;d.ctrl.assign(ctrl)
        graph=capture_step(wp,mjw,wm,d,pacer);advance(wp,graph,pacer,1);after=download(d,pacer)
        differences={k:float(np.max(np.abs(after[k][others]-baseline[0][k][others]))) for k in tolerances}
        for k,limit in tolerances.items():assert differences[k]<=limit,(reason,k,differences[k],limit)
        # Independently constructed one-world reset gives the new world's step.
        env.reset(seed=records[template]['seed'])
        with pacer.block():fresh=mjw.put_data(base.model,base.data,nworld=1,nconmax=128,njmax=512)
        fresh_resetter=object.__new__(ResetBank);fresh_resetter.wp=wp;fresh_resetter.pacer=pacer
        fresh_resetter.source=bank.source;fresh_resetter.dest=dict(world_arrays(fresh,wp))
        fresh_resetter.initialize(fresh,[template])
        with pacer.block():fresh.ctrl.assign(excitation[None])
        fresh_graph=capture_step(wp,mjw,wm,fresh,pacer);advance(wp,fresh_graph,pacer,1);reference=download(fresh,pacer)
        fresh_diff={k:float(np.max(np.abs(after[k][world]-reference[k][0]))) for k in tolerances}
        for k,limit in tolerances.items():assert fresh_diff[k]<=limit,(reason,'fresh',k,fresh_diff[k],limit)
        assert np.isfinite(after['qpos']).all() and not np.any(after['overflow'])
        np.savez_compressed(root/f'reset-{reason}.npz',world=world,
            **{'reset_'+k:after[k] for k in ('qpos','qvel','act','time')},
            **{'control_'+k:baseline[0][k] for k in ('qpos','qvel','act','time')},
            **{'fresh_'+k:reference[k] for k in ('qpos','qvel','act','time')})
        result.append({'reason':reason,'world':world,'new_seed':records[template]['seed'],
            'all_unreset_world_arrays_exact_before_step':True,'all_reset_arrays_exact_to_template':True,
            'unreset_contact_entries_exact':True,'unchanged_world_step_max_differences':differences,
            'new_world_step_max_differences_vs_fresh':fresh_diff})
        (root/'reset-audit.json').write_text(json.dumps({'passed':True,'cases':result,'same_batch_repeat_max_differences':repeats,
            'acceptance_absolute_tolerances':tolerances,'fallen_case_available':fallen is not None,
            'scope':'Immediate state/contacts exact; next-step comparisons tolerate declared float32 repeatability bounds.'},indent=2)+'\n')
        del graph,d,fresh_graph,fresh;gc.collect()
    return json.loads((root/'reset-audit.json').read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worlds',type=int,choices=(4,16),required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    for name in (__file__,'human_fly/warp_batch.py','human_fly/warp_bridge.py','human_fly/pacing.py','human_fly/warp_pacing.py','human_fly/warp_contacts.py','ops/mjwarp-daytime-20261102.md'):
        shutil.copy2(name,args.output/Path(name).name)
    pre=Path('artifacts/verification/warp-batch-bank-v2-20261102');prepared=json.loads((pre/'report.json').read_text())
    pace=json.loads(Path('artifacts/verification/warp-daytime-pacing-20261102/report.json').read_text())
    assert prepared['passed'] and pace['passed']
    if args.worlds==16:
        previous=json.loads(Path('artifacts/verification/warp-batch-four-20261102/report.json').read_text())
        assert previous['passed'] and previous['reset_audit']['passed']
    assert sha256(pre/'reset-bank.npz')==prepared['bank_sha256']
    templates=dict(np.load(pre/'reset-bank.npz'));records=prepared['records'];n=args.worlds
    torch.set_num_threads(2)
    wp,mjw,versions=load_warp('cuda:0');pacer=warp_pacer(wp)
    env,norm,_,config=load_components('zero',False,20,'full');base=env.unwrapped
    assert config==prepared['config'] and source_manifest('full')['files']==prepared['files']
    assert sha256(Path(prepared['checkpoint']))==prepared['checkpoint_sha256']
    actor=Student(Path(prepared['checkpoint']),backend='compiled');count_before=float(norm.obs_rms.count)
    host=HostBatch(base,norm,records[:n]);falls=[WarpFall(base) for _ in range(n)]
    def budget():
        used=read_vram(own_cgroup(),conservative_device=True)
        if used>=3_000_000_000:raise RuntimeError('Prototype whole-device 3 GB bound reached')
        return used
    budget();env.reset(seed=records[0]['seed'])
    with pacer.block():
        wm,conversion=put_pinned_model(base.model,mjw,wp)
        warm=mjw.put_data(base.model,base.data,nworld=n,nconmax=128,njmax=512)
    assert conversion==prepared['conversion']
    with pacer.block():mjw.step(wm,warm)
    del warm;gc.collect()
    with pacer.block():wd=mjw.put_data(base.model,base.data,nworld=n,nconmax=128,njmax=512)
    assert array_bytes(wm,wp)+array_bytes(wd,wp)<100_000_000
    bank=ResetBank(wp,templates,wd,pacer);bank.initialize(wd,range(n))
    graph=capture_step(wp,mjw,wm,wd,pacer);values=download(wd,pacer)
    _,obs=host.observations(values)
    with np.load(pre/'initial-observations.npz') as initial:np.testing.assert_array_equal(obs,initial['normalized'][:n])
    preparation_pacing=pacer.report();pacer=warp_pacer(wp);bank.pacer=pacer
    contact_sampler=WarpContacts(wp,mjw,wm,wd,pacer);contact_samples=[]
    with pacer.block():
        timing={'before':wp.Event('cuda:0',enable_timing=True),
                'after':wp.Event('cuda:0',enable_timing=True),'milliseconds':[]}
    traces={key:[] for key in ('qpos','qvel','act','time','logical_time','xpos','xipos','ximat','cvel','subtree_com','contacts','nefc',
        'observation','policy_observation','policy_action','applied_action','external_force','external_point','external_wrench')}
    def record_state():
        for key in ('qpos','qvel','act','time','xpos','xipos','ximat','cvel','subtree_com','nefc'):traces[key].append(values[key].copy())
        traces['logical_time'].append(host.elapsed.copy())
        ids=values['contact_world'];active=(ids>=0)&(ids<n)
        traces['contacts'].append(np.bincount(ids[active],minlength=n))
        for i,fall in enumerate(falls):fall.sample(host.elapsed[i],values['xpos'][i],values['contact_geom'][ids==i])
    record_state();started=time.perf_counter();inference_seconds=0.;max_action_difference=0.;interrupted=None
    def stop(signum,frame):raise KeyboardInterrupt('Supervised termination')
    old=signal.signal(signal.SIGTERM,stop)
    try:
        for step in range(275):
            raw,obs=host.observations(values);forces,points,wrenches=host.forces(values)
            assert np.isfinite(obs).all()
            stamp=time.perf_counter();actions=actor.predict(obs)[0];inference_seconds+=time.perf_counter()-stamp
            if step in (0,50,100,199):
                singles=np.asarray([actor.predict(o)[0] for o in obs])
                delta=float(np.max(np.abs(actions-singles)));assert delta<1e-5
                max_action_difference=max(max_action_difference,delta)
            excitation=np.asarray([env.action(a) for a in actions],dtype=np.float32)
            with pacer.block():wd.ctrl.assign(excitation);wd.xfrc_applied.assign(wrenches.astype(np.float32))
            advance(wp,graph,pacer,10,timing=timing);host.tick();values=download(wd,pacer)
            try:verify_states(values,host.elapsed)
            except RuntimeError:
                np.savez_compressed(args.output/'invalid-transition.npz',**values);raise
            for key,value in (('observation',raw),('policy_observation',obs),('policy_action',actions),
                              ('applied_action',excitation),('external_force',forces),('external_point',points),('external_wrench',wrenches)):
                traces[key].append(value.copy())
            record_state();contact_samples.append(contact_sampler.sample())
            if (step+1)%50==0:print(json.dumps({'worlds':n,'step':step+1,'falls':sum(f.first is not None for f in falls),'pacing':pacer.report()}),flush=True)
            # Fixed four-second diagnostic plus the complete aftermath of falls
            # that occurred within that horizon. Later falls are right-censored.
            if step>=199 and all(f.first is None or f.first['time']>4.+1e-9 or host.elapsed[i]>=f.first['time']+1.5-1e-9 for i,f in enumerate(falls)):break
        assert float(norm.obs_rms.count)==count_before
    except BaseException as error:
        interrupted=type(error).__name__+': '+str(error);raise
    finally:
        signal.signal(signal.SIGTERM,old)
        np.savez_compressed(args.output/'traces.npz',**{k:np.asarray(v) for k,v in traces.items()},
                            physics_gpu_event_ms=np.asarray(timing['milliseconds']),
                            **(pack_contacts(contact_samples) if contact_samples else {}))
        loop_seconds=time.perf_counter()-started
        result={'passed':False,'versions':versions,'worlds':n,'records':records[:n],
            'checkpoint':prepared['checkpoint'],'checkpoint_sha256':prepared['checkpoint_sha256'],
            'source_bank_report_sha256':sha256(pre/'report.json'),'preparation_pacing':preparation_pacing,'pacing':pacer.report(),
            'steps_per_world':len(traces['policy_action']),'wall_seconds_including_record_write':loop_seconds,
            'aggregate_control_decisions_per_second':n*len(traces['policy_action'])/loop_seconds,
            'cpu_batched_inference_seconds':inference_seconds,'max_batch_vs_single_action_difference':max_action_difference,
            'gpu_step_ms':{'median':float(np.median(timing['milliseconds'])) if timing['milliseconds'] else None,
                'p95':float(np.percentile(timing['milliseconds'],95)) if timing['milliseconds'] else None,
                'max':max(timing['milliseconds'],default=None)},
            'falls':[f.first for f in falls],'interrupted':interrupted,
            'contact_sample_timing':'One sample per completed control interval, from final solver cache at GPU time minus 0.002 s; no contact sample for initial reset frame.',
            'source_scope':'Training-only independent starts; unchanged graph commands, GPU physics, CPU inference. No learning or native recovery qualification.'}
        (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
        if interrupted is None:
            snapshot={}
            for name,value in all_arrays(wd,wp):
                with pacer.block():snapshot[name]=value.numpy()
            np.savez_compressed(args.output/'final-warp-arrays.npz',**snapshot)
            result['final_warp_arrays_sha256']=sha256(args.output/'final-warp-arrays.npz')
            (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    result['whole_device_bytes_before_reset_audit']=budget()
    result['contact_decoder_audit']=verify_native_decoder(base.model,mjw,wd,contact_samples[-1],pacer)
    result['reset_audit']=reset_audit(wp,mjw,wm,wd,bank,templates,base,env,actor,norm,records,falls,pacer,args.output,host.elapsed)
    result['pacing_with_reset_audit']=pacer.report();result['passed']=True;result['whole_device_bytes_after']=budget()
    (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    norm.close();print(json.dumps(result),flush=True)


if __name__=='__main__':main()
