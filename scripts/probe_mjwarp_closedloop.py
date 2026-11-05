"""Eight fixed-controller, one-world live-feedback GPU physics diagnostics."""
import gc
import json
from pathlib import Path
import shutil
import signal
import time
import mujoco
import numpy as np
import torch
from human_fly.disturbances import Disturbances
from human_fly.imitation import Student
from human_fly.observations import CycleFrame
from human_fly.runtime import own_cgroup,read_vram
from human_fly.stage0 import load_components,sha256,source_manifest
from human_fly.warp_bridge import CAPACITIES,JAB,native_clock,set_reference,mirror,observation,WarpFall
from scripts.mjwarp_tools import load_warp,put_pinned_model,array_bytes


def main():
    root=Path('artifacts/verification/mjwarp-closedloop-20261102')
    prepared=json.loads((root/'report.json').read_text());assert prepared['passed']
    output=root/'gpu';output.mkdir(exist_ok=False)
    for file in (__file__,'human_fly/warp_bridge.py','scripts/mjwarp_tools.py','ops/mjwarp-closedloop-20261102.md'):
        shutil.copy2(file,output/Path(file).name)
    torch.set_num_threads(2)
    wp,mjw,versions=load_warp('cuda:0')
    env,norm,teacher,config=load_components('teacher',False,20,'full')
    base=env.unwrapped;m=base.model
    assert source_manifest('full')['files']==prepared['files'] and config==prepared['config']
    checkpoint=Path(prepared['checkpoint']);assert sha256(checkpoint)==prepared['checkpoint_sha256']
    student=Student(checkpoint,backend='compiled');actors={'teacher':teacher,'graph':student}
    frame=CycleFrame(base,1);wm,conversion=put_pinned_model(m,mjw,wp)
    assert conversion==prepared['conversion']
    times=native_clock(475);results=[]
    norm_count=float(norm.obs_rms.count)
    def budget():
        used=read_vram(own_cgroup(),conservative_device=True)
        if used>=3_000_000_000:raise RuntimeError('Closed-loop probe 3 GB bound reached')
        return used
    def save_report():
        (output/'report.json').write_text(json.dumps({'versions':versions,'prepared_report_sha256':sha256(root/'report.json'),
            'cases':results,'scope':'Fixed CPU controllers receiving live GPU solver-cache observations; training-only simulator compatibility, not learned recovery or native qualification.'},indent=2)+'\n')
    def stop(signum,frame):raise KeyboardInterrupt('Bounded worker termination requested')
    old_handler=signal.signal(signal.SIGTERM,stop)
    try:
        for case in prepared['native_cases']:
            before=budget();seed=case['seed'];actor=actors[case['mode']]
            native_folder=Path(case['episode']);assert sha256(native_folder/'traces.npz')==case['trace_sha256']
            env.reset(seed=seed)
            with np.load(native_folder/'traces.npz') as original:
                for key in ('qpos','qvel','act'):np.testing.assert_array_equal(getattr(base.data,key),original[key][0])
                native_first=original['policy_action'][0].copy()
            disturbance=Disturbances(base,{} if case['scenario']=='calm' else JAB,seed)
            folder=output/case['mode']/case['scenario']/f'seed-{seed}';folder.mkdir(parents=True)
            # Compile on a disposable world; the real episode is reset afterward.
            warm=mjw.put_data(m,base.data,nworld=1,**CAPACITIES)
            assert array_bytes(wm,wp)+array_bytes(warm,wp)<100_000_000
            _,initial_obs=observation(base,norm,frame)
            warm.ctrl.assign(np.asarray(env.action(actor.predict(initial_obs,deterministic=True)[0]),dtype=np.float32)[None])
            stamp=time.perf_counter();mjw.step(wm,warm);wp.synchronize();warm_seconds=time.perf_counter()-stamp
            del warm;gc.collect()
            wd=mjw.put_data(m,base.data,nworld=1,**CAPACITIES)
            with wp.ScopedCapture() as capture:
                for _ in range(10):mjw.step(wm,wd)
            mirror(base,wd);set_reference(base,times[0])
            raw,obs=observation(base,norm,frame)
            first=actor.predict(obs,deterministic=True)[0]
            first_error=float(np.max(np.abs(first-native_first)));assert first_error<.001
            traces={k:[] for k in ('qpos','qvel','act','logical_time','gpu_time','pelvis_world','upright_cosine',
                                   'observation','policy_observation','policy_action','applied_action','external_force','external_point','external_wrench','external_body_ids',
                                   'contacts','constraints')}
            fall=WarpFall(base);invalid=None;interrupted=None;steps=0;physics_seconds=0.;inference_seconds=0.;copy_seconds=0.
            def record_state(t,gpu_time):
                count=int(wd.nacon.numpy()[0]);pairs=wd.contact.geom.numpy()[:count]
                assert pairs.ndim==2 and pairs.shape[1]==2
                diagnostic=fall.sample(t,base.data.xpos,pairs)
                for key in ('qpos','qvel','act'):traces[key].append(getattr(base.data,key).copy())
                traces['logical_time'].append(t);traces['gpu_time'].append(gpu_time)
                traces['pelvis_world'].append(base.data.xpos[base.pelvis_id].copy())
                traces['upright_cosine'].append(diagnostic['upright_cosine'])
                traces['contacts'].append(count);traces['constraints'].append(int(wd.nefc.numpy()[0]))
            record_state(times[0],float(wd.time.numpy()[0]))
            started=time.perf_counter()
            try:
                for i in range(475):
                    if i>=400 and fall.first is None:break
                    forces,points,wrenches=disturbance.apply()
                    raw,obs=observation(base,norm,frame)
                    assert np.isfinite(obs).all()
                    stamp=time.perf_counter();action=actor.predict(obs,deterministic=True)[0];inference_seconds+=time.perf_counter()-stamp
                    assert action.shape==(700,) and np.isfinite(action).all()
                    excitation=np.asarray(env.action(action),dtype=np.float32)
                    wd.ctrl.assign(excitation[None]);wd.xfrc_applied.assign(base.data.xfrc_applied.astype(np.float32)[None])
                    wp.synchronize();stamp=time.perf_counter();wp.capture_launch(capture.graph);wp.synchronize();physics_seconds+=time.perf_counter()-stamp
                    stamp=time.perf_counter();clock=float(wd.time.numpy()[0]);overflow=wd.overflow.numpy()
                    mirror(base,wd)
                    valid=np.isfinite(clock) and abs(clock-times[i+1])<=.002 and not np.any(overflow)
                    valid=valid and all(np.isfinite(getattr(base.data,k)).all() for k in ('qpos','qvel','qacc','act')) and np.abs(base.data.qvel).max()<=1000
                    if not valid:
                        np.savez_compressed(folder/'invalid-state.npz',qpos=base.data.qpos,qvel=base.data.qvel,act=base.data.act,overflow=overflow,gpu_time=clock,
                                            attempted_action=action,excitation=excitation,xfrc_applied=base.data.xfrc_applied)
                        invalid={'attempted_step':i+1,'expected_time':float(times[i+1]),'gpu_time':clock if np.isfinite(clock) else None,
                                 'overflow':overflow.tolist(),'last_valid_time':float(times[i]),'scope':'Rejected transition; valid prefix only.'}
                        break
                    set_reference(base,times[i+1])
                    for key,value in (('observation',raw),('policy_observation',obs),('policy_action',action),('applied_action',excitation),
                        ('external_force',forces),('external_point',points),('external_wrench',wrenches),('external_body_ids',disturbance.body_ids.copy())):
                        traces[key].append(np.asarray(value).copy())
                    record_state(times[i+1],clock);steps=i+1;copy_seconds+=time.perf_counter()-stamp
                    if fall.first and times[i+1]>=fall.first['time']+1.5-1e-9:break
                    assert float(norm.obs_rms.count)==norm_count
            except BaseException as error:
                interrupted=type(error).__name__+': '+str(error)
                raise
            finally:
                np.savez_compressed(folder/'traces.npz',**{k:np.asarray(v) for k,v in traces.items()})
                row={**case,'episode':str(folder),'native_episode':str(native_folder),'valid_steps':steps,
                    'recorded_seconds':float(traces['logical_time'][-1]),'fall':fall.first,'invalid':invalid,'interrupted':interrupted,
                    'first_action_max_error_vs_native':first_error,'trace_sha256':sha256(folder/'traces.npz'),
                    'warm_compile_seconds':warm_seconds,'wall_seconds':time.perf_counter()-started,
                    'physics_seconds':physics_seconds,'cpu_inference_seconds':inference_seconds,'copy_and_measurement_seconds':copy_seconds,
                    'maximum_clock_difference_seconds':float(np.max(np.abs(np.asarray(traces['logical_time'])-traces['gpu_time']))),
                    'whole_device_bytes_before':before,'backend':'mujoco_warp-float32',
                    'observation_semantics':'Released native builder on a read-only GPU cache mirror; exact native reference/control clock, recorded actual float32 physics clock.',
                    'fall_semantics':'Same contact-ID/low-pelvis criteria on GPU solver caches; not native qualification.',
                    'scope':'Frozen teacher or retained fly graph, CPU inference, training-only compatibility. No optimizer or final test.'}
                (folder/'metrics.json').write_text(json.dumps(row,indent=2)+'\n');results.append(row);save_report()
                print(json.dumps({k:row[k] for k in ('mode','scenario','seed','valid_steps','recorded_seconds','fall','invalid','interrupted','first_action_max_error_vs_native','wall_seconds')}),flush=True)
            del capture,wd;gc.collect();wp.synchronize();budget()
        save_report()
    finally:
        signal.signal(signal.SIGTERM,old_handler);norm.close()


if __name__=='__main__':main()
