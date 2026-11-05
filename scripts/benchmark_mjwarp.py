"""Bounded fixed-input GPU physics comparison; no controller or learning."""
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from human_fly.runtime import own_cgroup,read_vram
from scripts.mjwarp_tools import load_warp,fixture,array_bytes,sha,FIXTURE,option_value,put_pinned_model


def main():
    root=Path('artifacts/verification/mjwarp-gpu-v3-20261102')
    root.mkdir(parents=True,exist_ok=False)
    for file in (__file__,'scripts/mjwarp_tools.py','ops/mjwarp-feasibility-20261102.md'):
        shutil.copy2(file,root/Path(file).name)
    (root/'environment.json').write_text(json.dumps({'python':sys.executable,
        'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
        'supervised_device':os.environ.get('HUMAN_FLY_DEVICE'),
        'loader_path':os.environ.get('LD_LIBRARY_PATH')},indent=2)+'\n')
    preflight=json.loads(Path('artifacts/verification/mjwarp-cpu-preflight-v2-20261102/report.json').read_text())
    assert preflight['passed'] and preflight['fixture_report_sha256']==sha(FIXTURE/'report.json')
    wp,mjw,versions=load_warp('cuda:0')
    (root/'device.json').write_text(json.dumps({'name':wp.get_device('cuda:0').name,
        'uuid':wp.get_device('cuda:0').uuid,
        'driver_libraries':sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if '/libcuda.so' in line})},indent=2)+'\n')
    source,model,data,arrays=fixture()
    capacities=preflight['capacities'];results=[];started=time.perf_counter()
    wm,conversion=put_pinned_model(model,mjw,wp)
    assert conversion==preflight['conversion_audit']
    def budget(n):
        used=read_vram(own_cgroup(),conservative_device=True)
        if used>=3_000_000_000:raise RuntimeError('Small-probe 3 GB expansion guard reached')
        assert preflight['conservative_array_bytes_by_world_count'][str(n)]<1_000_000_000
        return used
    def verify(wd,expected_time):
        overflow=wd.overflow.numpy();clock=wd.time.numpy()
        values={k:getattr(wd,k).numpy() for k in ('qpos','qvel','act')}
        reasons=[]
        if np.any(overflow):reasons.append('contact/constraint buffer overflow')
        if not np.isfinite(clock).all() or np.max(np.abs(clock-expected_time))>1e-4:
            reasons.append('clock mismatch or numerical autoreset')
        if not all(np.isfinite(v).all() for v in values.values()) or np.abs(values['qvel']).max()>1000:
            reasons.append('invalid or excessive-speed dynamics')
        if reasons:
            failure=root/f'failed-worlds-{len(clock)}-time-{expected_time:.3f}.npz'
            np.savez_compressed(failure,**values,time=clock,overflow=overflow)
            failure.with_suffix('.json').write_text(json.dumps({'worlds':len(clock),
                'expected_time':expected_time,'reasons':reasons,'state':str(failure),
                'scope':'Rejected GPU physics transition; no larger batch authorized.'},indent=2)+'\n')
            raise RuntimeError('; '.join(reasons))
        return values
    def write():
        report={'versions':versions,'source':source,'cpu_preflight':preflight,'batches':results,
            'effective_warp_options':{k:option_value(getattr(wm.opt,k),wp) for k in ('timestep','integrator','solver','iterations','tolerance')},
            'elapsed_seconds':time.perf_counter()-started,
            'scope':'Identical cloned worlds and recorded excitations/wrenches. No policy, learning, rendering, native-transfer success or end-to-end RL speedup claim.'}
        (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    write()
    for n in (1,4,16):
        before=budget(n)
        wd=mjw.put_data(model,data,nworld=n,**capacities)
        actual=array_bytes(wm,wp)+array_bytes(wd,wp)
        assert actual<1_000_000_000
        wd.ctrl.assign(np.broadcast_to(arrays['ctrl'][0],(n,model.nu)).copy())
        wd.xfrc_applied.assign(np.broadcast_to(arrays['xfrc_applied'][0],(n,model.nbody,6)).copy())
        stamp=time.perf_counter();mjw.step(wm,wd);wp.synchronize()
        cold=time.perf_counter()-stamp
        first=verify(wd,source['physics_dt'])
        one_step_errors={k:float(np.max(np.abs(v-arrays[k][1]))) for k,v in first.items()}
        (root/f'worlds-{n}-first-step.json').write_text(json.dumps({'worlds':n,'cold_seconds':cold,
            'array_bytes':actual,'errors':one_step_errors},indent=2)+'\n')
        del wd;gc.collect();wp.synchronize()
        wd=mjw.put_data(model,data,nworld=n,**capacities)
        stamp=time.perf_counter()
        with wp.ScopedCapture() as capture:
            for _ in range(10):mjw.step(wm,wd)
        capture_seconds=time.perf_counter()-stamp
        traces={k:[np.repeat(arrays[k][0][None],n,axis=0)] for k in ('qpos','qvel','act')}
        pelvis_id=int(model.body('pelvis').id)
        diagnostics={'contacts':[], 'constraints':[], 'pelvis_height_solver_cache':[]}
        check_seconds=0.;transfer_seconds=0.;physics_seconds=0.
        for i in range(source['control_intervals']):
            stamp=time.perf_counter()
            wd.ctrl.assign(np.broadcast_to(arrays['ctrl'][i],(n,model.nu)).copy())
            wd.xfrc_applied.assign(np.broadcast_to(arrays['xfrc_applied'][i],(n,model.nbody,6)).copy())
            wp.synchronize();transfer_seconds+=time.perf_counter()-stamp
            stamp=time.perf_counter();wp.capture_launch(capture.graph);wp.synchronize()
            physics_seconds+=time.perf_counter()-stamp
            stamp=time.perf_counter();values=verify(wd,(i+1)*source['control_dt'])
            for k,v in values.items():traces[k].append(v)
            contact_count=int(wd.nacon.numpy()[0])
            ids=wd.contact.worldid.numpy()[:contact_count]
            assert np.all((ids>=0)&(ids<n))
            diagnostics['contacts'].append(np.bincount(ids,minlength=n))
            diagnostics['constraints'].append(wd.nefc.numpy())
            diagnostics['pelvis_height_solver_cache'].append(wd.xpos.numpy()[:,pelvis_id,2])
            check_seconds+=time.perf_counter()-stamp
        outputs={k:np.asarray(v) for k,v in traces.items()}
        diagnostic_arrays={k:np.asarray(v) for k,v in diagnostics.items()}
        np.savez_compressed(root/f'worlds-{n}.npz',time=arrays['time'][::10],
            diagnostics_time=arrays['time'][10::10],**outputs,**diagnostic_arrays)
        errors={k:np.max(np.abs(v-arrays[k][::10,None,:]),axis=(1,2)).tolist() for k,v in outputs.items()}
        after=budget(n)
        total=physics_seconds+transfer_seconds+check_seconds
        row={'worlds':n,'data_and_model_array_bytes':actual,'whole_device_bytes_before':before,
            'whole_device_bytes_after':after,'cold_first_step_seconds':cold,'capture_seconds':capture_seconds,
            'first_step_max_absolute_errors':one_step_errors,'control_frame_max_absolute_errors':errors,
            'warm_physics_seconds':physics_seconds,'input_transfer_seconds':transfer_seconds,'validation_copy_seconds':check_seconds,
            'aggregate_physics_steps_per_second':n*source['physics_steps']/physics_seconds,
            'control_intervals_per_second_with_transfers_and_checks':n*source['control_intervals']/total,
            'peak_contacts_per_world':int(diagnostic_arrays['contacts'].max()),
            'peak_constraints_per_world':int(diagnostic_arrays['constraints'].max()),
            'minimum_pelvis_height_solver_cache':float(diagnostic_arrays['pelvis_height_solver_cache'].min()),
            'height_and_contact_timing':'End-of-last-solver cache, preceding integration by one 2 ms step; not aligned centroidal telemetry.',
            'finite_valid_through_seconds':2.,'overflow':False,'recording':str(root/f'worlds-{n}.npz')}
        results.append(row);write();print(json.dumps({k:v for k,v in row.items() if k!='control_frame_max_absolute_errors'}),flush=True)
        del capture,wd,outputs,values,traces;gc.collect();wp.synchronize()
    write()


if __name__=='__main__':main()
