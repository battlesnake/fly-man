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


def legacy_main():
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


class AllocationBudget:
    """Cap Warp allocations before calling CUDA; the outer watchdog covers overhead."""
    def __init__(self, allocator, limit):
        self.allocator = allocator
        self.limit = limit
        self.live = self.peak = 0
        self.memory_kind = allocator.memory_kind
        self.deallocate_requires_context_guard = allocator.deallocate_requires_context_guard

    def allocate(self, size):
        if size < 0 or self.live + size > self.limit:
            raise MemoryError(f'Warp allocation refused: {self.live}+{size}>{self.limit}')
        ptr = self.allocator.allocate(size)
        self.live += size
        self.peak = max(self.peak, self.live)
        return ptr

    def deallocate(self, ptr, size):
        self.allocator.deallocate(ptr, size)
        self.live -= size


def distribution(values):
    a = np.asarray(values, dtype=float)
    if not len(a) or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError('Missing or invalid timings')
    return dict(samples=len(a), total_seconds=float(a.sum()),
                p50_ms=float(np.percentile(a, 50)*1000), p95_ms=float(np.percentile(a, 95)*1000))


def supervised_vram_sample(records, parent_pid, parent_ticks, cgroup, now):
    """Read the existing sole watchdog's fresh sample; never run a second CLI poll."""
    from datetime import datetime
    start = records[0] if records else {}
    if (start.get('event') != 'start' or not start.get('gpu') or
        start.get('supervisor_pid') != parent_pid or
        str(start.get('supervisor_start_ticks')) != str(parent_ticks) or
        start.get('cgroup') != str(cgroup)):
        raise RuntimeError('Wrong GPU supervisor telemetry owner')
    if records[-1].get('event') in ('finish','error'):
        raise RuntimeError('GPU supervisor is no longer healthy')
    samples = [r for r in records if r.get('event') == 'vram']
    if not samples:raise RuntimeError('No GPU supervisor telemetry yet')
    sample = samples[-1]
    age = now-datetime.fromisoformat(sample['time']).timestamp()
    if not 0 <= age <= 3:
        raise RuntimeError(f'Stale GPU supervisor telemetry: {age}s')
    used = sample['used_bytes']
    if not isinstance(used,int) or used < 0:raise RuntimeError('Invalid GPU memory sample')
    return used


def scaling(args):
    """Current-body compute ceiling, deliberately not a policy or RL qualification.

    Identical fitting-state clones receive fixed saved excitations. A fresh dummy
    MLP is timed but does not control them. The host path uses the current physical
    observation builder; the resident path uses random inputs and is only a ceiling.
    """
    import traceback
    import signal
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    report = dict(status='starting', batches=[], skipped=[], physical_steps=0, attempted_physical_steps=0,
                  native_integration_steps=0, optimizer_updates=0, teacher_queries=0,
                  modes=['current_phase_free_host', 'resident_random_stub'],
                  limitations=['Identical fitting-state clones, fixed saved excitations; dummy policy output is discarded.',
                      'Short repeated windows, no learned survival or transfer result.',
                      'Resident random input excludes real observation/reward/termination and PPO update costs.',
                      'All-world template resets are timed; independent selective resets still require qualification.',
                      'Muscle actuation is included in physics; its isolated timing is not an additive component.'])
    def write():
        report['elapsed_seconds'] = time.perf_counter()-started
        temporary = root/'report.tmp'
        temporary.write_text(json.dumps(report, indent=2)+'\n')
        temporary.replace(root/'report.json')
    write()
    shutil.copy2(__file__, root/'benchmark_mjwarp.py')
    def interrupted(signum, frame):
        raise InterruptedError(f'Benchmark interrupted by signal {signum}')
    previous_signals = {s:signal.signal(s, interrupted) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        if os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED') != '0':
            raise RuntimeError('This new benchmark is night-only; no daytime admission')
        wp, mjw, versions = load_warp('cuda:0')
        import mujoco
        import torch
        from human_fly.cuda import configure_allocator
        from human_fly.free_mocap import physical_state, normalize
        from human_fly.warp_batch import world_arrays
        torch.set_num_threads(1)
        torch.manual_seed(71108001)
        allocation = configure_allocator(torch, limit_bytes=500_000_000)
        device = wp.get_device('cuda:0')
        guard = AllocationBudget(device.get_allocator(), 3_500_000_000)
        wp.set_device_allocator(device, guard)
        wp.set_mempool_release_threshold(device, 0)
        body = Path('artifacts/verification/free-root-20261104/model.mjb')
        prepared = Path('artifacts/verification/free-mocap-data-20261104')
        prep = json.loads((prepared/'report.json').read_text())
        source = Path('artifacts/verification/full-recurrent-mobility-20261107/native/continuous/initial')
        metadata = json.loads(source.with_suffix('.json').read_text())
        assert sha(body) == prep['model_sha256']
        assert sha(source.with_suffix('.npz')) == metadata['arrays_sha256']
        assert sha(prepared/'normalization.npz') == prep['artifacts']['normalization.npz']
        model = mujoco.MjModel.from_binary_path(str(body))
        assert (model.nq, model.nv, model.nu) == (86, 85, 700)
        assert model.opt.timestep == .002
        data = mujoco.MjData(model)
        with np.load(source.with_suffix('.npz')) as saved:
            mujoco.mj_setState(model, data, saved['integration_state'], mujoco.mjtState.mjSTATE_INTEGRATION)
        # Derived-cache construction only. Never integrate the native simulator.
        mujoco.mj_forward(model, data)
        with np.load(prepared/'normalization.npz') as saved:
            mean, var = saved['mean'].copy(), saved['var'].copy()
        command = np.asarray(metadata['command'], dtype=np.float32)
        wm, conversion = put_pinned_model(model, mjw, wp)
        shadow = mujoco.MjData(model)
        mlp = torch.nn.Sequential(torch.nn.Linear(2304, 256), torch.nn.Tanh(),
                                 torch.nn.Linear(256, 256), torch.nn.Tanh(),
                                 torch.nn.Linear(256, 138)).cuda().eval()
        def sync():
            wp.synchronize(); torch.cuda.synchronize()
        def timed(fn):
            sync(); stamp = time.perf_counter(); value = fn(); sync()
            return value, time.perf_counter()-stamp
        def vram():
            parent = os.getppid()
            ticks = Path(f'/proc/{parent}/stat').read_text().rsplit(')',1)[1].split()[19]
            candidates = sorted(Path('artifacts/runtime').glob(f'*-{parent}.jsonl'),
                                key=lambda p:p.stat().st_mtime, reverse=True)
            if not candidates:raise RuntimeError('Missing parent GPU runtime log')
            # Ignore only a currently incomplete final write, never an error record.
            contents = candidates[0].read_text()
            lines = contents.splitlines() if contents.endswith('\n') else contents.splitlines()[:-1]
            used = supervised_vram_sample([json.loads(line) for line in lines],parent,ticks,
                                          own_cgroup(),time.time())
            if used >= 6_500_000_000:
                raise MemoryError(f'6.5 GB benchmark expansion guard: {used}')
            return used
        report.update(status='running', versions=versions, allocator=allocation,
                      warp_allocation_limit=guard.limit, conversion=conversion,
                      telemetry='Sole parent watchdog, fresh identity-checked samples; no child nvidia-smi polling',
                      body=str(body), body_sha256=sha(body), source=str(source),
                      source_sha256=metadata['arrays_sha256'], source_packet=metadata['packet'],
                      normalization_sha256=sha(prepared/'normalization.npz'),
                      code_sha256={p:sha(p) for p in [__file__, 'scripts/mjwarp_tools.py',
                          'human_fly/free_mocap.py', 'human_fly/free_root.py', 'human_fly/warp_batch.py',
                          'human_fly/runtime.py', 'human_fly/cuda.py']},
                      capacities={'nconmax':128, 'njmax':512}, initial_whole_device_bytes=vram())
        write()
        per_world = None
        for n in args.worlds:
            if per_world is not None:
                # Allow 50% additional array/workspace growth plus a 256 MB margin.
                estimate = guard.live + int(1.5*per_world*n) + 256_000_000
                if estimate > guard.limit:
                    report['skipped'].append(dict(worlds=n, reason='preallocation memory guard',
                                                  estimated_warp_bytes=estimate))
                    write(); continue
            before = vram()
            row = dict(worlds=n, modes=[], status='allocating', whole_device_before=before)
            if n in args.skip_host_worlds:
                row['skipped_modes'] = ['current_phase_free_host']
            report['batches'].append(row); write()
            wd = mjw.put_data(model, data, nworld=n, **report['capacities'])
            per_world = max(per_world or 0, array_bytes(wd, wp)/n)
            row['model_and_data_array_bytes'] = array_bytes(wm, wp)+array_bytes(wd, wp)
            # Capture one row of every world-indexed cache. These are fixed-input
            # benchmark resets, not a production selective-reset implementation.
            tensors = [(wp.to_torch(a), wp.to_torch(a)[0:1].clone()) for _,a in world_arrays(wd, wp)]
            def reset():
                mjw.reset_data(wm, wd)
                wp.synchronize()
                for target, initial in tensors:
                    target.copy_(initial.expand_as(target))
                torch.cuda.synchronize()
                wd.nacon.zero_(); wd.contact.worldid.fill_(-1)
            report['attempted_physical_steps'] += n
            _, cold = timed(lambda: mjw.step(wm, wd))
            report['physical_steps'] += n
            row['cold_first_step_seconds'] = cold
            reset(); sync()
            stamp = time.perf_counter()
            with wp.ScopedCapture() as capture:
                for _ in range(10): mjw.step(wm, wd)
            row['graph_capture_seconds'] = time.perf_counter()-stamp
            reset(); sync()
            stub = wp.array(np.random.default_rng(71108001).standard_normal((n,2304)).astype(np.float32),
                            device='cuda:0')
            resident = wp.to_torch(stub)
            with torch.no_grad(): mlp(resident)
            sync()
            actuation = []
            for _ in range(5):
                _, seconds = timed(lambda: mjw.fwd_actuation(wm, wd))
                actuation.append(seconds)
            row['isolated_fwd_actuation_one_substep'] = distribution(actuation)
            row['status'] = 'measuring'; write()
            for mode in report['modes']:
                if mode == 'current_phase_free_host' and n in args.skip_host_worlds:continue
                reset(); sync()
                phases = {k:[] for k in ['d2h','host_observation','h2d','inference','physics','reset','validation','total']}
                resets = []; minimum_height = float('inf')
                for i in range(args.intervals):
                    loop_start = time.perf_counter()
                    reset_seconds = 0.
                    if i and i % 16 == 0:
                        _, reset_seconds = timed(reset); resets.append(reset_seconds)
                    phases['reset'].append(reset_seconds)
                    if mode == 'current_phase_free_host':
                        values, seconds = timed(lambda: {k:getattr(wd,k).numpy() for k in ('qpos','qvel','act')})
                        phases['d2h'].append(seconds)
                        stamp = time.perf_counter(); rows = []
                        for j in range(n):
                            for k,v in values.items():getattr(shadow,k)[:] = v[j]
                            mujoco.mj_fwdPosition(model, shadow); mujoco.mj_fwdVelocity(model, shadow)
                            rows.append(np.r_[normalize(physical_state(model, shadow, prep['key_body_ids']),mean,var),command])
                        observations = np.asarray(rows, dtype=np.float32)
                        phases['host_observation'].append(time.perf_counter()-stamp)
                        policy_input, seconds = timed(lambda: torch.from_numpy(observations).cuda())
                        phases['h2d'].append(seconds)
                    else:
                        policy_input = resident
                        for k in ('d2h','host_observation','h2d'):phases[k].append(0.)
                    with torch.no_grad():
                        output, seconds = timed(lambda: mlp(policy_input))
                    phases['inference'].append(seconds)
                    # Deliberately fixed physical controls; output is timing-only.
                    report['attempted_physical_steps'] += 10*n
                    _, seconds = timed(lambda: wp.capture_launch(capture.graph))
                    report['physical_steps'] += 10*n
                    phases['physics'].append(seconds)
                    stamp = time.perf_counter()
                    q = wp.to_torch(wd.qpos); v = wp.to_torch(wd.qvel); a = wp.to_torch(wd.act)
                    expected = float(data.time)+.02*(i%16+1)
                    valid = bool(torch.isfinite(q).all() and torch.isfinite(v).all() and torch.isfinite(a).all()
                                 and torch.isfinite(output).all() and (v.abs().max()<1000))
                    overflow = wd.overflow.numpy()
                    clocks = wd.time.numpy()
                    if not valid or np.any(overflow) or np.max(np.abs(clocks-expected)) > 1e-3:
                        np.savez_compressed(root/f'failure-{n}-{mode}-{i}.npz', qpos=q.cpu().numpy(),
                                            qvel=v.cpu().numpy(), act=a.cpu().numpy(), time=clocks, overflow=overflow)
                        raise RuntimeError('Invalid dynamics, numerical auto-reset, or capacity overflow; stop scaling')
                    minimum_height = min(minimum_height, float(q[:,2].min()))
                    sync(); phases['validation'].append(time.perf_counter()-stamp)
                    phases['total'].append(time.perf_counter()-loop_start)
                    # Excluded from phase timings, included in full job wall cost.
                    # A signal now preserves completed work instead of a stale point header.
                    report['in_progress'] = dict(worlds=n, mode=mode, completed_intervals=i+1,
                                                 phase_seconds={k:sum(v) for k,v in phases.items()})
                    write()
                item = dict(mode=mode, intervals=args.intervals, phase_seconds={k:distribution(v) for k,v in phases.items()},
                            aggregate_decisions_per_second=n*args.intervals/sum(phases['total']),
                            raw_physics_decisions_per_second=n*args.intervals/sum(phases['physics']),
                            reset_events=distribution(resets) if resets else None,
                            minimum_pelvis_height=minimum_height, valid=True,
                            whole_device_bytes=vram())
                row['modes'].append(item); write()
                print(json.dumps(dict(worlds=n, **item)), flush=True)
                del policy_input, output
            row.update(status='complete', warp_peak_allocation_bytes=guard.peak,
                       whole_device_after=vram())
            report.pop('in_progress', None)
            # Avoid captured graph/closures retaining this batch into the next one.
            del reset, tensors, capture, wd, resident, stub, q, v, a
            gc.collect(); sync(); torch.cuda.empty_cache(); write()
        report.update(status='complete', warp_peak_allocation_bytes=guard.peak,
                      final_whole_device_bytes=vram())
        write()
    except BaseException as error:
        report.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        write()
        (root/'failure.json').write_text(json.dumps(report,indent=2)+'\n')
        raise
    finally:
        for s,handler in previous_signals.items():signal.signal(s,handler)


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scaling', action='store_true')
    p.add_argument('--output', default='artifacts/verification/mjwarp-scaling-20261108')
    p.add_argument('--worlds', nargs='+', type=int, default=[16,64,256,1024,4096])
    p.add_argument('--intervals', type=int, default=32)
    p.add_argument('--skip-host-worlds', nargs='*', type=int, default=[],
                   help='Explicitly omit already saved host measurements for these world counts')
    args = p.parse_args()
    if args.scaling:
        if args.worlds != sorted(set(args.worlds)) or not all(1 <= n <= 4096 for n in args.worlds):
            p.error('World counts must be unique, increasing and between 1 and 4096')
        if not 32 <= args.intervals <= 128:p.error('Intervals must be between 32 and 128')
        if not set(args.skip_host_worlds) <= set(args.worlds):p.error('Skipped host counts must be in worlds')
        scaling(args)
    else:legacy_main()


if __name__=='__main__':main()
