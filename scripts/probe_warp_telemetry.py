"""Night-only allocation/cache diagnostic: zero integration or learned inference.

Pairs flushed worker phase records with opt-in NVML ABI tracing in the external
watchdog. This is not a throughput benchmark or physics/collector qualification.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import signal
import time

from scripts.mjwarp_tools import load_warp, put_pinned_model, sha
from scripts.benchmark_mjwarp import AllocationBudget, supervised_vram_sample
from human_fly.runtime import own_cgroup


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED')!='0':
        raise RuntimeError('Unqualified daytime path; night supervisor required')
    args.output.mkdir(parents=True,exist_ok=False)
    phases=(args.output/'phases.jsonl').open('x',buffering=1)
    report=dict(status='starting',worlds=1024,cycles=0,physical_substeps=0,
                native_decisions=0,optimizer_updates=0,inference_calls=0,teacher_queries=0)
    started=time.monotonic()
    def save():
        report['elapsed_seconds']=time.monotonic()-started
        temporary=args.output/'report.tmp'
        temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(args.output/'report.json')
    def phase(name, fn):
        phases.write(json.dumps(dict(event='begin',phase=name,monotonic=time.monotonic(),wall_time=time.time()))+'\n')
        result=fn()
        phases.write(json.dumps(dict(event='end',phase=name,monotonic=time.monotonic(),wall_time=time.time()))+'\n')
        return result
    def interrupted(signum,frame):raise InterruptedError(f'Signal {signum}; no retry')
    for signum in (signal.SIGINT,signal.SIGTERM):signal.signal(signum,interrupted)
    save()
    try:
        wp,mjw,versions=phase('load_warp',lambda:load_warp('cuda:0'))
        import mujoco
        import numpy as np
        import torch
        from human_fly.cuda import configure_allocator
        torch.set_num_threads(1)
        report['torch_allocator']=configure_allocator(torch,500_000_000)
        device=wp.get_device('cuda:0')
        guard=AllocationBudget(device.get_allocator(),3_500_000_000)
        wp.set_device_allocator(device,guard);wp.set_mempool_release_threshold(device,0)
        def usage():
            parent=os.getppid()
            ticks=Path(f'/proc/{parent}/stat').read_text().rsplit(')',1)[1].split()[19]
            logs=sorted(Path('artifacts/runtime').glob(f'*-{parent}.jsonl'),key=lambda p:p.stat().st_mtime)
            if not logs:raise RuntimeError('Missing parent monitor')
            text=logs[-1].read_text();lines=text.splitlines()
            if not text.endswith('\n'):lines=lines[:-1]
            used=supervised_vram_sample([json.loads(line) for line in lines],parent,ticks,own_cgroup(),time.time())
            if used>=6_500_000_000:raise MemoryError('6.5GB expansion guard')
            return used
        body=Path('artifacts/verification/free-root-20261104/model.mjb')
        source=Path('artifacts/verification/full-recurrent-mobility-20261107/native/continuous/initial')
        prep=json.loads(Path('artifacts/verification/free-mocap-data-20261104/report.json').read_text())
        metadata=json.loads(source.with_suffix('.json').read_text())
        assert sha(body)==prep['model_sha256'] and sha(source.with_suffix('.npz'))==metadata['arrays_sha256']
        model=mujoco.MjModel.from_binary_path(str(body));data=mujoco.MjData(model)
        assert (model.nq,model.nv,model.nu)==(86,85,700)
        with np.load(source.with_suffix('.npz')) as saved:
            mujoco.mj_setState(model,data,saved['integration_state'],mujoco.mjtState.mjSTATE_INTEGRATION)
        # Derived caches only, not a native or GPU integration step.
        phase('native_cache',lambda:mujoco.mj_forward(model,data))
        wm,conversion=phase('put_model',lambda:put_pinned_model(model,mjw,wp))
        report.update(versions=versions,body_sha256=sha(body),source_sha256=metadata['arrays_sha256'],
                      conversion=conversion,initial_device_bytes=usage(),warp_limit=guard.limit)
        wd=phase('put_data',lambda:mjw.put_data(model,data,nworld=1024,nconmax=128,njmax=512))
        phase('allocation_sync',wp.synchronize)
        q=wp.to_torch(wd.qpos);v=wp.to_torch(wd.qvel);a=wp.to_torch(wd.act)
        initial=[x.clone() for x in (q,v,a)];clock=wp.to_torch(wd.time).clone()
        torch.cuda.synchronize()
        report['status']='cache_cycles';save()
        for i in range(32):
            usage()
            phase(f'position-{i}',lambda:mjw.fwd_position(wm,wd))
            phase(f'velocity-{i}',lambda:mjw.fwd_velocity(wm,wd))
            phase(f'synchronize-{i}',wp.synchronize)
            # Exercise interop and release separately, with no model or physics.
            tensor=phase(f'copy-{i}',lambda:wp.to_torch(wd.xpos).clone())
            phase(f'torch_sync-{i}',torch.cuda.synchronize)
            if not torch.isfinite(tensor).all():raise RuntimeError('Nonfinite geometry cache')
            del tensor
            phase(f'empty_cache-{i}',torch.cuda.empty_cache)
            report['cycles']=i+1;report['last_device_bytes']=usage();save()
        assert all(torch.equal(x,y) for x,y in zip((q,v,a),initial))
        assert torch.equal(wp.to_torch(wd.time),clock)
        report['integration_state_unchanged']=True
        del q,v,a,initial,clock,wd,wm
        phase('gc',gc.collect);phase('final_warp_sync',wp.synchronize)
        phase('final_torch_release',torch.cuda.empty_cache)
        report.update(status='complete',warp_peak_bytes=guard.peak,final_device_bytes=usage())
        save()
    except BaseException as error:
        report.update(status='failed',error=repr(error));save()
        (args.output/'failure.json').write_text(json.dumps(report,indent=2)+'\n')
        raise
    finally:phases.close()


if __name__=='__main__':main()
