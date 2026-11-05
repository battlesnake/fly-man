"""Small real-GPU verification before admitting longer paced Warp workers."""
import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
from human_fly.warp_pacing import warp_pacer, capture_step
from human_fly.runtime import own_cgroup,read_vram
from scripts.mjwarp_tools import load_warp,fixture,array_bytes,put_pinned_model


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    if os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED')!='1':
        raise RuntimeError('Use the supervised --gpu-daytime entry point')
    wp,mjw,versions=load_warp('cuda:0');pacer=warp_pacer(wp)
    source,m,d,arrays=fixture();n=4
    with pacer.block():
        wm,conversion=put_pinned_model(m,mjw,wp)
        warm=mjw.put_data(m,d,nworld=n,nconmax=128,njmax=512)
    with pacer.block():mjw.step(wm,warm)
    del warm;gc.collect()
    with pacer.block():wd=mjw.put_data(m,d,nworld=n,nconmax=128,njmax=512)
    assert array_bytes(wm,wp)+array_bytes(wd,wp)<100_000_000
    graph=capture_step(wp,mjw,wm,wd,pacer)
    preparation=pacer.report();pacer=warp_pacer(wp)
    events=[];started=time.perf_counter()
    with pacer.block():
        before=wp.Event('cuda:0',enable_timing=True);after=wp.Event('cuda:0',enable_timing=True)
    for i in range(200):
        if i%10==0:
            with pacer.block():
                wd.ctrl.assign(np.broadcast_to(arrays['ctrl'][i//10],(n,m.nu)).copy())
                wd.xfrc_applied.assign(np.broadcast_to(arrays['xfrc_applied'][i//10],(n,m.nbody,6)).copy())
        with pacer.block():
            wp.record_event(before);wp.capture_launch(graph);wp.record_event(after)
        events.append(wp.get_event_elapsed_time(before,after,synchronize=False))
    with pacer.block():
        values={key:getattr(wd,key).numpy() for key in ('qpos','qvel','act','time','overflow')}
    assert all(np.isfinite(v).all() for v in values.values()) and not np.any(values['overflow'])
    assert np.max(np.abs(values['time']-.4))<1e-4
    report=pacer.report()
    assert report['enabled'] and report['yields']>0
    assert report['target_work_seconds']==.005 and report['requested_pause_seconds']==.010
    assert report['minimum_measured_pause_seconds']>=.0099
    # One step must remain a short submission; never enlarge work chunks to
    # compensate for daytime yielding. Host scheduling can increase wall blocks.
    assert max(events)<20.,'Single physics step exceeds 20 ms; reduce workload before proceeding'
    used=read_vram(own_cgroup(),conservative_device=True);assert used<3_000_000_000
    np.savez_compressed(args.output/'states.npz',**values,physics_gpu_event_ms=events)
    result={'passed':True,'versions':versions,'worlds':n,'physics_steps_per_world':200,
        'pacing':report,'preparation_pacing':preparation,'wall_seconds':time.perf_counter()-started,
        'gpu_physics_step_ms':{'min':min(events),'median':float(np.median(events)),
            'p95':float(np.percentile(events,95)),'max':max(events)},
        'model_data_array_bytes':array_bytes(wm,wp)+array_bytes(wd,wp),
        'whole_device_bytes_after':used,'source':source,'conversion':conversion,
        'scope':'Real Warp device drain before each measured pause; one physics step per block. No training or desktop-latency guarantee.'}
    (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    for name in (__file__,'human_fly/pacing.py','human_fly/warp_pacing.py','scripts/mjwarp_tools.py'):
        shutil.copy2(name,args.output/Path(name).name)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
