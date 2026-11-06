"""Repair CPU/GPU annotation classification from the saved trace, no new workload."""
import json
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from human_fly.sequence_bank import digest,write_json

ORIGINAL=Path('artifacts/verification/task-sac-cuda-profile-20261107')
ROOT=ORIGINAL/'analysis-repair'


def union_duration(intervals):
    end=None;total=0.
    for start,stop in sorted(intervals):
        total+=max(0.,stop-max(start,end if end is not None else start));end=max(stop,end if end is not None else stop)
    return total


def main():
    started=time.monotonic();ROOT.mkdir(parents=True,exist_ok=False)
    report=dict(completed=False,new_optimizer_updates=0,new_gpu_operations=0,physical_decisions=0)
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
        old=json.loads((ORIGINAL/'report.json').read_text());assert not old['completed'] and old['actual_fresh_updates']==2
        report['original_sha256']={str(p):digest(p) for p in ORIGINAL.iterdir() if p.is_file()}
        trace=json.loads((ORIGINAL/'trace.json').read_text())['traceEvents']
        phases=[x for x in trace if x.get('cat')=='user_annotation' and x.get('name','').startswith('task_phase_') and x.get('ph')=='X']
        mirrors=[x for x in trace if x.get('cat')=='gpu_user_annotation' and x.get('name','').startswith('task_phase_') and x.get('ph')=='X']
        kernels=[x for x in trace if x.get('cat')=='kernel' and x.get('ph')=='X']
        activity=[x for x in trace if x.get('cat') in ('kernel','gpu_memcpy','gpu_memset') and x.get('ph')=='X']
        assert len(phases)==10 and kernels and mirrors
        assert {x['name'] for x in phases}=={f'task_phase_{i}' for i in range(1,11)}
        report['phases']=[]
        for phase in sorted(phases,key=lambda x:x['ts']):
            start,end=phase['ts'],phase['ts']+phase['dur']
            intervals=[(max(start,k['ts']),min(end,k['ts']+k['dur'])) for k in activity if k['ts']<end and k['ts']+k['dur']>start]
            report['phases'].append(dict(name=phase['name'],wall_ms=phase['dur']/1000,
                device_active_union_ms=union_duration(intervals)/1000,activity_events=len(intervals)))
        apis=[x for x in trace if x.get('cat') in ('cuda_runtime','cuda_driver') and x.get('ph')=='X']
        report.update(cpu_phases=len(phases),mirrored_gpu_phases=len(mirrors),kernel_events=len(kernels),
            maximum_kernel_ms=max(x['dur'] for x in kernels)/1000,
            total_device_active_union_ms=union_duration([(x['ts'],x['ts']+x['dur']) for x in activity])/1000,
            maximum_phase_device_active_ms=max(x['device_active_union_ms'] for x in report['phases']),
            longest_cuda_api_calls=[dict(name=x['name'],wall_ms=x['dur']/1000) for x in sorted(apis,key=lambda x:x['dur'],reverse=True)[:10]],
            original_failure_preserved=True,production_pacing_admitted=False,
            limitation='Profiler adds overhead; this probe does not prove the exact cause of previous cold delays or a desktop latency guarantee.')
        assert all(x['activity_events']>0 for x in report['phases'])
        fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained');x=np.arange(1,11)
        axes[0].bar(x,[p['wall_ms'] for p in report['phases']]);axes[0].set(title='CPU phase span, including synchronized pauses',xlabel='Five phases per update',ylabel='Wall milliseconds')
        axes[1].bar(x,[p['device_active_union_ms'] for p in report['phases']],color='tab:green')
        axes[1].axhline(5,color='red',linestyle='--',label='5 ms work target')
        axes[1].set(title='Union of GPU kernels, copies and memsets',xlabel='Five phases per update',ylabel='Device-active milliseconds');axes[1].legend()
        for ax in axes:ax.axvline(5.5,color='gray',linestyle=':');ax.set_xticks(x);ax.grid(axis='y',alpha=.2)
        fig.suptitle('Two fresh engineering updates — profiler overhead present; original failure retained')
        fig.savefig(ROOT/'host-device-timing.png',dpi=160);plt.close(fig)
        for p,h in report['original_sha256'].items():assert digest(p)==h,p
        report.update(completed=True,plot_sha256=digest(ROOT/'host-device-timing.png'),
            source_sha256={p:digest(p) for p in ('scripts/analyze_task_sac_profile.py','ops/task-sac-profile-analysis-20261107.md')})
    except BaseException as exc:
        report['error']=repr(exc);write_json(ROOT/'failure.json',dict(error=repr(exc)));raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started;write_json(ROOT/'report.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
