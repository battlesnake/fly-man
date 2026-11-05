"""Current quaternion teacher: matched serial/four-thread collection cost."""
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from human_fly.teacher_distillation import TeacherWorld, pulse, state

ROOT = Path('artifacts/verification/parallel-teacher-pool-20261106')
CASES = [(20+i,120+10*i) for i in range(8)]


def collect(world, case):
    seed,index = case
    started = time.perf_counter()
    previous_decisions = world.decisions
    previous_teacher_calls = world.teacher_calls
    x = world.reset(seed,index=index,disturbance=pulse(seed));xs=[];ys=[];error=None
    try:
        for _ in range(100):
            action = world.teacher_action()
            xs.append(x.copy());ys.append(action.copy())
            x,_ = world.step(action)
            if world.first_failure is not None:break
    except Exception as exc:
        error = dict(type=type(exc).__name__,message=str(exc))
    return dict(seed=seed,index=index,decisions=world.decisions-previous_decisions,
                teacher_calls=world.teacher_calls-previous_teacher_calls,
                first_failure=world.first_failure,error=error,elapsed_seconds=time.perf_counter()-started,
                source=world.sources[seed],completed=len(xs)==100 and world.first_failure is None and error is None),dict(
                x=np.asarray(xs),y=np.asarray(ys),state=state(world.model,world.data))


def collect_partition(world, cases):
    return [collect(world, case) for case in cases]


def main():
    torch.set_num_threads(1)
    ROOT.mkdir(parents=True,exist_ok=False)
    report=dict(completed=False,matched_exact=False,new_physical_decisions=0,optimizer_updates=0,results=[])
    baseline=None
    try:
        for workers in (1,4):
            worlds=[];setup=time.perf_counter()
            try:
                for _ in range(workers):
                    worlds.append(TeacherWorld())
                    (ROOT/'initialization.json').write_text(json.dumps(dict(
                        workers=workers,loaded_worlds=len(worlds),
                        peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))+'\n')
                setup_seconds=time.perf_counter()-setup;begin=time.perf_counter()
                if workers==1:rows=collect_partition(worlds[0],CASES)
                else:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        partitions=list(pool.map(collect_partition,worlds,
                            [CASES[i::workers] for i in range(workers)]))
                    rows=[row for partition in partitions for row in partition]
                    rows.sort(key=lambda row:row[0]['seed'])
                elapsed=time.perf_counter()-begin;arrays={f'{i}-{k}':v for i,(_,a) in enumerate(rows) for k,v in a.items()}
                np.savez_compressed(ROOT/f'workers-{workers}.npz',**arrays)
                metrics=[m for m,_ in rows];decisions=sum(m['decisions'] for m in metrics)
                report['new_physical_decisions']+=decisions
                report['results'].append(dict(workers=workers,cases=metrics,setup_seconds=setup_seconds,
                    elapsed_seconds=elapsed,decisions=decisions,decisions_per_second=decisions/elapsed,
                    peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
                (ROOT/'progress.json').write_text(json.dumps(report,indent=2)+'\n')
                if any(m['error'] for m in metrics):raise RuntimeError('Teacher collection error; see per-case records')
                if baseline is None:baseline=arrays
                else:
                    for k in baseline:np.testing.assert_array_equal(arrays[k],baseline[k],err_msg=k)
                print(json.dumps({k:v for k,v in report['results'][-1].items() if k!='cases'}),flush=True)
            finally:
                for world in worlds:world.close()
                if worlds:del world
                del worlds
                gc.collect()
        assert report['new_physical_decisions']<=1600
        report.update(completed=True,matched_exact=True,source_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__,'human_fly/teacher_distillation.py','human_fly/free_teacher.py','ops/parallel-teacher-benchmark-20261106.md')})
    except BaseException as exc:
        report['error']=repr(exc);(ROOT/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:(ROOT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
