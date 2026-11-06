"""Two fresh profiled updates plus unfinished frozen inference; never production."""
from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import signal
import time

import numpy as np
from scipy import sparse
import torch

from human_fly.connectome import PROCESSED
from human_fly.cuda import configure_allocator
from human_fly.sequence_bank import digest,write_json
from human_fly.task_graph_actor import TaskGraphActor
from human_fly.task_sac_pacing import PacedTaskSAC
from scripts.qualify_task_sac_cuda import ObservedPacer
from scripts.task_sac_profile_runtime import REQUEST

ROOT=Path('artifacts/verification/task-sac-cuda-profile-20261107')
ORIGINAL=Path('artifacts/verification/task-sac-cuda-20261107')
RECORDER=Path('artifacts/verification/native-task-recorder-20261107')
PREPARED=Path('artifacts/repertoire/common-students-20261106/prepared')


def union_duration(intervals):
    end=None;total=0.
    for start,stop in sorted(intervals):
        total+=max(0.,stop-max(start,end if end is not None else start));end=max(stop,end if end is not None else stop)
    return total


class ProfilePacer(ObservedPacer):
    def __init__(self):super().__init__();self.annotations=0
    @contextmanager
    def block(self):
        if self.phase.startswith('update-'):
            self.annotations+=1
            with torch.profiler.record_function(f'task_phase_{self.annotations}'):
                with super().block():yield
        else:
            with super().block():yield


def main():
    started=time.monotonic();ROOT.mkdir(parents=True,exist_ok=False)
    report=dict(completed=False,actual_fresh_updates=0,physical_decisions=0,old_optimizer_updates=0,
                repeated_cpu_inferences=0,production_admitted=False)
    pacer=None
    def interrupted(signum,frame):raise RuntimeError(f'Profile interrupted {signum}; no automatic retry')
    signal.signal(signal.SIGTERM,interrupted)
    try:
        request=json.loads(REQUEST.read_text())
        for p,h in {**request['source_sha256'],**request['evidence_sha256']}.items():assert digest(p)==h,p
        assert os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED')=='1' and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
        assert torch.__version__=='2.10.0+cu128'
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        pacer=ProfilePacer();report['allocator']=configure_allocator(torch,3_000_000_000)
        prepared=json.loads((PREPARED/'report.json').read_text());assert digest(PREPARED/'normalization.npz')==prepared['normalization_sha256']
        with np.load(PREPARED/'normalization.npz') as a:mean,variance=a['mean'].copy(),a['variance'].copy()
        groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        matrix=sparse.load_npz(PROCESSED/'incoming_l2.npz')
        prior=json.loads((RECORDER/'report.json').read_text())
        arrays={k:[] for k in ('observation','next_observation','executed_group','reward','terminated')}
        for folder in ('case-26-271','case-27-283','physical-terminal'):
            path=RECORDER/folder/'transitions.npz';assert digest(path)==prior['artifacts_sha256'][f'{folder}/transitions.npz']
            with np.load(path,allow_pickle=False) as a:
                for key in arrays:arrays[key].append(a[key].copy())
        data={k:torch.from_numpy(np.concatenate(v)).to(dtype=torch.bool if k=='terminated' else torch.float32) for k,v in arrays.items()}
        data['reward']=data['reward'][:,None];data['terminated']=data['terminated'][:,None]
        fresh=TaskGraphActor(groups,mean,variance,matrix=matrix,seed=71107031,graph_arithmetic='dense')
        with pacer.block():
            fresh.to('cuda:0');learner=PacedTaskSAC(fresh,seed=71107032,gamma=.999,initial_alpha=.001,pacer=pacer)
        assert torch.profiler.ProfilerActivity.CUDA in torch.profiler.supported_activities()
        report['metrics']=[]
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
            for update in range(2):
                assert digest('ops/work-paused.md')==request['pause_sha256'] and digest('ops/gpu-hold.md')==request['hold_sha256']
                pacer.phase='transfer'
                with pacer.block():batch={k:v[update*16:(update+1)*16].to('cuda:0') for k,v in data.items()}
                pacer.phase=f'update-{update+1}'
                report['metrics'].append(learner.update(batch));report['actual_fresh_updates']+=1
                write_json(ROOT/'progress.json',dict(actual_fresh_updates=report['actual_fresh_updates']))
        prof.export_chrome_trace(str(ROOT/'trace.json'))
        trace=json.loads((ROOT/'trace.json').read_text())['traceEvents']
        kernels=[x for x in trace if x.get('cat')=='kernel' and x.get('ph')=='X']
        annotations=[x for x in trace if x.get('name','').startswith('task_phase_') and x.get('ph')=='X']
        assert kernels and len(annotations)==10,'Missing CUDA activity/phase attribution'
        report['profile_phases']=[]
        for phase in sorted(annotations,key=lambda x:x['ts']):
            start,end=phase['ts'],phase['ts']+phase['dur']
            active=[(max(start,k['ts']),min(end,k['ts']+k['dur'])) for k in kernels if k['ts']<end and k['ts']+k['dur']>start]
            report['profile_phases'].append(dict(name=phase['name'],wall_ms=phase['dur']/1000,
                kernel_union_ms=union_duration(active)/1000,kernel_events=len(active)))
        report.update(kernel_events=len(kernels),maximum_kernel_ms=max(x['dur'] for x in kernels)/1000,
            total_kernel_union_ms=union_duration([(x['ts'],x['ts']+x['dur']) for x in kernels])/1000,
            trace_sha256=digest(ROOT/'trace.json'),maximum_profiled_phase_kernel_ms=max(x['kernel_union_ms'] for x in report['profile_phases']))
        assert sum(x['kernel_events'] for x in report['profile_phases'])>0,'No CPU/GPU timeline overlap'
        del learner,fresh,batch;gc.collect();torch.cuda.empty_cache()

        # Complete the previously unfinished comparison only. These tensors NEVER train.
        assert digest('ops/work-paused.md')==request['pause_sha256'] and digest('ops/gpu-hold.md')==request['hold_sha256']
        package=torch.load(ORIGINAL/'cpu-inference-input.pt',map_location='cpu',weights_only=True)
        assert package['engineering_only']
        c=package['config'];f=c['features']
        frozen=TaskGraphActor(f['groups'],package['normalization_mean'],package['normalization_variance'],matrix=matrix,
            seed=f['seed'],graph_arithmetic='dense',graph_inputs=f['graph_inputs'],graph_outputs=f['graph_outputs'],
            graph_interface_seed=f['graph_interface_seed'],log_std_bounds=c['log_std_bounds'],initial_log_std=c['initial_log_std'])
        frozen.load_checked(dict(config=c,state_dict=package['state_dict']))
        frozen.eval().requires_grad_(False);pacer.phase='frozen-inference-only'
        with pacer.block(),torch.inference_mode():
            frozen.to('cuda:0');actual=frozen.deterministic(package['raw'].to('cuda:0')).cpu()
        torch.save(dict(actions=actual,torch=str(torch.__version__),engineering_only=True),ROOT/'frozen-gpu-actions.pt')
        native=torch.load(ORIGINAL/'failure-audit/cpu-actions-safe.pt',weights_only=True)
        error=float((actual-native['actions']).abs().max());assert error<=1e-4,error
        report.update(completed=True,frozen_native_action_max_error=error,frozen_inference_frames=4,
            source_sha256=request['source_sha256'],evidence_sha256=request['evidence_sha256'],
            torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            interpretation='Diagnostic only. Profiler overhead present. Original pacing failure remains; no production or failed-tensor training.')
    except BaseException as exc:
        report['error']=repr(exc);write_json(ROOT/'failure.json',dict(error=repr(exc),automatic_retry=False))
        raise
    finally:
        if pacer is not None:
            report['pacing']=pacer.report();write_json(ROOT/'pacing-events.json',dict(events=pacer.events,blocks=pacer.timings))
        report['elapsed_seconds']=time.monotonic()-started;write_json(ROOT/'report.json',report)
        print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','evidence_sha256')}),flush=True)


if __name__=='__main__':main()
