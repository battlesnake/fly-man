"""Actual paced CUDA numerical/restoration check; every tensor is engineering only."""
from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import numpy as np
from scipy import sparse
import torch

from human_fly.common_students import tensor_differences
from human_fly.connectome import PROCESSED
from human_fly.cuda import configure_allocator
from human_fly.pacing import CudaPacer
from human_fly.sequence_bank import digest,write_json
from human_fly.task_graph_actor import TaskGraphActor
from human_fly.task_sac_pacing import PacedTaskSAC
from scripts.search_balance_primitives import PINS
from scripts.task_sac_gpu_runtime import ROOT as ROUTING,SOURCES

ROOT=Path('artifacts/verification/task-sac-cuda-20261107')
RECORDER=Path('artifacts/verification/native-task-recorder-20261107')
PREPARED=Path('artifacts/repertoire/common-students-20261106/prepared')


def cpu_copy(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_copy(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_copy(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_copy(v) for v in value)
    return value


class ObservedPacer(CudaPacer):
    def __init__(self):
        self.events=[];self.timings=[];self.phase='setup'
        def sync():
            torch.cuda.synchronize(0)
            assert torch.cuda.current_stream(0).query()
            self.events.append(dict(event='synchronized',phase=self.phase,drained=True))
        def sleep(seconds):
            assert self.events[-1]['event']=='synchronized' and torch.cuda.current_stream(0).query()
            before=time.perf_counter();time.sleep(seconds)
            self.events.append(dict(event='pause',phase=self.phase,seconds=time.perf_counter()-before))
        super().__init__(torch,'cuda:0',synchronize=sync,sleep=sleep)

    @contextmanager
    def block(self):
        before=self.total_work
        try:
            with super().block():yield
        finally:
            self.timings.append(dict(phase=self.phase,work_seconds=self.total_work-before))


def main():
    started=time.monotonic();ROOT.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,numerical_passed=False,pacing_qualified=False,actual_updates=0,
                physical_decisions=0,production_weights=False)
    pacer=None
    def interrupted(signum,frame):raise RuntimeError(f'Signalled engineering check {signum}; never resume')
    signal.signal(signal.SIGTERM,interrupted)
    try:
        assert torch.__version__=='2.10.0+cu128' and torch.version.cuda=='12.8'
        assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
        assert os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED')=='1'
        routing=json.loads((ROUTING/'report.json').read_text());assert routing['passed']
        for p,h in routing['source_sha256'].items():assert digest(p)==h,p
        assert digest('ops/work-paused.md')==routing['pause_sha256'] and digest('ops/gpu-hold.md')==routing['hold_sha256']
        for p,h in PINS.items():assert digest(p)==h,p
        report['source_sha256']=routing['source_sha256'];report['pins']=PINS
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        pacer=ObservedPacer();assert pacer.enabled
        report['allocator']=configure_allocator(torch,3_000_000_000)
        prepared=json.loads((PREPARED/'report.json').read_text())
        assert digest(PREPARED/'normalization.npz')==prepared['normalization_sha256']
        with np.load(PREPARED/'normalization.npz') as a:mean,variance=a['mean'].copy(),a['variance'].copy()
        groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        graph=PROCESSED/'incoming_l2.npz'
        old=json.loads(Path('artifacts/verification/common-students-cuda-20261106/report.json').read_text())
        assert digest(graph)==old['graph_sha256'];matrix=sparse.load_npz(graph)
        prior=json.loads((RECORDER/'report.json').read_text());assert prior['passed']
        arrays={k:[] for k in ('observation','next_observation','executed_group','reward','terminated')}
        report['data_sha256']={}
        for folder in ('case-26-271','case-27-283','physical-terminal'):
            path=RECORDER/folder/'transitions.npz'
            assert digest(path)==prior['artifacts_sha256'][f'{folder}/transitions.npz']
            report['data_sha256'][str(path)]=digest(path)
            with np.load(path,allow_pickle=False) as a:
                for key in arrays:arrays[key].append(a[key].copy())
        data={k:torch.from_numpy(np.concatenate(v)).to(dtype=torch.bool if k=='terminated' else torch.float32) for k,v in arrays.items()}
        data['reward']=data['reward'][:,None];data['terminated']=data['terminated'][:,None]
        assert len(data['reward'])==52
        raw=data['observation'][:4]
        def actor(arithmetic):
            return TaskGraphActor(groups,mean,variance,matrix=matrix,seed=71107021,graph_arithmetic=arithmetic)
        cpu=actor('sparse');gpu=actor('dense')
        assert not tensor_differences(cpu.state_dict(),gpu.state_dict())
        expected=cpu.distribution(raw)
        sum(t.square().mean() for t in expected).backward()
        with pacer.block():
            gpu.to('cuda:0');actual=gpu.distribution(raw.to('cuda:0'))
            sum(t.square().mean() for t in actual).backward()
        error=max(float((a.detach().cpu()-b.detach()).abs().max()) for a,b in zip(actual,expected))
        assert error<=1e-4,error
        gradient_error=0.
        for (name,p),(_,q) in zip(cpu.named_parameters(),gpu.named_parameters()):
            torch.testing.assert_close(p.grad,q.grad.cpu(),rtol=1e-3,atol=2e-5,msg=name)
            gradient_error=max(gradient_error,float((p.grad-q.grad.cpu()).abs().max()))
        report.update(initial_output_max_error=error,initial_gradient_max_error=gradient_error)
        del cpu,expected,actual;gpu.zero_grad(set_to_none=True);gc.collect()
        with pacer.block():
            learner=PacedTaskSAC(gpu,seed=71107022,gamma=.999,initial_alpha=.001,pacer=pacer)
        report['config']=learner.config
        sampler=torch.Generator().manual_seed(71107023)
        global_cuda=torch.cuda.get_rng_state(0).clone();history=[];indices=[]
        def update(model,index):
            assert digest('ops/work-paused.md')==routing['pause_sha256'] and digest('ops/gpu-hold.md')==routing['hold_sha256']
            assert time.time()<float(os.environ['HUMAN_FLY_JOB_DEADLINE_EPOCH'])-20
            selected=torch.randint(52,(16,),generator=sampler)
            pacer.phase='transfer'
            with pacer.block():batch={k:v[selected].to('cuda:0') for k,v in data.items()}
            pacer.phase=f'update-{index}'
            row=model.update(batch);report['actual_updates']+=1
            write_json(ROOT/'progress.json',dict(actual_updates=report['actual_updates'],last=row))
            return selected,row
        for i in range(8):
            selected,row=update(learner,i+1);indices.append(selected);history.append(row)
            if i==3:
                pacer.phase='checkpoint'
                with pacer.block():saved=cpu_copy(learner.snapshot())
                torch.save(dict(engineering_only=True,learner=saved,minibatch_rng=sampler.get_state()),ROOT/'engineering-four.pt')
        pacer.phase='checkpoint'
        with pacer.block():final=cpu_copy(learner.snapshot())
        final_rng=sampler.get_state().clone()
        del learner,gpu;gc.collect();torch.cuda.empty_cache()
        fresh=actor('dense')
        pacer.phase='restore'
        with pacer.block():
            fresh.to('cuda:0');restored=PacedTaskSAC(fresh,seed=71107022,gamma=.999,initial_alpha=.001,pacer=pacer)
            saved=torch.load(ROOT/'engineering-four.pt',map_location='cpu',weights_only=True)
            restored.restore(saved['learner'])
        sampler.set_state(saved['minibatch_rng'])
        for i in range(4,8):
            selected,row=update(restored,i+1)
            torch.testing.assert_close(selected,indices[i],rtol=0,atol=0)
            assert row==history[i],dict(update=i+1,expected=history[i],actual=row)
        pacer.phase='compare'
        with pacer.block():snapshot=cpu_copy(restored.snapshot())
        differences=tensor_differences(final,snapshot);report['differences']=differences
        assert not differences,json.dumps(differences[:8])
        torch.testing.assert_close(final_rng,sampler.get_state(),rtol=0,atol=0)
        torch.testing.assert_close(global_cuda,torch.cuda.get_rng_state(0),rtol=0,atol=0)
        pacer.phase='native-inference-transfer'
        with pacer.block():
            package=dict(engineering_only=True,config=restored.actor.config,state_dict=cpu_copy(restored.actor.state_dict()),
                normalization_mean=torch.from_numpy(mean),normalization_variance=torch.from_numpy(variance),raw=raw)
            actions=restored.actor.deterministic(raw.to('cuda:0')).detach().cpu()
        torch.save(package,ROOT/'cpu-inference-input.pt')
        subprocess.run(['.venv/bin/python','-m','scripts.task_sac_cpu_actions'],check=True,timeout=60,
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'','HUMAN_FLY_DEVICE':'cpu'})
        native=torch.load(ROOT/'cpu-actions.pt',weights_only=True)
        error=float((actions-native['actions']).abs().max());assert error<=1e-4,error
        report.update(numerical_passed=True,exact_optimizer_rng_restore=True,native_action_max_error=error,metrics=history,
                      torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),torch_peak_reserved_bytes=torch.cuda.max_memory_reserved())
        update_blocks=[x['work_seconds'] for x in pacer.timings if x['phase'].startswith('update-')]
        pauses=[x['seconds'] for x in pacer.events if x['event']=='pause']
        report['maximum_update_phase_seconds']=max(update_blocks)
        report['pacing_qualified']=bool(len(update_blocks)==60 and pauses and min(pauses)>=.010 and max(update_blocks)<=.020
            and pacer.work_seconds==.005 and pacer.pause_seconds==.010)
        report['passed']=report['numerical_passed'] and report['pacing_qualified']
        for p,h in report['source_sha256'].items():assert digest(p)==h,p
        for p,h in PINS.items():assert digest(p)==h,p
        if not report['pacing_qualified']:raise RuntimeError('Actual update pacing exceeded declared bound; no production admission')
    except BaseException as exc:
        report['passed']=False;report['error']=repr(exc)
        write_json(ROOT/'failure.json',dict(error=repr(exc),automatic_resume=False))
        raise
    finally:
        if pacer is not None:
            report['pacing']=pacer.report()
            write_json(ROOT/'pacing-events.json',dict(events=pacer.events,blocks=pacer.timings))
        report['elapsed_seconds']=time.monotonic()-started
        write_json(ROOT/'report.json',report)
        print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','config')}),flush=True)


if __name__=='__main__':main()
