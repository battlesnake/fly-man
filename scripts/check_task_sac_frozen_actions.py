"""Only the four unfinished GPU predictions; no learner or optimizer constructed."""
import json
import os
from pathlib import Path
import time
import torch
from scipy import sparse
from human_fly.connectome import PROCESSED
from human_fly.cuda import configure_allocator
from human_fly.sequence_bank import digest,write_json
from human_fly.task_graph_actor import TaskGraphActor
from scripts.qualify_task_sac_cuda import ObservedPacer
from scripts.task_sac_frozen_runtime import REQUEST

ROOT=Path('artifacts/verification/task-sac-cuda-20261107/frozen-inference-repair')


def main():
    started=time.monotonic();ROOT.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,inference_frames=0,optimizer_updates=0,physical_decisions=0,production_weights=False)
    pacer=None
    try:
        request=json.loads(REQUEST.read_text())
        for p,h in {**request['source_sha256'],**request['evidence_sha256']}.items():assert digest(p)==h,p
        assert os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED')=='1' and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        pacer=ObservedPacer();report['allocator']=configure_allocator(torch,3_000_000_000)
        original=ROOT.parent
        package=torch.load(original/'cpu-inference-input.pt',map_location='cpu',weights_only=True);assert package['engineering_only']
        c=package['config'];f=c['features']
        actor=TaskGraphActor(f['groups'],package['normalization_mean'],package['normalization_variance'],
            matrix=sparse.load_npz(PROCESSED/'incoming_l2.npz'),seed=f['seed'],graph_arithmetic='dense',
            graph_inputs=f['graph_inputs'],graph_outputs=f['graph_outputs'],graph_interface_seed=f['graph_interface_seed'],
            log_std_bounds=c['log_std_bounds'],initial_log_std=c['initial_log_std'])
        actor.load_checked(dict(config=c,state_dict=package['state_dict']));actor.eval().requires_grad_(False)
        with pacer.block():actor.to('cuda:0');raw=package['raw'].to('cuda:0')
        assert digest('ops/work-paused.md')==request['pause_sha256'] and digest('ops/gpu-hold.md')==request['hold_sha256']
        with pacer.block(),torch.inference_mode():actual=actor.deterministic(raw).cpu()
        report['inference_frames']=len(actual)
        torch.save(dict(actions=actual,torch=str(torch.__version__),engineering_only=True),ROOT/'gpu-actions.pt')
        expected=torch.load(original/'failure-audit/cpu-actions-safe.pt',map_location='cpu',weights_only=True)
        error=float((actual-expected['actions']).abs().max());assert error<=1e-4,error
        report.update(passed=True,maximum_action_error=error,source_sha256=request['source_sha256'],evidence_sha256=request['evidence_sha256'],
            gpu_actions_sha256=digest(ROOT/'gpu-actions.pt'),scope='Completes frozen action parity only; original failures and production exclusion remain.')
    except BaseException as exc:
        report['error']=repr(exc);write_json(ROOT/'failure.json',dict(error=repr(exc)));raise
    finally:
        if pacer is not None:report['pacing']=pacer.report()
        report['elapsed_seconds']=time.monotonic()-started;write_json(ROOT/'report.json',report)
        print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','evidence_sha256')}),flush=True)


if __name__=='__main__':main()
