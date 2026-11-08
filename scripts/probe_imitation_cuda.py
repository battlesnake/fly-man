"""Single discarded MLP pacing probe; never restores production or probe weights."""
import json
import os
import signal
from pathlib import Path
import time
import traceback
import numpy as np
import torch
from human_fly.common_data_packing import digest
from human_fly.common_fit import CommonFit, SequenceWindows
from human_fly.common_students import CommonStudent
from human_fly.cuda import configure_allocator
from human_fly.pacing import CudaPacer
from human_fly.imitation_baseline import SPLIT, evaluate

CPU = Path('artifacts/verification/imitation-baseline-cpu-20261108')
OUT = Path('artifacts/verification/imitation-baseline-cuda-20261108')


class ObservedPacer(CudaPacer):
    def __init__(self):
        self.drained_pauses = 0
        def synchronize():
            torch.cuda.synchronize(0)
            if not torch.cuda.current_stream(0).query():
                raise RuntimeError('CUDA stream did not drain')
        def sleep(seconds):
            if not torch.cuda.current_stream(0).query():
                raise RuntimeError('Pause attempted with queued CUDA work')
            self.drained_pauses += 1
            time.sleep(seconds)
        super().__init__(torch,'cuda:0',synchronize=synchronize,sleep=sleep)


def main():
    if os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED') != '1':
        raise ValueError('Supervised synchronized daytime pacing required')
    cpu = json.loads((CPU/'report.json').read_text())
    verified = json.loads((CPU/'verified.json').read_text())
    if not cpu['passed'] or not verified['passed'] or digest(CPU/'report.json') != verified['report_sha256']:
        raise ValueError('CPU integration not verified')
    if digest(CPU/'training-fixture.npz') != cpu['training_fixture_sha256']:
        raise ValueError('Changed training fixture')
    split = json.loads((SPLIT/'report.json').read_text())
    if digest(SPLIT/'report.json') != cpu['split_sha256'] or digest(SPLIT/'normalization.npz') != split['normalization_sha256']:
        raise ValueError('Changed training-only normalization')
    OUT.mkdir(parents=True,exist_ok=False)
    report = dict(passed=False, engineering_only=True, actual_updates=0, physics_decisions=0, teacher_queries=0)
    started = time.monotonic()
    def interrupted(signum, _):
        raise InterruptedError(f'Engineering probe signalled: {signum}; never resume')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        if torch.__version__ != '2.10.0+cu128' or os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
            raise ValueError('Require pinned CUDA environment and deterministic workspace')
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        with np.load(CPU/'training-fixture.npz') as f:
            raw, target = f['raw_x'].copy(), f['teacher_group'].copy()
        bank = SequenceWindows(list(zip(raw,target)),cpu['training_fixture_sha256'],context=0,targets=32)
        with np.load(SPLIT/'normalization.npz') as norm:
            groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
            actor = CommonStudent('mlp',groups,norm['mean'],norm['variance'],seed=81108002)
        pacer = ObservedPacer()
        report['allocator'] = configure_allocator(torch,1_000_000_000)
        with pacer.block():
            learner = CommonFit(actor,bank,device='cuda:0',batch_size=4,pacer=pacer)
        report['setup_pacing'] = pacer.report()
        # Cold first update is measured and included in admission, never hidden.
        pacer = ObservedPacer(); learner.pacer=pacer
        spans=[]
        for index in range(64):
            previous=pacer.total_work
            learner.update()
            spans.append(pacer.total_work-previous)
            report['actual_updates']=index+1
            if spans[-1] > .020:
                raise ValueError('An indivisible update exceeded 20ms; stop rather than extend a daytime burst')
        report['update_pacing'] = pacer.report()
        report['update_verified_drained_pauses'] = pacer.drained_pauses
        report['update_block_ms'] = dict(cold=spans[0]*1000,maximum=max(spans)*1000,p95=float(np.percentile(spans,95))*1000)
        pacer = ObservedPacer()
        rows = [dict(offset=i*250,rows=250,source_sha256=str(i),stratum='engineering') for i in range(2)]
        report['diagnostic'] = evaluate(actor,raw.reshape(-1,2304),target.reshape(-1,138),rows,chunk=32,pacer=pacer)
        report['evaluation_pacing'] = pacer.report()
        report['evaluation_verified_drained_pauses'] = pacer.drained_pauses
        report['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
        report['peak_reserved_bytes']=torch.cuda.max_memory_reserved()
        for key in ('update_pacing','evaluation_pacing'):
            p=report[key]
            if not p['enabled'] or p['max_block_seconds']>.005 or not p['yields'] or p['minimum_measured_pause_seconds']<.010:
                raise ValueError('Cold-inclusive 5ms work / 10ms synchronized pause gate failed: '+key)
        report['passed']=True
    except BaseException as e:
        report.update(error=repr(e),traceback=traceback.format_exc()); raise
    finally:
        if 'pacer' in locals(): report['last_phase_pacing']=pacer.report()
        report['elapsed_seconds']=time.monotonic()-started
        (OUT/('report.json' if report['passed'] else 'failure.json')).write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)


if __name__=='__main__':main()
