"""Run one explicitly declared matched fit; no intermediate model selection."""
import argparse
import json
import os
from pathlib import Path
import signal
import time
import traceback

import numpy as np
from scipy import sparse
import torch

from human_fly.common_fit import CommonFit,SequenceWindows
from human_fly.common_students import CommonStudent
from human_fly.connectome import PROCESSED
from human_fly.cuda import configure_allocator
from human_fly.pacing import CudaPacer
from human_fly.sequence_bank import digest,write_json
from scripts.pack_common_student_data import stream_digest

PREP=Path('artifacts/repertoire/common-students-20261106/prepared')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--run',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--seconds',type=float,default=1440.)
    args=parser.parse_args()
    if not 0<args.seconds<=1500:raise ValueError('Bound each fitting segment')
    spec=json.loads(args.spec.read_text());identity=digest(args.spec)
    assert spec['version']=='common-student-campaign-v1' and spec['declared_before_training']
    for path,expected in spec['pause_marker_sha256'].items():
        if digest(path)!=expected:raise RuntimeError('Pause/hold changed while queued; refusing CUDA')
    assert args.run in spec['runs'];run=spec['runs'][args.run]
    assert run['kind'] in ('mlp','gru','graph') and isinstance(run['target_updates'],int) and run['target_updates']>0
    for p,h in spec['source_sha256'].items():assert digest(p)==h,p
    qualification=Path(spec['qualification']);assert digest(qualification)==spec['qualification_sha256']
    qualified=json.loads(qualification.read_text());assert qualified['passed'] and qualified['actual_updates']==36
    for p,h in qualified['source_sha256'].items():assert digest(p)==h,p
    assert torch.__version__=='2.10.0+cu128' and torch.version.cuda=='12.8'
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    assert os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED')=='0','Night-only initial campaign'
    data_root=Path(run['data']);data_report=data_root/'report.json'
    assert digest(data_report)==run['data_report_sha256']
    data=json.loads(data_report.read_text());assert data['completed']
    for p,h in data['files'].items():assert stream_digest(data_root/p)==h,p
    assert digest(PREP/'normalization.npz')==data['normalization_sha256']==qualified['normalization_sha256']
    assert digest(PROCESSED/'incoming_l2.npz')==qualified['graph_sha256']
    if args.resume:
        prior=json.loads((args.resume.parent/'result.json').read_text())
        if (args.resume.parent/'failure.json').exists() or prior['complete'] or prior['reason']!='ordinary-deadline':
            raise ValueError('Only an ordinary incomplete deadline can resume')
        assert prior['spec_sha256']==identity and prior['run']==args.run
        assert digest(args.resume)==prior['checkpoint_sha256']
    args.output.mkdir(parents=True,exist_ok=False)
    report=dict(complete=False,run=args.run,spec=str(args.spec),spec_sha256=identity,kind=run['kind'],seed=run['seed'],
                target_updates=run['target_updates'],physical_decisions=0,reason='initializing')
    learner=None;started=time.monotonic()
    def interrupted(signum,_):raise InterruptedError(f'Training signal {signum}')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    def save():
        pending=args.output/'checkpoint.pending';path=args.output/'checkpoint.pt'
        torch.save(dict(**learner.checkpoint(),campaign_sha256=identity,run=args.run),pending)
        with pending.open('rb') as stream:os.fsync(stream.fileno())
        pending.replace(path)
        return digest(path)
    try:
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        for path,expected in spec['pause_marker_sha256'].items():
            if digest(path)!=expected:raise RuntimeError('Pause/hold changed before CUDA initialization')
        pacer=CudaPacer(torch,'cuda:0');report['allocator']=configure_allocator(torch,3_000_000_000)
        torch.manual_seed(run['seed'])
        raw=np.load(data_root/'raw_x.npy',mmap_mode='r');targets=np.load(data_root/'teacher_group.npy',mmap_mode='r')
        episodes=[(raw[r['offset']:r['offset']+r['rows']],targets[r['offset']:r['offset']+r['rows']])
                  for r in data['source_episodes']]
        bank=SequenceWindows(episodes,run['data_report_sha256'])
        groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        with np.load(PREP/'normalization.npz') as norm:
            actor=CommonStudent(run['kind'],groups,norm['mean'],norm['variance'],seed=run['seed'],
                matrix=sparse.load_npz(PROCESSED/'incoming_l2.npz') if run['kind']=='graph' else None,
                graph_arithmetic='dense' if run['kind']=='graph' else 'sparse')
        learner=CommonFit(actor,bank,device='cuda:0',pacer=pacer)
        if args.resume:
            saved=torch.load(args.resume,weights_only=True)
            assert saved['campaign_sha256']==identity and saved['run']==args.run
            learner.restore(saved)
        report['initial_updates']=learner.updates
        assert learner.updates<run['target_updates']
        deadline=min(started+args.seconds,time.monotonic()+max(0.,float(os.environ['HUMAN_FLY_JOB_DEADLINE_EPOCH'])-time.time()-15))
        last=None
        with (args.output/'metrics.jsonl').open('x') as log:
            while learner.updates<run['target_updates'] and time.monotonic()<deadline:
                last=learner.update()
                if learner.updates%128==0 or learner.updates==run['target_updates']:
                    row={k:v for k,v in last.items() if k!='selections'};row['elapsed_seconds']=time.monotonic()-started
                    log.write(json.dumps(row)+'\n');log.flush();print(json.dumps(row),flush=True)
                if learner.updates%256==0:save()
        checkpoint_sha=save();torch.cuda.synchronize()
        report.update(complete=learner.updates==run['target_updates'],updates=learner.updates,
            target_frames=learner.target_frames,checkpoint_sha256=checkpoint_sha,
            reason='fixed-endpoint' if learner.updates==run['target_updates'] else 'ordinary-deadline',
            elapsed_seconds=time.monotonic()-started,pacing=pacer.report(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
        write_json(args.output/'result.json',report)
    except BaseException as exc:
        report.update(reason='failed-or-signalled',error=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-started)
        # Preserve the last periodic snapshot; never create a fictitious deadline.
        write_json(args.output/'failure.json',report);raise


if __name__=='__main__':main()
