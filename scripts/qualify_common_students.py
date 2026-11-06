"""One shared actual GPU/output/gradient/optimizer check; all weights discarded."""
import argparse
import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback

import numpy as np
from scipy import sparse
import torch

from human_fly.common_fit import CommonFit, SequenceWindows
from human_fly.common_students import CommonStudent,tensor_differences
from human_fly.connectome import PROCESSED
from human_fly.cuda import configure_allocator
from human_fly.pacing import CudaPacer
from human_fly.sequence_bank import digest,write_json

PREP=Path('artifacts/repertoire/common-students-20261106/prepared')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('artifacts/verification/common-students-cuda-20261106'))
    args=parser.parse_args();root=args.output;root.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();report=dict(passed=False,production_weights=False,actual_updates=0,models={},phase='start')
    def phase(value):
        report['phase']=value;write_json(root/'progress.json',report)
    def interrupted(signum,_):raise InterruptedError(f'Qualification signal {signum}')
    signal.signal(signal.SIGTERM,interrupted)
    try:
        assert torch.__version__=='2.10.0+cu128' and torch.version.cuda=='12.8'
        assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
        assert os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED')=='0','This initial qualification is night-only'
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        pacer=CudaPacer(torch,'cuda:0');report['allocator']=configure_allocator(torch,3_000_000_000)
        torch.manual_seed(61106099)
        prepared=json.loads((PREP/'report.json').read_text());assert prepared['completed']
        for file,key in [('normalization.npz','normalization_sha256'),('engineering-fixture.npz','fixture_sha256')]:
            assert digest(PREP/file)==prepared[key]
        with np.load(PREP/'normalization.npz') as a:mean,var=a['mean'].copy(),a['variance'].copy()
        with np.load(PREP/'engineering-fixture.npz') as a:
            episodes=[(x.copy(),y.copy()) for x,y in zip(a['raw_x'],a['teacher_group'])]
        bank=SequenceWindows(episodes,prepared['fixture_sha256'])
        groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        phase('loading-fixed-graph');matrix=sparse.load_npz(PROCESSED/'incoming_l2.npz')
        raw=torch.from_numpy(np.stack([x[:16] for x,_ in episodes[:2]]))
        def model(kind,arithmetic='sparse'):
            return CommonStudent(kind,groups,mean,var,seed=61106101,matrix=matrix if kind=='graph' else None,
                                 graph_arithmetic=arithmetic)
        def differences(expected,actual,label):
            delta=tensor_differences(expected,actual)
            if delta:
                write_json(root/(label+'-differences.json'),delta)
                raise AssertionError(f'{label}: {len(delta)} exact mismatches; first {delta[0]}')
        for kind in ('mlp','gru','graph'):
            phase(kind+'-parity')
            record={};report['models'][kind]=record
            cpu=model(kind);dense=model(kind,'dense' if kind=='graph' else 'sparse')
            differences(cpu.state_dict(),dense.state_dict(),kind+'-initial-parameters')
            with torch.no_grad():expected,_=cpu.sequence(raw);actual,_=dense.sequence(raw)
            record['cpu_sparse_dense_max_error']=float((expected-actual).abs().max())
            assert record['cpu_sparse_dense_max_error']<=2e-6
            # A common scalar objective checks parameter gradients through the real graph.
            y,_=cpu.sequence(raw);y.square().mean().backward()
            z,_=dense.sequence(raw);z.square().mean().backward()
            record['cpu_gradient_max_error']=0.
            for (name,p),(_,q) in zip(cpu.named_parameters(),dense.named_parameters()):
                torch.testing.assert_close(p.grad,q.grad,rtol=1e-3,atol=2e-5,msg=name)
                record['cpu_gradient_max_error']=max(record['cpu_gradient_max_error'],float((p.grad-q.grad).abs().max()))
            dense.zero_grad(set_to_none=True);dense.to('cuda:0')
            z,_=dense.sequence(raw.cuda());z.square().mean().backward()
            record['cuda_output_max_error']=float((expected-z.detach().cpu()).abs().max())
            assert record['cuda_output_max_error']<=1e-4
            record['cuda_gradient_max_error']=0.
            for (name,p),(_,q) in zip(cpu.named_parameters(),dense.named_parameters()):
                torch.testing.assert_close(p.grad,q.grad.cpu(),rtol=1e-3,atol=2e-5,msg=name)
                record['cuda_gradient_max_error']=max(record['cuda_gradient_max_error'],float((p.grad-q.grad.cpu()).abs().max()))
            record['total_parameters']=sum(p.numel() for p in dense.parameters())
            record['effective_parameters']=record['total_parameters']
            if kind=='graph':
                nodes=torch.unique(torch.cat([getattr(dense.core,f'nodes_{i}') for i in range(dense.core.rounds)]))
                record['effective_parameters']-=2*(dense.core.neurons-len(nodes))
                record['compiled_shapes']=dense.core.compiled_shapes
            del cpu,expected,actual,y,z;gc.collect();dense.zero_grad(set_to_none=True)
            phase(kind+'-optimizer')
            learner=CommonFit(dense,bank,device='cuda:0',pacer=pacer)
            def update(fit):
                result=fit.update();report['actual_updates']+=1;phase(kind+'-optimizer');return result
            torch.cuda.synchronize();begin=time.monotonic();history=[]
            for _ in range(4):history.append(update(learner))
            split=learner.checkpoint();torch.save(split,root/(kind+'-engineering-4.pt'))
            for _ in range(4):history.append(update(learner))
            expected=learner.checkpoint();torch.cuda.synchronize()
            record['eight_updates_seconds']=time.monotonic()-begin
            record['target_frames_at_eight']=learner.target_frames
            del learner,dense;gc.collect();torch.cuda.empty_cache()
            restored=CommonFit(model(kind,'dense' if kind=='graph' else 'sparse'),bank,device='cuda:0',pacer=pacer)
            restored.restore(torch.load(root/(kind+'-engineering-4.pt'),weights_only=True))
            differences(split,restored.checkpoint(),kind+'-immediate-restore')
            for i in range(4):
                got=update(restored);assert got==history[4+i],(kind,i,got,history[4+i])
            differences(expected,restored.checkpoint(),kind+'-continued-restore')
            record['exact_optimizer_rng_resume']=True
            saved=root/(kind+'-engineering-8.pt');torch.save(restored.checkpoint(),saved)
            # Exercise the pinned CPU-only evaluator wheel, not just CPU in the CUDA wheel.
            phase(kind+'-native-wheel')
            output=root/(kind+'-cpu-actions.pt')
            subprocess.run(['.venv/bin/python','-m','scripts.common_student_cpu_actions',
                '--checkpoint',str(saved),'--fixture',str(PREP/'engineering-fixture.npz'),
                '--normalization',str(PREP/'normalization.npz'),'--output',str(output)],check=True,timeout=90,
                env={**os.environ,'CUDA_VISIBLE_DEVICES':'','HUMAN_FLY_DEVICE':'cpu'})
            native=torch.load(output,weights_only=True)
            with torch.inference_mode():actual,hidden=restored.actor.sequence(raw.cuda())
            record['trained_native_action_max_error']=float((actual.cpu()-native['actions']).abs().max())
            assert record['trained_native_action_max_error']<=1e-4
            if hidden is not None:
                record['trained_native_hidden_max_error']=float((hidden.cpu()-native['state']).abs().max())
                assert record['trained_native_hidden_max_error']<=1e-4
            # Fixed-normalization mismatch must fail before altering any actor state.
            changed=restored.checkpoint();changed['state_dict']['mean'][0]+=1
            try:restored.restore(changed)
            except ValueError as exc:assert 'fixed actor buffer' in str(exc)
            else:raise AssertionError('Changed normalization was accepted')
            record['fixed_buffer_refusal']=True
            del restored,expected,split,actual,hidden,changed,native;gc.collect();torch.cuda.empty_cache()
        assert report['actual_updates']==36
        report.update(passed=True,phase='complete',pacing=pacer.report(),
            torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            torch=torch.__version__,cuda=torch.version.cuda,physical_decisions=0,
            normalization_sha256=prepared['normalization_sha256'],fixture_sha256=prepared['fixture_sha256'],
            graph_sha256=digest(PROCESSED/'incoming_l2.npz'),
            source_sha256={p:digest(Path(p)) for p in ['human_fly/common_students.py','human_fly/common_fit.py',
                'scripts/qualify_common_students.py','scripts/common_student_cpu_actions.py','human_fly/graph_policy.py',
                'human_fly/cuda.py','human_fly/pacing.py','human_fly/runtime.py','tests/test_common_fit.py']})
    except BaseException as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc());raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started;write_json(root/'report.json',report)


if __name__=='__main__':main()
