"""Actual CPU original/mixed optimizer continuation; all weights discarded."""
import json
import hashlib
from pathlib import Path
import time

import torch

from human_fly.intrinsic_graph_fit import IntrinsicGraphFit,QUAL,DATA,data
from human_fly.imitation import checkpoint_policy
from human_fly.stage0 import sha256
from scripts.qualify_feedback_fit import equal
from scripts.train_cpu_coverage_fit import qualification as verify_base


def buffer_digests(actor):
    result={}
    for name,tensor in actor.named_buffers():
        parts=(tensor.crow_indices(),tensor.col_indices(),tensor.values()) if tensor.layout==torch.sparse_csr else (tensor,)
        result[name]=hashlib.sha256(b''.join(t.detach().cpu().contiguous().numpy().tobytes() for t in parts)).hexdigest()
    return result


def main():
    torch.set_num_threads(1);base=verify_base();bank,coverage,digest,_=data()
    QUAL.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(passed=False,production_weights=False,physical_decisions=0,actual_updates=0)
    def update(learner):
        row=learner.update();report['actual_updates']+=1;return row
    try:
        learner=IntrinsicGraphFit(bank,coverage,digest);fresh=learner.checkpoint()
        buffers=buffer_digests(learner.actor)
        for _ in range(8):update(learner)
        split=learner.checkpoint();torch.save(split,QUAL/'engineering-8.pt')
        for _ in range(8):update(learner)
        expected=learner.checkpoint();restored=IntrinsicGraphFit(bank,coverage,digest)
        restored.restore(torch.load(QUAL/'engineering-8.pt',weights_only=True));equal(split,restored.checkpoint())
        for _ in range(8):update(restored)
        equal(expected,restored.checkpoint())
        assert buffer_digests(learner.actor)==buffers
        assert buffer_digests(restored.actor)==buffers
        boundary=learner.checkpoint();boundary['supervised_updates']=2048;learner.restore(boundary)
        for _ in range(8):row=update(learner);assert row['coverage_rows']==64
        mixed=learner.checkpoint();torch.save(mixed,QUAL/'engineering-2056.pt')
        for _ in range(8):update(learner)
        expected=learner.checkpoint();restored.restore(torch.load(QUAL/'engineering-2056.pt',weights_only=True))
        equal(mixed,restored.checkpoint())
        for _ in range(8):update(restored)
        equal(expected,restored.checkpoint())
        for k,v in expected['state_dict'].items():
            if not k.startswith(('encoder.','decoder.')) and k not in ('raw_gain','bias'):assert torch.equal(v,fresh['state_dict'][k])
        changed={k:int((expected['state_dict'][k]!=fresh['state_dict'][k]).sum()) for k in ('raw_gain','bias')}
        assert all(changed.values()),'Both intrinsic tensors must actually learn'
        gain=torch.nn.functional.softplus(expected['state_dict']['raw_gain'])+.1
        assert torch.isfinite(gain).all() and (gain>.1).all()
        wrong=dict(mixed,fit_device='cuda:0')
        try:restored.restore(wrong)
        except ValueError:pass
        else:raise AssertionError('Changed fit device accepted')
        actor=checkpoint_policy(expected,backend='compiled').eval()
        with torch.inference_mode():equal(actor(bank[0][:16]),learner.actor(bank[0][:16]))
        for bad in (dict(mixed,trainable_rule='encoder-decoder-only'),dict(mixed,algorithm='wrong')):
            try:restored.restore(bad)
            except ValueError:pass
            else:raise AssertionError('Changed intrinsic method accepted')
        with torch.inference_mode():
            x=bank[0][:8]; normal=actor(x); silent=actor(x,silence_readout=True)
            assert float((normal-silent).abs().max())>1e-4
            assert torch.equal(silent,silent[:1].expand_as(silent))
            full=checkpoint_policy(expected,backend='full').eval()
            full_action=full(x)
            torch.testing.assert_close(full_action,normal,rtol=2e-5,atol=2e-6)
            parity=float((full_action-normal).abs().max())
        del full
        assert report['actual_updates']==48
        sources=['human_fly/intrinsic_graph_fit.py','scripts/train_intrinsic_graph_fit.py',
                 'scripts/review_intrinsic_graph_fit.py','scripts/check_intrinsic_graph_launcher.py',__file__]
        report.update(passed=True,original_resume_exact=True,mixed_resume_exact=True,native_actor_parity_exact=True,
                      synthetic_counter_scope='Mixed counter at2048 after16 actual updates; engineering only.',
                      torch_version=torch.__version__,base_qualification_sha256=base,
                      intrinsic_changed_neurons=changed,full_compiled_max_error=parity,
                      fixed_buffer_sha256=buffers,
                      graph_silence_max_action_change=float((normal-silent).abs().max()),
                      trainable_parameters=sum(p.numel() for p in learner.actor.parameters() if p.requires_grad),
                      data_report_sha256=digest,data_sha256=sha256(DATA/'admitted.npz'),
                      source_sha256={p:sha256(Path(p)) for p in sources},elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:report['error']=repr(exc);raise
    finally:(QUAL/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
