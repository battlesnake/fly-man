"""New distribution heads on the already qualified actual graph; CPU only."""
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy import sparse
import torch

from human_fly.connectome import PROCESSED
from human_fly.sequence_bank import digest, write_json
from human_fly.task_graph_actor import TaskGraphActor
from scripts.search_balance_primitives import PINS, PAUSE_SHA

ROOT=Path('artifacts/verification/task-graph-interface-20261107')
PREPARED=Path('artifacts/repertoire/common-students-20261106/prepared')
SOURCES=['human_fly/task_graph_actor.py','human_fly/common_students.py','human_fly/graph_policy.py',
         'scripts/qualify_task_graph_actor.py','tests/test_task_graph_actor.py','ops/task-graph-interface-20261107.md']


def main():
    started=time.monotonic();ROOT.mkdir(parents=True,exist_ok=False)
    result=dict(passed=False,physical_decisions=0,teacher_queries=0,optimizer_updates=0,
                production_checkpoint_written=False)
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        torch.set_num_threads(1)
        assert digest('ops/work-paused.md') == PAUSE_SHA
        result['source_sha256']={p:digest(p) for p in SOURCES}
        result['pins']=PINS
        for p,h in PINS.items():assert digest(p)==h,p
        prepared=json.loads((PREPARED/'report.json').read_text());assert prepared['completed']
        assert digest(PREPARED/'normalization.npz')==prepared['normalization_sha256']
        assert digest(PREPARED/'engineering-fixture.npz')==prepared['fixture_sha256']
        with np.load(PREPARED/'normalization.npz',allow_pickle=False) as data:
            mean,variance=data['mean'].copy(),data['variance'].copy()
        with np.load(PREPARED/'engineering-fixture.npz',allow_pickle=False) as data:
            raw=torch.from_numpy(data['raw_x'][0,:4].copy())
        matrix=sparse.load_npz(PROCESSED/'incoming_l2.npz')
        groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        actor=TaskGraphActor(groups,mean,variance,matrix=matrix,seed=71107001)
        result.update(config=actor.config,graph_edges=int(matrix.nnz),physical_inputs=list(raw.shape),
            normalization_sha256=prepared['normalization_sha256'],fixture_sha256=prepared['fixture_sha256'])
        old,_=actor.features.step(raw)
        torch.testing.assert_close(actor.deterministic(raw),old,rtol=0,atol=0)
        rng=torch.Generator().manual_seed(71107002);saved=rng.get_state().clone()
        first=actor.sample(raw,generator=rng)
        rng.set_state(saved);second=actor.sample(raw,generator=rng)
        for key in first:torch.testing.assert_close(first[key],second[key],rtol=0,atol=0)
        for i,members in enumerate(groups):
            torch.testing.assert_close(first['action'][:,members],first['group'][:,i:i+1].expand(-1,len(members)),rtol=0,atol=0)
        (first['group'].square().mean()+.01*first['log_prob'].mean()).backward()
        gradients={name:float(p.grad.abs().sum()) for name,p in actor.named_parameters() if p.grad is not None}
        for name in ('features.core.encoder.weight','features.core.decoder.weight','log_std_head.weight'):
            assert gradients[name]>0,name
        assert all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None)
        for a,b in zip(actor.distribution(raw,silence_graph=True),actor.distribution(raw+1,silence_graph=True)):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        normalized=(raw[:,:2289]-actor.features.mean)/actor.features.scale
        result.update(passed=True,deterministic_exact=True,sampling_rng_restore_exact=True,
            copied_muscle_mapping_exact=True,entropy_dimensions=138,finite_gradients=True,
            gradient_absolute_sums=gradients,normalization_clipped_fraction=float((normalized.abs()>10).float().mean()),
            sampled_saturation_fraction=float((first['group'].abs()>=.999).float().mean()),
            log_probability=first['log_prob'].detach().flatten().tolist(),
            scope='Distribution interface only; no SAC optimizer, GPU qualification or physical skill admission')
        for p,h in result['source_sha256'].items():assert digest(p)==h,p
        for p,h in PINS.items():assert digest(p)==h,p
    except BaseException as exc:
        result['passed']=False;result['error']=repr(exc)
        write_json(ROOT/'failure.json',dict(error=repr(exc),automatic_retry=False))
        raise
    finally:
        result['elapsed_seconds']=time.monotonic()-started
        write_json(ROOT/'report.json',result)
        print(json.dumps(result),flush=True)


if __name__=='__main__':main()
