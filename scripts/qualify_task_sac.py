"""Twelve CPU engineering updates, exact disk optimizer/RNG continuation."""
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy import sparse
import torch

from human_fly.common_students import tensor_differences
from human_fly.connectome import PROCESSED
from human_fly.sequence_bank import digest,write_json
from human_fly.task_graph_actor import TaskGraphActor
from human_fly.task_sac import TaskSAC
from scripts.search_balance_primitives import PINS,PAUSE_SHA

ROOT=Path('artifacts/verification/task-sac-engineering-20261107')
RECORDER=Path('artifacts/verification/native-task-recorder-20261107')
PREPARED=Path('artifacts/repertoire/common-students-20261106/prepared')
SOURCES=['human_fly/task_sac.py','human_fly/task_graph_actor.py','human_fly/common_students.py',
    'human_fly/graph_policy.py','scripts/qualify_task_sac.py','tests/test_task_sac.py',
    'tests/test_task_graph_actor.py','ops/task-sac-engineering-20261107.md']


def main():
    started=time.monotonic();ROOT.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,actual_engineering_updates=0,physical_decisions=0,teacher_queries=0,
        production_weights=False,production_replay_rows=0,metrics=[],resume_metrics=[])
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
        torch.set_num_threads(1)
        assert digest('ops/work-paused.md')==PAUSE_SHA
        report['source_sha256']={p:digest(p) for p in SOURCES};report['pins']=PINS
        for p,h in PINS.items():assert digest(p)==h,p
        prior=json.loads((RECORDER/'report.json').read_text());verified=json.loads((RECORDER/'verified.json').read_text())
        assert prior['passed'] and verified['passed'] and digest(RECORDER/'report.json')==verified['report_sha256']
        data={k:[] for k in ('observation','next_observation','executed_group','reward','terminated')}
        report['engineering_transition_sources']={}
        for folder in ('case-26-271','case-27-283','physical-terminal'):
            path=RECORDER/folder/'transitions.npz'
            assert digest(path)==prior['artifacts_sha256'][f'{folder}/transitions.npz']
            with np.load(path,allow_pickle=False) as a:
                assert np.all(a['bootstrap']==~a['terminated'])
                for key in data:data[key].append(a[key].copy())
            report['engineering_transition_sources'][str(path)]=digest(path)
        data={k:torch.from_numpy(np.concatenate(v)).to(dtype=torch.bool if k=='terminated' else torch.float32) for k,v in data.items()}
        data['reward']=data['reward'][:,None];data['terminated']=data['terminated'][:,None]
        assert len(data['reward'])==52 and data['terminated'].sum()==1
        report['engineering_rows']=52
        prepared=json.loads((PREPARED/'report.json').read_text())
        assert digest(PREPARED/'normalization.npz')==prepared['normalization_sha256']
        with np.load(PREPARED/'normalization.npz') as a:mean,variance=a['mean'].copy(),a['variance'].copy()
        groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        matrix=sparse.load_npz(PROCESSED/'incoming_l2.npz')
        def fresh():
            actor=TaskGraphActor(groups,mean,variance,matrix=matrix,seed=71107011)
            return TaskSAC(actor,seed=71107012)
        learner=fresh();sampler=torch.Generator().manual_seed(71107013)
        report['config']=learner.config
        global_rng=torch.get_rng_state().clone()
        indices=[]
        def update(model,rng):
            assert digest('ops/work-paused.md')==PAUSE_SHA
            selected=torch.randint(52,(16,),generator=rng)
            batch={k:v[selected] for k,v in data.items()}
            row=model.update(batch)
            report['actual_engineering_updates']+=1
            write_json(ROOT/'progress.json',dict(actual_engineering_updates=report['actual_engineering_updates']))
            return selected,row
        for i in range(8):
            selected,row=update(learner,sampler);indices.append(selected.clone());report['metrics'].append(row)
            if i==3:
                torch.save(dict(engineering_only=True,learner=learner.snapshot(),minibatch_rng=sampler.get_state()),ROOT/'engineering-four.pt')
        expected=learner.snapshot();expected_rng=sampler.get_state().clone()
        restored=fresh();saved=torch.load(ROOT/'engineering-four.pt',map_location='cpu',weights_only=True)
        assert saved['engineering_only'] is True
        restored.restore(saved['learner']);sampler.set_state(saved['minibatch_rng'])
        for i in range(4,8):
            selected,row=update(restored,sampler)
            torch.testing.assert_close(selected,indices[i],rtol=0,atol=0)
            report['resume_metrics'].append(row)
            assert row==report['metrics'][i],f'Metric divergence at update {i+1}'
        differences=tensor_differences(expected,restored.snapshot())
        report['differences']=differences
        assert not differences,json.dumps(differences[:8])
        torch.testing.assert_close(expected_rng,sampler.get_state(),rtol=0,atol=0)
        torch.testing.assert_close(global_rng,torch.get_rng_state(),rtol=0,atol=0)
        for p,h in report['source_sha256'].items():assert digest(p)==h,p
        for p,h in PINS.items():assert digest(p)==h,p
        report.update(passed=True,exact_optimizer_rng_restore=True,global_rng_untouched=True,
            engineering_checkpoint_sha256=digest(ROOT/'engineering-four.pt'),
            interpretation='Numerical SAC engineering only; all tensors/replay excluded from production. No physical improvement or GPU qualification.')
    except BaseException as exc:
        report['passed']=False;report['error']=repr(exc)
        write_json(ROOT/'failure.json',dict(error=repr(exc),automatic_resume=False))
        raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started
        write_json(ROOT/'report.json',report)
        print(json.dumps({k:v for k,v in report.items() if k not in ('config','source_sha256')}),flush=True)


if __name__=='__main__':main()
