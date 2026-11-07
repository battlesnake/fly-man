"""Bounded, discarded engineering checks for the full recurrent replacement."""
import argparse
import copy
from contextlib import ExitStack
import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback
from unittest.mock import patch

import numpy as np
from scipy import sparse
import torch

from human_fly.common_native_review import raw_input
from human_fly.connectome import PROCESSED
from human_fly.mobility_recording import MobilityRecorder
from human_fly.recurrent_mobility_run import QUAL, SOURCES, SETTINGS, declare
from human_fly.recurrent_ppo import SequencePPO
from human_fly.sequence_bank import write_json
from human_fly.task_replay import digest
from human_fly.teacher_distillation import state
from scripts.train_recurrent_mobility import make_model, RecurrentWorld, save_fall_tail


def exact(a, b, path='root'):
    if torch.is_tensor(a): torch.testing.assert_close(a, b, rtol=0, atol=0, msg=path)
    elif isinstance(a, dict):
        if a.keys() != b.keys(): raise AssertionError(path+' keys')
        for k in a: exact(a[k], b[k], path+'.'+str(k))
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b): raise AssertionError(path+' length')
        for i, (x, y) in enumerate(zip(a, b)): exact(x, y, path+f'[{i}]')
    elif a != b: raise AssertionError(f'{path}: {a!r} != {b!r}')


def require(stage):
    p = QUAL/stage
    report = json.loads((p/'report.json').read_text()); verified = json.loads((p/'verified.json').read_text())
    if not report['passed'] or not verified['passed'] or verified['report_sha256'] != digest(p/'report.json'):
        raise ValueError(f'Unverified stage: {stage}')
    for name, sha in report['source_sha256'].items():
        if digest(name) != sha: raise ValueError(f'Changed qualified source: {name}')


def full(folder, report):
    unit = json.loads((QUAL/'unit-verified.json').read_text())
    if not unit['passed']: raise ValueError('Unit checks incomplete')
    for p, h in unit['source_sha256'].items():
        if digest(p) != h: raise ValueError(f'Changed tested source: {p}')
    report['unit_receipt_sha256'] = digest(QUAL/'unit-verified.json')
    start = time.monotonic()
    model, _ = make_model(dict(SETTINGS, actor_seed=71107591))
    report['construction_seconds'] = time.monotonic()-start
    c = model.core
    assert c.n == 138639 and c.config['edges'] == 15091983
    assert c.operator._nnz() == 15091983 and c.operator.layout == torch.sparse_csr
    report.update(nodes=c.n, edges=c.operator._nnz(), config=model.config,
        dense_full_graph_materialized=False, state_bytes=c.n*4,
        parameter_count=sum(x.numel() for x in model.parameters()))
    # Independent SciPy forward/transpose reference; never a dense full matrix.
    m = sparse.csr_matrix((c.operator.values().numpy(), c.operator.col_indices().numpy(),
                           c.operator.crow_indices().numpy()), shape=c.operator.shape)
    rng = torch.Generator().manual_seed(71107594)
    x = torch.randn((c.n, 1), generator=rng)*.1
    y = torch.sparse.mm(c.operator, x)
    np.testing.assert_allclose(y.numpy(), m@x.numpy(), rtol=2e-5, atol=2e-7)
    np.testing.assert_allclose(torch.sparse.mm(c.transposed, x).numpy(), m.T@x.numpy(), rtol=2e-5, atol=2e-7)
    report['operator_reference_max_error'] = float(np.max(abs(y.numpy()-m@x.numpy())))
    settings = dict(SETTINGS['ppo'], rollout=64, epochs=2)
    learner = SequencePPO(model, seed=71107595, settings=settings)
    hidden = c.initial_state(); behavior = torch.Generator().manual_seed(71107596)
    start = time.monotonic()
    with torch.no_grad():
        for i in range(64):
            raw = torch.cat((model.mean[None]+.01*torch.randn((1,2289),generator=rng)*model.scale,
                             torch.zeros(1,15)),dim=-1)
            before = hidden.clone()
            sample = model.sample(raw, hidden, behavior, torch.tensor([i == 0]))
            hidden = sample['hidden']
            learner.append(raw=raw[0], hidden=before[0], reset=i == 0,
                pre_tanh=sample['pre_tanh'][0], log_prob=sample['log_prob'][0], value=sample['value'][0],
                reward=.01*(i%7), next_value=.1, terminated=False, truncated=False)
    report['64_inference_seconds'] = time.monotonic()-start
    report['state_abs_max'] = float(hidden.abs().max())
    assert torch.isfinite(hidden).all() and hidden.abs().max() <= 1
    start = time.monotonic(); first = learner.update_one()
    report['64_bptt_update_seconds'] = time.monotonic()-start
    for name in ('raw_gain', 'raw_bias', 'raw_tau'):
        grad = getattr(c, name).grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, name
    assert c.encoder.weight.grad.abs().sum() > 0
    snapshot = learner.snapshot()
    torch.save(dict(engineering_only=True, learner=snapshot, hidden=hidden, behavior=behavior.get_state()),folder/'midpoint.pt')
    second = learner.update_one(); expected = learner.snapshot()
    del learner, model, c, snapshot; gc.collect()
    model, _ = make_model(dict(SETTINGS, actor_seed=71107591))
    learner = SequencePPO(model, seed=71107595, settings=settings)
    saved = torch.load(folder/'midpoint.pt',map_location='cpu',weights_only=True)
    learner.restore(saved['learner']); actual = learner.update_one()
    exact(second, actual, 'full-update'); exact(expected, learner.snapshot(), 'full-restore')
    report.update(discarded_optimizer_executions=3, exact_optimizer_rng_cursor_restore=True,
                  metrics=[first,second], physical_decisions=0, teacher_queries=0,
                  midpoint_sha256=digest(folder/'midpoint.pt'))


def native(folder, report):
    require('full')
    settings = dict(SETTINGS, actor_seed=71107591, physical_limit=107)
    spec = dict(settings=settings,pause_sha256=digest('ops/work-paused.md'),hold_sha256=digest('ops/gpu-hold.md'))
    counters = dict(episode_id=0, learning_decisions=65536, physical_decisions=0, physical_attempts=0, tail_decisions=0)
    model, groups = make_model(settings)
    world = RecurrentWorld(spec,time.monotonic()+240,counters)
    rng = torch.Generator().manual_seed(71107597)
    initial_rng = rng.get_state()
    report.update(case=dict(source_seed=27,source_index=253,episode=0,start_learning_rows=65536),
                  physical_limit=107, teacher_queries=0)
    expected, actual = [], []
    def reset(name, restore=None):
        world.reset(27,index=253,disturbance=None)
        rec = MobilityRecorder(world,groups,folder/name,velocity=[0.,0.])
        if restore: rec.restore_snapshot(restore)
        return rec
    def run(rec, h, count, rows):
        for _ in range(count):
            with torch.no_grad():
                sample=model.sample(torch.from_numpy(raw_input(world))[None],h,rng)
                h=sample['hidden']
            row=rec.step(sample['group'][0].numpy())
            rows.append({k:copy.deepcopy(row[k]) for k in ('sampled_group','qpos','observation','next_observation','force','foot_load','foot_load_time','time','reward','terminated','truncated')})
            write_json(folder/'progress.json',dict(physical_decisions=world.decisions,phase=rec.folder.name))
            if rec.ended:
                rec.finish()
                if row['terminated']: save_fall_tail(world,rec,sample['group'][0].numpy(),counters,75)
                raise AssertionError('Early engineering boundary; preserve full fall, no automatic retry')
        return h
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(world.teacher,'predict',side_effect=AssertionError('Teacher forbidden')))
            stack.enter_context(patch('human_fly.teacher_distillation.reference_fields',side_effect=AssertionError('Reference forbidden')))
            rec=reset('continuous'); h=run(rec,model.core.initial_state(),16,expected)
            final=state(world.model,world.data).copy(); expected_h=h.clone(); rec.finish()
            rng.set_state(initial_rng); rec=reset('split-a')
            h=run(rec,model.core.initial_state(),8,actual); rec.finish()
            torch.save(dict(hidden=h,rng=rng.get_state()),folder/'neural-midpoint.pt')
            # Recreate world as in a new worker, not just an in-memory rewind.
            world.close(); world=RecurrentWorld(spec,time.monotonic()+120,counters)
            stack.enter_context(patch.object(world.teacher,'predict',side_effect=AssertionError('Teacher forbidden')))
            rec=reset('split-b',folder/'split-a/final')
            saved=torch.load(folder/'neural-midpoint.pt',map_location='cpu',weights_only=True)
            rng.set_state(saved['rng']); h=run(rec,saved['hidden'],8,actual); rec.finish()
            for i,(a,b) in enumerate(zip(expected,actual)):
                for k in a: np.testing.assert_array_equal(a[k],b[k],err_msg=f'row{i}:{k}')
            torch.testing.assert_close(h,expected_h,rtol=0,atol=0)
            np.testing.assert_array_equal(state(world.model,world.data),final)
            np.testing.assert_allclose([x['foot_load_time'] for x in actual],np.array([x['time'] for x in actual])-.002,rtol=0,atol=1e-12)
            assert not np.array_equal(actual[10]['observation'][-15:],actual[15]['observation'][-15:])
            assert world.teacher_calls == 0 and counters['physical_decisions'] == 32
            report.update(exact_actions_neural_native_program_rng_restore=True,
                          command_changes_without_reset=True,solver_load_lag_seconds=.002,
                          physical_decisions=32,optimizer_updates=0,teacher_queries=0)
    finally:
        report['partial_counters']=counters
        np.savez_compressed(folder/'native-at-exit.npz',integration_state=state(world.model,world.data))
        world.close()


def runner(folder, report):
    require('native')
    children=[]
    def child(spec, segment, extra=()):
        command=['.venv/bin/python','-m','scripts.train_recurrent_mobility','--spec',str(spec),
                 '--segment',str(segment),'--seconds','300',*extra]
        log=folder/f'child-{len(children)}.log'
        with log.open('x') as stream: done=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,timeout=330)
        record=dict(command=command,returncode=done.returncode,console=str(log),console_sha256=digest(log))
        children.append(record); report['children']=children; write_json(folder/'progress.json',dict(children=children))
        if done.returncode: raise RuntimeError(f'Recurrent runner child failed: {log}')
        out=spec.parent/'segments'/f'segment-{segment:04d}'
        result=json.loads((out/'result.json').read_text())
        if result['failed']: raise ValueError('Runner child result failed')
        for p,h in result['checkpoint_artifacts'].items():
            if digest(out/p)!=h: raise ValueError(f'Changed runner checkpoint: {p}')
        write_json(out/'verified.json',dict(passed=True,result_sha256=digest(out/'result.json'),
                   engineering_child_exit=record,not_production_admission=True))
        return out,result
    continuous=declare('engineering',engineering_name='continuous')
    split=declare('engineering',engineering_name='split')
    # Two planned matching engineering executions, not development performance.
    end_a,a=child(continuous,1)
    _,partial=child(split,1,('--stop-rows','5'))
    assert partial['learning_decisions']==5 and partial['updates']==0 and partial['partial_rows']==5
    _,partial=child(split,2,('--stop-updates','1'))
    assert partial['learning_decisions']==8 and partial['updates']==1 and partial['update_cursor']==1
    end_b,b=child(split,3)
    assert a['status']==b['status']=='complete' and a['learning_decisions']==16 and a['updates']==8
    sa=torch.load(end_a/'learner.pt',map_location='cpu',weights_only=True)
    sb=torch.load(end_b/'learner.pt',map_location='cpu',weights_only=True)
    for k in ('learner','hidden','behavior_rng','global_rng'): exact(sa[k],sb[k],'runner-'+k)
    ra=json.loads((end_a/'run-state.json').read_text());rb=json.loads((end_b/'run-state.json').read_text())
    exact(ra['counters'],rb['counters'])
    with np.load(end_a/ (ra['native_prefix']+'.npz')) as aa,np.load(end_b/(rb['native_prefix']+'.npz')) as bb:
        for k in aa.files: np.testing.assert_array_equal(aa[k],bb[k],err_msg=k)
    report.update(exact_partial_collection_optimizer_native_restore=True,learning_rows=32,
                  physical_decisions=a['counters']['physical_decisions']+b['counters']['physical_decisions'],
                  discarded_optimizer_executions=16,teacher_queries=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=('full','native','runner'),required=True)
    args=parser.parse_args();folder=QUAL/args.stage;folder.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    sources={p:digest(p) for p in SOURCES+('scripts/qualify_recurrent_mobility.py',)}
    report=dict(passed=False,stage=args.stage,engineering_only=True,source_sha256=sources,
                physical_decisions=0,teacher_queries=0,cuda_used=False)
    def interrupted(signum,frame):raise RuntimeError(f'Qualification signalled{signum}; no automatic retry')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and str(torch.__version__)=='2.10.0+cpu'
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        {'full':full,'native':native,'runner':runner}[args.stage](folder,report)
        for p,h in sources.items():
            if digest(p)!=h:raise ValueError(f'Source changed during qualification: {p}')
        report['passed']=True
    except BaseException as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc())
        write_json(folder/'failure.json',dict(error=repr(exc),automatic_retry=False));raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started;write_json(folder/'report.json',report)
        print(json.dumps({k:v for k,v in report.items() if k not in ('config','source_sha256')}),flush=True)


if __name__=='__main__':main()
