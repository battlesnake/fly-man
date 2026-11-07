"""New dynamic evaluation routing parity on a discarded fitting-only graph actor."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import time
import traceback
from unittest.mock import patch

import numpy as np
from scipy import sparse
import torch

from human_fly.common_native_review import ReviewWorld, raw_input
from human_fly.connectome import PROCESSED
from human_fly.mobility_evaluation import (MobilityReviewWorld, TaskMeanActor,
    PLAN, QUAL as INTERFACE, record_mobility_case)
from human_fly.mobility_review_plan import constant_program, program_velocity
from human_fly.mobility_run import ROOT as RUN, PREPARED, load_spec
from human_fly.sequence_bank import write_json, foot_loads
from human_fly.task_graph_actor import TaskGraphActor
from human_fly.task_objective import command
from human_fly.task_replay import digest
from human_fly.teacher_distillation import state

ROOT = Path('artifacts/verification/mobility-native-review-20261107')
NEW_SOURCES = ('scripts/qualify_mobility_native_review.py', 'ops/mobility-native-review-20261107.md')


class CountedActor:
    def __init__(self, actor):
        self.actor, self.calls, self.commands = actor, 0, []

    def step(self, raw, hidden=None):
        self.commands.append(raw[0, -15:].cpu().numpy().copy())
        self.calls += 1
        return self.actor.step(raw, hidden)


def main():
    started=time.monotonic();ROOT.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,engineering_only=True,production_rows=0,production_weights=False,
                physical_decisions=0,physical_limit=107,actor_inferences=0,optimizer_updates=0,teacher_queries=0)
    world=actor=None
    manual={k:[] for k in ('action','qpos','command','force','foot_load','time','foot_load_time')}
    def interrupted(signum,frame):raise RuntimeError(f'Qualification interrupted by signal{signum}')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        spec=load_spec(RUN/'spec.json')
        sources=dict(spec['source_sha256'])
        prerequisites={}
        for folder in (INTERFACE,PLAN,Path('artifacts/verification/task-evaluation-interface-20261107')):
            prior=json.loads((folder/'report.json').read_text());verified=json.loads((folder/'verified.json').read_text())
            assert prior['passed'] and verified['passed'] and digest(folder/'report.json')==verified['report_sha256']
            for p,h in prior['source_sha256'].items():assert digest(p)==h,p
            sources.update(prior['source_sha256']);prerequisites[str(folder/'report.json')]=digest(folder/'report.json')
        native=Path('artifacts/verification/common-native-review-20261106/report.json')
        old=json.loads(native.read_text());assert old['passed']
        for p,h in old['source_sha256'].items():assert digest(p)==h,p
        sources.update(old['source_sha256']);sources.update({p:digest(p) for p in NEW_SOURCES})
        report.update(source_sha256=sources,prerequisites=prerequisites,
                      original_native_report_sha256=digest(native),pins=spec['pins'],
                      cases_sha256=digest(PLAN/'cases.json'),tests_reused=6,
                      native_adapter_qualified=False,full_review_runner_qualified=False)
        assert report['cases_sha256']==json.loads((PLAN/'report.json').read_text())['cases_sha256']
        # Tiny task-command changes exercise two switches in a short new engineering
        # case. This schedule is NOT a development acquisition/performance trial.
        program=constant_program([0.,0.])
        program['segments']=[dict(start_tick=2,end_tick=6,source_velocity=[0.,0.],destination_velocity=[.02,0.],hold_end_tick=8),
                             dict(start_tick=8,end_tick=13,source_velocity=[.02,0.],destination_velocity=[0.,.02],hold_end_tick=1500)]
        case=dict(id='engineering-dynamic-routing',pair=-1,condition='calm',source_seed=27,
                  source_index=253,rng_seed=71107390,pulses=[],mobility_family='transitions',command_program=program)
        report['case']=case;write_json(ROOT/'declaration.json',dict(case=case,physical_limit=107,expected_no_fall_decisions=32))
        groups=json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        with np.load(PREPARED/'normalization.npz') as norm:mean,variance=norm['mean'].copy(),norm['variance'].copy()
        graph=PROCESSED/'incoming_l2.npz'
        graph_report=json.loads(Path('artifacts/verification/common-students-cuda-20261106/report.json').read_text())
        assert digest(graph)==graph_report['graph_sha256']
        model=TaskGraphActor(groups,mean,variance,matrix=sparse.load_npz(graph),seed=71107391,graph_arithmetic='dense')
        torch.save(dict(engineering_only=True,seed=71107391,config=model.config,state_dict=model.state_dict()),ROOT/'engineering-actor.pt')
        report['engineering_actor_sha256']=digest(ROOT/'engineering-actor.pt')
        actor=CountedActor(TaskMeanActor(model));world=MobilityReviewWorld()
        source=world.sources[27];assert digest(source['path'])==source['sha256'];report['fitting_source']=source
        with ExitStack() as stack:
            stack.enter_context(patch.object(world.teacher,'predict',side_effect=AssertionError('Teacher forbidden')))
            stack.enter_context(patch('human_fly.teacher_distillation.reference_fields',side_effect=AssertionError('Reference query forbidden')))
            # Independent manual route bypasses BOTH new overrides. One matched
            # repeat below is explicitly required for the new adapter parity.
            ReviewWorld.set_case(world,case)
            for tick in range(16):
                assert time.monotonic()-started<180 and world.decisions<107
                world.command=command(program_velocity(program,tick))
                with torch.inference_mode():output,_=actor.step(torch.from_numpy(raw_input(world))[None])
                action=output[0].numpy().copy()
                _,applied=ReviewWorld.step(world,action)
                for key,value in dict(action=action,qpos=world.data.qpos.copy(),command=world.command.copy(),
                    force=applied['force'],foot_load=foot_loads(world),time=float(world.data.time-world.rollout_start),
                    foot_load_time=float(world.data.time-world.rollout_start-world.model.opt.timestep)).items():manual[key].append(value)
                write_json(ROOT/'progress.json',dict(phase='manual',physical_decisions=world.decisions,actor_inferences=actor.calls))
                if world.first_failure is not None:
                    # Preserve the full fall once, then fail admission without
                    # repeating this case through the recorder or choosing weights.
                    tail=[]
                    for _ in range(75):
                        ReviewWorld.step(world,action);tail.append(world.data.qpos.copy())
                    np.savez_compressed(ROOT/'manual-excluded-fall-tail.npz',qpos=tail)
                    raise AssertionError('Engineering manual route fell; no automatic retry')
            final=state(world.model,world.data).copy()
            np.savez_compressed(ROOT/'manual.npz',**manual,final_integration_state=final)
            before_calls=actor.calls
            row=record_mobility_case(world,actor,case,ROOT/'recorded',horizon_ticks=16,engineering=True)
            assert row['invalid'] is None and row['first_failure_time'] is None and row['successful_decisions']==16
            assert world.decisions==32 and actor.calls==32 and world.teacher_calls==0
            with np.load(ROOT/'recorded/traces.npz') as trace:
                for key in ('action','force','foot_load','foot_load_time'):
                    np.testing.assert_array_equal(trace[key],manual[key],err_msg=key)
                np.testing.assert_array_equal(trace['qpos'][1:],manual['qpos'],err_msg='qpos')
                np.testing.assert_array_equal(trace['final_integration_state'],final,err_msg='final native state')
                np.testing.assert_allclose(trace['foot_load_time'],trace['time'][1:]-.002,rtol=0,atol=1e-12)
            with np.load(ROOT/'recorded/commands.npz') as commands:
                np.testing.assert_array_equal(commands['executed_velocity'],np.asarray(manual['command'])[:,12:14])
                np.testing.assert_array_equal(commands['post_step_time'],manual['time'])
            np.testing.assert_array_equal(actor.commands[before_calls:],manual['command'],err_msg='actual actor command')
            assert not row['mobility_metrics']['acquisition']['acquisition_success']
            assert row['step_pose_writes']==row['root_assistance']==row['actor_reference_queries']==0
        for p,h in sources.items():assert digest(p)==h,p
        report.update(passed=True,native_adapter_qualified=True,exact_action_qpos_final_parity=True,
                      exact_executed_command_force_load_parity=True,solver_load_lag_seconds=.002,
                      interpretation='New dynamic evaluation routing qualified on32 discarded fitting decisions; not a learned skill or complete600-case review runner.')
    except BaseException as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc())
        write_json(ROOT/'failure.json',dict(error=repr(exc),automatic_retry=False));raise
    finally:
        np.savez_compressed(ROOT/'manual-partial.npz',**manual)
        if world is not None:
            report.update(physical_decisions=world.decisions,teacher_queries=world.teacher_calls)
            np.savez_compressed(ROOT/'native-at-exit.npz',integration_state=state(world.model,world.data))
            world.close()
        if actor is not None:report['actor_inferences']=actor.calls
        report['elapsed_seconds']=time.monotonic()-started
        write_json(ROOT/'report.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
