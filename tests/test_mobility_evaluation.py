import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from human_fly.mobility_evaluation import (MobilityReviewWorld, ReviewWorld, require_complete,
    aligned_metrics, record_mobility_case, completed_mobility_case)
from human_fly.mobility_review_plan import constant_program
from human_fly.task_objective import command
from human_fly.task_replay import digest


def fixture(n=1500, *, invalid=None):
    times=np.arange(n+1)*.02
    goal=np.array([.35,0.],dtype=np.float32)
    case=dict(id='synthetic-only',mobility_family='forward',command_program=constant_program(goal.tolist()))
    base=dict(completed=True,engineering=False,teacher_calls=0,case=case,successful_decisions=n,
              invalid=invalid,first_failure_time=None,outcome=dict(time=float(times[-1])),
              mean_com_velocity_error_m_s=.65,files={})
    v=np.tile(np.r_[goal,0.],(n+1,1));v[0]=100. # Initial sample must not count as an executed interval.
    traces=dict(time=times,com_velocity=v,com=np.c_[times*.35,np.zeros((n+1,2))])
    return base,traces,np.tile(goal,(n,1)),times[1:]


class MobilityEvaluationTests(unittest.TestCase):
    def test_complete_guard_rejects_old_partial_failed_and_engineering_runs(self):
        row=dict(status='complete',failed=False,mode='production',spec_sha256='s',
                 learning_decisions=131072,updates=130560)
        verified=dict(passed=True,result_sha256='r')
        require_complete(row,verified,spec_sha='s',result_sha='r')
        for key,value in [('status','ordinary-deadline'),('failed',True),('mode','engineering'),
                          ('learning_decisions',100000),('updates',99488),('spec_sha256','foreign')]:
            with self.subTest(key=key):
                bad=dict(row);bad[key]=value
                with self.assertRaises(ValueError):require_complete(bad,verified,spec_sha='s',result_sha='r')
        with self.assertRaises(ValueError):require_complete(row,dict(verified,result_sha256='changed'),spec_sha='s',result_sha='r')

    def test_dynamic_commands_route_without_another_plant_reset(self):
        world=object.__new__(MobilityReviewWorld)
        p=constant_program([0.,0.]);p['segments']=[dict(start_tick=0,end_tick=2,
            source_velocity=[0.,0.],destination_velocity=[.5,0.],hold_end_tick=1500)]
        def reset(w,c):w.data=SimpleNamespace(time=4.);w.rollout_start=4.;w.physical=np.array([7.])
        seen=[]
        def step(w,action):
            seen.append(w.command.copy());w.data.time+=.02;w.physical+=1
            return 'observation','applied'
        with patch.object(ReviewWorld,'set_case',reset) as unused, patch.object(ReviewWorld,'step',step):
            world.set_case(dict(command_program=p))
            for _ in range(4):self.assertEqual(world.step(np.zeros(700)),('observation','applied'))
        np.testing.assert_array_equal(np.array(world.executed_velocity),[[0.,0.],[.25,0.],[.5,0.],[.5,0.]])
        np.testing.assert_array_equal(np.array(seen)[:,12:14],world.executed_velocity)
        np.testing.assert_array_equal(world.physical,[11.])
        np.testing.assert_allclose(world.executed_time,[.02,.04,.06,.08],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(world.command,command([.5,0.]))

    def test_failed_integration_has_no_fabricated_post_step_command(self):
        world=object.__new__(MobilityReviewWorld)
        world.mobility_program=constant_program([.5,0.]);world.mobility_tick=0
        world.command=command([.5,0.]);world.executed_velocity=[];world.executed_time=[]
        with patch.object(ReviewWorld,'step',side_effect=RuntimeError('synthetic integration fault')):
            with self.assertRaisesRegex(RuntimeError,'synthetic'):world.step(np.zeros(700))
        self.assertEqual(world.mobility_tick,0);self.assertEqual(world.executed_velocity,[])

    def test_metrics_use_actual_executed_targets_and_exclude_initial_frame(self):
        base,traces,goals,times=fixture()
        row=aligned_metrics(base,traces,goals,times)
        self.assertTrue(row['acquisition']['acquisition_success'])
        self.assertEqual(row['mean_executed_interval_velocity_error_m_s'],0.)
        self.assertLess(row['horizontal_displacement_error_m'],.001)
        bad=goals.copy();bad[0,0]=.5
        with self.assertRaises(AssertionError):aligned_metrics(base,traces,bad,times)
        with self.assertRaises(AssertionError):aligned_metrics(base,traces,goals,times+.02)

    def test_first_step_invalid_and_full_fall_tail_remain_failures(self):
        base,traces,goals,times=fixture(0,invalid=dict(reason='synthetic'))
        row=aligned_metrics(base,traces,goals,times)
        self.assertFalse(row['acquisition']['acquisition_success'])
        self.assertTrue(row['acquisition']['numerical_invalid'])
        self.assertIsNone(row['mean_executed_interval_velocity_error_m_s'])
        base['invalid']=None
        with self.assertRaises(ValueError):aligned_metrics(base,traces,goals,times)
        base,traces,goals,times=fixture()
        base['first_failure_time']=29.;base['outcome']['time']=29.
        self.assertFalse(aligned_metrics(base,traces,goals,times)['acquisition']['acquisition_success'])

    def test_command_shard_and_metric_identity_are_preserved(self):
        base,traces,goals,times=fixture(3)
        world=SimpleNamespace(executed_velocity=goals,executed_time=times)
        with tempfile.TemporaryDirectory(prefix='mobility-evaluation-') as temporary:
            folder=Path(temporary)/'case'
            def saved_recorder(w,a,c,f,**kwargs):
                f.mkdir();np.savez_compressed(f/'traces.npz',**traces)
                row=copy.deepcopy(base);row['files']={'traces.npz':digest(f/'traces.npz')}
                (f/'metrics.json').write_text(json.dumps(row));return row
            with patch('human_fly.mobility_evaluation.record_case',saved_recorder):
                row=record_mobility_case(world,None,base['case'],folder)
            identity=dict(synthetic=True)
            (folder/'identity.json').write_text(json.dumps(identity))
            (folder/'receipt.json').write_text(json.dumps(dict(metrics_sha256=digest(folder/'mobility-metrics.json'))))
            self.assertEqual(completed_mobility_case(folder,base['case'],identity),row)
            self.assertEqual(row['original_recorder_mean_1m_s_error'],.65)
            self.assertEqual(row['mean_com_velocity_error_m_s'],0.)
            with (folder/'commands.npz').open('ab') as f:f.write(b'changed')
            with self.assertRaises(ValueError):completed_mobility_case(folder,base['case'],identity)


if __name__=='__main__':unittest.main()
