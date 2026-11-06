from contextlib import contextmanager
import os
import unittest
from unittest.mock import patch

import torch

from human_fly.common_students import tensor_differences
from human_fly.pacing import CudaPacer
from human_fly.task_sac import TaskSAC
from human_fly.task_sac_pacing import PacedTaskSAC
import test_task_graph_actor as actor_fixture


class CountingPacer:
    def __init__(self):self.blocks=0
    @contextmanager
    def block(self):
        self.blocks+=1
        yield


class TaskSACPacingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):actor_fixture.TaskGraphActorTest.setUpClass()

    def test_five_phase_boundaries_preserve_actual_update_exactly(self):
        fixture=actor_fixture.TaskGraphActorTest()
        plain=TaskSAC(fixture.make(),seed=71104,widths=(16,8),gamma=.999,initial_alpha=.001)
        pacer=CountingPacer()
        paced=PacedTaskSAC(fixture.make(),seed=71104,widths=(16,8),gamma=.999,initial_alpha=.001,pacer=pacer)
        generator=torch.Generator().manual_seed(7)
        batch=dict(observation=torch.randn(4,2304,generator=generator),next_observation=torch.randn(4,2304,generator=generator),
            executed_group=torch.zeros(4,138),reward=torch.ones(4,1),terminated=torch.tensor([[False],[True],[False],[False]]))
        self.assertEqual(plain.update(batch),paced.update(batch))
        self.assertEqual(pacer.blocks,5)
        self.assertEqual(tensor_differences(plain.snapshot(),paced.snapshot()),[])

    def test_sync_precedes_pause_including_exception(self):
        now=[0.];events=[]
        def sync():events.append('sync')
        def sleep(seconds):
            self.assertEqual(events[-1],'sync');events.append('sleep');now[0]+=seconds
        with patch.dict(os.environ,{'HUMAN_FLY_GPU_PACING_REQUIRED':'1','HUMAN_FLY_GPU_WORK_SECONDS':'.005','HUMAN_FLY_GPU_SLEEP_SECONDS':'.010'}):
            pacer=CudaPacer(None,'cuda:0',clock=lambda:now[0],sleep=sleep,synchronize=sync)
            with self.assertRaisesRegex(RuntimeError,'preserved'):
                with pacer.block():
                    events.append('work');now[0]+=.006;raise RuntimeError('preserved')
            self.assertEqual(events,['work','sync','sleep'])
            self.assertEqual(pacer.report()['yields'],1)
            self.assertGreaterEqual(pacer.report()['minimum_measured_pause_seconds'],.010)

    def test_temporary_qualification_registration_accepts_no_other_new_module(self):
        from human_fly import runtime
        from scripts.task_sac_gpu_runtime import QUALIFICATION_MODULE, qualification_arguments
        args=qualification_arguments()
        self.assertTrue(args.gpu_daytime and args.overnight)
        self.assertEqual((args.gpu_work_ms,args.gpu_pause_ms),(5.,10.))
        self.assertEqual(args.command[-1],QUALIFICATION_MODULE)
        before=runtime.PACED_MODULES.copy()
        with patch.object(runtime,'PACED_MODULES',before|{QUALIFICATION_MODULE}):
            runtime.require_paced_entrypoint(args.command)
            with self.assertRaises(ValueError):runtime.require_paced_entrypoint(['python','-m','human_fly.task_sac'])
        self.assertEqual(runtime.PACED_MODULES,before)


if __name__=='__main__':unittest.main()
