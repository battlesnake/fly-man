import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from human_fly.pacing import CudaPacer
from human_fly.cuda import configure_allocator


class PacingTests(unittest.TestCase):
    def test_custom_device_callback_drains_work_before_pause(self):
        now=[0.]; events=[]
        def sync(): events.append('warp-sync'); now[0]+=.006
        def sleep(seconds): events.append(('sleep',seconds)); now[0]+=seconds
        with patch.dict(os.environ,{'HUMAN_FLY_GPU_PACING_REQUIRED':'1'},clear=True):
            p=CudaPacer(None,'cuda:0',synchronize=sync,clock=lambda:now[0],sleep=sleep)
            with p.block(): events.append('warp-launch')
        self.assertEqual(events,['warp-launch','warp-sync',('sleep',.01)])
        self.assertAlmostEqual(p.report()['minimum_measured_pause_seconds'],.01)

    def test_custom_synchronization_runs_even_when_block_raises(self):
        calls=[]
        with patch.dict(os.environ,{'HUMAN_FLY_GPU_PACING_REQUIRED':'1'},clear=True):
            p=CudaPacer(None,'cuda:0',synchronize=lambda:calls.append('sync'))
            with self.assertRaises(RuntimeError),p.block(): raise RuntimeError('worker failed')
        self.assertEqual(calls,['sync'])

    def test_20ms_work_target_accumulates_synchronized_blocks_before_5ms_sleep(self):
        now=[0.];events=[]
        def sync(device):events.append('sync');now[0]+=.006
        def sleep(seconds):events.append(('sleep',seconds));now[0]+=seconds
        with patch.dict(os.environ,{'HUMAN_FLY_GPU_PACING_REQUIRED':'1','HUMAN_FLY_GPU_WORK_SECONDS':'.02','HUMAN_FLY_GPU_SLEEP_SECONDS':'.005'},clear=True):
            p=CudaPacer(SimpleNamespace(cuda=SimpleNamespace(synchronize=sync)),'cuda:0',clock=lambda:now[0],sleep=sleep)
            for _ in range(3):
                with p.block():pass
            self.assertEqual(events,['sync']*3)
            with p.block():pass
            self.assertEqual(events,['sync']*4+[('sleep',.005)])
            self.assertEqual(p.report()['target_work_seconds'],.02)
            self.assertAlmostEqual(p.report()['measured_sleep_seconds'],.005)

    def test_worker_rejects_work_targets_above_authorized_range(self):
        for value in ('0','-.001','.020001','nan','inf'):
            with self.subTest(value=value),patch.dict(os.environ,{'HUMAN_FLY_GPU_PACING_REQUIRED':'1','HUMAN_FLY_GPU_WORK_SECONDS':value},clear=True):
                with self.assertRaises(ValueError):CudaPacer(None,'cuda:0')

    def test_synchronizes_before_sleep_and_disabled_mode_does_not_touch_cuda(self):
        now=[0.]; events=[]
        def sync(device):
            events.append('sync'); now[0]+=.003
        def sleep(seconds):
            events.append('sleep'); now[0]+=seconds
        with patch.dict(os.environ,{'HUMAN_FLY_GPU_PACING_REQUIRED':'1'},clear=True):
            p=CudaPacer(SimpleNamespace(cuda=SimpleNamespace(synchronize=sync)),'cuda:0',clock=lambda:now[0],sleep=sleep)
            for _ in range(2):
                with p.block(): pass
            self.assertEqual(events,['sync','sync','sleep'])
            self.assertEqual(p.report()['yields'],1)
            self.assertAlmostEqual(p.report()['measured_sleep_seconds'],.01)
        # Overnight CUDA and ordinary CPU mode must not synchronize or sleep.
        with patch.dict(os.environ,{'HUMAN_FLY_GPU_PACING_REQUIRED':'0'},clear=True):
            for device in ('cpu','cuda:0'):
                p=CudaPacer(None,device)
                with p.block(): pass
                self.assertFalse(p.report()['enabled'])

    def test_daytime_allocator_rejects_unregistered_loop_before_cuda(self):
        from human_fly.runtime import GPU_UUID
        with patch.dict(os.environ,{'HUMAN_FLY_GPU_PACING_REQUIRED':'1','HUMAN_FLY_DEVICE':'cuda:0','CUDA_VISIBLE_DEVICES':GPU_UUID},clear=True):
            with self.assertRaises(RuntimeError): configure_allocator(None)

    def test_insufficient_pause_rejected(self):
        with patch.dict(os.environ,{'HUMAN_FLY_GPU_PACING_REQUIRED':'1','HUMAN_FLY_GPU_SLEEP_SECONDS':'0'},clear=True):
            with self.assertRaises(ValueError): CudaPacer(None,'cuda:0')

    def test_longer_pause_occurs_only_after_synchronized_work(self):
        now=[0.];events=[]
        def sync(device):events.append('sync');now[0]+=.003
        def sleep(seconds):events.append(('sleep',seconds));now[0]+=seconds
        with patch.dict(os.environ,{'HUMAN_FLY_GPU_PACING_REQUIRED':'1','HUMAN_FLY_GPU_SLEEP_SECONDS':'.01'},clear=True):
            p=CudaPacer(SimpleNamespace(cuda=SimpleNamespace(synchronize=sync)),'cuda:0',clock=lambda:now[0],sleep=sleep)
            for _ in range(4):
                with p.block():pass
            self.assertEqual(events,['sync','sync',('sleep',.01),'sync','sync',('sleep',.01)])
            self.assertAlmostEqual(p.report()['measured_sleep_seconds'],.02)
