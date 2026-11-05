"""Cooperative CUDA pacing; sleeps occur only after queued work completes."""
from contextlib import contextmanager
import os
import time


class CudaPacer:
    def __init__(self, torch, device, *, clock=time.perf_counter, sleep=time.sleep, synchronize=None):
        self.enabled = device == 'cuda:0' and os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED') == '1'
        self.torch, self.clock, self.sleep = torch, clock, sleep
        self.synchronize = synchronize if synchronize is not None else lambda: self.torch.cuda.synchronize(0)
        if not callable(self.synchronize):
            raise TypeError('A device synchronization callback must be callable')
        self.work_seconds = float(os.environ.get('HUMAN_FLY_GPU_WORK_SECONDS', '.005'))
        self.pause_seconds = float(os.environ.get('HUMAN_FLY_GPU_SLEEP_SECONDS', '.010'))
        if self.enabled and not (0 < self.work_seconds <= .020 and .001 <= self.pause_seconds <= 1):
            raise ValueError('Daytime pacing requires a work target of at most 20 ms and pauses of at least 1 ms')
        self.accumulated = self.total_work = self.total_sleep = self.max_block = 0.
        self.blocks = self.yields = 0
        self.minimum_pause = None
        if self.enabled:
            os.environ['HUMAN_FLY_GPU_PACING_READY'] = '1'

    @contextmanager
    def block(self):
        if not self.enabled:
            yield
            return
        started = self.clock()
        try:
            yield
        finally:
            self.synchronize()
            elapsed = self.clock()-started
            self.accumulated += elapsed
            self.total_work += elapsed
            self.max_block = max(self.max_block, elapsed)
            self.blocks += 1
            if self.accumulated >= self.work_seconds:
                before = self.clock()
                self.sleep(self.pause_seconds)
                pause = self.clock()-before
                self.total_sleep += pause
                self.minimum_pause = pause if self.minimum_pause is None else min(self.minimum_pause,pause)
                self.accumulated = 0.
                self.yields += 1

    def report(self):
        return {'enabled':self.enabled,'target_work_seconds':self.work_seconds,
                'requested_pause_seconds':self.pause_seconds,'synchronized_blocks':self.blocks,
                'yields':self.yields,'measured_sleep_seconds':self.total_sleep,
                'minimum_measured_pause_seconds':self.minimum_pause,
                'measured_block_seconds':self.total_work,'max_block_seconds':self.max_block,
                'scope':'Cooperative block-boundary pacing, not GPU preemption or a desktop-latency guarantee. Block timings include host work and CUDA synchronization.'}
