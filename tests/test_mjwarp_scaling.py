import unittest
from scripts.benchmark_mjwarp import AllocationBudget, distribution, supervised_vram_sample


class FakeAllocator:
    memory_kind = 'fake'
    deallocate_requires_context_guard = False
    def __init__(self): self.calls = 0
    def allocate(self, size):
        self.calls += 1
        if size == 13: raise RuntimeError('allocation failed')
        return self.calls
    def deallocate(self, ptr, size): pass


class ScalingTests(unittest.TestCase):
    def test_refuses_before_device_allocation_and_reclaims(self):
        base = FakeAllocator(); guarded = AllocationBudget(base, 100)
        ptr = guarded.allocate(75)
        with self.assertRaises(MemoryError): guarded.allocate(26)
        self.assertEqual(base.calls, 1)
        guarded.deallocate(ptr, 75)
        guarded.allocate(100)
        self.assertEqual((guarded.live, guarded.peak), (100, 100))

    def test_failed_allocation_does_not_consume_budget(self):
        guarded = AllocationBudget(FakeAllocator(), 100)
        with self.assertRaises(RuntimeError): guarded.allocate(13)
        self.assertEqual((guarded.live, guarded.peak), (0, 0))

    def test_timing_units_and_invalid_samples(self):
        stats = distribution([.001, .003])
        self.assertEqual(stats['p50_ms'], 2.)
        self.assertEqual(stats['total_seconds'], .004)
        for values in ([], [-1], [float('nan')]):
            with self.assertRaises(ValueError): distribution(values)

    def test_supervisor_sample_identity_freshness_and_failure(self):
        from datetime import datetime, timezone
        rows=[dict(event='start',gpu=True,supervisor_pid=12,supervisor_start_ticks='345',cgroup='/owned'),
              dict(event='vram',time=datetime.fromtimestamp(1000,timezone.utc).isoformat(),used_bytes=1234)]
        self.assertEqual(supervised_vram_sample(rows,12,'345','/owned',1001),1234)
        for pid,ticks,group,now in [(13,'345','/owned',1001),(12,'346','/owned',1001),
                                    (12,'345','/other',1001),(12,'345','/owned',1004)]:
            with self.assertRaises(RuntimeError):supervised_vram_sample(rows,pid,ticks,group,now)
        with self.assertRaises(RuntimeError):supervised_vram_sample(rows+[dict(event='error')],12,'345','/owned',1001)
