import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from human_fly.cuda import configure_allocator
from human_fly.runtime import GPU_UUID


class FakeCuda:
    fraction = 1.
    def is_available(self): return True
    def device_count(self): return 1
    def get_device_properties(self, device): return SimpleNamespace(total_memory=16_000_000_000)
    def set_per_process_memory_fraction(self, fraction, device): self.fraction = fraction
    def get_per_process_memory_fraction(self, device): return self.fraction


class CudaGuardTests(unittest.TestCase):
    def test_no_cuda_access_without_supervised_device(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                configure_allocator(SimpleNamespace())

    def test_installs_small_cap_and_rejects_oversized_request_before_device_access(self):
        env = {'HUMAN_FLY_DEVICE':'cuda:0', 'CUDA_VISIBLE_DEVICES':GPU_UUID,
               'HUMAN_FLY_TORCH_LIMIT_BYTES':'6000000000'}
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaises(ValueError):
                configure_allocator(SimpleNamespace(), 7_000_000_000)
            fake = SimpleNamespace(cuda=FakeCuda())
            report = configure_allocator(fake)
            self.assertEqual(report['allocator_limit_bytes'], 512_000_000)
            self.assertEqual(fake.cuda.fraction, .032)


if __name__ == '__main__':
    unittest.main()
