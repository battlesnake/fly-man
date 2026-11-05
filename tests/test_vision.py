import unittest

import numpy as np

from human_fly.vision import VisionConfig, small_rgb


class VisionTests(unittest.TestCase):
    def test_area_average_preserves_mean_and_source(self):
        frame = np.zeros((128, 128, 3), np.uint8)
        frame[::2] = 255
        before = frame.copy()
        result = small_rgb(frame, VisionConfig(64, 64, 0, 0), np.random.default_rng(4))
        self.assertTrue(np.allclose(result, 128 / 255))
        np.testing.assert_array_equal(frame, before)

    def test_seeded_bounded_noise(self):
        frame = np.full((256, 256, 3), 100, np.uint8)
        cfg = VisionConfig()
        a = small_rgb(frame, cfg, np.random.default_rng(7))
        b = small_rgb(frame, cfg, np.random.default_rng(7))
        c = small_rgb(frame, cfg, np.random.default_rng(8))
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        self.assertLessEqual(float(np.abs(a - 100 / 255).max()), cfg.noise_bound + 1e-7)
        self.assertEqual(a.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
