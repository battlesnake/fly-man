import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from human_fly.mocap import read_bvh


SAMPLE = '''HIERARCHY
ROOT Hips
{
 OFFSET 0 0 0
 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
 JOINT Knee
 {
  OFFSET 1 0 0
  CHANNELS 3 Zrotation Xrotation Yrotation
  End Site { OFFSET 0 1 0 }
 }
}
MOTION
Frames: 3
Frame Time: 0.5
0 0 0 90 90 0 0 0 0
1 0 0 90 90 0 0 0 0
2 0 0 90 90 0 0 0 0
'''


class MocapTests(unittest.TestCase):
    def load(self, text=SAMPLE):
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as root:
            p = Path(root) / 'fixture.bvh'; p.write_text(text)
            return read_bvh(p)

    def test_channel_order_and_parent_rotation(self):
        clip = self.load(); p, r = clip.world()
        # Rz(90) Rx(90): x maps to y, y maps to z.
        np.testing.assert_allclose(p[0], [[0, 0, 0], [0, 1, 0], [0, 1, 1]], atol=1e-12)
        np.testing.assert_allclose(p[-1] - p[0], [[2, 0, 0]] * 3, atol=1e-12)

    def test_speed_changes_velocity_not_pose_path(self):
        clip = self.load()
        for speed in (.9, 1., 1.1):
            fast = clip.resample(speed=speed, dt=.1)
            p, _ = fast.world()
            np.testing.assert_allclose(np.diff(p[:, 0, 0]) / fast.dt, 2 * speed, atol=1e-12)
            np.testing.assert_allclose(p[:, 2] - p[:, 0], np.tile([0, 1, 1], (len(p), 1)), atol=1e-12)

    def test_slerp_shortest_path(self):
        text = SAMPLE.replace('90 90 0', '0 0 0').replace('2 0 0 0 0 0', '2 0 0 180 0 0')
        clip = self.load(text)
        half = clip.resample(dt=.25)
        p, _ = half.world()
        np.testing.assert_allclose(p[3, 1] - p[3, 0], [0, 1, 0], atol=1e-12)

    def test_bad_inputs_rejected(self):
        for text in (SAMPLE.replace('Frames: 3', 'Frames: 4'), SAMPLE.replace('Frame Time: 0.5', 'Frame Time: 0'),
                     SAMPLE.replace('Xposition', 'Qposition'), SAMPLE.replace('1 0 0 90', 'nan 0 0 90')):
            with self.assertRaises(ValueError):
                self.load(text)
        clip = self.load()
        for speed in (0, -1, np.nan):
            with self.assertRaises(ValueError):
                clip.resample(speed=speed)
        with self.assertRaises(ValueError):
            clip.sample([clip.duration + .01])


if __name__ == '__main__':
    unittest.main()
