import contextlib
import io
import unittest
from unittest.mock import patch
from human_fly.vector_ppo import main


class CoordinateGuards(unittest.TestCase):
    def reject(self,flags,message):
        with patch('sys.argv',['vector_ppo','--output','/not-created',*flags]),contextlib.redirect_stderr(io.StringIO()) as out:
            with self.assertRaises(SystemExit) as error:main()
        self.assertEqual(error.exception.code,2);self.assertIn(message,out.getvalue())

    def test_no_unqualified_gpu_or_default_method(self):
        self.reject(['--coordinate-readout'],'native wide-batch prefix method')

    def test_no_legacy_covariance_for_coordinates(self):
        self.reject(['--coordinate-readout','--native-physics','--readout-warmstart','--long-credit','--wide-actor-batch',
            '--recovery-prefix-bank','unused','--coordination-basis','unused','--exploration-covariance','unused'],'without legacy exploration')

    def test_no_basis_for_old_actor(self):
        self.reject(['--stability-readout','--coordination-basis','unused'],'Coordination basis requires coordinate actor')


if __name__=='__main__':unittest.main()
