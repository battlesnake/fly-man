"""Refuse accidental method changes before creating any output or loading assets."""
import contextlib
import io
import unittest
from unittest.mock import patch
from human_fly.vector_ppo import main


class WideActorBatchGuards(unittest.TestCase):
    def reject(self, flags, message):
        with patch('sys.argv', ['vector_ppo', '--output', '/not-created', *flags]), contextlib.redirect_stderr(io.StringIO()) as output:
            with self.assertRaises(SystemExit) as error:
                main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn(message, output.getvalue())

    def test_coordinate_temporal_requires_declared_correlation(self):
        self.reject(['--coordinate-readout','--native-physics','--readout-warmstart',
            '--long-credit','--wide-actor-batch','--recovery-prefix-bank','unused',
            '--coordination-basis','unused','--temporal-rho','.8'], 'declared rho=.9')

    def test_coordinate_temporal_refuses_legacy_qualification_directory(self):
        flags=['--coordinate-readout','--native-physics','--readout-warmstart',
            '--long-credit','--wide-actor-batch','--recovery-prefix-bank','unused',
            '--coordination-basis','unused','--temporal-rho','.9','--audit-credit-collection',
            '--audit-temporal-collection','--steps','3072','--rollout','256','--epochs','3',
            '--warmup','2','--seed','3511','--output','artifacts/verification/prefix-coordinate-ppo-20261104/prefix']
        self.reject(flags, 'declared 3072/4096 qualification')

    def test_requires_declared_prefix_method(self):
        self.reject(['--wide-actor-batch'], 'declared lambda=1 prefix method')

    def test_cannot_change_critic_batch(self):
        self.reject(['--wide-actor-batch', '--long-credit', '--recovery-prefix-bank', 'unused', '--batch', '512'], 'critic batch 128')

    def test_old_short_qualification_does_not_admit_new_method(self):
        self.reject(['--wide-actor-batch', '--long-credit', '--recovery-prefix-bank', 'unused', '--audit-credit-collection', '--steps', '768'], 'declared 3072/4096 qualification')

    def test_engineering_output_cannot_be_selectable(self):
        self.reject(['--wide-actor-batch', '--long-credit', '--recovery-prefix-bank', 'unused', '--audit-credit-collection',
                     '--steps', '4096', '--rollout', '256', '--epochs', '3', '--warmup', '2', '--seed', '3511'],
                    'declared 3072/4096 qualification')


if __name__ == '__main__':
    unittest.main()
