import unittest
from unittest.mock import patch

from scripts import review_mobility as base
from scripts import review_recurrent_mobility as routed


class RoutingTests(unittest.TestCase):
    def test_only_identity_and_endpoint_routing_change(self):
        names = ('ROOT', 'load_spec', 'load_complete_actor', 'NATIVE', 'SOURCES')
        original = {k: getattr(base, k) for k in names}
        methods = {k: getattr(base, k) for k in ('record_mobility_case', 'saved_and_remaining',
                    'prepare_output', 'summarize', 'PLAN', 'QUAL', 'VIEWER')}
        with routed.recurrent_routing():
            self.assertEqual(base.ROOT, routed.ROOT)
            self.assertIs(base.load_spec, routed.load_spec)
            self.assertIs(base.load_complete_actor, routed.load_complete_actor)
            self.assertEqual(base.NATIVE, routed.NATIVE)
            self.assertNotEqual(base.NATIVE, original['NATIVE'])
            self.assertTrue(set(routed.SOURCES).issubset(base.SOURCES))
            for name, value in methods.items(): self.assertIs(getattr(base, name), value)
        for name, value in original.items(): self.assertIs(getattr(base, name), value)

    def test_missing_native_gate_refuses_before_weights_or_physics(self):
        original_root = base.ROOT
        def qualification(folder):
            if folder == routed.NATIVE:
                raise ValueError('Recurrent native evaluation qualification still pending')
            return {'passed': True}
        with patch.dict('os.environ', {'CUDA_VISIBLE_DEVICES': ''}), \
             patch('sys.argv', ['review', '--training', 'not-a-complete-endpoint']), \
             patch.object(base, 'checked_qualification', side_effect=qualification), \
             patch.object(routed, 'load_complete_actor') as loader, \
             patch.object(base, 'MobilityReviewWorld') as world:
            with self.assertRaisesRegex(ValueError, 'still pending'): routed.main()
            loader.assert_not_called(); world.assert_not_called()
        self.assertIs(base.ROOT, original_root)


if __name__ == '__main__': unittest.main()
