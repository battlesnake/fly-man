import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from human_fly.common_review_batch import digest
from scripts import common_campaign_entry as entry


class CampaignRoutingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='common-routing-')
        self.root = Path(self.tmp.name)
        self.source = self.root / 'source.py'; self.source.write_text('fixed method')
        self.original = self.root / 'original.json'
        self.base = dict(version='common-student-campaign-v1', declared_before_training=True,
                         qualification_sha256='fixed', source_sha256={str(self.source): digest(self.source)},
                         pause_marker_sha256={})
        self.original.write_text(json.dumps(self.base))
        self.extension = self.root / 'new/campaign.json'; self.extension.parent.mkdir()
        self.extension.write_text(json.dumps(dict(**self.base, extension_of_sha256=digest(self.original))))
        self.patcher = patch.object(entry, 'ORIGINAL', self.original); self.patcher.start()

    def tearDown(self):
        self.patcher.stop(); self.tmp.cleanup()

    def test_routing_changes_only_campaign_or_root_and_restores_on_failure(self):
        for tool, (module_name, field) in entry.ROUTES.items():
            observed = {}
            def main():
                observed.update(field=getattr(module, field), args=sys.argv[:], prep=module.PREP)
                raise RuntimeError('deliberate downstream failure')
            module = SimpleNamespace(**{field: Path('old')}, PREP='unchanged', main=main)
            prior = sys.argv
            with patch.object(entry.importlib, 'import_module', return_value=module):
                with self.assertRaisesRegex(RuntimeError, 'deliberate'):
                    entry.dispatch(tool, self.extension, ['--seconds', '12'])
            self.assertEqual(observed['field'], self.extension if field == 'CAMPAIGN' else self.extension.parent)
            self.assertEqual(observed['args'], [module_name, '--seconds', '12'])
            self.assertEqual(observed['prep'], 'unchanged')
            self.assertEqual(getattr(module, field), Path('old'))
            self.assertIs(sys.argv, prior)

    def test_changed_original_source_identity_is_refused(self):
        changed = dict(self.base, extension_of_sha256=digest(self.original), source_sha256={})
        self.extension.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, 'original method identity'):
            entry.validate_campaign(self.extension)

    def test_wrong_parent_and_changed_source_bytes_are_refused(self):
        changed = dict(self.base, extension_of_sha256='wrong')
        self.extension.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, 'Unidentified'):
            entry.validate_campaign(self.extension)
        self.extension.write_text(json.dumps(dict(self.base, extension_of_sha256=digest(self.original))))
        self.source.write_text('changed method')
        with self.assertRaisesRegex(ValueError, 'Changed campaign source'):
            entry.validate_campaign(self.extension)


if __name__ == '__main__':
    unittest.main()
