"""Exercise actual campaign CLI routing with identifier fixtures, no physics."""
import json
import os
from pathlib import Path
import subprocess
import time

from human_fly.common_review_batch import digest

ROOT = Path('artifacts/verification/common-campaign-routing-20261106')
BASE = Path('artifacts/repertoire/common-students-20261106')
SOURCES = ('scripts/common_campaign_entry.py', 'scripts/declare_common_large_campaign.py',
           __file__, 'tests/test_common_campaign_entry.py', 'ops/common-large-student-campaign-20261106.md')


def main():
    ROOT.mkdir(parents=True, exist_ok=False)
    began = time.monotonic()
    report = dict(passed=False, new_physical_decisions=0, optimizer_updates=0,
                  fixtures_are_not_actor_weights=True, commands=[])
    try:
        unit_log = Path('artifacts/runtime/common-campaign-routing-tests-20261106-console.log')
        assert 'Ran 3 tests' in unit_log.read_text() and '\nOK\n' in unit_log.read_text()
        original = BASE / 'campaign.json'
        spec = json.loads(original.read_text())
        spec['extension_of_sha256'] = digest(original)
        spec['engineering_identifier_fixture_only'] = True
        spec['runs']['identifier-fixture'] = dict(target_updates=1)
        spec['runs']['incomplete-fixture'] = dict(target_updates=1)
        spec['source_sha256'].update({p: digest(p) for p in SOURCES})
        fixture = ROOT / 'fixture'; fixture.mkdir()
        campaign = fixture / 'campaign.json'
        campaign.write_text(json.dumps(spec, indent=2) + '\n')
        for name, complete in (('identifier-fixture', True), ('incomplete-fixture', False)):
            folder = fixture / 'runs' / name / 'training'; folder.mkdir(parents=True)
            checkpoint = folder / 'checkpoint.pt'
            checkpoint.write_bytes(b'IDENTIFIER FIXTURE ONLY; NOT A TORCH CHECKPOINT OR ACTOR')
            (folder / 'result.json').write_text(json.dumps(dict(complete=complete, run=name,
                updates=1 if complete else 0, target_updates=1, spec_sha256=digest(campaign),
                checkpoint_sha256=digest(checkpoint))) + '\n')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        def call(name, tool, args, error=None):
            command = ['.venv/bin/python', '-m', 'scripts.common_campaign_entry', tool,
                       '--campaign', str(campaign), *args]
            done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=90)
            (ROOT / (name + '.log')).write_text(done.stdout + done.stderr)
            if error is None:
                assert done.returncode == 0, done.stderr
            else:
                assert done.returncode != 0 and error in done.stderr, done.stderr
            report['commands'].append(dict(name=name, command=command, returncode=done.returncode,
                expected_refusal=error, log_sha256=digest(ROOT / (name + '.log'))))
        output = fixture / 'prepared'
        call('prepare', 'prepare-review', ['--training', str(fixture / 'runs/identifier-fixture/training'),
                                         '--output', str(output)])
        identity = json.loads((output / 'identity.json').read_text())
        assert identity['campaign_sha256'] == digest(campaign)
        assert (output / 'segments/directory-prepared.json').exists()
        call('incomplete-review', 'review', ['--training', str(fixture / 'runs/incomplete-fixture/training'),
                                            '--output', str(fixture / 'must-not-exist')],
             error='Only a complete, nonfailed fixed endpoint')
        assert not (fixture / 'must-not-exist').exists()
        call('cross-campaign', 'prepare-review', ['--training', str(BASE / 'runs/graph-160000-61106111/training'),
                                                  '--output', str(fixture / 'must-not-exist')],
             error='Changed campaign')
        assert not (fixture / 'must-not-exist').exists()
        call('cpu-fit-refusal', 'fit-batch', ['--output', str(fixture / 'must-not-exist'), '--seconds', '120'],
             error='Batch requires the qualified unpaced GPU supervisor')
        assert not (fixture / 'must-not-exist').exists()
        report.update(passed=True, unit_tests=3, actual_cli_checks=4,
                      original_campaign_sha256=digest(original), fixture_campaign_sha256=digest(campaign),
                      source_sha256={p: digest(p) for p in SOURCES})
    except BaseException as error:
        report['error'] = repr(error)
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - began
        (ROOT / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
