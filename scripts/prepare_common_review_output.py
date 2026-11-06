"""Prepare reporting directories without changing the sealed native reviewer."""
import argparse
import json
from pathlib import Path
import time

from human_fly.common_review_batch import completed_endpoint, completed_case, digest

CAMPAIGN = Path('artifacts/repertoire/common-students-20261106/campaign.json')
QUAL = Path('artifacts/verification/common-native-review-20261106')
RUNNER = Path('scripts/review_common_student.py')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit-report-failure-sha256')
    args = parser.parse_args(); started = time.monotonic()
    _, endpoint, _ = completed_endpoint(args.training, CAMPAIGN)
    qualification = json.loads((QUAL/'report.json').read_text())
    assert qualification['passed']
    assert digest(QUAL/'cases.json') == qualification['cases_sha256']
    identity = dict(checkpoint_sha256=endpoint['checkpoint_sha256'], campaign_sha256=digest(CAMPAIGN),
                    run=endpoint['run'], cases_sha256=qualification['cases_sha256'],
                    qualification_sha256=digest(QUAL/'report.json'), runner_sha256=digest(RUNNER),
                    batch_source_sha256=digest('human_fly/common_review_batch.py'))
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    if (root/'identity.json').exists():
        assert json.loads((root/'identity.json').read_text()) == identity
    else:
        if list(root.iterdir()): raise ValueError('Cannot adopt an unidentified directory')
        (root/'identity.json').write_text(json.dumps(identity, indent=2)+'\n')
    (root/'segments').mkdir(exist_ok=True)
    report = dict(prepared=True, identity=identity, physics_decisions=0, model_inference=0,
                  source_sha256=digest(__file__), reviewer_unchanged=True)
    failure = root/'failure.json'
    if args.audit_report_failure_sha256:
        assert digest(failure) == args.audit_report_failure_sha256
        failed = json.loads(failure.read_text())
        assert failed['error'] == "FileNotFoundError(2, 'No such file or directory')"
        assert "write_json(root/'segments'/(stamp+'.json'), summary)" in failed['traceback']
        assert str(root/'segments') in failed['traceback']
        matrix = json.loads((QUAL/'cases.json').read_text())['cases']
        folders = {p.name for p in (root/'cases').iterdir() if p.is_dir()}
        expected = {c['id']: c for c in matrix}
        assert folders <= set(expected) and len(folders) == failed['completed_cases']
        verified = []
        for name in sorted(folders):
            row = completed_case(root/'cases'/name, expected[name], identity)
            verified.append(dict(case=name, metrics_sha256=digest(root/'cases'/name/'metrics.json'),
                                 successful_decisions=row['successful_decisions']))
        # Preserve the exact original failure bytes. This is an explicit repair
        # of post-collection serialization, never a fabricated normal deadline.
        archive = root/'diagnostics/report-write-failure.json'
        archive.parent.mkdir(exist_ok=True)
        if archive.exists(): raise ValueError('Existing failure archive requires review')
        report.update(recovery_reason='post-physics segment-report write failed; all completed shards verified',
                      archived_failure=str(archive), failure_sha256=args.audit_report_failure_sha256,
                      verified_cases=verified, allowed_resume=True, no_normal_deadline_result_created=True)
        # Write evidence before moving the original marker out of the active path.
        report['elapsed_seconds'] = time.monotonic()-started
        receipt = root/'segments/report-directory-repair.json'
        if receipt.exists(): raise ValueError('Repair receipt already exists')
        receipt.write_text(json.dumps(report, indent=2)+'\n')
        failure.rename(archive)
        assert digest(archive) == args.audit_report_failure_sha256
    elif failure.exists():
        raise ValueError('An existing review failure needs explicit evidence-based repair')
    else:
        report['elapsed_seconds'] = time.monotonic()-started
        (root/'segments/directory-prepared.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'verified_cases'}), flush=True)


if __name__ == '__main__': main()
