"""One explicit fresh retry after a supervision interruption; no failed restore."""
import argparse
import json
from pathlib import Path
import sys

from human_fly.common_review_batch import digest
from scripts.common_campaign_entry import validate_campaign
from scripts.run_common_student_batch import next_segment


def validate_receipt(path):
    record = json.loads(Path(path).read_text())
    if record['version'] != 'common-supervision-fresh-retry-v1' or not record['fresh_only']:
        raise ValueError('Require the explicit fresh-retry declaration')
    if record['maximum_fresh_attempts'] != 1:
        raise ValueError('No unbounded retry selection')
    spec = validate_campaign(record['campaign'])
    assert digest(record['campaign']) == record['campaign_sha256']
    for name, expected in record['preserved_files'].items():
        assert digest(name) == expected, name
    assert record['run'] in spec['runs']
    failure = json.loads(Path(record['failure_file']).read_text())
    assert failure['run'] == record['run'] and failure['reason'] == 'failed-or-signalled'
    assert failure['error'] == "InterruptedError('Training signal 15')"
    assert record['failure_file'] in record['preserved_files']
    assert not (Path(record['failure_file']).parent/'result.json').exists()
    runtime = [json.loads(x) for x in Path(record['runtime']).read_text().splitlines()]
    assert runtime[-1]['event'] == 'finish' and runtime[-1]['reason'] == 'supervision_error'
    assert any(x.get('event') == 'error' and 'nvidia-smi' in x['detail'] and 'timed out after 3 seconds' in x['detail'] for x in runtime)
    assert Path(record['retry_root']).resolve() == Path(record['campaign']).parent.resolve()/'fresh-retry-1'
    return record, spec


def choose(record, root, run, spec_hash, target):
    """Only the one declared interrupted run gets a separate fresh output tree."""
    if Path(root).resolve() != Path(record['campaign']).parent.resolve() or spec_hash != record['campaign_sha256']:
        raise ValueError('Retry routing requires the unchanged original campaign')
    destination = record['retry_root'] if run == record['run'] else root
    # Unmodified selection refuses failed, signalled or missing-result attempts.
    # The original failed directory is never a source of weights or optimizer state.
    return next_segment(destination, run, spec_hash, target)


def dispatch(receipt, output, seconds):
    record, _ = validate_receipt(receipt)
    module = __import__('scripts.run_common_student_batch', fromlist=['main'])
    old_root, old_selector, old_argv = module.ROOT, module.next_segment, sys.argv
    try:
        module.ROOT = Path(record['campaign']).parent
        module.next_segment = lambda root, run, identity, target: choose(record, root, run, identity, target)
        sys.argv = [module.__name__, '--output', str(output), '--seconds', str(seconds)]
        return module.main()
    finally:
        module.ROOT, module.next_segment, sys.argv = old_root, old_selector, old_argv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seconds',type=float,default=1440)
    args=parser.parse_args();dispatch(args.receipt,args.output,args.seconds)


if __name__=='__main__':main()
