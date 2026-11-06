"""Continue verified teacher shards after the summary-directory output failure."""
import argparse
import json
from pathlib import Path
import sys

from human_fly.common_review_batch import digest

RECEIPT = Path('artifacts/verification/common-teacher-output-repair-20261106/report.json')


def verify():
    report = json.loads(RECEIPT.read_text())
    if not report['passed'] or report['new_physical_decisions'] != 0:
        raise ValueError('Require the saved-shard output-repair audit')
    for path, expected in report['preserved_files'].items():
        if digest(path) != expected:
            raise ValueError(f'Changed preserved evidence: {path}')
    for path, expected in report['source_sha256'].items():
        if digest(path) != expected:
            raise ValueError(f'Changed repair source: {path}')
    root = Path(report['recovered_root'])
    if not (root/'segments').is_dir():
        raise ValueError('Missing summary destination')
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=1200)
    args = parser.parse_args()
    root = verify()
    # The qualified recorder, case matrix, teacher and guards remain unchanged.
    from scripts import review_common_teacher as original
    old_root, old_argv = original.ROOT, sys.argv
    try:
        original.ROOT = root
        sys.argv = [original.__name__, '--seconds', str(args.seconds)]
        original.main()
    finally:
        original.ROOT, sys.argv = old_root, old_argv


if __name__ == '__main__':
    main()
