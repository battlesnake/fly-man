"""Route a separate data-dose campaign through the unchanged qualified tools."""
import argparse
import importlib
import json
from pathlib import Path
import sys

from human_fly.common_review_batch import digest

ORIGINAL = Path('artifacts/repertoire/common-students-20261106/campaign.json')
ROUTES = {
    'fit-batch': ('scripts.run_common_student_batch', 'ROOT'),
    'prepare-review': ('scripts.prepare_common_review_output', 'CAMPAIGN'),
    'review': ('scripts.review_common_student', 'CAMPAIGN'),
    'viewer': ('scripts.build_common_student_review', 'ROOT'),
}


def validate_campaign(campaign):
    campaign = Path(campaign)
    spec = json.loads(campaign.read_text())
    baseline = json.loads(ORIGINAL.read_text())
    if spec['version'] != baseline['version'] or not spec['declared_before_training']:
        raise ValueError('Undeclared or incompatible common campaign')
    if campaign.resolve() != ORIGINAL.resolve():
        if spec.get('extension_of_sha256') != digest(ORIGINAL):
            raise ValueError('Unidentified campaign extension')
        if spec['qualification_sha256'] != baseline['qualification_sha256']:
            raise ValueError('Changed common learning qualification')
        for path, expected in baseline['source_sha256'].items():
            if spec['source_sha256'].get(path) != expected:
                raise ValueError(f'Changed original method identity: {path}')
    for path, expected in spec['source_sha256'].items():
        if digest(path) != expected:
            raise ValueError(f'Changed campaign source: {path}')
    for path, expected in spec['pause_marker_sha256'].items():
        if digest(path) != expected:
            raise ValueError('Pause/hold changed')
    return spec


def dispatch(tool, campaign, argv):
    validate_campaign(campaign)
    module_name, attribute = ROUTES[tool]
    module = importlib.import_module(module_name)
    previous = getattr(module, attribute)
    previous_argv = sys.argv
    try:
        # Only identity/output routing changes. PREP, qualification, cases,
        # body, model, optimizer, recorder and evaluation semantics stay fixed.
        value = Path(campaign) if attribute == 'CAMPAIGN' else Path(campaign).parent
        setattr(module, attribute, value)
        sys.argv = [module_name, *argv]
        return module.main()
    finally:
        setattr(module, attribute, previous)
        sys.argv = previous_argv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tool', choices=ROUTES)
    parser.add_argument('--campaign', type=Path, required=True)
    args, remaining = parser.parse_known_args()
    dispatch(args.tool, args.campaign, remaining)


if __name__ == '__main__':
    main()
