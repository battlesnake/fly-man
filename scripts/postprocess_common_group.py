"""Run existing saved-data contrast, gallery and software checks in one CPU job."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from human_fly.common_review_batch import digest
from scripts.common_campaign_entry import validate_campaign
from scripts.run_common_student_batch import next_segment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--dose', type=int, required=True)
    parser.add_argument('--gallery-dose', type=int, help='Defaults to the higher comparison dose')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--low-campaign', type=Path, required=True)
    parser.add_argument('--low-dose', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--contrast-output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.contrast_output.exists():
        raise ValueError('Preserve completed or partial postprocessing; do not rerun it')
    # The existing selector refuses failed original runs. The one seed2 retry
    # already has its own completed, receipt-checked analysis and gallery.
    spec = validate_campaign(args.campaign)
    training = []
    for kind in ('graph', 'mlp', 'gru'):
        run = f'{kind}-{args.gallery_dose or args.dose}-{args.seed}'
        choice = next_segment(args.campaign.parent, run, digest(args.campaign),
                              spec['runs'][run]['target_updates'])
        if not choice['complete']:
            raise ValueError('Require all fixed training endpoints')
        path = Path(choice['training'])
        report = json.loads((path.parent/'development/report.json').read_text())
        if not report['complete'] or report['completed_cases'] != 500:
            raise ValueError('Require all completed physical reviews')
        training.append(str(path))
    # Each existing tool performs its original full identity/file checks.
    subprocess.run(['.venv/bin/python', '-m', 'scripts.compare_common_campaigns',
        '--kinds', 'graph', 'mlp', 'gru', '--seed', str(args.seed),
        '--low-campaign', str(args.low_campaign), '--high-campaign', str(args.campaign),
        '--low-dose', str(args.low_dose), '--high-dose', str(args.dose),
        '--output', str(args.contrast_output)], check=True, timeout=90)
    subprocess.run(['.venv/bin/python', '-m', 'scripts.common_campaign_entry', 'viewer',
        '--campaign', str(args.campaign), '--training', *training,
        '--output', str(args.output)], check=True, timeout=90)
    count = json.loads((args.output/'build.json').read_text())['clips']
    env = dict(os.environ, HUMAN_FLY_BROWSER_HTTP='1', HUMAN_FLY_BROWSER_TRACE='1',
        HUMAN_FLY_CDP_TIMEOUT_MS='60000', HUMAN_FLY_SWIFTSHADER_MODE='swiftshader-webgl')
    subprocess.run(['node', 'scripts/check_mocap_preview.mjs', str(args.output), str(count),
        'physical', ','.join(map(str, range(count))), 'both'], env=env, check=True, timeout=210)
    print(json.dumps(dict(completed=True, clips=count, visual_inspection_pending=True,
        new_physical_decisions=0, actor_inference=0)), flush=True)


if __name__ == '__main__':
    main()
