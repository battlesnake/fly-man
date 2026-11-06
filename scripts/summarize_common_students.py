"""Descriptive table of all 27 fixed endpoints and completed physical reviews."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

from human_fly.common_review_batch import completed_endpoint, digest
from scripts.common_campaign_entry import validate_campaign
from scripts.run_common_fresh_retry import choose, validate_receipt
from scripts.run_common_student_batch import next_segment

ROOT = Path('artifacts/repertoire/common-students-20261106')
CONDITIONS = ('calm', 'wind', 'lateral', 'back', 'mixed')
KINDS = ('graph', 'mlp', 'gru')
SEEDS = (61106111, 61106112, 61106113)
DOSES = (16000, 160000, 1600000)


def collect():
    campaigns = [ROOT/'campaign.json', ROOT/'large-dose/campaign.json']
    specs = {p: validate_campaign(p) for p in campaigns}
    retry_path = ROOT/'large-dose/fresh-retry-1/receipt.json'
    retry, _ = validate_receipt(retry_path)
    case_path = Path('artifacts/verification/common-native-review-20261106/cases.json')
    qualification = Path('artifacts/verification/common-native-review-20261106/report.json')
    evidence = {str(p): digest(p) for p in [*campaigns, retry_path, case_path, qualification]}
    expected = {f'{kind}-{dose}-{seed}' for kind in KINDS for dose in DOSES for seed in SEEDS}
    if set.union(*(set(spec['runs']) for spec in specs.values())) != expected:
        raise ValueError('Require the declared 27-cell comparison')
    rows, missing, exposure, normalization = [], [], set(), set()
    for campaign, spec in specs.items():
        for run, config in spec['runs'].items():
            if campaign == campaigns[1]:
                choice = choose(retry, campaign.parent, run, digest(campaign), config['target_updates'])
            else:
                choice = next_segment(campaign.parent, run, digest(campaign), config['target_updates'])
            if not choice['complete']:
                missing.append(run + ': incomplete training')
                continue
            training = Path(choice['training'])
            _, endpoint, _ = completed_endpoint(training, campaign)
            folder = training.parent/'development'
            if (folder/'failure.json').exists():
                raise ValueError(f'Failed physical review: {folder}')
            path = folder/'report.json'
            if not path.exists():
                missing.append(run + ': incomplete physical review')
                continue
            report = json.loads(path.read_text())
            identity = json.loads((folder/'identity.json').read_text())
            if not report['complete'] or report['completed_cases'] != 500:
                raise ValueError(f'Incomplete physical report: {path}')
            if report['identity'] != identity or identity['run'] != run:
                raise ValueError(f'Changed physical identity: {path}')
            for key, value in [('checkpoint_sha256', endpoint['checkpoint_sha256']),
                               ('campaign_sha256', digest(campaign)),
                               ('cases_sha256', digest(case_path)),
                               ('qualification_sha256', digest(qualification)),
                               ('runner_sha256', digest('scripts/review_common_student.py')),
                               ('batch_source_sha256', digest('human_fly/common_review_batch.py'))]:
                if identity[key] != value:
                    raise ValueError(f'Changed {key}: {path}')
            if report['all_teacher_calls'] != 0 or report['source_clusters'] != 10:
                raise ValueError(f'Unexpected teacher calls or source families: {path}')
            data_path = Path(config['data'])/'report.json'
            if digest(data_path) != config['data_report_sha256']:
                raise ValueError(f'Changed data: {data_path}')
            data = json.loads(data_path.read_text())
            dose = int(run.split('-')[1])
            if not data['completed'] or data['rows'] != dose:
                raise ValueError('Wrong data dose')
            exposure.add((endpoint['updates'], endpoint['target_frames']))
            normalization.add(data['normalization_sha256'])
            if set(report['conditions']) != set(CONDITIONS):
                raise ValueError('Missing or unexpected physical condition')
            conditions = {}
            for condition, result in report['conditions'].items():
                if result['cases'] != 100 or result['source_clusters'] != 10:
                    raise ValueError('Wrong condition size or clustering')
                values = {name: item['mean'] for name, item in result['estimates'].items()}
                if not all(math.isfinite(value) for value in values.values()):
                    raise ValueError('Nonfinite reported estimate')
                conditions[condition] = dict(**values, survivors=result['survivors'],
                    physical_falls=result['physical_falls'], invalids=result['invalid_trials'])
            rows.append(dict(run=run, kind=config['kind'], dose=dose, seed=config['seed'],
                training=str(training), report=str(path), report_sha256=digest(path),
                checkpoint_sha256=endpoint['checkpoint_sha256'], conditions=conditions))
            evidence[str(training/'result.json')] = digest(training/'result.json')
            evidence[str(path)] = digest(path)
    if missing:
        raise ValueError('Full comparison not ready: ' + '; '.join(missing))
    if len(rows) != 27 or exposure != {(16384, 1967150)} or len(normalization) != 1:
        raise ValueError('Unmatched endpoint exposure or normalization')
    rows.sort(key=lambda row: (row['dose'], KINDS.index(row['kind']), row['seed']))
    return dict(complete=True, generated_at=datetime.now(ZoneInfo('Europe/Tallinn')).isoformat(),
        models=27, physical_cases=13500, source_families=10, training_seeds=list(SEEDS),
        updates_each=16384, target_frames_each=1967150, normalization_sha256=normalization.pop(),
        rows=rows, evidence_sha256=evidence,
        survivors=sum(c['survivors'] for row in rows for c in row['conditions'].values()),
        invalids=sum(c['invalids'] for row in rows for c in row['conditions'].values()),
        new_physical_decisions=0, optimizer_updates=0, model_inference_calls=0,
        source_sha256={p: digest(p) for p in [__file__, 'scripts/run_common_fresh_retry.py',
            'scripts/run_common_student_batch.py', 'human_fly/common_review_batch.py']},
        limitations=['Descriptive report extraction; no new pooled interval or significance test.',
            'The same 500 cases and ten source families recur across models; not 13,500 independent starts.',
            'All models have matched target exposure, not matched epochs or proven convergence.',
            'No raw simulation traces reread here; immutable per-run physical verification is separate.',
            'Privileged expert-state data, not current-student DAgger. No wiring or recovery attribution.',
            'The original interrupted actor is preserved and excluded; its declared fresh replacement is used.'])


def markdown(report):
    lines = ['# Matched phase-free students: fixed endpoint results', '',
        '27 models; 500 development cases each, 100 per condition, 30-second horizon. '
        'Same 10 source families across models. MLP/GRU are diagnostic controls.', '',
        f"30-second survivors: **{report['survivors']}/13,500**. Numerical invalids: **{report['invalids']}**.", '',
        'Mean failure-free seconds by training seed (61106111 / 61106112 / 61106113):', '',
        '| Teacher rows | Model | Calm | Wind | Lateral | Back | Mixed |',
        '| ---: | --- | --- | --- | --- | --- | --- |']
    for dose in DOSES:
        for kind in KINDS:
            group = [r for r in report['rows'] if r['dose'] == dose and r['kind'] == kind]
            values = [' / '.join(f"{r['conditions'][c]['restricted_mean_seconds']:.2f}" for r in group)
                      for c in CONDITIONS]
            lines.append(f'| {dose:,} | {kind} | ' + ' | '.join(values) + ' |')
    lines += ['', 'All fits used 16,384 updates and 1,967,150 target frames with the same normalization. '
        'More data changes coverage and reuse; these runs do not establish convergence. '
        'Individual reports retain source-cluster intervals, progress, velocity error and full falls.', '',
        'This table is descriptive. It does not pool training-seed uncertainty or select a model. '
        'Student-state aggregation and null-wiring controls remain untested in this campaign.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('Use a new output directory inside the common campaign')
    report = collect()  # Refuse incomplete comparisons before creating output.
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    (args.output/'summary.md').write_text(markdown(report))
    print(json.dumps({k: report[k] for k in ['complete', 'models', 'physical_cases', 'survivors', 'invalids']}))


if __name__ == '__main__':
    main()
