"""Paired saved-review contrasts across two explicitly declared common campaigns."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from human_fly.common_evaluation import CONDITIONS, clustered_summary
from human_fly.common_review_batch import digest
from scripts.build_common_student_review import ROOT, COLORS, LABELS
from scripts import build_common_student_review as viewer
from scripts.common_campaign_entry import validate_campaign
from scripts.run_common_student_batch import next_segment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kinds', nargs='+', choices=('graph', 'mlp', 'gru'), required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--low-campaign', type=Path, required=True)
    parser.add_argument('--high-campaign', type=Path, required=True)
    parser.add_argument('--low-dose', type=int, required=True)
    parser.add_argument('--high-dose', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.kinds)) != len(args.kinds):
        raise ValueError('Duplicate architecture')
    if not args.output.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('Keep results within this campaign')
    if args.output.exists():
        raise ValueError('Preserve previous reports')
    if not 0 < args.low_dose < args.high_dose:
        raise ValueError('Require increasing positive data doses')
    campaigns = {args.low_dose: args.low_campaign, args.high_dose: args.high_campaign}
    specs = {dose: validate_campaign(path) for dose, path in campaigns.items()}
    assert specs[args.low_dose]['qualification_sha256'] == specs[args.high_dose]['qualification_sha256']
    comparisons, evidence = {}, {}
    for kind in args.kinds:
        reviews = {}
        normalizations = []
        exposure = []
        for dose, campaign in campaigns.items():
            spec = specs[dose]
            run_root = campaign.parent
            run = f'{kind}-{dose}-{args.seed}'
            choice = next_segment(run_root, run, digest(campaign), spec['runs'][run]['target_updates'])
            if not choice['complete']:
                raise ValueError(f'Only fixed complete endpoints: {run}')
            previous = viewer.ROOT
            try:
                viewer.ROOT = run_root
                review = viewer.read_review(Path(choice['training']))
            finally:
                viewer.ROOT = previous
            config = review['config']
            assert config['kind'] == kind and config['seed'] == args.seed
            packed = Path(config['data'])/'report.json'
            assert digest(packed) == config['data_report_sha256']
            data = json.loads(packed.read_text())
            assert data['completed'] and data['rows'] == dose
            normalizations.append(data['normalization_sha256'])
            exposure.append((review['endpoint']['updates'], review['endpoint']['target_frames']))
            reviews[dose] = review
            evidence[run] = dict(training=choice['training'], checkpoint_sha256=review['endpoint']['checkpoint_sha256'],
                report=str(review['folder'] / 'report.json'), report_sha256=digest(review['folder'] / 'report.json'),
                cases=review['report']['completed_cases'], identity=review['report']['identity'])
        assert len(set(normalizations)) == len(set(exposure)) == 1, 'Unmatched normalization or exposure'
        comparisons[kind] = {}
        for condition in CONDITIONS:
            low = [r for r in reviews[args.low_dose]['rows'] if r['case']['condition'] == condition]
            high = [r for r in reviews[args.high_dose]['rows'] if r['case']['condition'] == condition]
            paired = clustered_summary(high, reference=low)
            assert len(low) == len(high) == 100 and paired['source_clusters'] == 10
            # Independent arithmetic check of the equal-size source groups.
            expected = np.mean([r['outcome']['time'] for r in high]) - np.mean([r['outcome']['time'] for r in low])
            np.testing.assert_allclose(paired['estimates']['restricted_mean_seconds']['mean'], expected, atol=1e-12)
            comparisons[kind][condition] = dict(difference=paired,
                low=reviews[args.low_dose]['report']['conditions'][condition],
                high=reviews[args.high_dose]['report']['conditions'][condition])
    args.output.mkdir(parents=True, exist_ok=False)
    metrics = [('restricted_mean_seconds', 'Failure-free time difference (s)'),
               ('forward_progress_m', 'Forward progress difference (m)'),
               ('mean_com_velocity_error_m_s', 'COM velocity error difference (m/s)')]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout='constrained')
    for axis, (key, label) in zip(axes, metrics):
        for i, kind in enumerate(args.kinds):
            values = [comparisons[kind][c]['difference']['estimates'][key] for c in CONDITIONS]
            means = np.array([v['mean'] for v in values])
            bounds = np.array([v['cluster_percentile_95'] for v in values])
            x = np.arange(len(CONDITIONS)) + (i - (len(args.kinds)-1)/2) * .18
            axis.errorbar(x, means, yerr=np.maximum(0, [means-bounds[:, 0], bounds[:, 1]-means]),
                          fmt='o', capsize=4, color=COLORS[kind], label=LABELS[kind])
        axis.axhline(0, color='#777777', lw=1, ls='--')
        axis.set(xticks=np.arange(len(CONDITIONS)), xticklabels=CONDITIONS, ylabel=label)
        axis.grid(axis='y', alpha=.2)
    axes[-1].legend(fontsize=8)
    fig.suptitle(f'{args.high_dose:,} minus {args.low_dose:,} teacher rows · identical optimizer exposure · training seed {args.seed}\n'
                 '100 paired cases/condition; 10 source clusters; pointwise 95% bootstrap intervals')
    fig.savefig(args.output / 'data-dose-differences.png', dpi=160)
    fig.savefig(args.output / 'data-dose-differences.svg')
    plt.close(fig)
    report = dict(complete=True, generated_at=datetime.now(ZoneInfo('Europe/Tallinn')).isoformat(),
        seed=args.seed, kinds=args.kinds, contrast=f'{args.high_dose} minus {args.low_dose} admitted teacher rows',
        campaign_sha256={str(path):digest(path) for path in campaigns.values()}, evidence=evidence, comparisons=comparisons,
        new_physical_decisions=0, optimizer_updates=0, model_inference_calls=0,
        limitations=['One training seed; no pooled training-seed conclusion.',
            'Ten source trajectory families, not 100 independent source trajectories.',
            'Intervals are pointwise exploratory summaries; no multiplicity correction or promotion gate.',
            'Longer survival/progress is not established recovery; pre-pulse failures remain included.',
            'Fixed update/target exposure, not matched epochs or evidence of convergence.'],
        source_sha256={p: digest(p) for p in (__file__, 'human_fly/common_evaluation.py',
            'human_fly/evaluation_statistics.py', 'scripts/build_common_student_review.py')})
    (args.output / 'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({kind: {condition: comparisons[kind][condition]['difference']['estimates']['restricted_mean_seconds']
                            for condition in CONDITIONS} for kind in args.kinds}), flush=True)


if __name__ == '__main__':
    main()
