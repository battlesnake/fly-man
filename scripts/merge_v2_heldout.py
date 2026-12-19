"""Merge condition-sharded eval_review_tracker v2 held-out runs into a single
canonical 400-case report with exact paired statistics, clustered summaries,
exact two-sided McNemar p-values, and review_extra_metrics impulse/first-pulse analysis.
"""
import argparse
import json
from pathlib import Path
import shutil

from scipy.stats import binomtest

from scripts.eval_review_tracker import paired, row_of, select
from scripts.eval_student import summarize
from scripts.review_extra_metrics import analyse

CASES_V2 = Path('artifacts/verification/common-native-review-v2-20261127/cases.json')


def collect_shards(shards: list[Path], out_dir: Path, expected_ids: set[str]):
    out_cases = out_dir / 'cases'
    out_cases.mkdir(parents=True, exist_ok=True)
    cfg = None
    seen = {}
    for shard in shards:
        scfg = json.loads((shard / 'config.json').read_text())
        if cfg is None:
            cfg = scfg
        else:
            assert scfg == cfg, f'Config mismatch between shards: {shard}'
        for mpath in sorted((shard / 'cases').glob('*/metrics.json')):
            cid = mpath.parent.name
            if cid not in expected_ids:
                continue
            seen[cid] = mpath

    missing = sorted(expected_ids - set(seen))
    if missing:
        raise RuntimeError(f'Missing {len(missing)} expected held-out cases (first 5: {missing[:5]})')

    metrics, rows = [], []
    for cid in sorted(expected_ids):
        src = seen[cid]
        dst_dir = out_cases / cid
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / 'metrics.json'
        if not dst.exists():
            shutil.copy2(src, dst)
        d = json.loads(dst.read_text())
        metrics.append(d)
        rows.append(row_of(d, d['elapsed_seconds']))

    (out_dir / 'config.json').write_text(json.dumps(cfg, indent=1))
    return cfg, metrics, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-shards', nargs='+', type=Path, required=True)
    p.add_argument('--base-out', type=Path, required=True)
    p.add_argument('--cand-shards', nargs='+', type=Path, required=True)
    p.add_argument('--cand-out', type=Path, required=True)
    p.add_argument('--cases', type=Path, default=CASES_V2)
    a = p.parse_args()

    expected = select(json.loads(a.cases.read_text())['cases'], 'calm,wind,lateral,back,mixed', split='heldout')
    expected_ids = {c['id'] for c in expected}
    assert len(expected_ids) == 400, len(expected_ids)

    b_cfg, b_metrics, b_rows = collect_shards(a.base_shards, a.base_out, expected_ids)
    b_report = dict(
        tracker=b_cfg['tracker'],
        config=b_cfg,
        rows=sorted(b_rows, key=lambda r: r['id']),
        summary=summarize(b_rows),
        extra_metrics=analyse(b_metrics),
    )
    b_rep_path = a.base_out / 'report.json'
    b_rep_path.write_text(json.dumps(b_report, indent=1))

    c_cfg, c_metrics, c_rows = collect_shards(a.cand_shards, a.cand_out, expected_ids)
    c_paired = paired(c_metrics, b_rep_path)
    for k, v in c_paired.items():
        g, l = v['tracker_only_survives'], v['baseline_only_survives']
        v['mcnemar_two_sided_p'] = float(binomtest(g, g + l, 0.5).pvalue) if (g + l) > 0 else 1.0

    c_report = dict(
        tracker=c_cfg['tracker'],
        config=c_cfg,
        rows=sorted(c_rows, key=lambda r: r['id']),
        summary=summarize(c_rows),
        paired=c_paired,
        extra_metrics=analyse(c_metrics),
    )
    c_rep_path = a.cand_out / 'report.json'
    c_rep_path.write_text(json.dumps(c_report, indent=1))

    compact = {
        'baseline_summary': b_report['summary'],
        'candidate_summary': c_report['summary'],
        'paired_heldout': {
            k: {
                x: v[x]
                for x in (
                    'n', 'events', 'baseline_events', 'falls', 'baseline_falls',
                    'invalid', 'baseline_invalid', 'tracker_only_survives',
                    'baseline_only_survives', 'mean_time_difference', 'mcnemar_two_sided_p',
                )
            }
            for k, v in c_paired.items()
            if k.endswith('/heldout')
        },
        'baseline_mixed_first_pulse': b_report['extra_metrics']['mixed']['first_pulse'],
        'candidate_mixed_first_pulse': c_report['extra_metrics']['mixed']['first_pulse'],
        'baseline_impulse_bins': {
            c: b_report['extra_metrics'][c]['by_first_pulse_impulse_Ns'] for c in ('lateral', 'back', 'mixed')
        },
        'candidate_impulse_bins': {
            c: c_report['extra_metrics'][c]['by_first_pulse_impulse_Ns'] for c in ('lateral', 'back', 'mixed')
        },
    }
    print(json.dumps(compact, indent=2), flush=True)


if __name__ == '__main__':
    main()
