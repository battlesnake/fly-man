"""Describe complete, predeclared loss passes without loading model weights."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified_passes(roots, split, config_hash, updates):
    """Combine disjoint continuation outputs; reject ambiguous or missing passes.

    No copying, precedence, repeated evaluation or model loading. Existing config,
    partition, group and count checks apply equally to every segment.
    """
    roots = [Path(root) for root in roots]
    inputs = {}
    passes = {}
    for part in ('train', 'validation'):
        rows = split['partitions'][part]
        identity = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        counts = Counter()
        for row in rows:
            for key in ('all', 'source:' + row['source_sha256'], 'stratum:' + row['stratum']):
                counts[key] += row['rows']
        passes[part] = {}
        for u in updates:
            matches = [root / f'loss-{u}-{part}.json' for root in roots
                       if (root / f'loss-{u}-{part}.json').exists()]
            if len(matches) != 1:
                raise ValueError(f'Expected exactly one loss-{u}-{part}.json; found {len(matches)}')
            path = matches[0]
            value = json.loads(path.read_text())
            expected = dict(model_sha256=f'{config_hash}:update:{u}', rows_sha256=identity)
            if (not value['complete'] or value['update'] != u or value['partition'] != part
                    or value['rows'] != counts['all'] or value['episodes'] != len(rows)
                    or value['identity'] != expected or set(value['metrics']) != set(counts)):
                raise ValueError(f'Incomplete or changed pass: {path}')
            for key, count in counts.items():
                m = value['metrics'][key]
                if (m['rows'] != count or any(not math.isfinite(m[k]) or m[k] < 0
                        for k in ('action_mse', 'excitation_mse', 'loss'))
                        or not math.isclose(m['action_mse'] + m['excitation_mse'], m['loss'], rel_tol=1e-10, abs_tol=1e-12)):
                    raise ValueError(f'Invalid group metric: {path}:{key}')
            inputs[str(path)] = digest(path)
            passes[part][u] = value['metrics']
    return passes, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--input', type=Path, action='append', required=True,
                        help='Repeat for disjoint ordinary-deadline segment outputs')
    parser.add_argument('--through', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    split = json.loads(args.split.read_text())
    config_hash = digest(args.config)
    if digest(args.split) != config['split_sha256']:
        raise ValueError('Changed split')
    if args.through not in config['evaluate_updates']:
        raise ValueError('Require a predeclared evaluation point')
    updates = [u for u in config['evaluate_updates'] if u <= args.through]
    inputs = {str(args.config): config_hash, str(args.split): digest(args.split)}
    passes, loss_inputs = verified_passes(args.input, split, config_hash, updates)
    inputs.update(loss_inputs)
    if len(updates) < 2:
        raise ValueError('Need two declared full passes for a comparison')
    before, after = updates[-2:]
    changes = {}
    for part in passes:
        changes[part] = {}
        for key, latest in passes[part][after].items():
            old = passes[part][before][key]['loss']
            changes[part][key] = dict(before=old, after=latest['loss'], rows=latest['rows'],
                reduction_fraction=None if old == 0 else 1 - latest['loss']/old)
    labels = {r['source_sha256']: r['source_seed'] for r in split['partitions']['validation']}
    report = dict(created=datetime.now(timezone.utc).isoformat(), through_update=args.through,
        endpoint_complete=args.through == config['target_updates'], comparison_updates=[before, after],
        config_sha256=config_hash, input_sha256=inputs, source_sha256=digest(__file__),
        full_passes=passes, changes=changes, validation_source_seeds=labels,
        physical_decisions=0, inference_calls=0, optimizer_updates=0, gpu_used=False,
        interpretation='Descriptive fixed-update imitation losses on fixed source partitions; no checkpoint selection, statistical interval or physical recovery claim.')
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
        for part in passes:
            axes[0].semilogy(updates, [passes[part][u]['all']['loss'] for u in updates], 'o-', label=part)
        axes[0].set(xlabel='Optimizer updates', ylabel='Action + excitation MSE', title='Full fixed-partition loss')
        axes[0].legend()
        for key, seed in sorted(labels.items(), key=lambda item: item[1]):
            values = [passes['validation'][u]['source:'+key]['loss'] for u in (before, after)]
            axes[1].plot([0, 1], values, 'o-', label=f'Source {seed}')
        axes[1].set(xticks=[0, 1], xticklabels=[str(before), str(after)], xlabel='Optimizer updates',
                    ylabel='Validation loss', title='Six held-out source trajectories')
        axes[1].legend(fontsize=7)
        strata = sorted(split['summary']['validation']['rows_per_stratum'])
        for i, u in enumerate((before, after)):
            axes[2].bar([j + .35*i for j in range(len(strata))],
                [passes['validation'][u]['stratum:'+s]['loss'] for s in strata], width=.35, label=str(u))
        axes[2].set(xticks=[j+.175 for j in range(len(strata))], xticklabels=strata,
                    ylabel='Validation loss', title='Held-out collection conditions')
        axes[2].legend(title='Updates')
        fig.suptitle('Imitation optimization diagnostic — one seed, no physical evaluation')
        fig.tight_layout()
        fig.savefig(args.output/'losses.png', dpi=140)
        plt.close(fig)
        report['plot_sha256'] = digest(args.output/'losses.png')
        (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    except Exception as error:
        (args.output/'failure.json').write_text(json.dumps(dict(error=repr(error), inputs=inputs), indent=2)+'\n')
        raise
    print(json.dumps(dict(output=str(args.output), comparison=[before, after],
        train=changes['train']['all'], validation=changes['validation']['all'])))


if __name__ == '__main__':
    main()
