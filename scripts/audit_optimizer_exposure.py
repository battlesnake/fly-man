"""Read completed training logs; no policy loading, optimization or simulation."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import statistics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(root):
    histories = []
    sources = {}
    configurations = []
    results = []
    for folder in root.glob('training*'):
        if not folder.is_dir():
            continue
        result = json.loads((folder / 'result.json').read_text())
        assert not (folder / 'failure.json').exists(), folder
        results.append(result)
        configurations.append(json.loads((folder / 'manifest.json').read_text())['configuration'])
        histories.extend(json.loads(line) for line in (folder / 'history.jsonl').read_text().splitlines())
        for name in ('result.json', 'manifest.json', 'history.jsonl', 'source/vector_ppo.py'):
            path = folder / name
            sources[str(path)] = digest(path)
    assert results and all(c == configurations[0] for c in configurations)
    result = max(results, key=lambda r: r['steps'])
    assert result['completed_endpoint'] and result['steps'] == 262144
    assert digest(Path(result['checkpoint'])) == result['checkpoint_sha256']
    config = configurations[0]
    size = config['worlds'] * config['rollout']
    actor_batch = config.get('actor_batch',config['batch'])
    assert size % config['batch'] == 0 and size % actor_batch == 0
    batches = size // actor_batch
    history = sorted(histories, key=lambda r: r['update'])
    assert [r['update'] for r in history] == list(range(1, len(history) + 1))
    assert [r['steps'] for r in history] == [size * i for i in range(1, len(history) + 1)]
    assert history[-1]['steps'] == result['steps']
    rows = []
    for r in history:
        warmup = r['update'] <= config['warmup']
        accepted = r['actor_minibatches']
        assert 0 <= accepted <= batches * config['epochs']
        assert not r['actor_update_rejected'], 'Audit is restricted to retained update gradients'
        if warmup:
            assert accepted == 0
        if 'actor_sample_visits' in r:
            assert r['actor_sample_visits'] == accepted * actor_batch
            assert r['actor_batch_sizes'] == ([actor_batch] if accepted else [])
            assert r['critic_sample_visits'] == size * config['epochs']
        rows.append({
            'steps': r['steps'], 'warmup': warmup,
            'accepted_actor_minibatches': accepted,
            'actor_sample_visits': accepted * actor_batch,
            'unique_actor_rows': min(accepted, batches) * actor_batch,
            'unique_actor_row_fraction': min(accepted, batches) / batches,
            'actor_early_stop': r['actor_early_stop'],
            'critic_sample_visits': size * config['epochs'],
            'mean_physical_reward': r['mean_reward'],
        })
    eligible = [r for r in rows if not r['warmup']]
    visits = sum(r['actor_sample_visits'] for r in eligible)
    unique = sum(r['unique_actor_rows'] for r in eligible)
    return {
        'root': str(root), 'checkpoint_sha256': result['checkpoint_sha256'],
        'configuration': config, 'updates': len(rows),
        'actor_eligible_updates': len(eligible),
        'early_stopped_updates': sum(r['actor_early_stop'] for r in eligible),
        'actor_minibatches_median': statistics.median(r['accepted_actor_minibatches'] for r in eligible),
        'actor_sample_visits': visits,
        'actor_max_configured_visits': len(eligible) * size * config['epochs'],
        'actor_requested_visit_fraction': visits / (len(eligible) * size * config['epochs']),
        'unique_actor_rows': unique,
        'unique_actor_row_fraction_excluding_warmup': unique / (len(eligible) * size),
        'critic_sample_visits_including_warmup': sum(r['critic_sample_visits'] for r in rows),
        'source_sha256': sources, 'rows': rows,
        'scope': 'Completed noisy-training updates only. Coverage is not physical improvement or evidence that larger updates would help.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    roots = [Path('artifacts/recovery') / name for name in (
        'native-stability-20261103', 'temporal-stability-20261103', 'prefix-stability-20261103')]
    reports = [inspect(root) for root in roots]
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.output / 'source.py')
    shutil.copy2('ops/optimizer-exposure-audit-20261104.md', args.output / 'spec.md')
    report = {'completed': True, 'experiments': reports,
              'scope': 'Read-only completed logs; no actors loaded, no optimizer, no new physics or selection.'}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    for r in reports:
        label = Path(r['root']).name.replace('-20261103', '')
        rows = [row for row in r['rows'] if not row['warmup']]
        x = [row['steps'] / 1000 for row in rows]
        axes[0].plot(x, [100 * row['unique_actor_row_fraction'] for row in rows], label=label)
        axes[1].plot(x, [row['accepted_actor_minibatches'] for row in rows], label=label)
    axes[0].set(ylabel='Unique rollout rows used by actor (%)', ylim=(0, 105))
    axes[0].axhline(100, color='black', linestyle=':', alpha=.5)
    axes[1].set(ylabel='Accepted actor minibatches')
    for ax in axes:
        ax.set_xlabel('Optimized decisions (thousands)')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('Actor update coverage in three rejected endpoints\nCritic uses all rows; early stops can be protective. No physical gain inferred.')
    for ext in ('png', 'svg'):
        fig.savefig(args.output / ('optimizer-coverage.' + ext), dpi=150)
    plt.close(fig)
    for r in reports:
        print(json.dumps({k: v for k, v in r.items() if k not in ('rows', 'source_sha256', 'configuration')}))


if __name__ == '__main__':
    main()
