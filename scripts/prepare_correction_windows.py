"""Immutable, episode-disjoint training views of qualified intervention windows."""
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from human_fly.ppo import command_anchor_targets
from human_fly.stage0 import sha256


def main():
    root = Path('artifacts/imitation/early-correction-20261102-data')
    source = Path('artifacts/fullbody/early-correction-20261102')
    summary = json.loads((source/'summary.json').read_text())
    assert summary['trials'] == 48 and summary['enough_for_separate_learning_hypothesis']
    retained = json.loads(Path('configs/retained-controller.json').read_text())
    checkpoint = Path(retained['checkpoint'])
    assert sha256(checkpoint) == retained['checkpoint_sha256']
    parent = json.loads((checkpoint.parent/'manifest.json').read_text())
    original_roots = sorted({str(Path(e['path']).parents[1]) for e in parent['train_episodes']})
    assert {str(p) for folder in original_roots for p in Path(folder).glob('seed-*/traces.npz')} == {e['path'] for e in parent['train_episodes']}
    for entry in [*parent['train_episodes'], *parent['validation_episodes']]:
        assert sha256(Path(entry['path'])) == entry['sha256']
    groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
    qualified = json.loads((source/'qualified/manifest.json').read_text())
    root.mkdir(parents=True, exist_ok=False)
    records = {'train': [], 'validation': []}
    for split in records:
        (root/split).mkdir()
    for entry in qualified['episodes']:
        folder = Path(entry['path'])
        assert sha256(folder/'traces.npz') == entry['sha256']
        metadata = json.loads((folder/'metrics.json').read_text())
        original = Path(metadata['source_episode'])
        metrics = json.loads((original/'metrics.json').read_text())
        assert metrics['correction']['useful_correction'] and metrics['correction']['physical_qualification']
        assert sha256(original/'traces.npz') == metadata['source_trace_sha256']
        assert sha256(original/'teacher-queries.npz') == metrics['correction']['query_sha256']
        seed = entry['seed']; assert seed in range(640, 644)
        split = 'validation' if seed == 643 else 'train'
        destination = root/split/folder.name
        destination.mkdir()
        with np.load(folder/'traces.npz') as data, np.load(original/'traces.npz') as actual, np.load(original/'teacher-queries.npz') as queries:
            n = metadata['steps']
            np.testing.assert_array_equal(data['policy_observation'], actual['policy_observation'])
            np.testing.assert_array_equal(data['expert_action'], queries['expert_action'][:n])
            times = queries['query_times'][:n]
            mask = (times >= 1.3-1e-9) & (times <= metrics['correction']['takeover_time']+2.+1e-9)
            np.testing.assert_array_equal(mask, data['correction_window'])
            assert data['policy_observation'].shape == (800, 3636)
            x = data['policy_observation'][mask, :3601].astype(np.float32)
            y = data['expert_action'][mask].astype(np.float32)
            assert np.isfinite(x).all() and np.isfinite(y).all() and len(x) == entry['correction_window_rows']
            command_anchor_targets(torch.from_numpy(y), groups)
            np.savez_compressed(destination/'traces.npz', policy_observation=x, expert_action=y, source_times=times[mask])
        view = {**metadata, 'steps': len(x), 'source_qualified_episode': str(folder),
            'source_qualified_sha256': entry['sha256'], 'feature_view': 'Unchanged original normalized 3601-value prefix; added balance block omitted',
            'selection': 'Saved predeclared correction window, from fully qualified teacher intervention',
            'split': split, 'scope': 'Teacher-action labels from training diagnostics, not pure-fly recovery'}
        (destination/'metrics.json').write_text(json.dumps(view, indent=2)+'\n')
        records[split].append({'path': str(destination), 'seed': seed, 'rows': len(x), 'scenario': entry['scenario'],
            'branch': entry['branch'], 'sha256': sha256(destination/'traces.npz')})
    fit, held = records['train'], records['validation']
    assert len(fit) >= 4 and len({e['seed'] for e in fit}) >= 2 and sum(e['rows'] for e in fit) >= 400
    assert len(held) >= 1 and {e['seed'] for e in held} == {643}
    report = {**records, 'parent_checkpoint': str(checkpoint), 'parent_sha256': sha256(checkpoint),
        'original_training_roots': original_roots,
        'original_validation_root': str(Path(parent['validation_episodes'][0]['path']).parents[1]),
        'original_training_rows': sum(e['steps'] for e in parent['train_episodes']),
        'behavior_archive': retained['behavior_anchor']['path'],
        'source_qualification_sha256': sha256(source/'qualified/manifest.json'),
        'train_rows': sum(e['rows'] for e in fit), 'validation_rows': sum(e['rows'] for e in held),
        'ready_for_declared_pilot': True, 'scope': 'Training-only curation; original datasets and recordings unchanged'}
    (root/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    shutil.copy2(__file__, root/Path(__file__).name)
    shutil.copy2('ops/early-correction-learning-20261102.md', root/'learning-specification.md')
    print(json.dumps({k:v for k,v in report.items() if k not in ('train','validation')}), flush=True)


if __name__ == '__main__':
    main()
