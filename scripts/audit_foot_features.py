"""Read-only foot-feedback decodability on already audited training recordings."""
import json
import argparse
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from human_fly.imitation import Student
from human_fly.stage0 import sha256


def main():
    assert torch.version.cuda is None
    # Match the recorder's inference arithmetic, including its thread count.
    torch.set_num_threads(2)
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    root = parser.parse_args().output
    root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, root / 'source.py')
    shutil.copy2('ops/foot-feature-audit-20261104.md', root / 'spec.md')
    pin = json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    assert sha256(Path(pin['checkpoint'])) == pin['checkpoint_sha256']
    policy = Student(pin['checkpoint'], backend='compiled').policy
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    source = Path('artifacts/verification/toe-clearance-20261103-v2')
    samples = []
    with torch.no_grad():
        for file in sorted(source.glob('search-*.json')):
            audit = json.loads(file.read_text())
            path = Path(audit['path'])
            metrics = json.loads((path / 'metrics.json').read_text())
            assert metrics['seed'] in (761, 762)
            assert sha256(path / 'traces.npz') == audit['trace_sha256']
            assert sha256(path / 'telemetry.json') == audit['telemetry_sha256']
            assert audit['checks']['current_clearance_positions_match_recorded']
            end = audit['fall']['time'] - .5 if audit['fall'] else audit['observation_end']
            invalid = metrics['invalid_transition']
            if invalid is not None:
                # The failed search has a valid pre-fall prefix and a later
                # solver reset. Keep the declared pre-fall window only.
                assert audit['fall'] is not None
                assert invalid['time'] > audit['fall']['time'] > end
            with np.load(path / 'traces.npz') as trace, np.load(path / 'teaching-commands.npz') as commands:
                observations = trace['policy_observation']
                times = trace['observation_time']
                expected_mean = commands['mean']
                frames = audit['frames'][:len(times)]
                np.testing.assert_allclose(times[:len(frames)], [f['time'] for f in frames], atol=1e-12, rtol=0)
                x, y, kept_times = [], [], []
                for i in range(0, len(frames), 2):
                    if not 1.4 - 1e-9 <= times[i] < end - 1e-9:
                        continue
                    observation = torch.from_numpy(observations[i:i+1])
                    feature = policy.graph_features(observation)
                    mean = torch.tanh(policy.decoder(feature) + observation[:, -1:] * policy.impact_decoder(feature))
                    np.testing.assert_array_equal(mean.numpy()[0], expected_mean[i])
                    target = []
                    for side in ('r', 'l'):
                        foot = frames[i]['feet'][side]
                        target.extend([foot['toe_clearance_m'], foot['heel_clearance_m'],
                                       foot['toe_velocity_world_mps'][0], foot['toe_velocity_world_mps'][2]])
                    x.append(feature.numpy()[0]); y.append(target); kept_times.append(times[i])
                assert len(x) > 20 and np.isfinite(y).all()
                samples.append({'label': file.stem, 'seed': metrics['seed'], 'path': str(path),
                    'audit_sha256': sha256(file), 'trace_sha256': audit['trace_sha256'],
                    'telemetry_sha256': audit['telemetry_sha256'],
                    'commands_sha256': sha256(path / 'teaching-commands.npz'),
                    'window_end_exclusive': end, 'later_invalid_event': invalid,
                    'x': np.asarray(x, dtype=np.float64), 'y': np.asarray(y), 'time': np.asarray(kept_times)})
    assert len(samples) == 8
    fitting = [r for r in samples if r['seed'] == 761]
    checking = [r for r in samples if r['seed'] == 762]
    assert len(fitting) == len(checking) == 4
    x = np.concatenate([r['x'] for r in fitting]); y = np.concatenate([r['y'] for r in fitting])
    xm, ym = x.mean(0), y.mean(0)
    xs, ys = np.maximum(x.std(0), 1e-5), np.maximum(y.std(0), 1e-5)
    z = (x - xm) / xs
    a = z.T @ z / len(z) + 1e-3 * np.eye(z.shape[1])
    b = z.T @ ((y - ym) / ys) / len(z)
    weights = np.linalg.solve(a, b)
    assert np.max(np.abs(a @ weights - b)) < 1e-8
    def score(actual, predicted):
        error = predicted - actual
        denominator = np.square(actual - actual.mean(0)).sum(0)
        return {'rmse': np.sqrt(np.square(error).mean(0)).tolist(),
                'fitting_mean_rmse': np.sqrt(np.square(actual - ym).mean(0)).tolist(),
                'r2': [float(1 - np.square(error[:, i]).sum() / d) if d > 1e-12 else None
                       for i, d in enumerate(denominator)]}
    arrays = {}; rows = []
    for r in samples:
        prediction = ((r['x'] - xm) / xs) @ weights * ys + ym
        r['prediction'] = prediction
        rows.append({k: v for k, v in r.items() if k not in ('x', 'y', 'time', 'prediction')} |
                    {'count': len(prediction), 'split': 'fit' if r['seed'] == 761 else 'held-out-training-start',
                     'scores': score(r['y'], prediction)})
        for key, value in (('time', r['time']), ('actual', r['y']), ('prediction', prediction)):
            arrays[r['label'] + '_' + key] = value
    actual = np.concatenate([r['y'] for r in checking])
    predicted = np.concatenate([r['prediction'] for r in checking])
    pooled = score(actual, predicted)
    assert all(torch.equal(v, before[k]) for k, v in policy.state_dict().items())
    labels = [side + ' ' + name for side in ('Right', 'Left') for name in ('toe gap', 'heel gap', 'toe vx', 'toe vz')]
    report = {'completed': True, 'checkpoint_sha256': pin['checkpoint_sha256'],
        'fit_seed': 761, 'held_out_seed': 762, 'fit_rows': len(x), 'held_out_rows': len(actual),
        'ridge': 1e-3, 'weighting': 'equal per retained frame; per-recording scores also reported',
        'labels': labels, 'units': ['m', 'm', 'm/s', 'm/s'] * 2,
        'held_out': pooled, 'recordings': rows, 'recorded_mean_commands_exact': True,
        'frozen_tensors_exact': True, 'elapsed_seconds': time.monotonic() - started,
        'scope': 'One held-out training start, linear prediction only. No dynamics or motor learning; not a causal or recovery test.'}
    np.savez_compressed(root / 'diagnostic-predictions.npz', **arrays)
    (root / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    indices = np.arange(len(labels))
    axes[0].barh(indices, pooled['r2']); axes[0].axvline(0, color='black', lw=.7)
    ratio = np.asarray(pooled['rmse']) / np.maximum(pooled['fitting_mean_rmse'], 1e-12)
    axes[1].barh(indices, ratio); axes[1].axvline(1, color='black', lw=.7)
    axes[0].set(xlabel='Held-out R²', yticks=indices, yticklabels=labels)
    axes[1].set(xlabel='RMSE / fitting-mean RMSE', yticks=indices, yticklabels=labels)
    fig.suptitle('Foot information in frozen graph outputs\nFit start 761; check start 762. Linear diagnostic, not motor recovery.')
    for ext in ('png', 'svg'): fig.savefig(root / ('foot-decodability.' + ext), dpi=150)
    plt.close(fig)
    print(json.dumps({k: v for k, v in report.items() if k != 'recordings'}), flush=True)


if __name__ == '__main__':
    main()
