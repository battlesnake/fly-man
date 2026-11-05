"""Training-only audit of calm-preserving graph readout directions.

No physical controller is changed and no candidate checkpoint is created.
Fit and held-out training starts use the same elapsed frame indices in paired
calm/forced recordings, before either falls. This reduces gait-phase confounding;
it does not establish a useful recovery action or a true calm null space.
"""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.linalg import eigh
import torch

from human_fly.imitation import Student
from human_fly.parameter_search import calibrated_delta, readout_commands
from human_fly.stage0 import sha256


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('artifacts/verification/recovery-feature-audit-20261102'))
    root = parser.parse_args().output
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    retained = json.loads(Path('configs/retained-controller.json').read_text())
    checkpoint = Path(retained['checkpoint'])
    assert sha256(checkpoint) == retained['checkpoint_sha256']
    policy = Student(checkpoint, backend='compiled').policy
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    source = Path('artifacts/fullbody/exploration-probe-20261101/std-0')
    features = {'fit': {'calm': [], 'forced': []}, 'hold': {'calm': [], 'forced': []}}
    records = []
    skipped = []
    maximum_error = 0.
    parameters = [policy.decoder.weight.detach(), policy.decoder.bias.detach()]
    for seed in range(500, 508):
        partition = 'fit' if seed < 504 else 'hold'
        paths = [source / s / f'seed-{seed}' for s in ('calm', 'sequence-1.0')]
        manifests = [json.loads((p.parent / 'manifest.json').read_text()) for p in paths]
        assert all(m['checkpoint_sha256'] == retained['checkpoint_sha256'] and m['std'] == 0 for m in manifests)
        metrics = [json.loads((p / 'metrics.json').read_text()) for p in paths]
        ends = [min(m['simulation_seconds'], m['physical_fall']['time'] if m['physical_fall'] else float('inf'),
                    m['invalid_transition'].get('time', m['invalid_transition'].get('last_valid_time', m['simulation_seconds'])) if m['invalid_transition'] else float('inf')) for m in metrics]
        with np.load(paths[0] / 'traces.npz') as calm, np.load(paths[1] / 'traces.npz') as forced:
            for key in ('qpos', 'qvel', 'act'):
                np.testing.assert_array_equal(calm[key][0], forced[key][0])
            n = min(len(calm['policy_observation']), len(forced['policy_observation']))
            np.testing.assert_allclose(calm['state_time'][:n], forced['state_time'][:n], atol=1e-9, rtol=0)
            # All sampled times are after the latest possible first pulse onset.
            indices = np.flatnonzero((calm['state_time'][:n] >= 1.6) &
                                     (calm['state_time'][:n] < min(ends) - .5))[::5]
            if len(indices) < 10:
                skipped.append({'seed': seed, 'partition': partition, 'paired_rows': len(indices),
                                'terminal_seconds': ends, 'reason': 'Fewer than ten common post-onset states before terminal minus 0.5 s',
                                'invalid_transitions': [m['invalid_transition'] for m in metrics]})
                continue
            for condition, data, path in zip(('calm', 'forced'), (calm, forced), paths):
                x = torch.from_numpy(data['policy_observation'][indices].astype(np.float32))
                captured = []
                hook = policy.decoder.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].detach().clone()))
                with torch.no_grad():
                    actions = torch.cat([policy.latent_actions(batch) for batch in x.split(64)])
                hook.remove()
                f = torch.cat(captured)
                maximum_error = max(maximum_error, float((readout_commands(f, parameters) - actions).abs().max()))
                features[partition][condition].append(f)
                records.append({'seed': seed, 'partition': partition, 'condition': condition,
                                'source': str(path), 'trace_sha256': sha256(path / 'traces.npz'),
                                'rows': len(indices), 'first_seconds': float(data['state_time'][indices[0]]),
                                'last_seconds': float(data['state_time'][indices[-1]])})
    assert maximum_error < 1e-6
    for values in features.values():
        for condition in values:
            assert len(values[condition]) >= 2, 'Require at least two starts per training partition'
            values[condition] = torch.cat(values[condition])
            assert len(values[condition]) >= 100, 'Insufficient total paired feature samples'
    mean = features['fit']['calm'].mean(0)
    a = (features['fit']['calm'] - mean).double().numpy()
    b = (features['fit']['forced'] - mean).double().numpy()
    calm_cov, forced_cov = a.T @ a / len(a), b.T @ b / len(b)
    eigenvalues = np.linalg.eigvalsh(calm_cov)
    scale = np.trace(calm_cov) / len(calm_cov)
    if scale <= 0:
        raise ValueError('No measured calm feature variation')
    rng = np.random.default_rng(603)
    output_direction = torch.from_numpy(rng.normal(size=policy.control_dim).astype(np.float32))
    output_direction /= output_direction.norm()
    rows = []
    for relative_ridge in (1e-2, 1e-3, 1e-4):
        ratios, axes = eigh(forced_cov, calm_cov + relative_ridge * scale * np.eye(len(calm_cov)))
        for rank in (1, 2, 3):
            axis = torch.from_numpy(axes[:, -rank].astype(np.float32))
            delta_weight = torch.outer(output_direction, axis)
            delta = calibrated_delta(features['fit']['calm'], parameters,
                                     [delta_weight, -(delta_weight @ mean)], .001)
            measurements = {}
            with torch.no_grad():
                for partition, values in features.items():
                    for condition, f in values.items():
                        change = readout_commands(f, [p + d for p, d in zip(parameters, delta)]) - readout_commands(f, parameters)
                        measurements[f'{partition}_{condition}'] = {
                            'independent_command_rms': float(change.square().mean().sqrt()),
                            'maximum_absolute_change': float(change.abs().max())}
            rows.append({'relative_ridge': relative_ridge, 'axis_rank': rank,
                         'fit_regularized_energy_ratio': float(ratios[-rank]), 'measurements': measurements})
    assert all(torch.equal(before[k], v) for k, v in policy.state_dict().items())
    report = {'checkpoint_sha256': sha256(checkpoint), 'source_records': records, 'skipped_starts': skipped,
              'readout_features': len(mean), 'cached_action_max_error': maximum_error,
              'calm_covariance_eigenvalues': eigenvalues.tolist(),
              'calm_effective_rank_1e6': int(sum(eigenvalues > eigenvalues[-1] * 1e-6)),
              'calm_max_variance': float(eigenvalues[-1]), 'mean_feature_variance': float(scale),
              'directions': rows, 'elapsed_seconds': time.perf_counter() - started,
              'policy_unchanged': True, 'final_test_opened': False,
              'scope': 'Offline feature selectivity only, fit seeds 500-503 and held-out TRAINING seeds 504-507. No true null-space, recovery, causal feature meaning or physical calm preservation claim. All regularizers and directions reported; no candidate saved.'}
    shutil.copy2(__file__, root / Path(__file__).name)
    (root / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('readout_features', 'calm_effective_rank_1e6', 'cached_action_max_error', 'elapsed_seconds')}), flush=True)
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
