"""Plot recorded teacher mechanics against matched calm traces; no new simulation."""
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    metrics = json.loads((path / 'metrics.json').read_text())
    rows = json.loads((path / 'telemetry.json').read_text())
    state = [r['aligned_balance'] for r in rows]
    assert all(s['measurement_version'] == 'aligned-centroidal-v1' for s in state)
    with np.load(path / 'traces.npz') as trace:
        time = trace['state_time'].copy()
        forces = trace['external_force'].sum(axis=1)
        initial = {k: trace[k][0].copy() for k in ('qpos', 'qvel', 'act')}
    np.testing.assert_allclose(time, [r['time'] for r in rows], atol=1e-9, rtol=0)
    assert len(forces) == len(time) - 1
    return {'time': time, 'force': forces, 'initial': initial, 'metrics': metrics,
            'velocity': np.asarray([s['com_velocity_world'] for s in state]),
            'angular': np.asarray([s['whole_body_angular_momentum'] for s in state]),
            'regions': {k: np.asarray([s['angular_by_region_kg_m2_s'][k] for s in state])
                        for k in state[0]['angular_by_region_kg_m2_s']},
            'contact_time': np.asarray([s['contact_solver']['time'] for s in state]),
            'loads': np.asarray([[s['feet'][side]['normal_force_newtons'] for side in ('r', 'l')] for s in state]),
            'bodyweight': state[0]['targets']['mass_kg'] * 9.81,
            'upright': np.asarray([s['upright_cosine'] for s in state]),
            'height': np.asarray([s['pelvis_height'] for s in state])}


def main():
    source = Path('artifacts/fullbody/impulse-teacher-20261101/episodes')
    output = Path('artifacts/biomechanics/impulse-mechanics-20261101')
    output.mkdir(parents=True, exist_ok=False)
    cases = [(440, 'right-jab-10Ns', 1, 0), (440, 'right-sustained-10Ns', 1, 0),
             (442, 'back-jab-10Ns', 0, 1), (442, 'back-sustained-20Ns', 0, 1)]
    evidence = []
    for pair in (cases[:2], cases[2:]):
        fig, axes = plt.subplots(6, 2, figsize=(12, 15), sharex='col', layout='constrained')
        for column, (seed, scenario, linear_axis, angular_axis) in enumerate(pair):
            path = source / scenario / f'seed-{seed}'
            calm_path = source / 'calm' / f'seed-{seed}'
            trial, calm = load(path), load(calm_path)
            for key in trial['initial']:
                np.testing.assert_array_equal(trial['initial'][key], calm['initial'][key])
            t = trial['time']; ct = calm['time']; m = trial['metrics']
            force = m['disturbances']['config']['push']
            start, end = force['start_seconds'], force['start_seconds'] + force['duration_seconds']
            ax = axes[:, column]
            ax[0].step(t[:-1], trial['force'][:, linear_axis], where='post', color='#b65b21')
            ax[0].set(ylabel='Applied push (N)', title=f'Human teacher · {scenario} · seed {seed}')
            for row, key in ((1, 'velocity'), (2, 'angular')):
                axis = linear_axis if row == 1 else angular_axis
                ax[row].plot(ct, calm[key][:, axis], color='#999999', linestyle='--', label='Matched calm')
                ax[row].plot(t, trial[key][:, axis], color='#1b6e9d', label='Pushed')
            ax[1].set_ylabel(f'COM velocity {"xyz"[linear_axis]} (m/s)')
            ax[2].set_ylabel(f'Whole-body L{ "xyz"[angular_axis] } (kg m²/s)')
            ax[1].legend(loc='upper left', fontsize=8)
            regions = trial['regions']
            for label, value, color in [('arms', regions['right-arm'] + regions['left-arm'], '#8a4e9c'),
                                         ('legs', regions['right-leg'] + regions['left-leg'], '#34825a'),
                                         ('trunk/head/pelvis', regions['trunk-head-pelvis'], '#b6801f')]:
                ax[3].plot(t, value[:, angular_axis], color=color, label=label)
            np.testing.assert_allclose(sum(regions.values()), trial['angular'], atol=1e-10)
            ax[3].set_ylabel('Regional L, same axis')
            ax[3].legend(loc='upper left', fontsize=8)
            for side, label, style in ((0, 'right foot', '-'), (1, 'left foot', '--')):
                ax[4].plot(trial['contact_time'], trial['loads'][:, side] / trial['bodyweight'], style, color='#1b6e9d', label=label)
            ax[4].set_ylabel('Foot normal load / BW')
            ax[4].legend(loc='upper left', fontsize=8)
            ax[5].plot(t, trial['upright'], label='Trunk upright cosine')
            ax[5].plot(t, trial['height'], label='Pelvis height (m)')
            ax[5].legend(loc='lower left', fontsize=8)
            ax[5].set(xlabel='Simulation time (s)', ylabel='Orientation / height')
            end_plot = min(5., t[-1])
            for item in ax:
                item.set_xlim(.6, end_plot)
                item.axvspan(start, end, color='#dfaa6a', alpha=.16)
                if m['physical_fall']:
                    item.axvline(m['physical_fall']['time'], color='#a43232', linestyle=':', linewidth=1)
                item.grid(alpha=.2)
            evidence.append({'episode': str(path), 'trace_sha256': sha256(path / 'traces.npz'),
                             'telemetry_sha256': sha256(path / 'telemetry.json'), 'calm': str(calm_path),
                             'calm_telemetry_sha256': sha256(calm_path / 'telemetry.json'),
                             'fall': m['physical_fall'], 'matched_initial_state': True})
        fig.suptitle('Recorded native physics: teacher examples, not learned fly recovery\n'
                     'Current COM/segment state; contact loads at their 2 ms earlier solver time. Dotted red: first fall.\n'
                     'Regional momentum is a decomposition, not proof of which action caused recovery.', fontsize=11)
        name = 'lateral-equal-impulse' if pair[0][0] == 440 else 'back-short-and-sustained'
        for extension in ('png', 'svg'):
            fig.savefig(output / f'{name}.{extension}', dpi=130)
        plt.close(fig)
    shutil.copy2(__file__, output / Path(__file__).name)
    (output / 'manifest.json').write_text(json.dumps({'examples': evidence,
        'scope': 'Selected recorded teacher traces and matched calm states. Regional sums checked. No new simulation, learning, causal limb attribution or exact impulse-closure claim.'}, indent=2) + '\n')
    print(output, flush=True)


if __name__ == '__main__':
    main()
