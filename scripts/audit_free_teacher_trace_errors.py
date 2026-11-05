"""Inspect completed teacher replay traces without repeating any physics."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('artifacts/verification/free-teacher-continuation-20261104')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'error-audit')
    args = parser.parse_args()
    source_report = ROOT/'report.json'
    report = json.loads(source_report.read_text())
    assert report['completed'] and len(report['cases']) == 8
    output = args.output
    output.mkdir(exist_ok=False)
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for case in report['cases']:
        source = Path(case['source']['path'])
        assert digest(source) == case['source']['sha256']
        path = Path(case['path'])/'traces.npz'
        with np.load(path) as a:
            times = a['time'].copy()
            actual, target = a['model_markers'].copy(), a['target_markers'].copy()
            act, velocity, controls = a['act'].copy(), a['qvel'].copy(), a['controls'].copy()
        begin = case['source_index']
        with np.load(source) as a:
            expected_act = a['act'][begin:begin+len(times)].copy()
            expected_velocity = a['qvel'][begin:begin+len(times)].copy()
            expected_controls = a['applied_action'][begin:begin+len(controls)].copy()
        np.testing.assert_array_equal(controls, expected_controls)
        absolute = np.sqrt(np.mean(np.sum((actual-target)**2, axis=2), axis=1))
        relative = np.sqrt(np.mean(np.sum(((actual-actual[:,:1])-(target-target[:,:1]))**2, axis=2), axis=1))
        activation = np.max(np.abs(act-expected_act), axis=1)
        child_velocity = np.sqrt(np.mean((velocity[:,6:]-expected_velocity[:,6:])**2, axis=1))
        samples = []
        for second in (0., .02, .1, .2, .5, 1., 1.4, 2.):
            index = int(round(second/.02))
            if index < len(times):
                samples.append(dict(time=float(times[index]), marker_rms_m=float(absolute[index]),
                                    relative_marker_rms_m=float(relative[index]),
                                    maximum_activation_error=float(activation[index]),
                                    child_velocity_rms_error=float(child_velocity[index])))
        label = f"{case['seed']}/{begin}"
        axes[0].semilogy(times, np.maximum(absolute, 1e-12), label=label)
        axes[1].plot(times, activation, label=label)
        rows.append(dict(seed=case['seed'], source_index=begin, samples=samples,
                         first_failure_time=case['first_failure_time'], controls_exact=True,
                         trace_sha256=digest(path)))
    for axis, title, ylabel in zip(axes, ('Cartesian marker divergence', 'Activation divergence'),
                                   ('Marker RMS (m)', 'Maximum activation difference')):
        axis.set(title=title, xlabel='Seconds after coordinate transfer', ylabel=ylabel, xlim=(0, 2))
        axis.grid(alpha=.25)
    axes[1].legend(title='Training seed / start index', fontsize=7)
    axes[0].text(.02, .03, 'Display floor: 1e-12 m', transform=axes[0].transAxes, fontsize=8)
    axes[1].text(.02, .03, 'Linear scale: exact zero remains zero', transform=axes[1].transAxes, fontsize=8)
    fig.suptitle('Recorded teacher excitations: saved replay comparison, no new physics')
    fig.tight_layout()
    fig.savefig(output/'error-growth.png', dpi=150)
    plt.close(fig)
    result = dict(completed=True, created_at=datetime.now(ZoneInfo('Europe/Tallinn')).isoformat(),
                  source_report_sha256=digest(source_report), code_sha256=digest(__file__),
                  cases=rows, physical_steps=0, actor_calls=0, learned_updates=0,
                  scope='Saved-trace divergence and exact excitation alignment. Does not isolate coordinate dynamics, integration or missing feedback as the cause.')
    (output/'report.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'}), flush=True)


if __name__ == '__main__':
    main()
