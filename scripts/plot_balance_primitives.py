"""Plot and replay the saved primitive screen; zero new native decisions."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from human_fly.sequence_bank import digest, write_json
from human_fly.retarget import LANDMARKS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--screen', type=Path, required=True)
    parser.add_argument('--resume-postprocess', action='store_true')
    args = parser.parse_args()
    root = args.screen
    report = json.loads((root/'report.json').read_text())
    if not report['completed'] or (root/'failure.json').exists():
        raise ValueError('Screen must complete normally before acquisition summary')
    selected = [('baseline', root/'baseline', 'Unmodified privileged teacher')]
    rows = {}
    for task, result in report.get('tasks', {}).items():
        rows[task] = [json.loads(p.read_text()) for p in sorted((root/task).glob('generation-*/candidate-*/task.json'))]
        selected.append((task, Path(result['best']['path']), f'Best searched {task} candidate'))
        fallen = [row for row in rows[task] if row['outcome']['first_failure_time'] is not None]
        if fallen and fallen[0]['path'] != result['best']['path']:
            selected.append((task+'-fall', Path(fallen[0]['path']), f'First searched {task} fall'))
    output = root/'viewer'
    if args.resume_postprocess:
        repair = json.loads((output/'postprocess-repair.json').read_text())
        for path, key in (('scripts/search_balance_primitives.py', 'recorder_sha256'),
                          ('human_fly/retarget.py', 'retarget_sha256'),
                          ('human_fly/teacher_distillation.py', 'teacher_world_sha256')):
            assert digest(path) == repair[key], path
        assert digest(root/'report.json') == repair['report_sha256']
        for name, expected in repair['preserved_outputs'].items():
            assert digest(output/name) == expected, name
        if any((output/name).exists() for name in ('selected-mechanics.png', 'index.html', 'build.json')):
            raise ValueError('Repair is only for the inspected marker-name failure, not arbitrary reruns')
    else:
        output.mkdir(exist_ok=False)
    if not args.resume_postprocess:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
        for ax, task in zip(axes, ('lateral', 'brake')):
            data = rows.get(task, [])
            for row in data:
                val = row['lateral_support_change_m'] if task == 'lateral' else row['active_speed_reduction_m_s']
                if val is None:
                    continue
                i = row['generation']*12+row['candidate']
                ax.scatter(i, val, marker='o' if row['measured']['stable_tail'] else 'x',
                           color='#207f55' if row['passed'] else '#c86131', s=35)
            ax.axhline(.06 if task == 'lateral' else .2, color='black', linestyle='--', label='Task threshold (other gates also required)')
            ax.set(title=task, xlabel='Search candidate', ylabel='Support change (m)' if task=='lateral' else 'Speed reduction (m/s)')
            ax.grid(alpha=.2)
        axes[0].legend(fontsize=8)
        fig.suptitle('Offline acquisition screen · circle = stable tail; cross = failed stability · green = all task gates')
        fig.savefig(output/'search-outcomes.png', dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout='constrained')
    clips = []
    for name, folder, label in selected:
        result = json.loads((folder/'metrics.json').read_text())
        assert digest(folder/'traces.npz') == result['traces_sha256']
        with np.load(folder/'traces.npz') as a:
            t = a['time'].copy()
            points = a['model_markers'].tolist()
            # screen-1 wrote LANDMARKS (dict) as object metadata. Its recorder
            # and TeacherWorld both use this exact key order. Leave the original
            # archive untouched; do not enable pickle to read the bad member.
            names = list(LANDMARKS)
            assert a['model_markers'].shape[1:] == (len(names), 3)
            if not name.endswith('-fall'):
                axes[0, 0].plot(t, a['com_velocity'][:, 0], label=name)
                axes[0, 1].plot(t, a['com'][:, 1]-a['com'][0, 1], label=name)
                axes[1, 0].plot(t, a['pelvis_height'], label=name)
                axes[1, 1].plot(t[1:], a['foot_load'][:, report.get('target_side', 0)], label=name)
            np.testing.assert_allclose(a['foot_load_time'], t[1:]-.002, atol=1e-10, rtol=0)
            mechanics = dict(com=a['com'].tolist(), velocity=a['com_velocity'].tolist(),
                angular=a['angular_momentum'].tolist(), feet=a['foot_positions'].tolist(),
                clearance=a['toe_heel_clearance'].tolist(), load=[[None, None]]+a['foot_load'].tolist(),
                force=np.zeros((len(t), 3)).tolist(), forceOrigin=a['com'].tolist())
        verdict = json.loads((folder/'task.json').read_text()) if (folder/'task.json').exists() else None
        clips.append(dict(category='Offline teaching search', source_name=label, time=t.tolist(),
            dt=.02, names=names, target=points, model=points, mechanics=mechanics,
            passed=bool(verdict and verdict['passed']), fallTime=result['first_failure_time'],
            successLabel='Passes fitting acquisition screen; not recovery',
            failureLabel='Baseline control' if verdict is None else 'Does not pass all acquisition gates',
            controlLabel='Privileged teacher plus searched muscle offsets; no graph actor, root assistance or applied push.',
            report=os.path.relpath(folder/'metrics.json', output)))
    for ax, title, ylabel in zip(axes.flat,
        ('Forward speed', 'Lateral COM displacement', 'Pelvis height', 'Target-foot solver load (2 ms lag)'),
        ('m/s', 'm', 'm', 'N')):
        ax.set(title=title, xlabel='Seconds', ylabel=ylabel)
        ax.grid(alpha=.2)
        ax.axvline(1.6, color='black', alpha=.5, linestyle='--')
    axes[0, 0].legend()
    fig.suptitle('One fitting start · offsets end at 1.6 s · unchanged teacher continues afterward')
    fig.savefig(output/'selected-mechanics.png', dpi=160)
    plt.close(fig)
    bundle = output/'viewer.js'
    subprocess.run(['web/viewer/node_modules/.bin/esbuild', 'web/viewer/mocap.js', '--bundle',
                    '--format=iife', '--target=chrome110', '--minify', '--outfile='+str(bundle)], check=True)
    html = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Balance movement acquisition screen</title><style>:root{color-scheme:dark;font:16px/1.5 system-ui;background:#101c26;color:#e1ecf2}body{max-width:1150px;margin:24px auto;padding:0 20px}p{color:#b7cbd6}select,button{font:inherit;padding:7px;background:#243b49;color:#e1ecf2;border:1px solid #597989}nav{display:flex;flex-wrap:wrap;gap:10px;align-items:center}canvas{display:block;width:100%;height:55vh;min-height:350px;border:1px solid #375263;margin:12px 0}#frame{width:100%}a{color:#7be1ca}#mechanics-chart{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}#mechanics-chart svg{width:100%;height:auto}</style>
<h1>Balance movement acquisition screen</h1><p>Offline muscle search with a privileged walking teacher. One fitting start; selected trials are not independent validation. These are candidate teaching movements, not learned graph skills or demonstrated recovery.</p>
<p>Muscle offsets end at1.6s. Both tasks require actual loaded stepping and a stable final second. Failed trials and full recorded falls remain available.</p>
<nav><select id="clip" aria-label="Recorded trial"></select><button data-camera="wide">Fixed camera</button><button data-camera="chase">Chase</button><button data-camera="orbit">Mouse orbit</button><input id="separate" type="checkbox" hidden></nav>
<canvas aria-label="Recorded muscle-driven body"></canvas><nav><button id="play">Play</button><select id="speed" aria-label="Playback speed"><option>.25</option><option>.5</option><option selected>1</option></select><span id="time"></span></nav>
<input id="frame" type="range" min="0" value="0" step="1" aria-label="Frame"><p id="stats"></p><div id="mechanics-chart"></div><p><a id="source">Trial metrics</a></p>
<script id="motion-data" type="application/json">__DATA__</script><script>__BUNDLE__</script></html>'''
    html = html.replace('__DATA__', json.dumps(dict(kind='physical', clips=clips)).replace('</', '<\\/')).replace('__BUNDLE__', bundle.read_text())
    (output/'index.html').write_text(html)
    write_json(output/'build.json', dict(completed=True, clips=len(clips), report_sha256=digest(root/'report.json'),
        trials=[str(p) for _, p, _ in selected], new_physical_decisions=0, model_inferences=0, optimizer_updates=0))
    print(json.dumps(dict(output=str(output), clips=len(clips))), flush=True)


if __name__ == '__main__':
    main()
