"""Saved-data plots and all-trial replay for the fixed reference-speed screen."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from human_fly.sequence_bank import digest, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--screen', type=Path, required=True)
    root = parser.parse_args().screen
    report = json.loads((root/'report.json').read_text())
    seal = json.loads((root/'seal.json').read_text())
    scope = json.loads(Path('artifacts/runtime/reference-speed-screen-20261106-scope.json').read_text())
    assert report['completed'] and not (root/'failure.json').exists()
    assert scope['ran'] and scope['exit'] == 0 and scope['terminated_by'] == 'normal'
    for path, sha in {**seal['sources'], **seal['pins']}.items():
        assert digest(path) == sha, path
    assert len(report['trials']) == 12
    output = root/'viewer'
    output.mkdir(exist_ok=False)
    colors = {1.: '#596477', .8: '#168168', .6: '#c45b30'}
    fig, axes = plt.subplots(4, 3, figsize=(14, 12), layout='constrained')
    clips, rows = [], []
    for row in report['trials']:
        folder, outcome, rate = Path(row['path']), row['outcome'], row['rate']
        assert digest(folder/'traces.npz') == outcome['traces_sha256']
        assert json.loads((folder/'metrics.json').read_text()) == outcome
        assert json.loads((folder/'task.json').read_text()) == row
        i = outcome['seed']-20
        color, label = colors[rate], f'Reference rate {rate:g}'
        with np.load(folder/'traces.npz', allow_pickle=False) as a:
            t, names, points = a['time'], a['marker_names'].tolist(), a['model_markers'].tolist()
            np.testing.assert_allclose(a['foot_load_time'], t[1:]-.002, atol=1e-10, rtol=0)
            assert len(t) == outcome['decisions']+1
            assert np.count_nonzero(a['force']) == 0
            axes[i, 0].plot(t, a['com_velocity'][:, 0], color=color, label=label)
            axes[i, 1].plot(t, a['pelvis_height'], color=color, label=label)
            for foot, linestyle in enumerate(('-', '--')):
                axes[i, 2].plot(a['foot_load_time'], a['foot_load'][:, foot],
                    color=color, linestyle=linestyle, linewidth=1, alpha=.8)
            fall = outcome['first_failure_time']
            if fall is not None:
                assert t[-1] >= fall+1.5-1e-8
                for ax in axes[i]:
                    ax.axvline(fall, color=color, linestyle=':', alpha=.8)
            mechanics = dict(com=a['com'].tolist(), velocity=a['com_velocity'].tolist(),
                angular=a['angular_momentum'].tolist(), feet=a['foot_positions'].tolist(),
                clearance=a['toe_heel_clearance'].tolist(), load=[[None, None]]+a['foot_load'].tolist(),
                force=np.zeros((len(t), 3)).tolist(), forceOrigin=a['com'].tolist())
            clips.append(dict(category=f"Fitting start {outcome['seed']}/{outcome['source_index']}",
                source_name=label, time=t.tolist(), dt=.02, names=names, target=points, model=points,
                mechanics=mechanics, passed=bool(row['passed']), fallTime=fall,
                successLabel='Passes fitting acquisition screen; not recovery',
                failureLabel='Unedited control' if rate == 1. else 'Fails controlled-braking criteria',
                controlLabel='Privileged teacher with reference progression edit; no graph actor, root assistance or external push.',
                report=os.path.relpath(folder/'task.json', output)))
        rows.append(dict(seed=outcome['seed'], rate=rate,
            active_speed=row['measured']['active_vx'],
            reduction=row['active_speed_reduction_m_s'], stable=row['measured']['stable_tail'],
            fall=fall, acquisition=row['passed']))
    for i, seed in enumerate(range(20, 24)):
        for j, (title, unit) in enumerate((('Forward COM speed', 'm/s'), ('Pelvis height', 'm'),
                                          ('Foot normal loads · right solid, left dashed', 'N'))):
            ax = axes[i, j]
            ax.set(title=f'Start {seed} · {title}', xlabel='Physical seconds', ylabel=unit, xlim=(0, 3.9))
            ax.axvspan(.2, 1.6, alpha=.06, color='black')
            ax.grid(alpha=.2)
        axes[i, 0].axvspan(.4, 1.4, alpha=.08, color='#2266aa')
    axes[0, 0].legend(fontsize=9)
    fig.suptitle('All 12 assigned trials · dotted lines: falls · shaded: reference edit / speed scoring\n'
                 'Load times use the actual 2 ms offset; normal force is not horizontal braking impulse', fontsize=12)
    fig.savefig(output/'all-trial-mechanics.png', dpi=150)
    plt.close(fig)
    # Display the declared smooth clock, not an inferred physical speed target.
    t = np.linspace(0, 3.9, 391)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for rate in colors:
        def smooth(x):
            u = np.clip(x/.3, 0., 1.)
            return 3*u*u-2*u*u*u
        def integral(x):
            u = np.clip(x/.3, 0., 1.)
            return .3*(u**3-.5*u**4)+np.maximum(x-.3, 0.)
        clock_rate = 1+(rate-1)*(smooth(t-.2)-smooth(t-1.3))
        offset = (rate-1)*(integral(t-.2)-integral(t-1.3))
        axes[0].plot(t, clock_rate, color=colors[rate], label=f'Rate {rate:g}')
        axes[1].plot(t, offset, color=colors[rate])
    for ax, title, unit in zip(axes, ('Reference progression rate', 'Retained reference phase lag'),
                               ('Dimensionless · not body speed', 'Reference seconds')):
        ax.set(title=title, xlabel='Physical seconds', ylabel=unit)
        ax.grid(alpha=.2)
    axes[0].legend()
    fig.suptitle('Smooth clock; archived poses still use nearest-frame sampling')
    fig.savefig(output/'reference-profile.png', dpi=150)
    plt.close(fig)
    bundle = output/'viewer.js'
    subprocess.run(['web/viewer/node_modules/.bin/esbuild', 'web/viewer/mocap.js', '--bundle',
        '--format=iife', '--target=chrome110', '--minify', '--outfile='+str(bundle)], check=True)
    html = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Reference speed screen</title><style>:root{color-scheme:dark;font:16px/1.5 system-ui;background:#101c26;color:#e1ecf2}body{max-width:1200px;margin:24px auto;padding:0 20px}h1{font-size:1.6rem}p{color:#b7cbd6}select,button{font:inherit;max-width:100%;padding:7px;background:#243b49;color:#e1ecf2;border:1px solid #597989}nav{display:flex;flex-wrap:wrap;gap:10px;align-items:center}canvas{display:block;width:100%;height:55vh;min-height:350px;border:1px solid #375263;margin:12px 0}#frame{width:100%}a{color:#7be1ca}#mechanics-chart{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}svg,img{width:100%;height:auto}#mechanics-values{font-variant-numeric:tabular-nums}</style>
<h1>Reference speed: all 12 fitting trials</h1><p>Privileged teacher, four starts, three reference rates. These are physical muscle-driven trials, not learned graph skills or recovery validation. No external pushes or root assistance. All eight edited trials fail the declared controlled-braking criteria.</p>
<nav><select id="clip" aria-label="Recorded trial"></select><button data-camera="wide">Fixed camera</button><button data-camera="chase">Chase</button><button data-camera="orbit">Mouse orbit</button><input id="separate" type="checkbox" hidden></nav>
<canvas aria-label="Recorded physical human body and mechanics"></canvas><nav><button id="play">Play</button><select id="speed" aria-label="Playback speed"><option>.25</option><option>.5</option><option selected>1</option></select><span id="time"></span></nav>
<input id="frame" type="range" min="0" value="0" step="1" aria-label="Frame"><p id="stats"></p><p id="mechanics-values"></p><div id="mechanics-chart"></div>
<p>Yellow: actual COM and velocity. Purple: nominal 1 m/s walking velocity, not the edited reference rate. Green foot dots: solver load over 30 N, a display threshold only. Loads precede displayed states by 2 ms. External force is zero. Dashed timeline marks a fall; its full 1.5-second tail is retained.</p>
<p><a id="source">Trial metrics</a> · <a href="build.json">Provenance</a></p><details><summary>All trials and commanded reference clock</summary><img src="all-trial-mechanics.png" alt="All recorded trial mechanics"><img src="reference-profile.png" alt="Reference progression rate and phase lag"></details>
<script id="motion-data" type="application/json">__DATA__</script><script>__BUNDLE__</script></html>'''
    html = html.replace('__DATA__', json.dumps(dict(kind='physical', clips=clips)).replace('</', '<\\/'))
    for name in ('all-trial-mechanics.png', 'reference-profile.png'):
        encoded = base64.b64encode((output/name).read_bytes()).decode('ascii')
        html = html.replace(f'src="{name}"', f'src="data:image/png;base64,{encoded}"')
    (output/'index.html').write_text(html.replace('__BUNDLE__', bundle.read_text()))
    write_json(output/'build.json', dict(completed=True, clips=len(clips), rows=rows,
        report_sha256=digest(root/'report.json'), source_sha256=digest(__file__),
        scope_sha256=digest('artifacts/runtime/reference-speed-screen-20261106-scope.json'),
        sources_and_pins_verified=True, every_assigned_trial_included=True,
        all_fall_tails_verified=True, new_physical_decisions=0, model_inferences=0, optimizer_updates=0))
    print(json.dumps(dict(output=str(output), clips=len(clips))), flush=True)


if __name__ == '__main__':
    main()
