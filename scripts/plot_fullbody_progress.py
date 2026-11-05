"""Plot matched development survival; finite-horizon survival is not recovery."""
import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main(args):
    candidates = [
        ('Teacher', 'teacher-diagnostics-20261030'),
        ('Graph 100k', 'graph-100k-dev'),
        ('Query 150k', 'fullbody-dagger-150k-dev'),
        ('Balanced 150k', 'fullbody-balanced-150k-dev'),
        ('Grouped 150k', 'fullbody-grouped-150k-dev'),
        ('Grouped + PPO 50k', 'grouped-ppo-50k-dev'),
    ]
    if args.candidates:
        candidates = [tuple(value.split('=',1)) for value in args.candidates]
        if any(len(item)!=2 for item in candidates):
            raise ValueError('Use Label=directory for plot candidates')
    scenarios = [('calm', 'Calm'), ('wind', 'Wind ≤5 N'),
                 ('shoulder-right-jab', 'Right upper-arm jab · 10 N·s'),
                 ('back-shove', 'Back shove · 10 N·s')]
    colors = ['#8291a6', '#9da9b7', '#a09bd2', '#b98aaf', '#418fa0', '#df9456']
    data = {name: json.loads((Path('artifacts/fullbody')/name/'results.json').read_text())
            for _, name in candidates}
    args.output.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
    export = []
    for ax, (scenario, title) in zip(axes.flat, scenarios):
        for x, (label, name) in enumerate(candidates):
            color=colors[x%len(colors)]
            rows = [r for r in data[name] if r['scenario']==scenario]
            rows=[r for r in rows if r['seed'] in (100,101,102,103)]
            assert sorted(r['seed'] for r in rows)==[100,101,102,103]
            durations = [r['physical_fall']['time'] if r['physical_fall'] else r['simulation_seconds'] for r in rows]
            successes = sum(r['physical_fall'] is None and r['invalid_transition'] is None for r in rows)
            ax.bar(x, np.mean(durations), color=color, width=.7, alpha=.85)
            for offset, row, duration in zip(np.linspace(-.18,.18,4), rows, durations):
                marker='o' if row['physical_fall'] else 'x' if row['invalid_transition'] else '^'
                ax.scatter(x+offset, duration, marker=marker,
                           s=28, color='#15242e', zorder=3)
            ax.text(x, 12.2, f'{successes}/4', ha='center', fontsize=9)
            export.append({'candidate':name,'label':label,'scenario':scenario,'seeds':[r['seed'] for r in rows],
                           'durations_seconds':durations,'no_fall_through_horizon':successes,
                           'invalid_trials':sum(r['invalid_transition'] is not None for r in rows)})
        ax.axhline(11.7, color='#65727b', linewidth=.8, linestyle='--')
        ax.set(title=title, ylim=(0,13.3), ylabel='Time before fall / observation end (s)')
        ax.set_xticks(range(len(candidates)), [label for label,_ in candidates], rotation=20, ha='right')
        ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    fig.suptitle('Articulated-body development comparisons · seeds 100–103', fontsize=16)
    fig.text(.5,.015,'Bars: mean observed duration. Dots: falls; triangles: observation ended without a fall; ×: invalid before fall. '
             'Counts: no-fall trials / 4.\n11.7 s is a finite observation limit. These are different training variants, '
             'not a single learning curve; survival alone is not recovery.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0,.065,1,.96))
    fig.savefig(args.output/'survival.svg'); fig.savefig(args.output/'survival.png',dpi=140)
    plt.close(fig)
    (args.output/'data.json').write_text(json.dumps(export,indent=2)+'\n')
    shutil.copy2(__file__,args.output/Path(__file__).name)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('artifacts/fullbody-progress-20261030'))
    p.add_argument('--candidates',nargs='+',help='Label=directory entries under artifacts/fullbody')
    main(p.parse_args())
