"""Saved physical comparison of the explicit-balance fit and its prior method."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path('artifacts/repertoire/free-balance-fit-20261105')
PRIOR = Path('artifacts/repertoire/student-coverage-fit-20261105')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'viewer')
    args = parser.parse_args()
    assert args.output.parent == ROOT
    reports = [json.loads((folder/'development/report.json').read_text()) for folder in (PRIOR, ROOT)]
    assert all(r['completed'] and not (folder/'development/failure.json').exists() for folder, r in zip((PRIOR, ROOT), reports))
    args.output.mkdir(exist_ok=False)
    clips = []
    for label, report in zip(('Previous student-state fit', 'Explicit balance inputs'), reports):
        for case in report['trials']:
            folder = Path(case['path'])
            condition = case['condition'].replace('_', ' ')
            control = 'Physical-state graph; no teacher clock, phase or reference'
            if case['pulse']:
                p = case['pulse']
                control += f"; {np.linalg.norm(p['force']):.1f} N on {p['body']} at {p['start']:.2f}s for {p['duration']:.2f}s"
            horizon = 30 if case['condition'] == 'calm_30s' else 6
            with np.load(folder/'traces.npz') as saved:
                points = saved['model_markers'].tolist()
                clips.append(dict(category=label, source_name=f"Seed {case['seed']} · {condition}",
                    time=saved['time'].tolist(), dt=.02, names=saved['marker_names'].tolist(), target=points, model=points,
                    passed=case['passed'], fallTime=case['first_failure_time'],
                    successLabel=f'Passed {horizon}-second screen', failureLabel=f'Failed {horizon}-second screen',
                    controlLabel=control, report=str(Path('../../../..')/folder/'metrics.json')))
    for clip in clips:
        assert (args.output/clip['report']).resolve().is_file()
    subprocess.run(['web/viewer/node_modules/.bin/esbuild', 'web/viewer/mocap.js', '--bundle', '--format=iife',
                    '--target=chrome110', '--minify', '--outfile='+str(args.output/'viewer.js')], check=True)
    counts = []
    for label, report in zip(('Previous fit', 'Explicit balance inputs'), reports):
        parts = [f"calm {report['calm_passes']}/8"]
        if report['mild_pulse_passes'] is not None: parts.append(f"mild pushes {report['mild_pulse_passes']}/8")
        if report['endurance_passes'] is not None: parts.append(f"30-second calm {report['endurance_passes']}/8")
        counts.append(label+': '+', '.join(parts)+'.')
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Explicit balance inputs</title>
<style>:root{color-scheme:dark;font:16px/1.5 system-ui;background:#101c26;color:#e1ecf2}body{max-width:1150px;margin:24px auto;padding:0 20px}h1{margin:0}p{color:#b7cbd6}select,button{font:inherit;padding:7px;background:#243b49;color:#e1ecf2;border:1px solid #597989;border-radius:5px}nav{display:flex;flex-wrap:wrap;gap:10px;align-items:center}canvas{display:block;width:100%;height:62vh;min-height:350px;border:1px solid #375263;margin:18px 0}#frame{width:100%}a{color:#7be1ca}</style>
<h1>Explicit balance inputs</h1><p>Two fresh graph fits share the same teaching data and 16,384-update budget. The new fit receives explicit COM motion, angular momentum, foot placement and clearance observations. Every muscle command passes through the fly graph. Neither controller receives teacher timing during these physical runs.</p>
<p>__COUNTS__ These development screens do not establish robust large-impulse recovery or a learned movement repertoire. All recorded falls are retained.</p>
<nav><select id="clip" aria-label="Physical trial"></select><button data-camera="wide">Fixed camera</button><button data-camera="chase">Chase</button><button data-camera="orbit">Mouse orbit</button><input id="separate" type="checkbox" hidden></nav>
<canvas aria-label="Recorded physical human body"></canvas>
<nav><button id="play">Play</button><select id="speed" aria-label="Playback speed"><option>.25</option><option>.5</option><option selected>1</option></select><span id="time"></span></nav>
<input id="frame" type="range" min="0" value="0" step="1" aria-label="Frame"><p id="stats"></p><p>Playback speed changes viewing only. <a id="source">Physical trial metrics</a></p>
<script id="motion-data" type="application/json">__DATA__</script><script>__BUNDLE__</script></html>'''
    page = page.replace('__COUNTS__', ' '.join(counts))
    page = page.replace('__DATA__', json.dumps(dict(kind='physical', clips=clips)).replace('</', '<\\/'))
    page = page.replace('__BUNDLE__', (args.output/'viewer.js').read_text())
    (args.output/'index.html').write_text(page)
    build = dict(clips=len(clips), new_physics=False,
                 source_report_sha256={str(p/'development/report.json'): hashlib.sha256((p/'development/report.json').read_bytes()).hexdigest() for p in (PRIOR, ROOT)},
                 failed_clips=[i for i, c in enumerate(clips) if not c['passed']])
    (args.output/'build.json').write_text(json.dumps(build, indent=2)+'\n')
    print(json.dumps(dict(clips=len(clips), viewer=str(args.output/'index.html'))))


if __name__ == '__main__': main()
