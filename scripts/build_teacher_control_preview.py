"""Compare saved open-loop failures with new closed-loop teacher controls."""
import json
from pathlib import Path
import subprocess

import numpy as np


def main():
    root=Path('artifacts/verification/free-teacher-closed-loop-20261105')
    current=json.loads((root/'report.json').read_text());assert current['completed']
    previous=json.loads(Path('artifacts/verification/free-teacher-continuation-20261104/report.json').read_text())
    assert previous['completed']
    output=root/'viewer';output.mkdir(exist_ok=False)
    clips=[]
    for prior in previous['cases']:
        match=[c for c in current['cases'] if (c['seed'],c['source_index'])==(prior['seed'],prior['source_index'])]
        assert len(match)==2
        for case in [dict(prior,variant='recorded quaternion commands'),*match]:
            folder=Path(case['path'])
            with np.load(folder/'traces.npz') as data:
                clips.append(dict(category=f"Seed {case['seed']} / start {case['source_index']}",
                                  source_name=case['variant'],time=data['time'].tolist(),dt=.02,
                                  names=data['marker_names'].tolist(),target=data['target_markers'].tolist(),
                                  model=data['model_markers'].tolist(),passed=case['passed'],
                                  fallTime=case['first_failure_time'],successLabel='Passed two-second teacher control',
                                  failureLabel='Failed two-second teacher control',
                                  controlLabel=('muscle-driven recorded commands; no feedback' if case['variant'].startswith('recorded')
                                                else 'muscle-driven feedback teacher; privileged reference and phase'),
                                  report=str(Path('../../../..')/folder/'metrics.json')))
    # Viewer is four directory levels below repository root.
    assert len(clips)==24
    for clip in clips:assert (output/clip['report']).resolve().is_file(),clip['report']
    subprocess.run(['web/viewer/node_modules/.bin/esbuild','web/viewer/mocap.js','--bundle','--format=iife','--target=chrome110',
                    '--minify','--outfile='+str(output/'viewer.js')],check=True)
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Teacher feedback control</title>
<style>:root{color-scheme:dark;font:16px/1.5 system-ui;background:#101c26;color:#e1ecf2}body{max-width:1150px;margin:24px auto;padding:0 20px}h1{margin:0}p{color:#b7cbd6}select,button{font:inherit;padding:7px;background:#243b49;color:#e1ecf2;border:1px solid #597989;border-radius:5px}nav{display:flex;flex-wrap:wrap;gap:10px;align-items:center}canvas{display:block;width:100%;height:62vh;min-height:350px;border:1px solid #375263;margin:18px 0}#frame{width:100%}a{color:#7be1ca}</style>
<h1>Teacher feedback control</h1><p>Eight matched starts: previous recorded-command replay, original-body feedback teacher, and quaternion-body feedback teacher. These are teacher diagnostics, not learned fly-graph skills. The feedback teacher uses reference poses and phase.</p>
<p>__COUNTS__ Full recorded fall tails are retained. Two-second control is not sustained walking or disturbance recovery.</p>
<nav><select id="clip" aria-label="Physical trial"></select><button data-camera="wide">Fixed camera</button><button data-camera="chase">Chase</button><button data-camera="orbit">Mouse orbit</button><input id="separate" type="checkbox" hidden></nav>
<canvas aria-label="Recorded physical human body"></canvas>
<nav><button id="play">Play</button><select id="speed" aria-label="Playback speed"><option>.25</option><option>.5</option><option selected>1</option></select><span id="time"></span></nav>
<input id="frame" type="range" min="0" value="0" step="1" aria-label="Frame"><p id="stats"></p><p>Playback speed changes viewing only. <a id="source">Physical trial metrics</a></p>
<script id="motion-data" type="application/json">__DATA__</script><script>__BUNDLE__</script></html>'''
    counts=current['passing_cases']
    page=page.replace('__COUNTS__',f"Passed: recorded replay {previous['passing_cases']}/8; original feedback {counts['scalar']}/8; quaternion feedback {counts['quaternion']}/8.")
    page=page.replace('__DATA__',json.dumps(dict(kind='physical',clips=clips)).replace('</','<\\/'))
    page=page.replace('__BUNDLE__',(output/'viewer.js').read_text())
    (output/'index.html').write_text(page)
    print(output/'index.html')


if __name__=='__main__':main()
