"""Selected frozen-noise comparisons: complete falls, clear labels, all-trial context."""
import html
import json
import os
from pathlib import Path
import subprocess
import sys


root=Path.cwd();study=Path('artifacts/fullbody/exploration-probe-20261101')
output=Path('artifacts/exploration-review-20261101');output.mkdir(parents=True,exist_ok=False)
viewer=Path('artifacts/three-viewer-exploration-20261101')
selection=[]
for sigma,scenario,seed in [(.005,'sequence-1.0',501),(0.,'sequence-1.0',501),(.02,'sequence-1.0',501),
                             (0.,'calm',504),(.005,'calm',504)]:
    path=study/f'std-{sigma:g}'/scenario/f'seed-{seed}'
    m=json.loads((path/'metrics.json').read_text());assert m['invalid_transition'] is None
    a=json.loads((path/'sequence-analysis.json').read_text())
    pulses=sum(p['applied_intervals']>0 for p in a['pushes'])
    outcome=f"Fall at {m['physical_fall']['time']:.2f} s, including 1.5 s aftermath." if m['physical_fall'] else f"No fall through {m['simulation_seconds']:.2f} s."
    reason=('Same frozen 300k graph and matched starting state; no optimizer or teacher takeover. '
            'Selected to show that command noise can help one trial and hurt another. '+outcome+
            f" {pulses} applied pulses; {m['recovery']['classification'].replace('_',' ')}. No extra-step claim.")
    selection.append({'path':str(path),'label':f'Frozen fly · command σ={sigma:g} · {scenario} · {seed}',
                      'group':'Frozen-controller exploration, not learning','reason':reason})
config=Path('configs/viewer-exploration-20261101.json');config.write_text(json.dumps(selection,indent=2)+'\n')
import numpy as np
starts={}
for item in selection:
    path=Path(item['path']);m=json.loads((path/'metrics.json').read_text());key=m['seed']
    with np.load(path/'traces.npz') as trace:
        initial={name:trace[name][0].copy() for name in ('qpos','qvel','act')}
    if key in starts:
        for name,value in initial.items():np.testing.assert_array_equal(value,starts[key]['state'][name])
        assert m['disturbances']['config']==starts[key]['disturbances']
    else:starts[key]={'state':initial,'disturbances':m['disturbances']['config']}
(output/'matched-starts.json').write_text(json.dumps({'passed':True,'episodes':len(selection),
    'seeds':list(starts),'verified':'Bit-identical qpos/qvel/act and identical realized forcing configuration across command-noise scales.'},indent=2)+'\n')
videos=[]
for index,item in enumerate(selection[:3]):
    render=Path('artifacts/replays')/f'exploration-20261101-{index}-seed-501'
    subprocess.run([sys.executable,'-B','-m','human_fly.replay','--episode',item['path'],
        '--output',str(render),'--camera','oblique','--quality','fast','--annotate','--hide-tendons'],check=True)
    manifest=json.loads((render/'manifest.json').read_text());m=json.loads((Path(item['path'])/'metrics.json').read_text())
    assert manifest['includes_final_state'] and all(v==0 for v in manifest['state_max_abs_error'].values())
    assert abs(manifest['frame_times'][-1]-m['simulation_seconds'])<1e-9
    if m['physical_fall']:assert manifest['frame_times'][-1]-m['physical_fall']['time']>=1.5-1e-9
    videos.append({**item,'render':str(render)})


def link(path):return html.escape(os.path.relpath(root/path,root/output),quote=True)
cards=[]
for item in videos:
    cards.append(f'<article><h2>{html.escape(item["label"])}</h2><label><input class="compare" type="checkbox" checked> Compare from start</label>'
        f'<video controls preload="metadata" poster="{link(Path(item["render"])/"thumbnail.png")}" src="{link(Path(item["render"])/"audience.mp4")}"></video><p>{html.escape(item["reason"])}</p></article>')
report=json.loads((study/'report.json').read_text())
rows=[]
for sigma,scenarios in report['summary'].items():
    rows.append('<tr><td>'+sigma+'</td>'+''.join(f'<td>{scenarios[s]["no_fall"]}/8</td>' for s in ('calm','sequence-0.1','sequence-1.0'))+'</tr>')
(output/'index.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Human Fly · Frozen command-noise study</title>
<style>:root{{color-scheme:dark;font:15px/1.5 system-ui;background:#10171c;color:#e0e9eb}}body{{max-width:1500px;margin:auto;padding:28px}}a{{color:#91d7d4}}h1{{font-size:30px}}h2{{font-size:17px;min-height:3em}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(350px,1fr));gap:16px}}article{{background:#18232b;border:1px solid #31434e;border-radius:10px;padding:16px}}video,img{{width:100%;display:block;margin-top:14px}}button,select{{background:#23353e;color:inherit;border:1px solid #44606b;padding:9px;border-radius:6px}}.toolbar{{display:flex;gap:12px;margin:22px 0}}table{{border-collapse:collapse}}td,th{{padding:8px 22px;border-bottom:1px solid #44606b}}</style>
<h1>Same fly controller, different command noise</h1><p><a href="{link(viewer/'index.html')}">Interactive 3D viewer: fixed, chase and mouse-controlled cameras</a></p>
<p>All these runs use the unchanged 300k graph controller. Random noise is added to its muscle-group commands, separately from the physical wind and pushes. There was no optimizer or teacher takeover: a lucky noisy success is not a learned recovery.</p>
<p>The three videos share seed 501 and the same four-pulse schedule. The selected smaller-noise run completes 16 seconds; its deterministic counterpart and larger-noise counterpart fall. The viewer also includes seed 504, where smaller noise breaks a calm walk. Every selected fall includes its complete saved 1.5-second aftermath.</p>
<table><thead><tr><th>Command noise std</th><th>Calm</th><th>Tiny sequence</th><th>Gentle sequence</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<p>Valid no-fall completions through 16 seconds, eight training starts per cell. Numerical failures count as failures. These are training diagnostics, not final-test results or evidence of a distinct recovery step. <a href="{link(study/'paired-report.json')}">All paired results</a> · <a href="{link(study/'action-validation.json')}">Action reproduction check</a></p>
<div class="toolbar"><button id="play">Play checked from start</button><button id="pause">Pause all</button><label>Speed <select id="rate"><option value="1">1×</option><option value="0.5">½×</option><option value="0.25">¼×</option></select></label></div>
<div class="grid">{''.join(cards)}</div><a href="{link(study/'paired-noise.png')}"><img src="{link(study/'paired-noise.png')}" alt="All paired noise-study trials"></a>
<p><a href="{link(Path('artifacts/verification/recovery-steps-20261101/seed-111-contact-zoom.png'))}">Separate retained-controller contact audit, seed 111</a>: the earlier 140 ms contact advance does not meet the added clearance and sustained-load criteria.</p>
<script>const videos=[...document.querySelectorAll('video')];document.querySelector('#pause').onclick=()=>videos.forEach(v=>v.pause());document.querySelector('#play').onclick=()=>videos.forEach(v=>{{v.pause();if(v.closest('article').querySelector('.compare').checked){{v.currentTime=0;v.play().catch(()=>{{}})}}}});document.querySelector('#rate').onchange=e=>videos.forEach(v=>v.playbackRate=Number(e.target.value));</script></html>''')
(output/'selection.json').write_text(json.dumps({'runs':selection,'videos':videos},indent=2)+'\n')
for command in [
    ['npm','run','build','--prefix','web/viewer'],
    [sys.executable,'-B','-m','human_fly.three_export','--runs',str(config),'--output',str(viewer),
     '--body','full','--hide-tendons','--review',str(output/'index.html')],
    ['node','scripts/check_fullbody_viewer.mjs',str(viewer)],
    ['node','scripts/check_fullbody_review.mjs',str(output)],
]:subprocess.run(command,check=True)
print(json.dumps({'viewer':str(viewer/'index.html'),'review':str(output/'index.html'),'runs':len(selection),'videos':len(videos)}),flush=True)
