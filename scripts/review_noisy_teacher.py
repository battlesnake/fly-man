"""Saved-trace action/state audit and selected gallery; no new physics."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

ROOT=Path('artifacts/verification/noisy-teacher-control-20261105')
BANK=Path('artifacts/repertoire/feedback-distillation-20261105')


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report=json.loads((ROOT/'report.json').read_text());assert report['completed'] and not (ROOT/'failure.json').exists()
    assert digest(BANK/'teacher-bank.json')==report['teacher_bank_sha256']
    bank=json.loads((BANK/'teacher-bank.json').read_text())
    audit=[]
    for item in report['noisy_trials']:
        folder=Path(item['path']);old=next(c for c in bank['cases'] if c['seed']==item['seed'])
        assert old['pulse'] is None and item['pulse'] is None
        with np.load(folder/'traces.npz') as a,np.load(Path(old['path'])/'traces.npz') as b,np.load(folder/'nominal-intentions-unadmitted.npz') as n:
            for key in ('qpos','qvel','act','model_markers'):np.testing.assert_array_equal(a[key][0],b[key][0])
            count=min(len(a['time']),len(b['time']))
            np.testing.assert_allclose(a['time'][:count],b['time'][:count],rtol=0,atol=1e-9)
            points=a['model_markers'][:count];base=b['model_markers'][:count]
            relative=(points-points[:,:1])-(base-base[:,:1])
            index=n['index'];valid=index<len(b['y'])
            action_change=n['nominal'][valid]-b['y'][index[valid]]
            noise=n['executed']-n['nominal']
            audit.append(dict(seed=item['seed'],matched_frames=count,initial_physical_state_exact=True,
                              root_position_max_difference_m=float(np.linalg.norm(points[:,0]-base[:,0],axis=1).max()),
                              root_velocity_rms_difference_mps=float(np.sqrt(np.mean((a['qvel'][:count,:3]-b['qvel'][:count,:3])**2))),
                              relative_marker_rms_difference_m=float(np.sqrt(np.mean(relative**2))),
                              nominal_feedback_action_rms_difference=float(np.sqrt(np.mean(action_change**2))),
                              applied_raw_noise_rms=float(np.sqrt(np.mean(noise**2))),
                              noisy_trace_sha256=digest(folder/'traces.npz'),baseline_trace_sha256=digest(Path(old['path'])/'traces.npz')))
    (ROOT/'state-deviation.json').write_text(json.dumps(dict(completed=True,new_physical_decisions=0,trials=audit,
        scope='Matched saved calm-teacher prefixes and noisy-teacher trajectories. Action/state differences demonstrate an intervention, not learned graph recovery.'),indent=2)+'\n')
    output=ROOT/'viewer';output.mkdir(exist_ok=False);clips=[]
    selected=[]
    for passed in (True,False):selected.extend([c for c in report['branches'] if c['passed']==passed][:2])
    for branch,cases in ((False,report['noisy_trials']),(True,selected)):
        for item in cases:
            folder=Path(item['path'])
            label='1.5-second pure teacher continuation' if branch else 'four-second noisy teacher control'
            detail='privileged reference/phase feedback teacher'
            if branch:detail+=f"; starts at noisy-trial {item['source_noisy_seconds']:.2f}s, branch playback time is relative"
            else:detail+='; bounded correlated noise in 138 muscle groups, no external shove'
            with np.load(folder/'traces.npz') as a:
                points=a['model_markers'].tolist()
                clips.append(dict(category='Selected pure continuations' if branch else 'Noisy feedback teacher',
                                  source_name=f"Seed {item['seed']}",time=a['time'].tolist(),dt=.02,names=a['marker_names'].tolist(),
                                  target=points,model=points,passed=item['passed'],fallTime=item['first_failure_time'],
                                  successLabel='Passed '+label,failureLabel='Failed '+label,controlLabel=detail,
                                  report=str(Path('../../../..')/folder/'metrics.json')))
    for c in clips:assert (output/c['report']).resolve().is_file()
    subprocess.run(['web/viewer/node_modules/.bin/esbuild','web/viewer/mocap.js','--bundle','--format=iife',
                    '--target=chrome110','--minify','--outfile='+str(output/'viewer.js')],check=True)
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Motor-error teacher control</title>
<style>:root{color-scheme:dark;font:16px/1.5 system-ui;background:#101c26;color:#e1ecf2}body{max-width:1150px;margin:24px auto;padding:0 20px}h1{margin:0}p{color:#b7cbd6}select,button{font:inherit;padding:7px;background:#243b49;color:#e1ecf2;border:1px solid #597989;border-radius:5px}nav{display:flex;flex-wrap:wrap;gap:10px;align-items:center}canvas{display:block;width:100%;height:62vh;min-height:350px;border:1px solid #375263;margin:18px 0}#frame{width:100%}a{color:#7be1ca}</style>
<h1>Motor-error teacher control</h1><p>The feedback teacher walks with small correlated errors added to its muscle commands. Pure teacher continuations then start from the visited physical states. These are privileged teacher diagnostics, not learned fly-graph skills.</p>
<p>__COUNTS__ All eight noisy trials and the first two passing/two failing branches (when available) are included. Full recorded fall tails are retained. The teacher uses reference poses and timing.</p>
<nav><select id="clip" aria-label="Physical trial"></select><button data-camera="wide">Fixed camera</button><button data-camera="chase">Chase</button><button data-camera="orbit">Mouse orbit</button><input id="separate" type="checkbox" hidden></nav>
<canvas aria-label="Recorded physical human body"></canvas>
<nav><button id="play">Play</button><select id="speed" aria-label="Playback speed"><option>.25</option><option>.5</option><option selected>1</option></select><span id="time"></span></nav>
<input id="frame" type="range" min="0" value="0" step="1" aria-label="Frame"><p id="stats"></p><p>Playback speed changes viewing only. <a id="source">Physical trial metrics</a></p>
<script id="motion-data" type="application/json">__DATA__</script><script>__BUNDLE__</script></html>'''
    page=page.replace('__COUNTS__',f"Noisy controls {report['noisy_passes']}/8; pure continuations {report['admitted_branches']}/{len(report['branches'])}; data admission {'passed' if report['admission_passed'] else 'failed'}.")
    page=page.replace('__DATA__',json.dumps(dict(kind='physical',clips=clips)).replace('</','<\\/')).replace('__BUNDLE__',(output/'viewer.js').read_text())
    (output/'index.html').write_text(page)
    (output/'build.json').write_text(json.dumps(dict(clips=len(clips),new_physics=False,source_report_sha256=digest(ROOT/'report.json')),indent=2)+'\n')
    print(json.dumps(dict(viewer=str(output/'index.html'),clips=len(clips),matched_state_audit=str(ROOT/'state-deviation.json'))))


if __name__=='__main__':main()
