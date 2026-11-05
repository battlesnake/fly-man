"""Standalone, explicitly kinematic marker preview of completed IK outputs."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('artifacts/mocap/retarget-pilot-v2-20261104'))
    parser.add_argument('--physical-review',action='store_true')
    parser.add_argument('--motion-review',action='store_true')
    parser.add_argument('--viewer-name',default='viewer')
    args=parser.parse_args()
    report=json.loads((args.root/'report.json').read_text());assert report.get('complete',report.get('completed'))
    if Path(args.viewer_name).name!=args.viewer_name:raise ValueError('Expected a directory name')
    output=args.root/args.viewer_name;output.mkdir(exist_ok=False)
    clips=[]
    for trial in report.get('trials',[]) if args.motion_review else []:
        folder=Path(trial['path'])
        with np.load(folder/'traces.npz') as data:
            clips.append(dict(category=trial['category'],source_name=f"{trial['actor']} · {trial['clip']} · {trial['rate']}x",
                time=data['time'].tolist(),dt=.02,names=data['marker_names'].tolist(),
                target=data['target_markers'].tolist(),model=data['model_markers'].tolist(),
                passed=trial['completed_motion'],fallTime=trial['first_failure_time'],
                successLabel='Completed reference duration',failureLabel='Did not complete motion',
                rms=trial['marker_rms_m'],report='../'+folder.name+'/metrics.json'))
    for trial in report.get('trials',[]) if args.physical_review else []:
        folder=args.root/f"seed-{trial['seed']}"
        with np.load(folder/'traces.npz') as data:
            clips.append(dict(category=f"Seed {trial['seed']}",source_name='Reference-free walking',time=data['time'].tolist(),dt=.02,
                names=data['marker_names'].tolist(),target=data['model_markers'].tolist(),model=data['model_markers'].tolist(),
                passed=trial['survived_16s'],fallTime=trial['physical_fall']['time'] if trial['physical_fall'] else None,
                report=f"../seed-{trial['seed']}/metrics.json"))
    for clip in [] if args.physical_review or args.motion_review else report['clips']:
        with np.load(clip['reference']) as data:
            clips.append(dict(category=clip['category'],source_name=clip['source']['name'],
                time=data['time'].tolist(),dt=clip['frame_dt'],names=data['marker_names'].tolist(),
                target=data['target_markers'].tolist(),model=data['model_markers'].tolist(),
                passed=clip['kinematic_screen_passed'],rms=clip['coordinate_rms_m'],maximum=clip['maximum_marker_error_m'],
                report='../'+clip.get('id',clip['category'])+'/report.json'))
    subprocess.run(['web/viewer/node_modules/.bin/esbuild','web/viewer/mocap.js','--bundle','--format=iife','--target=chrome110','--minify','--outfile='+str(output/'viewer.js')],check=True)
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Human Fly · Mocap retargeting</title>
<style>:root{color-scheme:dark;font:16px/1.5 system-ui;background:#101c26;color:#e1ecf2}body{margin:24px auto;max-width:1150px;padding:0 20px}h1{margin:0}p{color:#b7cbd6}select,button{font:inherit;padding:7px;background:#243b49;color:#e1ecf2;border:1px solid #597989;border-radius:5px}nav{display:flex;flex-wrap:wrap;gap:10px;align-items:center}canvas{display:block;width:100%;height:62vh;min-height:350px;border:1px solid #375263;margin:18px 0}#frame{width:100%}a{color:#7be1ca}.mint{color:#7be1ca}.gold{color:#f2bf78}</style>
<h1>Mocap retargeting</h1><p>Kinematic references only. These poses have not been executed by muscles or learned by the controller.</p>
<nav><select id="clip" aria-label="Motion clip"></select><button data-camera="wide">Fixed camera</button><button data-camera="chase">Chase</button><button data-camera="orbit">Mouse orbit</button><label><input type="checkbox" id="separate">Side by side</label></nav>
<p><span class="gold">Gold: morphology-adjusted mocap targets</span> · <span class="mint">Mint: fitted human model markers</span></p><canvas aria-label="3D kinematic comparison"></canvas>
<nav><button id="play">Play</button><select id="speed" aria-label="Preview speed"><option>.9</option><option selected>1</option><option>1.1</option><option>.25</option></select><span id="time"></span></nav><input id="frame" type="range" min="0" value="0" step="1" aria-label="Frame"><p id="stats"></p><p>Speed here changes preview playback only; it does not demonstrate physical feasibility. <a id="source">Motion source and fitting report</a></p>
<script id="motion-data" type="application/json">__DATA__</script><script>__BUNDLE__</script></html>'''
    if args.physical_review or args.motion_review:
        decision='passed' if report['admission_passed'] else 'failed'
        page=page.replace('Mocap retargeting','Reference-free walking review').replace('Kinematic references only. These poses have not been executed by muscles or learned by the controller.',f'Recorded physical muscle control. No live teacher poses or clock inputs. This candidate {decision} its physical admission gate.')
        page=page.replace('<span class="gold">Gold: morphology-adjusted mocap targets</span> · ','').replace('Mint: fitted human model markers','Mint: recorded human body markers')
        page=page.replace('<label><input type="checkbox" id="separate">Side by side</label>','<input type="checkbox" id="separate" hidden>')
        page=page.replace('Speed here changes preview playback only; it does not demonstrate physical feasibility.','Playback speed changes viewing only. Full fall tails are included.').replace('Motion source and fitting report','Physical trial metrics')
    if args.motion_review:
        page=page.replace('Reference-free walking review','Seven-motion physical review')
        page=page.replace('No live teacher poses or clock inputs.','Actor receives physical state, skill, velocity and rate. Targets scored pretraining only.')
    page=page.replace('__DATA__',json.dumps({'kind':'physical' if args.physical_review or args.motion_review else 'kinematic','clips':clips}).replace('</','<\\/')).replace('__BUNDLE__',(output/'viewer.js').read_text())
    (output/'index.html').write_text(page)
    print(output/'index.html')


if __name__=='__main__':main()
