"""Saved teacher, initializer and fixed-endpoint student physical comparison."""
import json
import argparse
from pathlib import Path
import subprocess

import numpy as np


def main():
    root=Path('artifacts/repertoire/feedback-distillation-20261105')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=root/'viewer')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--weighted',action='store_true',help='Compare the separate correction-weighted endpoint with saved original controls')
    mode.add_argument('--coverage',action='store_true',help='Compare the fixed16384-update coverage endpoint')
    mode.add_argument('--coverage-cpu',action='store_true',help='Compare the separately qualified CPU16384 endpoint')
    mode.add_argument('--intrinsic',action='store_true',help='Compare learned neuron gain/bias with frozen-graph coverage')
    mode.add_argument('--student-coverage',action='store_true',help='Compare the fixed fit with longer student-state teacher labels')
    args=parser.parse_args()
    intrinsic_mode=args.intrinsic or args.student_coverage
    coverage_mode=args.coverage or args.coverage_cpu or intrinsic_mode
    weighted=Path('artifacts/repertoire/correction-weighted-fit-20261105')
    coverage=Path('artifacts/repertoire/noise-coverage-fit-cpu-20261105' if args.coverage_cpu or intrinsic_mode else 'artifacts/repertoire/noise-coverage-fit-20261105')
    intrinsic=Path('artifacts/repertoire/intrinsic-graph-fit-20261105')
    student_coverage=Path('artifacts/repertoire/student-coverage-fit-20261105')
    assert args.output.parent==(student_coverage if args.student_coverage else intrinsic if args.intrinsic else coverage if coverage_mode else weighted if args.weighted else root)
    teacher=json.loads((root/'teacher-bank.json').read_text())
    initial=json.loads((root/'initial-review/report.json').read_text())
    final=json.loads((root/'final-review/report.json').read_text())
    assert teacher['completed'] and initial['completed'] and final['completed']
    output=args.output;output.mkdir(exist_ok=False);clips=[]
    groups=[('Feedback teacher (training data)',teacher['cases'],True),
            ('Fresh graph initializer',initial['trials'],False),
            ('4096-update graph endpoint',final['trials'],False)]
    if args.weighted or coverage_mode:
        prior=final
        final=json.loads((weighted/'development/report.json').read_text());assert final['completed']
        groups=[('Fresh graph initializer',initial['trials'],False),
                ('Rejected uniform-correction fit',prior['trials'],False),
                ('Correction-weighted fit',final['trials'],False)]
    if coverage_mode:
        weighted_final=final
        final=json.loads((coverage/'development/report.json').read_text());assert final['completed']
        groups.append(('Broader coverage · 16384 updates',final['trials'],False))
    if intrinsic_mode:
        frozen_final=final
        final=json.loads((intrinsic/'development/report.json').read_text());assert final['completed']
        groups.append(('Learned neuron gains/biases · 16384 updates',final['trials'],False))
    if args.student_coverage:
        intrinsic_final=final
        final=json.loads((student_coverage/'development/report.json').read_text());assert final['completed']
        groups.append(('Longer student-state labels · 16384 updates',final['trials'],False))
    correction=json.loads((root/'corrections/report.json').read_text())
    assert correction['completed'] and correction['admission_passed']
    selected=[]
    for passed in (True,False):
        selected.extend([c for c in correction['branches'] if c['passed']==passed][:2])
    groups.append(('Teacher takeover (selected training branches)',selected,True))
    for label,cases,privileged in groups:
        for c in cases:
            folder=Path(c['path']);pulse=c['pulse'];control=('privileged reference/phase teacher' if privileged else 'physical-state graph; no reference/phase input')
            takeover='source_student_seconds' in c
            if takeover:control+=f"; starts from student state at {c['source_student_seconds']:.2f}s (branch time is relative)"
            if pulse:
                clock=' on original student clock' if takeover else ''
                control+=f"; {np.linalg.norm(pulse['force']):.1f} N on {pulse['body']} at {pulse['start']:.2f}s{clock} for {pulse['duration']:.2f}s"
            with np.load(folder/'traces.npz') as a:
                points=a['model_markers'].tolist()
                screen='30-second calm screen' if c.get('condition')=='calm_30s' else 'six-second physical screen'
                condition=c.get('condition','mild_pulse' if pulse else 'calm').replace('_',' ')
                clips.append(dict(category=label,source_name=f"Seed {c['seed']} · {condition}",
                                  time=a['time'].tolist(),dt=.02,names=a['marker_names'].tolist(),target=points,model=points,
                                  passed=bool(c.get('passed',c.get('admitted',False))),fallTime=c['first_failure_time'],
                                  successLabel='Passed 1.5-second teaching branch' if takeover else 'Passed '+screen,
                                  failureLabel='Failed 1.5-second teaching branch' if takeover else 'Failed '+screen,
                                  controlLabel=control,report=str(Path('../../../..')/folder/'metrics.json')))
    for c in clips:assert (output/c['report']).resolve().is_file()
    subprocess.run(['web/viewer/node_modules/.bin/esbuild','web/viewer/mocap.js','--bundle','--format=iife',
                    '--target=chrome110','--minify','--outfile='+str(output/'viewer.js')],check=True)
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Feedback distillation</title>
<style>:root{color-scheme:dark;font:16px/1.5 system-ui;background:#101c26;color:#e1ecf2}body{max-width:1150px;margin:24px auto;padding:0 20px}h1{margin:0}p{color:#b7cbd6}select,button{font:inherit;padding:7px;background:#243b49;color:#e1ecf2;border:1px solid #597989;border-radius:5px}nav{display:flex;flex-wrap:wrap;gap:10px;align-items:center}canvas{display:block;width:100%;height:62vh;min-height:350px;border:1px solid #375263;margin:18px 0}#frame{width:100%}a{color:#7be1ca}</style>
<h1>Feedback distillation</h1><p>Saved muscle-driven runs on the quaternion body. The teaching network uses reference timing. Graph students use physical state and commands only. The final student has exactly 4096 supervised updates, including qualified corrections from student-visited states.</p>
<p>__COUNTS__ This six-second screen does not establish robust walking, strong-push recovery, transitions or a learned movement repertoire. Full recorded falls are retained.</p>
<nav><select id="clip" aria-label="Physical trial"></select><button data-camera="wide">Fixed camera</button><button data-camera="chase">Chase</button><button data-camera="orbit">Mouse orbit</button><input id="separate" type="checkbox" hidden></nav>
<canvas aria-label="Recorded physical human body"></canvas>
<nav><button id="play">Play</button><select id="speed" aria-label="Playback speed"><option>.25</option><option>.5</option><option selected>1</option></select><span id="time"></span></nav>
<input id="frame" type="range" min="0" value="0" step="1" aria-label="Frame"><p id="stats"></p><p>Playback speed changes viewing only. <a id="source">Physical trial metrics</a></p>
<script id="motion-data" type="application/json">__DATA__</script><script>__BUNDLE__</script></html>'''
    counts=f"Teacher bank {teacher['admitted_episodes']}/16; matched calm initializer {initial['calm_passes']}/8 → endpoint {final['calm_passes']}/8."
    if args.weighted:
        counts=f"Matched calm: initializer {initial['calm_passes']}/8; uniform-correction fit {prior['calm_passes']}/8; weighted fit {final['calm_passes']}/8."
        page=page.replace('Feedback distillation','Correction-weighted fit').replace(
            'The final student has exactly 4096 supervised updates, including qualified corrections from student-visited states.',
            'Each fitted student has 4096 supervised updates from fresh initialization. The weighted fit gives the first takeover states more weight; the physical tests are unchanged.')
    if coverage_mode:
        counts=f"Six-second calm: initializer {initial['calm_passes']}/8; uniform fit {prior['calm_passes']}/8; weighted fit {weighted_final['calm_passes']}/8; broader coverage {final['calm_passes']}/8."
        if final['endurance_passes'] is not None:counts+=f" Thirty-second calm screen {final['endurance_passes']}/8."
        page=page.replace('Feedback distillation','Broader physical-error coverage').replace(
            'The final student has exactly 4096 supervised updates, including qualified corrections from student-visited states.',
            'Earlier fitted students have 4096 updates. The new student has 16384 updates from fresh initialization and uses qualified continuations from noisy-teacher states. It changes both data and fitting dose.').replace(
            'This six-second screen does not establish robust walking, strong-push recovery, transitions or a learned movement repertoire.',
            'These development tests do not establish robust large-impulse recovery, transitions or a learned movement repertoire.')
    if final['mild_pulse_passes'] is not None:counts+=f" Endpoint mild-pulse screen {final['mild_pulse_passes']}/8."
    if intrinsic_mode:
        counts=f"Six-second calm: frozen graph {frozen_final['calm_passes']}/8; learned neuron gains/biases {final['calm_passes']}/8."
        if final['mild_pulse_passes'] is not None:counts+=f" Mild pulses {final['mild_pulse_passes']}/8."
        if final['endurance_passes'] is not None:counts+=f" Thirty-second calm {final['endurance_passes']}/8."
        page=page.replace('Broader physical-error coverage','Learning neuron responses').replace(
            'Earlier fitted students have 4096 updates. The new student has 16384 updates from fresh initialization and uses qualified continuations from noisy-teacher states. It changes both data and fitting dose.',
            'The two coverage fits share the same fresh initialization, data, sampler and 16384-update dose. The new fit additionally learns neuron gains and biases. Signed wiring remains fixed; every muscle command still passes through the graph.')
    if args.student_coverage:
        counts=f"Six-second calm: previous intrinsic fit {intrinsic_final['calm_passes']}/8; longer student-state labels {final['calm_passes']}/8."
        if final['mild_pulse_passes'] is not None:counts+=f" Mild pulses {final['mild_pulse_passes']}/8."
        if final['endurance_passes'] is not None:counts+=f" Thirty-second calm {final['endurance_passes']}/8."
        page=page.replace('Learning neuron responses','Learning from student-state corrections').replace(
            'The two coverage fits share the same fresh initialization, data, sampler and 16384-update dose. The new fit additionally learns neuron gains and biases. Signed wiring remains fixed; every muscle command still passes through the graph.',
            'The two intrinsic fits share fresh initialization, graph wiring and a 16384-update budget. The new fit adds qualified four-second teacher continuations from student-visited training states. Its mixed batches retain original and noisy-state examples. Every muscle command still passes through the graph.')
    page=page.replace('__COUNTS__',counts).replace('__DATA__',json.dumps(dict(kind='physical',clips=clips)).replace('</','<\\/'))
    page=page.replace('__BUNDLE__',(output/'viewer.js').read_text());(output/'index.html').write_text(page)
    reports=[str(root/p) for p in ['teacher-bank.json','initial-review/report.json','final-review/report.json','corrections/report.json']]
    if args.weighted or coverage_mode:reports.append(str(weighted/'development/report.json'))
    if coverage_mode:reports.append(str(coverage/'development/report.json'))
    if intrinsic_mode:reports.append(str(intrinsic/'development/report.json'))
    if args.student_coverage:reports.append(str(student_coverage/'development/report.json'))
    (output/'build.json').write_text(json.dumps(dict(clips=len(clips),new_physics=False,source_reports=reports),indent=2)+'\n')
    print(json.dumps(dict(viewer=str(output/'index.html'),clips=len(clips))))


if __name__=='__main__':main()
