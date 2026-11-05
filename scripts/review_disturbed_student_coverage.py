"""Audit saved teacher-label provenance and build a selected physical gallery."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo

import numpy as np

ROOT=Path('artifacts/teaching/disturbed-student-coverage-20261105')
BANK=Path('artifacts/repertoire/feedback-distillation-20261105')


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    report=json.loads((ROOT/'report.json').read_text())
    assert report['completed'] and not (ROOT/'failure.json').exists()
    assert digest(BANK/'teacher-bank.json')==report['teacher_bank_sha256']
    bank=json.loads((BANK/'teacher-bank.json').read_text());audit=[];rows=0
    admitted=None
    if report['admitted_rows']:
        assert digest(ROOT/'admitted.npz')==report['data_sha256']
        admitted=np.load(ROOT/'admitted.npz')
    try:
        for source in report['students']:
            folder=Path(source['path']);assert digest(folder/'traces.npz')==source['trace_sha256']
            base=next(c for c in bank['cases'] if c['seed']==source['seed'])
            with np.load(folder/'traces.npz') as a,np.load(Path(base['path'])/'traces.npz') as b:
                for key in ('qpos','qvel','act','model_markers'):np.testing.assert_array_equal(a[key][0],b[key][0])
                count=min(len(a['time']),len(b['time']))
                np.testing.assert_allclose(a['time'][:count],b['time'][:count],rtol=0,atol=1e-9)
                assert source['pulse']==base['pulse'] and source['pulse'] is not None
                np.testing.assert_array_equal(a['force'],b['force'][:len(a['force'])])
                np.testing.assert_array_equal(a['force_body'],b['force_body'][:len(a['force_body'])])
                points=a['model_markers'][:count];baseline=b['model_markers'][:count]
                relative=(points-points[:,:1])-(baseline-baseline[:,:1])
                item=dict(seed=source['seed'],source_passed=source['passed'],source_fall_time=source['first_failure_time'],
                          matched_frames=count,initial_physical_state_exact=True,applied_force_matches_teacher_bank_exact=True,
                          applied_impulse_Ns=source['applied_impulse_Ns'],pulse_end_seconds=source['pulse_end_seconds'],
                          fall_after_pulse_end_seconds=source['fall_after_pulse_end_seconds'],
                          root_position_max_difference_m=float(np.linalg.norm(points[:,0]-baseline[:,0],axis=1).max()),
                          relative_marker_rms_difference_m=float(np.sqrt(np.mean(relative**2))),branches=[])
                for branch in [c for c in report['branches'] if c['seed']==source['seed']]:
                    path=Path(branch['path'])/'traces.npz';assert digest(path)==branch['trace_sha256']
                    for name,expected in branch['source_packet_sha256'].items():assert digest(Path(branch['source_packet'])/name)==expected
                    index=round(branch['source_student_seconds']/.02)
                    with np.load(path) as t:
                        assert not np.any(t['force'])
                        np.testing.assert_array_equal(t['integration_state'][0],a['integration_state'][index])
                        change=None
                        if len(t['x']):
                            np.testing.assert_array_equal(t['x'][0],a['x'][index])
                            change=t['y'][0]-a['y'][index]
                        else:
                            assert branch['invalid']['reason']=='teacher_chart_refused' and not branch['passed']
                        item['branches'].append(dict(time=branch['source_student_seconds'],post_pulse_offset=branch['post_pulse_offset'],passed=branch['passed'],
                            fall_time=branch['first_failure_time'],invalid=branch['invalid'],
                            first_teacher_vs_student_action_rms=None if change is None else float(np.sqrt(np.mean(change**2))),
                            first_full_state_exact=True,first_recorded_observation_exact=True if len(t['x']) else None))
                        if branch['passed']:
                            assert len(t['x'])==200 and not t['tail_held'].any()
                            assert branch['admitted_row_start']==rows and branch['admitted_rows']==200
                            np.testing.assert_array_equal(admitted['x'][rows:rows+200],t['x'])
                            np.testing.assert_array_equal(admitted['y'][rows:rows+200],t['y']);rows+=200
                audit.append(item)
        assert rows==report['admitted_rows']
        if admitted is not None:assert len(admitted['x'])==len(admitted['y'])==rows
    finally:
        if admitted is not None:admitted.close()
    (ROOT/'data-audit.json').write_text(json.dumps(dict(completed=True,created_at=datetime.now(ZoneInfo('Europe/Tallinn')).isoformat(),
        report_sha256=digest(ROOT/'report.json'),admitted_rows_exact=rows,all_row_provenance_verified=True,
        new_physical_decisions=0,new_teacher_calls=0,new_actor_calls=0,optimizer_updates=0,trials=audit,
        scope='Saved training-state and pure teacher-label audit; action differences are not learned recovery.'),indent=2)+'\n')
    # Prespecified selection: all eight sources, then first passing/failing
    # branch at each of the four fixed post-pulse offsets, when present.
    selected=[]
    for time in (.02,.20,.60,1.20):
        for passed in (True,False):
            options=[c for c in report['branches'] if abs(c['post_pulse_offset']-time)<1e-8 and c['passed']==passed]
            selected.extend(options[:1])
    output=ROOT/'viewer';output.mkdir(exist_ok=False);clips=[]
    for branch,cases in ((False,report['students']),(True,selected)):
        for case in cases:
            folder=Path(case['path']);control='physical-state graph; no teacher reference or phase'
            p=case['pulse'];control+=f"; {np.linalg.norm(p['force']):.1f}N on {p['body']} at {p['start']:.2f}s for {p['duration']:.2f}s"
            label='four-second pushed source walk'
            if branch:
                control=f"privileged feedback teacher; takeover at source {case['source_student_seconds']:.2f}s; playback time is relative; prior push has ended"
                label='four-second teacher continuation'
            with np.load(folder/'traces.npz') as a:
                points=a['model_markers'].tolist()
                clips.append(dict(category='Selected teacher takeovers' if branch else 'Frozen student sources',
                    source_name=f"Seed {case['seed']}"+(f" · takeover {case['source_student_seconds']:.2f}s" if branch else ''),
                    time=a['time'].tolist(),dt=.02,names=a['marker_names'].tolist(),model=points,target=points,
                    passed=case['passed'],fallTime=case['first_failure_time'],successLabel='Passed '+label,
                    failureLabel='Failed '+label,controlLabel=control,
                    report=str(Path('../../../..')/folder/'metrics.json')))
    for clip in clips:assert (output/clip['report']).resolve().is_file()
    subprocess.run(['web/viewer/node_modules/.bin/esbuild','web/viewer/mocap.js','--bundle','--format=iife',
        '--target=chrome110','--minify','--outfile='+str(output/'viewer.js')],check=True)
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Feedback after student pushes</title>
<style>:root{color-scheme:dark;font:16px/1.5 system-ui;background:#101c26;color:#e1ecf2}body{max-width:1150px;margin:24px auto;padding:0 20px}h1{margin:0}p{color:#b7cbd6}select,button{font:inherit;padding:7px;background:#243b49;color:#e1ecf2;border:1px solid #597989;border-radius:5px}nav{display:flex;flex-wrap:wrap;gap:10px;align-items:center}canvas{display:block;width:100%;height:62vh;min-height:350px;border:1px solid #375263;margin:18px 0}#frame{width:100%}a{color:#7be1ca}</style>
<h1>Feedback after student pushes</h1><p>A frozen graph controller receives small physical pushes at eight training starts. At fixed offsets after each push ends, a separate feedback teacher takes over for four seconds. The teacher uses reference timing; the graph controller does not. This collects teaching examples, not new learned skills.</p>
<p>__COUNTS__ All source runs and selected teacher takeovers are shown. Full recorded falls are retained. Branch time starts at takeover. The student remains below its separate admission gate.</p>
<nav><select id="clip" aria-label="Physical trial"></select><button data-camera="wide">Fixed camera</button><button data-camera="chase">Chase</button><button data-camera="orbit">Mouse orbit</button><input id="separate" type="checkbox" hidden></nav>
<canvas aria-label="Recorded physical human body"></canvas>
<nav><button id="play">Play</button><select id="speed" aria-label="Playback speed"><option>.25</option><option>.5</option><option selected>1</option></select><span id="time"></span></nav>
<input id="frame" type="range" min="0" value="0" step="1" aria-label="Frame"><p id="stats"></p><p>Playback speed changes viewing only. <a id="source">Physical trial metrics</a></p>
<script id="motion-data" type="application/json">__DATA__</script><script>__BUNDLE__</script></html>'''
    counts=f"Student source passes {report['student_passes']}/8; teacher passes {report['admitted_branches']}/{report['snapshots']} collected branches ({report['missing_snapshots']} of32 snapshots unavailable); data admission {'passed' if report['admission_passed'] else 'failed'}."
    page=page.replace('__COUNTS__',counts).replace('__DATA__',json.dumps(dict(kind='physical',clips=clips)).replace('</','<\\/'))
    page=page.replace('__BUNDLE__',(output/'viewer.js').read_text());(output/'index.html').write_text(page)
    (output/'build.json').write_text(json.dumps(dict(clips=len(clips),new_physics=False,source_report_sha256=digest(ROOT/'report.json'),failed_clips=[i for i,c in enumerate(clips) if not c['passed']],
        selected_paths=[c['report'] for c in clips]),indent=2)+'\n')
    print(json.dumps(dict(clips=len(clips),viewer=str(output/'index.html'),admitted_rows_verified=rows)),flush=True)


if __name__=='__main__':main()
