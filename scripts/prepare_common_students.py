"""Freeze training-only normalization and build a labelled pilot-data viewer."""
import json
from pathlib import Path
import subprocess

import numpy as np

from human_fly.sequence_bank import STRATA, digest, write_json

BANK=Path('artifacts/teaching/common-sequences-20261106')
OUTPUT=Path('artifacts/repertoire/common-students-20261106/prepared')


def main():
    pilot=json.loads((BANK/'pilot.json').read_text())
    assert pilot['collection_admitted']
    assert pilot['saved_data_audit_sha256']==digest(BANK/'pilot-data-audit.json')
    OUTPUT.mkdir(parents=True,exist_ok=False)
    rows=[json.loads((BANK/'episodes'/f'{i:05d}'/'metrics.json').read_text()) for i in range(128)]
    chosen=[]
    for stratum in STRATA:
        cases=[r for r in rows if r['admitted'] and r['spec']['stratum']==stratum][:16]
        assert len(cases)==16
        chosen.extend(cases)
    chosen.sort(key=lambda r:r['episode'])
    total=np.zeros(2289);square=np.zeros(2289);count=0;source=[];fixtures=[]
    for row in chosen:
        path=BANK/'episodes'/f"{row['episode']:05d}"/'sequence.npz'
        assert digest(path)==row['sequence_sha256']
        with np.load(path) as data:
            assert data['fit_mask'].all()
            raw=data['raw_x'][:,:2289].astype(np.float64)
            count+=len(raw);total+=raw.sum(0);square+=np.square(raw).sum(0)
            if len(fixtures)<4:
                fixtures.append((data['raw_x'][:64].copy(),data['teacher_group'][:64].copy()))
        source.append(dict(episode=row['episode'],stratum=row['spec']['stratum'],
                           path=str(path),sha256=row['sequence_sha256'],rows=len(raw)))
    assert count==16000
    mean=total/count;variance=np.maximum(square/count-mean**2,0.)
    np.savez_compressed(OUTPUT/'normalization.npz',mean=mean.astype(np.float32),variance=variance.astype(np.float32))
    np.savez_compressed(OUTPUT/'engineering-fixture.npz',raw_x=np.stack([x for x,_ in fixtures]),
                        teacher_group=np.stack([y for _,y in fixtures]))
    write_json(OUTPUT/'report.json',dict(completed=True,rows=count,episodes=len(source),sources=source,
        pilot_sha256=digest(BANK/'pilot.json'),saved_data_audit_sha256=pilot['saved_data_audit_sha256'],
        normalization_sha256=digest(OUTPUT/'normalization.npz'),fixture_sha256=digest(OUTPUT/'engineering-fixture.npz'),
        variance_floor_for_models=1e-4,physical_clip=10.,command_fields_not_normalized=15,
        model_training_updates=0,new_physical_decisions=0,
        scope='Common normalization from first16 admitted pilot episodes per stratum; reused unchanged at every data dose.'))

    selected=[r for r in rows if not r['admitted']]
    for stratum in STRATA:selected.extend([r for r in rows if r['admitted'] and r['spec']['stratum']==stratum][:2])
    viewer=BANK/'viewer';viewer.mkdir(exist_ok=False);clips=[]
    for row in selected:
        folder=BANK/'episodes'/f"{row['episode']:05d}"
        with np.load(folder/'sequence.npz') as data:
            points=data['model_markers'].tolist()
            lowest=int(np.argmin(data['model_markers'][:,0,2]))
            detail=f" Minimum pelvis {data['model_markers'][lowest,0,2]:.2f} m at {data['time'][lowest]:.2f} s."
            clips.append(dict(category=row['spec']['stratum'],source_name=f"Teacher episode {row['episode']}",
                time=data['time'].tolist(),dt=.02,names=data['marker_names'].tolist(),target=points,model=points,
                passed=row['admitted'],fallTime=row['first_failure_time'],successLabel='Admitted five-second teacher sequence',
                failureLabel='Excluded from fitting',controlLabel='Privileged reference teacher; no graph student. '+row['spec']['stratum']+detail,
                report=f"../episodes/{row['episode']:05d}/metrics.json"))
    subprocess.run(['web/viewer/node_modules/.bin/esbuild','web/viewer/mocap.js','--bundle','--format=iife',
                    '--target=chrome110','--minify','--outfile='+str(viewer/'viewer.js')],check=True)
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Shared teaching bank</title>
<style>:root{color-scheme:dark;font:16px/1.5 system-ui;background:#101c26;color:#e1ecf2}body{max-width:1150px;margin:24px auto;padding:0 20px}h1{margin:0}p{color:#b7cbd6}select,button{font:inherit;padding:7px;background:#243b49;color:#e1ecf2;border:1px solid #597989;border-radius:5px}nav{display:flex;flex-wrap:wrap;gap:10px;align-items:center}canvas{display:block;width:100%;height:62vh;min-height:350px;border:1px solid #375263;margin:18px 0}#frame{width:100%}a{color:#7be1ca}</style>
<h1>Shared teaching bank</h1><p>Recorded muscle-driven teacher sequences. The teacher uses reference timing; these are training data, not learned graph recovery. The student inputs contain current physical state and commands only.</p>
<p>Pilot: 32/32 calm, 29/32 wind, 32/32 single-jab and 32/32 paired-jab sequences admitted. All three rejected wind cases are shown first, followed by two successes per group. Complete recorded falls are retained; failed episodes supply no fitting labels.</p>
<nav><select id="clip" aria-label="Teacher episode"></select><button data-camera="wide">Fixed camera</button><button data-camera="chase">Chase</button><button data-camera="orbit">Mouse orbit</button><input id="separate" type="checkbox" hidden></nav>
<canvas aria-label="Recorded muscle-driven teacher"></canvas>
<nav><button id="play">Play</button><select id="speed" aria-label="Playback speed"><option>.25</option><option>.5</option><option selected>1</option></select><span id="time"></span></nav>
<input id="frame" type="range" min="0" value="0" step="1" aria-label="Frame"><p id="stats"></p><p>Playback speed changes viewing only. <a id="source">Episode metrics</a></p>
<script id="motion-data" type="application/json">__DATA__</script><script>__BUNDLE__</script></html>'''
    page=page.replace('__DATA__',json.dumps(dict(kind='physical',clips=clips)).replace('</','<\\/')).replace('__BUNDLE__',(viewer/'viewer.js').read_text())
    (viewer/'index.html').write_text(page)
    write_json(viewer/'build.json',dict(clips=len(clips),episodes=[r['episode'] for r in selected],
        pilot_sha256=digest(BANK/'pilot.json'),new_physical_decisions=0))
    print(json.dumps(dict(prepared=str(OUTPUT),viewer=str(viewer),clips=len(clips))),flush=True)


if __name__=='__main__':main()
