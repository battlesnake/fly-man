"""A labelled teacher-takeover viewer, separate from pure-controller evaluation."""
import json
from pathlib import Path
import subprocess
import sys

root=Path('artifacts/fullbody/teacher-rescue-20261031');selection=[]
for branch,group,reason in [
    ('baseline','Retained fly controller','Pure fly baseline; no teacher actions.'),
    ('rescue','Teacher takeover','Whole-body teacher takeover after sustained instability; not learned fly recovery.'),
    ('teacher','Teacher from start','Released teacher controls the whole recording; matched physical start.'),
    ('regional/legs','Regional teacher takeover','Teacher takes only 100 leg muscles; graph controls the upper body.'),
    ('regional/upper','Regional teacher takeover','Teacher takes 600 torso/arm muscles; graph controls the legs.'),
    ('regional/arms','Regional teacher takeover','Teacher takes 122 shoulder/arm muscles; graph controls all others.'),
]:
    path=root/branch/'sequence-0.1/seed-406';m=json.loads((path/'metrics.json').read_text())
    fall=m['physical_fall'];outcome=f"Fall at {fall['time']:.2f} s; aftermath included." if fall else f"No fall through {m['simulation_seconds']:.2f} s."
    if m['invalid_transition']: outcome+=' Invalid dynamics limit the recording.'
    if 'rescue' in m:
        outcome+=f" Final continuous stability band: {m['rescue']['final_stable_dwell_seconds']:.2f} s."
    selection.append({'path':str(path),'label':f'{branch.replace("regional/","")} · four tiny pushes · 406','group':group,'reason':reason+' '+outcome})
for seed in (400,405):
    for branch in ('baseline','rescue'):
        path=root/branch/'calm'/f'seed-{seed}';m=json.loads((path/'metrics.json').read_text())
        selection.append({'path':str(path),'label':f'{branch} · failed calm correction · {seed}',
            'group':'Failed teacher takeovers','reason':f'Training-state counterexample. {"Pure fly" if branch=="baseline" else "Teacher-assisted"} fall at {m["physical_fall"]["time"]:.2f} s; complete aftermath. Longer survival does not establish sustained recovery.'})
config=Path('configs/viewer-teacher-rescue-20261031.json');config.write_text(json.dumps(selection,indent=2)+'\n')
output=Path('artifacts/three-viewer-teacher-rescue-20261031')
subprocess.run(['npm','run','build','--prefix','web/viewer'],check=True)
subprocess.run([sys.executable,'-B','-m','human_fly.three_export','--runs',str(config),'--output',str(output),'--body','full','--hide-tendons'],check=True)
subprocess.run(['node','scripts/check_fullbody_viewer.mjs',str(output)],check=True)
print(json.dumps({'viewer':str(output/'index.html'),'runs':len(selection),'scope':'Teacher interventions, not a new fly controller.'}))
