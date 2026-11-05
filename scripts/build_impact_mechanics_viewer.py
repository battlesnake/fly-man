"""Show every selected upper-body counterfactual, including neutral and bad ones."""
import html
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    source=Path('artifacts/biomechanics/impact-recovery-20261102')
    report=json.loads((source/'report.json').read_text());assert report['passed']
    root=Path('artifacts/impact-mechanics-review-20261102');root.mkdir(parents=True,exist_ok=False)
    viewer=Path('artifacts/three-viewer-impact-mechanics-20261102')
    selected=[];table=[];figures=[]
    def link(path):return html.escape(os.path.relpath(path,root),quote=True)
    for case in report['cases']:
        seed=case['seed']
        for label,row in case['cases'].items():
            path=Path(row['path']);m=json.loads((path/'metrics.json').read_text())
            reason='Selected same-start back-shove comparison. '
            if label=='Full graph feedback':reason+='The supervised graph controller drives every muscle.'
            else:reason+='Calm commands replace the indicated muscles; other muscles retain live graph feedback. This is a diagnostic intervention.'
            if m['physical_fall']:reason+=f' Fall at {m["physical_fall"]["time"]:.2f} s; recorded aftermath retained.'
            else:reason+=f' No detected fall through {m["simulation_seconds"]:.2f} s.'
            selected.append({'path':str(path),'label':f'{label} · back shove · {seed}',
                'group':f'Upper-body intervention · start {seed}','reason':reason})
            recovery=m['recovery'];time=recovery.get('recovery_seconds')
            table.append((seed,label,f'Fall {m["physical_fall"]["time"]:.2f}s' if m['physical_fall'] else 'No fall through 16s',
                recovery['classification'],f'{time:.2f}s' if time is not None else '—'))
        selected.append({'path':case['calm'],'label':f'Matched calm · {seed}',
            'group':f'Upper-body intervention · start {seed}',
            'reason':'The same supervised candidate without the shove. Its saved commands supply the explicitly labelled replay interventions.'})
        figures.append(f'<p>Start {seed}: <a href="{link(source/f"back-{seed}-push-zoom.png")}">Push close-up</a> · '
            f'<a href="{link(source/f"back-{seed}.png")}">Full momentum traces</a></p>')
    cells=''.join('<tr>'+''.join('<td>'+html.escape(str(value))+'</td>' for value in row)+'</tr>' for row in table)
    (root/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Human Fly — upper-body recovery checks</title><style>body{font:17px/1.6 system-ui;max-width:1150px;margin:3rem auto;padding:0 1rem;background:#10191f;color:#e0edf4}a{color:#74ddce}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:.5rem;border-bottom:1px solid #354650}</style><h1>What changes when arm or torso feedback is removed?</h1>'''
        +f'<p><a href="{link(viewer/"index.html")}">Open all {len(selected)} matched replays</a> · <a href="{link(source/"report.json")}">Measured results and qualified contacts</a></p>'
        +'<p>Three selected back-shove starts compare the qualified supervised controller with calm shoulder/arm commands replayed, or calm torso/arm commands replayed. Other muscles still use live graph feedback. All outcomes are shown, including neutral and harmful interventions.</p>'
        +'<p>These are selected diagnostic cases, not new independent success-rate evidence. A changed outcome is a closed-loop effect: leg feedback also changes as the body state changes. Arm motion or an angular-momentum curve alone does not establish which muscles caused recovery.</p>'
        +'<table><tr><th>Start</th><th>Controller</th><th>Fall outcome</th><th>Recovery diagnostic</th><th>Final settling after force end</th></tr>'+cells+'</table>'
        +''.join(figures)+'<p>Charts use current COM and segment momenta. Recorded solver foot loads and the legacy touchdown positions lag body integration by 2 ms; collision clearance is reconstructed from saved states without stepping physics. Unmatched contacts are not counted as extra steps.</p>')
    config=root/'selected-runs.json';config.write_text(json.dumps(selected,indent=2)+'\n')
    subprocess.run([sys.executable,'-u','-B','-m','human_fly.three_export','--runs',str(config),
        '--output',str(viewer),'--body','full','--hide-tendons','--review',str(root/'index.html')],check=True)
    subprocess.run(['node','scripts/check_fullbody_viewer.mjs',str(viewer)],check=True)
    (root/'report.json').write_text(json.dumps({'passed':True,'runs':len(selected),'viewer':str(viewer)},indent=2)+'\n')


if __name__=='__main__':main()
