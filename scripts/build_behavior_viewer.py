"""Export explicit matched successes and failures from the preservation pilot."""
import json
from pathlib import Path
import subprocess
import sys

from human_fly.runtime import ROOT


preparation=Path('artifacts/fullbody/curriculum-preparation-20261031/calibration')
comparison=Path('artifacts/recovery/behavior-comparison-20261031')
output=Path('artifacts/three-viewer-behavior-20261031')
selection=[]

def add(path,label,group,reason):
    if any(row['path']==str(path) for row in selection): return
    m=json.loads((path/'metrics.json').read_text())
    analysis=json.loads((path/'sequence-analysis.json').read_text())
    applied=sum(p['applied_intervals']>0 for p in analysis['pushes'])
    fall=m['physical_fall']
    outcome=f"Fall at {fall['time']:.2f} s; aftermath included." if fall else f"No fall through {m['simulation_seconds']:.2f} s."
    if m['invalid_transition']: outcome+=' Invalid dynamics limit the aftermath.'
    if applied: outcome+=f" {applied} actual pulses; {m['recovery']['classification'].replace('_',' ')}."
    selection.append({'path':str(path),'label':label,'group':group,'reason':reason+' '+outcome})


def run(command): subprocess.run(command,check=True)


# Refresh derived contact matching; native states and the earlier comparison
# fields remain intact. This does not simulate or relabel recovered behavior.
run([sys.executable,'-B','-m','scripts.analyze_push_sequence',str(preparation)])
for scenario,seed,reason in [
    ('sequence-0.1',105,'Baseline survived four tiny loads; no new learning and no departed stability band.'),
    ('calm',105,'Matched baseline calm recording; the disturbed counterpart surviving longer does not establish a general benefit.'),
    ('sequence-0.1',100,'Baseline failure after all four tiny pulses; compare its matched calm run.'),
    ('calm',100,'Matched calm baseline for the four-pulse failure.'),
]:
    add(preparation/scenario/f'seed-{seed}',f'Baseline · {scenario} · {seed}','Retained baseline',reason)

reports=json.loads((comparison/'comparison.json').read_text())
for name,report in reports.items():
    development=comparison/name/'development'
    rows=json.loads((development/'results.json').read_text())
    sequence=[r for r in rows if r['scenario']=='sequence-0.1']
    def rank(row):
        return (row['physical_fall'] is None and row['invalid_transition'] is None,
                row['physical_fall']['time'] if row['physical_fall'] else row['simulation_seconds'])
    status='Passed initial screen; not promoted' if report['screening_passed'] else 'Failed initial screen; not promoted'
    for chosen,why in [(max(sequence,key=rank),'Best observed sequence'),(min(sequence,key=rank),'Worst observed sequence')]:
        for scenario in ('sequence-0.1','calm'):
            seed=chosen['seed']
            add(development/scenario/f'seed-{seed}',f'{name} pilot · {scenario} · {seed}',status,
                f'{why} and matching calm start, selected from six development starts. {status}.')
    expanded=comparison/name/'expanded-development'
    if (expanded/'comparison.json').exists():
        rows=json.loads((expanded/'candidate/results.json').read_text())
        stronger=[r for r in rows if r['scenario']=='sequence-1.0']
        for chosen,why in [(max(stronger,key=rank),'Best'),(min(stronger,key=rank),'Worst')]:
            for controller in ('candidate','baseline'):
                seed=chosen['seed']
                add(expanded/controller/'sequence-1.0'/f'seed-{seed}',
                    f'{controller} · 1.0× sequence · {seed}','Expanded development',
                    f'{why} stronger-sequence candidate and matched baseline, selected from ten additional development starts. No final-test claim.')

strong=Path('artifacts/fullbody/sequences-student-prep-20261030')
for scenario in ('sequence-varied','sequence-very-strong'):
    add(strong/scenario/'seed-103',f'Baseline · {scenario} · 103','Stronger diagnostic failures',
        'Previously recorded baseline stress test. Stronger loads were retained as failure diagnostics; this is not a newly trained response.')

config=Path('configs/viewer-behavior-20261031.json')
config.write_text(json.dumps(selection,indent=2)+'\n')
run(['npm','run','build','--prefix',str(ROOT/'web/viewer')])
run([sys.executable,'-B','-m','human_fly.three_export','--runs',str(config),'--output',str(output),'--body','full','--hide-tendons'])
run(['node','scripts/check_fullbody_viewer.mjs',str(output)])
print(json.dumps({'viewer':str(output/'index.html'),'runs':len(selection),'selection':str(config)}))
