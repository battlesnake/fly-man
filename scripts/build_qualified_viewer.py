"""Selected pure-fly successes, complete falls and matched upper-feedback interventions."""
import json
from pathlib import Path
import subprocess
import sys

expanded=Path('artifacts/recovery/qualified-imitation-20261031/300k/expanded-development')
diagnostics=Path('artifacts/fullbody/qualified-diagnostics-20261031')
selection=[]


def add(path,label,group,reason):
    if any(r['path']==str(path) for r in selection): return
    m=json.loads((path/'metrics.json').read_text());fall=m['physical_fall']
    a=json.loads((path/'sequence-analysis.json').read_text())
    applied=sum(p['applied_intervals']>0 for p in a['pushes'])
    outcome=f"Fall at {fall['time']:.2f} s; recorded aftermath included." if fall else f"No fall through {m['simulation_seconds']:.2f} s."
    if m['invalid_transition']: outcome+=' Invalid dynamics stop the recording.'
    if applied: outcome+=f" {applied} actual pulses; {a['recovery']['classification'].replace('_',' ')}."
    selection.append({'path':str(path),'label':label,'group':group,'reason':reason+' '+outcome})


stress=json.loads((diagnostics/'stress/results.json').read_text())
def rank(m):
    return (m['physical_fall'] is None and m['invalid_transition'] is None,
            m['physical_fall']['time'] if m['physical_fall'] else m['simulation_seconds'])
best=max((m for m in stress if m['scenario']=='calm'),key=rank)
add(diagnostics/'stress/calm'/f"seed-{best['seed']}",f"Fly 300k · longest calm · {best['seed']}",
    'New whole-body controller','Longest calm recording among four 30-second development starts. Qualified teacher-data imitation; no teacher takeover or PPO gain claim.')
gentle=max((m for m in stress if m['scenario']=='sequence-gentle'),key=rank)
add(diagnostics/'stress/sequence-gentle'/f"seed-{gentle['seed']}",f"Fly 300k · six gentle pulses · {gentle['seed']}",
    'Longer repeated-push trial','Best six-pulse recording among four development starts observed for up to 30 s. Random directions, locations and spacing; this tier has no wind.')
for who,scenario in [('candidate','sequence-1.0'),('candidate','calm'),('baseline','sequence-1.0')]:
    add(expanded/who/scenario/'seed-111',f'{"Fly 300k" if who=="candidate" else "Old fly 250k"} · {scenario} · 111',
        'Matched four-pulse recovery','Selected complete 1.0x sequence recovery and matched controls. Same gait reference; no established extra recovery step.')
for region in ('upper','arms'):
    path=diagnostics/f'{region}-replay/sequence-1.0/seed-111'
    if path.exists():
        add(path,f'Fly 300k · {region} calm-command replay · 111','Feedback interventions',
            'Selected case: replay matched calm commands for this region; other muscles retain the same state-feedback law. Net closed-loop intervention, not isolated arm causality.')
results=json.loads((expanded/'candidate/results.json').read_text())
sequence_failures=[m for m in results if m['scenario']=='sequence-1.0' and m['physical_fall']]
longest=max(sequence_failures,key=rank)
for scenario in ('sequence-1.0','calm'):
    seed=longest['seed']
    add(expanded/'candidate'/scenario/f'seed-{seed}',f'Fly 300k · {scenario} · {seed}',
        'Long failed sequence and calm match','Longest sequence failure among ten development starts. Later failure remains a failure.')
back=[m for m in results if m['scenario']=='back-shove' and m['recovery']['classification']=='recovered_through_observation_horizon']
if back:
    seed=min(back,key=lambda m:m['seed'])['seed']
    for who,scenario in [('candidate','back-shove'),('candidate','calm'),('baseline','back-shove')]:
        add(expanded/who/scenario/f'seed-{seed}',f'{"Fly 300k" if who=="candidate" else "Old fly 250k"} · {scenario} · {seed}',
            'Matched back-shove recovery','First sorted qualifying back-shove recovery, with matched calm and old-controller comparisons.')
add(expanded/'candidate/shoulder-right-jab/seed-111','Fly 300k · 100 N shoulder jab · 111',
    'Remaining strong-load failures','Matched seed 111; all ten trials of this jab still fell.')
for scenario in ('sequence-gentle','sequence-varied','sequence-strong','sequence-very-strong'):
    add(diagnostics/'stress'/scenario/'seed-110',f'Fly 300k · {scenario} · 110',
        'Preselected stress tiers','Seed 110 shown across all four tiers, selected before results. Scheduled pulses after a fall are cancelled.')
add(diagnostics/'stress/sequence-very-strong/seed-111','Fly 300k · very strong shoves · 111',
    'Preselected stress tiers','A second very strong schedule with different seeded directions/timing; full recorded fall.')
config=Path('configs/viewer-qualified-20261031.json');config.write_text(json.dumps(selection,indent=2)+'\n')
output=Path('artifacts/three-viewer-qualified-20261031')
for command in [
    ['npm','run','build','--prefix','web/viewer'],
    [sys.executable,'-B','-m','human_fly.three_export','--runs',str(config),'--output',str(output),'--body','full','--hide-tendons',
     '--review','artifacts/qualified-review-20261031/index.html'],
    ['node','scripts/check_fullbody_viewer.mjs',str(output)],
]: subprocess.run(command,check=True)
print(json.dumps({'viewer':str(output/'index.html'),'runs':len(selection)}),flush=True)
