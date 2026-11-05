"""Matched, newly opened development starts for a pilot that passed screening."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys


p=argparse.ArgumentParser()
p.add_argument('--pilot',type=Path,required=True)
args=p.parse_args()
screen=json.loads((args.pilot/'report.json').read_text())
if not screen['screening_passed']: raise ValueError('Initial physical gates did not pass')
root=args.pilot/'expanded-development';root.mkdir(exist_ok=False)
small=json.loads(Path('configs/fullbody-curriculum-small.json').read_text())
gentle=copy.deepcopy(small)
for profile in gentle['push_sequence']['profiles']:
    profile['force_newtons']=[v*10 for v in profile['force_newtons']]
gentle['wind']['max_newtons']*=10
single=json.loads(Path('configs/fullbody-diagnostics.json').read_text())
scenarios=[{'name':'calm','config':{}},{'name':'sequence-0.1','config':small},
           {'name':'sequence-1.0','config':gentle},
           *[row for row in single if row['name'] in ('shoulder-right-jab','back-shove')]]
config=root/'scenarios.json';config.write_text(json.dumps(scenarios,indent=2)+'\n')
cpu=str(Path.cwd()/'.venv/bin/python')
baseline='artifacts/imitation/fullbody-grouped-round2-250k/checkpoint-250000.pt'
for name,checkpoint in [('baseline',baseline),('candidate',screen['checkpoint'])]:
    output=root/name
    print(json.dumps({'stage':'expanded-development','controller':name,'seeds':'110–119'}),flush=True)
    with (root/f'{name}.log').open('x') as log:
        subprocess.run([cpu,'-u','-B','-m','scripts.evaluate_fullbody','--checkpoint',checkpoint,
            '--output',str(output),'--scenarios',str(config),'--seeds',*[str(s) for s in range(110,120)],
            '--cycles','20','--max-steps','800'],stdout=log,stderr=subprocess.STDOUT,check=True)
        for module in ('scripts.validate_balance','scripts.analyze_push_sequence'):
            subprocess.run([cpu,'-B','-m',module,str(output)],stdout=log,stderr=subprocess.STDOUT,check=True)

def rows(name):
    return {(r['scenario'],r['seed']):r for r in json.loads((root/name/'results.json').read_text())}

before,after=rows('baseline'),rows('candidate')
assert before.keys()==after.keys()
def duration(row): return row['physical_fall']['time'] if row['physical_fall'] else row['simulation_seconds']
def valid_survivor(row): return row['physical_fall'] is None and row['invalid_transition'] is None
comparisons={}
for scenario in scenarios:
    name=scenario['name'];pairs=[]
    for key in before:
        if key[0]!=name: continue
        a,b=before[key],after[key]
        pairs.append({'seed':key[1],'baseline_prefall_seconds':duration(a),'candidate_prefall_seconds':duration(b),
                      'baseline_valid_survivor':valid_survivor(a),'candidate_valid_survivor':valid_survivor(b),
                      'candidate_invalid':b['invalid_transition'] is not None,
                      'candidate_recovery':b['recovery']['classification']})
    comparisons[name]={'pairs':pairs,'baseline_survivors':sum(r['baseline_valid_survivor'] for r in pairs),
        'candidate_survivors':sum(r['candidate_valid_survivor'] for r in pairs),
        'candidate_invalid':sum(r['candidate_invalid'] for r in pairs),
        'mean_paired_prefall_gain_seconds':sum(r['candidate_prefall_seconds']-r['baseline_prefall_seconds'] for r in pairs)/len(pairs)}
report={'checkpoint':screen['checkpoint'],'development_seeds':list(range(110,120)),
        'comparisons':comparisons,
        'scope':'New development observations after the initial six-start screen; no final-test opening or automatic promotion. Inspect matched motion, per-pulse recovery, timing and strong-load failures before claiming useful recovery.'}
(root/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
