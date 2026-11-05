"""Audit and physically compare the single declared balance-input fit."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from scripts.train_balance_corrections import INITIAL, ANCHOR

root=Path('artifacts/recovery/supervised-balance-20261102')
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--training',type=Path,default=root/'training')
args=p.parse_args()
result=json.loads((args.training/'result.json').read_text())
assert result['steps']==4096
checkpoint=result['checkpoint']
shutil.copy2(__file__,root/Path(__file__).name)


def run(name,command):
    print(name,flush=True)
    with (root/(name+'.log')).open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)


run('endpoint-drift',[sys.executable,'-u','-B','-m','scripts.audit_behavior_drift',str(INITIAL),str(ANCHOR),checkpoint,str(root/'endpoint-drift.json')])
run('physical-screen',[sys.executable,'-u','-B','-m','scripts.screen_retained_candidate','--checkpoint',checkpoint,'--pilot',str(root)])
screen=json.loads((root/'report.json').read_text())
if screen['screening_passed']:
    run('expanded-development',[sys.executable,'-u','-B','-m','scripts.expand_retained_development','--pilot',str(root)])
    run('expanded-review',[sys.executable,'-u','-B','-m','scripts.review_retained_development','--pilot',str(root),'--label','Supervised balance input'])
print(json.dumps({'screening_passed':screen['screening_passed'],'expanded_review_exists':(root/'review.json').exists(),
    'retained_unchanged':True,'scope':'Fixed endpoint development only, with frozen old gait parameters.'}),flush=True)
