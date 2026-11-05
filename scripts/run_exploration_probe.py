"""Use one scientific worker at a time to bound host memory during the noise study."""
from pathlib import Path
import argparse
import subprocess
import sys

parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--resume',action='store_true')
args=parser.parse_args()
logs=Path('artifacts/verification')/('exploration-resume-20261101' if args.resume else 'exploration-20261101')
logs.mkdir(parents=True,exist_ok=False)
commands=[]
if not args.resume:
    commands.append(('tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-v']))
if not (args.resume and Path('artifacts/fullbody/exploration-probe-20261101/report.json').exists()):
    commands.append(('probe',[sys.executable,'-u','-B','-m','scripts.probe_exploration']+(['--resume'] if args.resume else [])))
for sigma in ('0','0.001','0.005','0.02'):
    root=f'artifacts/fullbody/exploration-probe-20261101/std-{sigma}'
    for module in ('scripts.validate_balance','scripts.analyze_push_sequence'):
        result='validation.json' if module.endswith('validate_balance') else 'sequence-analysis.json'
        if args.resume and (Path(root)/result).exists():continue
        commands.append((f'{sigma}-{module.split(".")[-1]}',[sys.executable,'-B','-m',module,root]))
commands.extend([(name,[sys.executable,'-u','-B','-m',module]) for name,module in
    [('action-validation','scripts.check_exploration_actions'),('paired-review','scripts.review_exploration')]])
for name,command in commands:
    print(name,flush=True)
    with (logs/f'{name}.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
