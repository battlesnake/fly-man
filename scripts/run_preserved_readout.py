"""One follow-up after failed small pilots: value units and stronger preservation."""
import json
import os
from pathlib import Path
import subprocess
import sys


root=Path('artifacts/recovery/behavior-comparison-20261031')
reports=json.loads((root/'comparison.json').read_text())
assert all(not r['screening_passed'] for r in reports.values())
cpu=str(Path.cwd()/'.venv/bin/python')
environment={**os.environ,'CUDA_VISIBLE_DEVICES':'','HUMAN_FLY_DEVICE':'cpu'}
with (root/'preserved-readout-tests.log').open('x') as log:
    subprocess.run([cpu,'-B','-m','unittest','discover','-s','tests','-v'],
                   env=environment,stdout=log,stderr=subprocess.STDOUT,check=True)
print('CPU unit checks passed; beginning preserved readout pilot.',flush=True)
output=root/'preserved-readout'
subprocess.run([cpu,'-u','-B','-m','scripts.run_behavior_pilot','--scope','decoder',
                '--learning-rate','.0000002','--steps','32768','--behavior-weight','10',
                '--reward-scale','.02','--output',str(output)],check=True)
reports['preserved-readout']=json.loads((output/'report.json').read_text())
(root/'comparison.json').write_text(json.dumps(reports,indent=2)+'\n')
if reports['preserved-readout']['screening_passed']:
    subprocess.run([cpu,'-u','-B','-m','scripts.expand_behavior_development','--pilot',str(output)],check=True)
print('Building selected success/failure replays with software rendering.',flush=True)
with (root/'viewer.log').open('x') as log:
    subprocess.run([cpu,'-u','-B','-m','scripts.build_behavior_viewer'],
                   env=environment,stdout=log,stderr=subprocess.STDOUT,check=True)
    subprocess.run([cpu,'-u','-B','-m','scripts.plot_behavior_comparison'],
                   env=environment,stdout=log,stderr=subprocess.STDOUT,check=True)
