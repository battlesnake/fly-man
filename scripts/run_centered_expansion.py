"""Bounded expansion of the screened centred readout candidate, with complete audit plots."""
import json
from pathlib import Path
import subprocess
import sys


root=Path('artifacts/recovery/centered-search-20261101')
pilot=root/'accepted-01'
assert json.loads((pilot/'report.json').read_text())['screening_passed']
commands=[('search-review',[sys.executable,'-B','-m','scripts.review_readout_search','--root',str(root)]),
    ('expanded-development',[sys.executable,'-u','-B','-m','scripts.expand_retained_development','--pilot',str(pilot)]),
    ('expanded-review',[sys.executable,'-B','-m','scripts.review_retained_development','--pilot',str(pilot),'--label','Centred search'])]
for name,command in commands:
    print(json.dumps({'stage':name}),flush=True)
    with (root/f'{name}.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
