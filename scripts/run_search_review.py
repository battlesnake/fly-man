"""Bounded post-search action audit, complete-fall media and browser verification."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from human_fly.runtime import ZONE


root=Path('artifacts/verification/search-review-20261101');root.mkdir(parents=True,exist_ok=False)
for module in ('scripts.review_readout_search','scripts.analyze_search_directions','scripts.build_exploration_review'):
    name=module.split('.')[-1]
    print(json.dumps({'stage':name,'time':datetime.now(ZONE).isoformat()}),flush=True)
    with (root/f'{name}.log').open('x') as log:
        subprocess.run([sys.executable,'-u','-B','-m',module],stdout=log,stderr=subprocess.STDOUT,check=True)
print(json.dumps({'completed':str(root)}),flush=True)
