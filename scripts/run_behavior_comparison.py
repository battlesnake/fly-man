"""Try a small full-actor update; compare readout-only if it fails physical gates."""
import json
from pathlib import Path
import subprocess
import sys

root=Path('artifacts/recovery/behavior-comparison-20261031')
root.mkdir(parents=True,exist_ok=False)
reports={}
for name,scope,rate in [('full','all','.0000002'),('readout','decoder','.000002')]:
    subprocess.run([sys.executable,'-u','-B','-m','scripts.run_behavior_pilot',
                    '--scope',scope,'--learning-rate',rate,'--output',str(root/name)],check=True)
    reports[name]=json.loads((root/name/'report.json').read_text())
    (root/'comparison.json').write_text(json.dumps(reports,indent=2)+'\n')
    if reports[name]['screening_passed']:
        print(f'{name}: passed initial physical screening; expand matched development evaluation.',flush=True)
        subprocess.run([sys.executable,'-u','-B','-m','scripts.expand_behavior_development',
                        '--pilot',str(root/name)],check=True)
        break
