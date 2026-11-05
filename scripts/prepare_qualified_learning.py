"""Run CPU diagnostics and new-parent behavior collection in separate workers."""
import json
from pathlib import Path
import subprocess

cpu=str(Path.cwd()/'.venv/bin/python')
root=Path('artifacts/recovery/qualified-imitation-20261031/300k')
checkpoint=json.loads((root/'report.json').read_text())['checkpoint']
commands=[
    ('development-review',[cpu,'-u','-B','-m','scripts.review_qualified_development']),
    ('physical-diagnostics',[cpu,'-u','-B','-m','scripts.probe_qualified_candidate']),
    ('behavior-collection',[cpu,'-u','-B','-m','scripts.collect_behavior_anchor',
        '--checkpoint',checkpoint,'--output','artifacts/fullbody/qualified-behavior-20261031',
        '--seeds',*[str(s) for s in range(220,236)]]),
    ('behavior-native-validation',[cpu,'-B','-m','scripts.validate_balance','artifacts/fullbody/qualified-behavior-20261031']),
    ('candidate-viewer',[cpu,'-u','-B','-m','scripts.build_qualified_viewer']),
    ('candidate-videos',[cpu,'-u','-B','-m','scripts.render_qualified_review']),
]
for name,command in commands:
    print(name,flush=True)
    with (root/f'{name}.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
