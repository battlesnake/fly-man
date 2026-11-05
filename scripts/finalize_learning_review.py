"""Build selected learning comparisons and recheck the final noise-review layout."""
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
from human_fly.runtime import ZONE


root=Path('artifacts/verification/learning-review-20261101')
root.mkdir(parents=True,exist_ok=False)
shutil.copy2(__file__,root/Path(__file__).name)
commands=[('learning-review',[sys.executable,'-u','-B','-m','scripts.render_selected_review',
            '--config','configs/review-learning-20261101.json']),
    ('noise-viewer',['node','scripts/check_fullbody_viewer.mjs','artifacts/three-viewer-exploration-20261101']),
    ('noise-video-review',['node','scripts/check_fullbody_review.mjs','artifacts/exploration-review-20261101'])]
for name,command in commands:
    print(json.dumps({'stage':name,'time':datetime.now(ZONE).isoformat()}),flush=True)
    with (root/f'{name}.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
print(json.dumps({'completed':str(root)}),flush=True)
