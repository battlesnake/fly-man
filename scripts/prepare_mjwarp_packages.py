"""Install two hashed official wheels into an isolated, CPU-only target."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
from human_fly.runtime import ZONE, seconds_available, own_cgroup

root=Path('/home/mark/tmp/human-fly/mjwarp-20261102')
target=root/'packages'
assert not target.exists(), 'Do not modify an existing dependency target'
own_cgroup()
seconds=seconds_available(datetime.now(ZONE),300,restrict_window=True)
root.mkdir(parents=True,exist_ok=True)
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','UV_CACHE_DIR':str(root/'cache')}
command=['uv','pip','install','--target',str(target),'--no-deps','--require-hashes',
    '-r','artifacts/research/mjwarp-20261102/isolated-wheels.lock']
subprocess.run(command,env=env,check=True,timeout=seconds-5)
print(json.dumps({'target':str(target),'cuda_initialization':False,
    'scope':'Isolated wheel deployment only; no native dependency changes or physics benchmark.'}),flush=True)
