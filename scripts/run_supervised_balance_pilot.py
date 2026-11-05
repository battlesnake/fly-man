"""Serial bounded prerequisites, one fitting endpoint, and unchanged physical gates."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

root = Path('artifacts/recovery/supervised-balance-20261102')
root.mkdir(parents=True, exist_ok=False)
shutil.copy2(__file__,root/Path(__file__).name)
shutil.copy2('ops/supervised-balance-pilot-20261102.md', root/'specification.md')


def supervised(name, seconds, mode, command):
    print(name, flush=True)
    flags = ['--gpu'] if mode == 'gpu' else ['--overnight','--verify-cpu']
    with (root/(name+'.log')).open('x') as log:
        subprocess.run([sys.executable,'-u','-B','-m','human_fly.runtime',*flags,'--seconds',str(seconds),
                        '--',*command],stdout=log,stderr=subprocess.STDOUT,check=True)


supervised('cpu-smoke',180,'cpu',[sys.executable,'-u','-B','-m','scripts.train_balance_corrections',
    '--output',str(root/'cpu-smoke'),'--steps','20'])
smoke=json.loads((root/'cpu-smoke/result.json').read_text())
assert smoke['steps']==20 and smoke['frozen_gait_state_bit_identical'] and smoke['reload_actions_bit_identical']
supervised('gpu-fit',600,'gpu',['/home/mark/tmp/human-fly/venv-cuda/bin/python','-u','-B','-m',
    'scripts.train_balance_corrections','--output',str(root/'training'),'--steps','4096','--device','cuda:0'])
endpoint=json.loads((root/'training/result.json').read_text())
assert endpoint['steps']==4096 and endpoint['frozen_gait_state_bit_identical'] and endpoint['reload_actions_bit_identical']
supervised('physical-comparison',1200,'cpu',[sys.executable,'-u','-B','-m','scripts.finish_supervised_balance_pilot'])
print(json.dumps({'completed':str(root),'retained_unchanged':True}),flush=True)
