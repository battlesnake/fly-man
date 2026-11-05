"""One predeclared 300k-to-350k supervised continuation with physical development gates."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from human_fly.runtime import ZONE, seconds_available


def main():
    root=Path('artifacts/recovery/correction-continuation-20261101')
    seconds_available(datetime.now(ZONE), 5400)
    selected=json.loads(Path('configs/retained-controller.json').read_text())
    expected='2e3f9dc68d23872a007b1f1be45061e4e64423119ae47c887bbb4712e11b07d0'
    def sha(path):
        with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
    checkpoint=Path(selected['checkpoint'])
    assert selected['checkpoint_sha256']==expected and sha(checkpoint)==expected
    manifest=json.loads((checkpoint.parent/'manifest.json').read_text())
    assert manifest['train_rows']==52189 and manifest['steps_requested']==300000
    for row in manifest['train_episodes']+manifest['validation_episodes']:
        assert sha(row['path'])==row['sha256'],row['path']
    root.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,root/Path(__file__).name)
    shutil.copy2('ops/continuation-20261101.md',root/'declaration.md')
    (root/'provenance-check.json').write_text(json.dumps({
        'parent_checkpoint':str(checkpoint),'sha256':expected,
        'all_training_and_validation_trace_hashes_verified':True,
        'parent_manifest_sha256':sha(checkpoint.parent/'manifest.json'),
        'time':datetime.now(ZONE).isoformat()},indent=2)+'\n')
    cpu=sys.executable;cuda='/home/mark/tmp/human-fly/venv-cuda/bin/python'
    environment={**os.environ,'CUDA_VISIBLE_DEVICES':'','HUMAN_FLY_DEVICE':'cpu',
                 'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    def run(name,command):
        print(json.dumps({'stage':name,'time':datetime.now(ZONE).isoformat()}),flush=True)
        with (root/f'{name}.log').open('x') as log:
            subprocess.run(command,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True)
    def supervised(name,command,seconds,gpu=False):
        run(name,[cpu,'-u','-B','-m','human_fly.runtime','--overnight',
            '--gpu' if gpu else '--verify-cpu','--seconds',str(seconds),'--',*command])
    # This helper itself must be under bounded AIRA. Each experiment gets its own
    # runtime lock, telemetry and owned process-group cleanup, without nesting locks.
    run('live-timeout-check',[cpu,'-B','-m','scripts.check_runtime'])
    supervised('tests',[cpu,'-B','-m','unittest','discover','-s','tests','-v'],180)
    supervised('cuda-preflight',[cuda,'-B','-m','scripts.check_cuda','--checkpoint',str(checkpoint),
        '--output',str(root/'cuda-preflight.json')],120,True)
    training=Path('artifacts/imitation/fullbody-qualified-recovery-350k')
    supervised('training',[cuda,'-u','-B','-m','human_fly.imitation','--kind','graph',
        '--graph-backend','compiled','--device','cuda:0','--resume',str(checkpoint),
        '--train-data','artifacts/imitation/fullbody-teacher-train',
        'artifacts/imitation/fullbody-queries-round1','artifacts/imitation/fullbody-queries-round2',
        'artifacts/fullbody/teacher-rescue-20261031/qualified',
        '--validation-data','artifacts/imitation/fullbody-teacher-validation',
        '--output',str(training),'--steps','350000','--batch','32','--report-every','10000',
        '--learning-rate','.00003','--seed','30'],1200,True)
    pilot=root/'350k';pilot.mkdir();evaluation=pilot/'development'
    endpoint=training/'checkpoint-350000.pt'
    baseline=Path('artifacts/recovery/qualified-imitation-20261031/300k/development')
    supervised('development',[cpu,'-u','-B','-m','scripts.evaluate_fullbody','--checkpoint',str(endpoint),
        '--output',str(evaluation),'--scenarios','configs/fullbody-curriculum-calibration.json',
        '--only','calm','sequence-0.1','--seeds','100','101','102','103','104','105',
        '--cycles','20','--max-steps','800'],900)
    for module in ('scripts.validate_balance','scripts.analyze_push_sequence'):
        supervised(module.split('.')[-1],[cpu,'-B','-m',module,str(evaluation)],180)
    import numpy as np
    for scenario in ('calm','sequence-0.1'):
        old=json.loads((baseline/scenario/'manifest.json').read_text())
        new=json.loads((evaluation/scenario/'manifest.json').read_text())
        assert old['checkpoint_sha256']==expected and new['checkpoint_sha256']==sha(endpoint)
        for field in ('msgym_commit','body_commit','versions','config','disturbances','seeds'):
            assert old[field]==new[field],field
        for seed in range(100,106):
            paths=[folder/scenario/f'seed-{seed}' for folder in (baseline,evaluation)]
            a,b=[json.loads((path/'metrics.json').read_text()) for path in paths]
            assert a['disturbances']['config']==b['disturbances']['config']
            with np.load(paths[0]/'traces.npz') as old_trace,np.load(paths[1]/'traces.npz') as new_trace:
                for key in ('qpos','qvel','act'):np.testing.assert_array_equal(old_trace[key][0],new_trace[key][0])
    from human_fly.development_screen import screen
    report=screen(evaluation,baseline)
    report.update(checkpoint=str(endpoint),checkpoint_sha256=sha(endpoint),
        parent_checkpoint=str(checkpoint),baseline_reused=str(baseline),
        matched_parent_starts_verified=True,retained_unchanged=True,
        scope='One supervised endpoint, whole-body correction data, unchanged development gates. No final test or automatic promotion.')
    (pilot/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    if report['screening_passed']:
        supervised('expanded-development',[cpu,'-u','-B','-m','scripts.expand_retained_development',
            '--pilot',str(pilot)],2400)
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
