"""Check actual exposure accounting, then run the single declared fresh endpoint."""
import json
from pathlib import Path
import subprocess
import sys


def main():
    qualification=Path('artifacts/verification/prefix-ppo-v2-20261103')
    assert json.loads((qualification/'report.json').read_text())['passed']
    fixture=qualification/'exposure-fixture';fixture.mkdir(parents=True,exist_ok=False)
    for destination,source in (('training','prefix'),('training-resume-1','resumed')):
        (fixture/destination).symlink_to((qualification/source).resolve(),target_is_directory=True)
    for module in ('analyze_training_exposure','plot_stability_training'):
        with (fixture/(module+'.log')).open('x') as log:
            subprocess.run([sys.executable,'-u','-B','-m','scripts.'+module,str(fixture)],stdout=log,stderr=subprocess.STDOUT,check=True)
    exposure=json.loads((fixture/'training-exposure.json').read_text())
    assert exposure['completed_episodes']==1 and exposure['episodes']['recovery-prefix']['count']==1
    assert not exposure['pulses']
    count=exposure['recovery_initializations']['all_reset_initialization_decisions']
    expected=json.loads((qualification/'resumed/result.json').read_text())['collector_counters']['prefix_initialization_decisions']
    assert count==expected==1530
    row=exposure['recovery_initializations']['completed_episodes'][0]
    assert row['past_pulses'] and abs(row['learner_seconds']-.1)<1e-9
    (fixture/'report.json').write_text(json.dumps({'passed':True,'completed_recovery_episode':1,
        'learner_exposure_pulses':0,'initialization_decisions_separately_counted':count,
        'learner_seconds':row['learner_seconds'],'scope':'Actual engineering episode accounting and plot generation; no physical recovery claim.'},indent=2)+'\n')
    root=Path('artifacts/recovery/prefix-stability-20261103');root.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,'-u','-B','-m','human_fly.vector_ppo','--native-physics','--stability-readout','--readout-warmstart',
        '--recovery-prefix-bank','artifacts/verification/recovery-prefixes-20261103','--early-collapse',
        '--invalid-dynamics','terminal','--max-invalid-episodes','3',
        '--exploration-covariance','artifacts/verification/command-exploration-20261102/covariance.pt',
        '--worlds','4','--native-workers','2','--rollout','1024','--batch','128','--epochs','3','--warmup','2',
        '--horizon','16','--seed','2711','--seconds','5100','--steps','262144','--output',str(root/'training')]
    print('exposure-accounting-passed; fixed-endpoint-learning',flush=True)
    with (root/'training-console.log').open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    result=json.loads((root/'training/result.json').read_text())
    print(json.dumps(result),flush=True)
    if result['completed_endpoint']:
        (root/'ready-for-review.json').write_text(json.dumps({'ready':True,'checkpoint_sha256':result['checkpoint_sha256'],
            'next':'scripts.finish_stability_learning --training '+str(root/'training')+' --slug prefix-stability-20261103 --label Recovery-state curriculum',
            'scope':'Training endpoint only. Physical gates and any applicable longer diagnostic remain required.'},indent=2)+'\n')


if __name__=='__main__':main()
