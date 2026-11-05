"""Verify an actual training-collapse count across PPO checkpoint continuation."""
import json
from pathlib import Path
import subprocess
import sys
import torch
from human_fly.stage0 import sha256
from human_fly.training_collapse import TRAINING_COLLAPSE_VERSION


def main():
    root=Path('artifacts/verification/collapse-ppo-20261102');root.mkdir(parents=True,exist_ok=False)
    qualification=Path('artifacts/verification/training-collapse-v2-20261102/report.json')
    assert json.loads(qualification.read_text())['passed']
    pin=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    results=[]
    for name,steps in (('prefix',512),('resumed',768)):
        command=[sys.executable,'-u','-B','-m','scripts.smoke_collapse_ppo',
            '--impact-readout','--readout-warmstart','--early-collapse','--invalid-dynamics','terminal',
            '--exploration-covariance','artifacts/verification/command-exploration-20261102/covariance.pt',
            '--worlds','4','--rollout','64','--batch','64','--epochs','1','--warmup','0',
            '--horizon','2','--seed','3011','--seconds','240','--steps',str(steps),'--output',str(root/name)]
        if results:command+=['--resume',results[-1]['checkpoint']]
        with (root/(name+'.log')).open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        result=json.loads((root/name/'result.json').read_text())
        assert result['completed_endpoint'] and result['steps']==steps
        assert result['collector_counters']['training_collapses']==1
        assert result['collector_counters']['numerical_terminals']==0
        assert result['collector_counters']['returned_decisions']==steps
        assert result['frozen_parameters_exact'] and result['checkpoint_reload_active_balance_actions_exact']
        assert result['adaptive_parameter_max_change_this_segment']>0
        saved=torch.load(result['checkpoint'],map_location='cpu',weights_only=True)
        assert saved['training_configuration']['training_collapse_version']==TRAINING_COLLAPSE_VERSION
        assert saved['initializer_sha256']==pin['checkpoint_sha256']
        results.append(result)
    assert results[-1]['resume_optimizer_and_rng_exact']
    report={'passed':True,'qualification_sha256':sha256(qualification),
        'version':TRAINING_COLLAPSE_VERSION,'actual_test_decisions':768,
        'injected_collapse_count_persists':1,'optimizer_and_rng_resume_exact':True,
        'scope':'Engineering-only injected collapse and optimizer continuation; not a learned recovery or selectable actor.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
