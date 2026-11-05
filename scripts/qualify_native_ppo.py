"""Exercise native PPO updates, real collapse termination, and resumption."""
import json
from pathlib import Path
import subprocess
import sys
import torch
from human_fly.stage0 import sha256


def main():
    root=Path('artifacts/verification/native-ppo-20261103');root.mkdir(parents=True,exist_ok=False)
    qualification=Path('artifacts/verification/native-collector-20261103/report.json')
    assert json.loads(qualification.read_text())['passed']
    pin=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    results=[]
    for name,steps in (('prefix',512),('resumed',768)):
        command=[sys.executable,'-u','-B','-m','scripts.smoke_native_ppo',
            '--native-physics','--impact-readout','--readout-warmstart','--early-collapse','--invalid-dynamics','terminal',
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
        assert result['timed_gpu_physics_steps']==0 and result['gpu_step_ms_max'] is None
        saved=torch.load(result['checkpoint'],map_location='cpu',weights_only=True)
        assert saved['trainer']=='native-vector-ppo-v1'
        assert saved['training_configuration']['physics_backend']=='native-float64-cpu-v1'
        assert saved['initializer_sha256']==pin['checkpoint_sha256']
        results.append(result)
    assert results[-1]['resume_optimizer_and_rng_exact']
    report={'passed':True,'qualification_sha256':sha256(qualification),'actual_test_decisions':768,
        'injected_collapse_count_persists':1,'optimizer_and_rng_resume_exact':True,
        'zero_gpu_physics_steps':True,'results':results,
        'scope':'Native engineering smoke only; these are not selectable recovery actors.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
