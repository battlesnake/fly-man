"""Qualify readout GPU observations and coordinated PPO before a fixed endpoint."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import torch
from human_fly.stage0 import sha256


def main():
    torch.set_num_threads(2)
    root=Path('artifacts/verification/readout-ppo-20261102');root.mkdir(parents=True,exist_ok=False)
    candidate=json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    assert sha256(Path(candidate['checkpoint']))==candidate['checkpoint_sha256']
    assert json.loads(Path(candidate['decision_evidence']).read_text())['qualified']
    def run(name,command):
        print(name,flush=True)
        with (root/(name+'.log')).open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    run('correlated-input',[sys.executable,'-u','-B','-m','scripts.qualify_correlated_ppo'])
    covariance_report=Path('artifacts/verification/correlated-ppo-20261102/report.json')
    assert json.loads(covariance_report.read_text())['passed']
    run('gpu-readout',[sys.executable,'-u','-B','-m','scripts.check_impact_gpu','--readout'])
    gpu_report=Path('artifacts/verification/impact-readout-gpu-20261102/report.json')
    assert json.loads(gpu_report.read_text())['passed']
    covariance=Path('artifacts/verification/command-exploration-20261102/covariance.pt')
    common=['--impact-readout','--readout-warmstart','--invalid-dynamics','terminal',
        '--exploration-covariance',str(covariance),'--worlds','4','--rollout','64','--batch','64',
        '--epochs','1','--warmup','0','--horizon','2','--seed','2994','--seconds','240']
    results=[]
    for name,steps in (('prefix',512),('resumed',768)):
        command=[sys.executable,'-u','-B','-m','human_fly.vector_ppo','--output',str(root/name),
            '--steps',str(steps),*common]
        if results:command+=['--resume',results[-1]['checkpoint']]
        run(name,command)
        result=json.loads((root/name/'result.json').read_text())
        assert result['completed_endpoint'] and result['steps']==steps
        assert result['actor_scope']=='impact_decoder' and result['adaptive_parameter_max_change_this_segment']>0
        assert result['frozen_parameters_exact'] and result['checkpoint_reload_active_balance_actions_exact']
        saved=torch.load(result['checkpoint'],map_location='cpu',weights_only=True)
        assert saved['initializer_sha256']==candidate['checkpoint_sha256']
        assert saved['training_configuration']['exploration_covariance_sha256']==sha256(covariance)
        assert result['collector_counters']['returned_decisions']==steps and result['collector_counters']['numerical_terminals']==0
        history=[json.loads(line) for line in (root/name/'history.jsonl').read_text().splitlines()]
        assert any(row['force_cue_fraction']>0 and row['actor_minibatches']>0 for row in history)
        results.append(result)
    assert results[-1]['resume_optimizer_and_rng_exact']
    shutil.copy2(__file__,root/Path(__file__).name)
    report={'passed':True,'supervised_initializer_sha256':candidate['checkpoint_sha256'],
        'covariance_sha256':sha256(covariance),'covariance_qualification':str(covariance_report),
        'gpu_readout_qualification':str(gpu_report),'actual_readout_decisions':768,
        'active_cue_updates_verified':True,'frozen_original_weights_exact':True,'resume_optimizer_and_rng_exact':True,
        'scope':'Engineering prerequisites only. Smoke actors are not native development candidates.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
