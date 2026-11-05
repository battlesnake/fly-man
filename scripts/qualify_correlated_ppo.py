"""Actual paced vector PPO and resume with a fixed full command covariance."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import pstats
import torch
from human_fly.stage0 import sha256


def main():
    torch.set_num_threads(2)
    root=Path('artifacts/verification/correlated-ppo-20261102')
    root.mkdir(parents=True,exist_ok=False)
    covariance=Path('artifacts/verification/command-exploration-20261102/covariance.pt')
    prepared=json.loads(covariance.with_name('report.json').read_text())
    assert prepared['passed'] and prepared['covariance_sha256']==sha256(covariance)
    def run(name,command):
        print(name,flush=True)
        with (root/(name+'.log')).open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    run('regression',[sys.executable,'-B','-m','unittest','discover','-s','tests','-v'])
    common=['--impact','--invalid-dynamics','terminal','--exploration-covariance',str(covariance),
        '--worlds','4','--rollout','64','--batch','64','--epochs','1','--warmup','0',
        '--horizon','2','--seed','2993','--seconds','240']
    results=[]
    for name,steps in (('prefix',512),('resumed',768)):
        entry=['-m','cProfile','-o',str(root/'training-profile.pstats'),'-m','human_fly.vector_ppo'] if name=='prefix' else ['-m','human_fly.vector_ppo']
        command=[sys.executable,'-u','-B',*entry,'--output',str(root/name),
            '--steps',str(steps),*common]
        if results:command+=['--resume',results[-1]['checkpoint']]
        run(name,command)
        result=json.loads((root/name/'result.json').read_text())
        assert result['completed_endpoint'] and result['steps']==steps
        assert result['checkpoint_reload_actions_exact'] and result['checkpoint_reload_active_balance_actions_exact']
        assert result['frozen_parameters_exact'] and result['adaptive_parameter_max_change_this_segment']>0
        saved=torch.load(result['checkpoint'],map_location='cpu',weights_only=True)
        assert saved['training_configuration']['exploration_covariance_sha256']==sha256(covariance)
        assert result['collector_counters']['returned_decisions']==steps
        assert result['collector_counters']['numerical_terminals']==0
        history=[json.loads(line) for line in (root/name/'history.jsonl').read_text().splitlines()]
        assert any(row['force_cue_fraction']>0 and row['actor_minibatches']>0 for row in history)
        results.append(result)
    assert results[-1]['resume_optimizer_and_rng_exact']
    for name in ('prefix','resumed'):
        assert sha256(root/name/'exploration-covariance.pt')==sha256(covariance)
    with (root/'profile.txt').open('x') as log:
        pstats.Stats(str(root/'training-profile.pstats'),stream=log).strip_dirs().sort_stats('cumulative').print_stats(45)
    shutil.copy2(__file__,root/Path(__file__).name)
    report={'passed':True,'covariance_sha256':sha256(covariance),'actual_decisions':768,
        'completed_updates':results[-1]['updates'],'resume_optimizer_and_rng_exact':True,
        'active_cue_updates_verified':True,'frozen_original_weights_exact':True,
        'profile_scope':'Prefix includes cProfile overhead; use to locate costs, not as a throughput benchmark.',
        'scope':'Paced GPU/CPU engineering smoke; no native development or selectable learned controller.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
