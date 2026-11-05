"""Qualify fault accounting; the learning endpoint uses a separate bounded job."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import torch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qualify-only',action='store_true',required=True)
    parser.parse_args()
    root=Path('artifacts/recovery/impact-terminal-20261102');root.mkdir(parents=True,exist_ok=False)
    def run(name,command):
        print(name,flush=True)
        with (root/(name+'.log')).open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    run('qualification',[sys.executable,'-u','-B','-m','scripts.check_vector_terminals'])
    qualification=Path('artifacts/verification/vector-terminals-20261102/report.json')
    assert json.loads(qualification.read_text())['passed']
    common=['--impact','--invalid-dynamics','terminal','--worlds','4','--rollout','64',
        '--batch','64','--epochs','1','--warmup','0','--horizon','.4','--seed','2978','--seconds','240']
    smoke=Path('artifacts/verification/vector-terminal-ppo-20261102')
    resumed=Path('artifacts/verification/vector-terminal-resume-20261102')
    run('optimizer-smoke',[sys.executable,'-u','-B','-m','scripts.smoke_vector_terminals',
        '--output',str(smoke),'--steps','512',*common])
    first=json.loads((smoke/'result.json').read_text())
    assert first['completed_endpoint'] and first['collector_counters']['numerical_terminals']==1
    run('resume-smoke',[sys.executable,'-u','-B','-m','scripts.smoke_vector_terminals',
        '--output',str(resumed),'--resume',first['checkpoint'],'--steps','768',*common])
    second=json.loads((resumed/'result.json').read_text())
    assert second['completed_endpoint'] and second['resume_optimizer_and_rng_exact']
    for r,expected in ((first,512),(second,768)):
        c=r['collector_counters'];assert c['numerical_terminals']==1 and c['returned_decisions']==expected and c['valid_physical_transitions']==expected-1
        saved=torch.load(r['checkpoint'],map_location='cpu',weights_only=True)
        assert saved['collector_resume']['numerical_terminals']==1
        assert r['checkpoint_reload_actions_exact'] and r['frozen_parameters_exact']
    (root/'prerequisites.json').write_text(json.dumps({'passed':True,'qualification':str(qualification),
        'actual_optimizer_with_injected_terminal':str(smoke),'actual_checkpoint_resume_count_verified':str(resumed),
        'scope':'Test actors are never candidates; main run starts fresh.'},indent=2)+'\n')
    print('Numerical-terminal prerequisites passed. The fresh 131,072 endpoint needs its own bounded job.',flush=True)


if __name__=='__main__':main()
