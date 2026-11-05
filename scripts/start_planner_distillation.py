"""Data admission, engineering qualification, then one fixed teaching fit."""
import json
from pathlib import Path
import subprocess
import sys
from scripts.prepare_planner_distillation import OUTPUT as DATA


def main():
    assert json.loads(Path('artifacts/teaching/local-search-20261103/review-complete.json').read_text())['completed']
    def run(name,command,log):
        print(name,flush=True)
        with log.open('x') as stream:subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
    if not (DATA/'admission.json').exists():
        run('data-admission',[sys.executable,'-u','-B','-m','scripts.prepare_planner_distillation'],Path('artifacts/runtime/planner-data-admission-20261103.log'))
    admission=json.loads((DATA/'admission.json').read_text())
    if not admission['passed']:
        print(json.dumps({'learning_started':False,'data_admission':admission}),flush=True);return
    assert json.loads((DATA/'manifest.json').read_text())['passed']
    qualified=Path('artifacts/verification/planner-distillation-20261103/report.json')
    if not qualified.exists():
        run('engineering-qualification',[sys.executable,'-u','-B','-m','scripts.qualify_planner_distillation'],Path('artifacts/runtime/planner-fit-qualification-20261103.log'))
    assert json.loads(qualified.read_text())['passed']
    root=Path('artifacts/recovery/planner-stability-supervised-20261103');root.mkdir(parents=True,exist_ok=False)
    run('fixed-teaching-fit',[sys.executable,'-u','-B','-m','scripts.train_planner_distillation','--output',str(root/'training'),'--steps','4096'],root/'training.log')
    result=json.loads((root/'training/result.json').read_text())
    print(json.dumps(result),flush=True)
    if result['completed_endpoint']:
        run('physical-review',[sys.executable,'-u','-B','-m','scripts.finish_stability_learning','--training',str(root/'training'),
            '--expected-steps','4096','--slug','planner-stability-supervised-20261103','--label','Graph fit to searched corrections'],root/'physical-review.log')


if __name__=='__main__':main()
