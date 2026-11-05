"""Diagnose a fixed teaching endpoint on the searched training cases, not selection."""
import json
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from human_fly.imitation import Student
from human_fly.stage0 import load_components,record_episode,sha256
from human_fly.balance import stable
from scripts.local_recovery_search import disturbance


def main():
    torch.set_num_threads(2);assert torch.version.cuda is None;started=time.monotonic()
    pilot=Path('artifacts/recovery/planner-stability-supervised-20261103')
    assert json.loads((pilot/'pipeline-complete.json').read_text())['completed']
    result=json.loads((pilot/'training/result.json').read_text())
    assert result['completed_endpoint'] and result['steps']==4096
    checkpoint=Path(result['checkpoint']);assert sha256(checkpoint)==result['checkpoint_sha256']
    student=Student(checkpoint,backend='compiled')
    root=pilot/'training-reproduction';root.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,root/'source.py')
    search=Path('artifacts/teaching/local-search-20261103')
    reviewed=json.loads((search/'review-complete.json').read_text());assert reviewed['completed']
    env,norm,_,config=load_components('zero',False,30,'full');reports=[]
    try:
        for source in reviewed['rows']:
            if source['branch']!='searched':continue
            seed,sign,case=source['seed'],source['sign'],source['case'];path=Path(source['path'])
            folder=root/f'case-{case}';folder.mkdir()
            manifest=json.loads((path.parent/'manifest.json').read_text())
            manifest.update(checkpoint=str(checkpoint),checkpoint_sha256=result['checkpoint_sha256'],config=config,
                scope='Training-case reproduction diagnostic of the fixed endpoint; no model selection or generalization claim.')
            (folder/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
            out=folder/f'seed-{seed}'
            m=record_episode(env,norm,student,'student',seed,out,800,0,False,cycle_frame=1,
                disturbance_config=disturbance(sign),continue_after_failure=True,aligned_balance=True)
            m['scenario']=f'training-case-{case}';(out/'metrics.json').write_text(json.dumps(m,indent=2)+'\n')
            end=m['physical_fall']['time'] if m['physical_fall'] else m['simulation_seconds']
            rows=json.loads((out/'telemetry.json').read_text());original=json.loads((path/'telemetry.json').read_text())
            pref=[r for r in rows if r['time']<=end+1e-9];tail=0
            for r in reversed(pref):
                if m['physical_fall'] or m['invalid_transition'] or not stable(r['aligned_balance']):break
                tail+=1
            tail_seconds=pref[-1]['time']-pref[-tail]['time'] if tail else 0.
            same_state=[]
            with np.load(path/'traces.npz') as trace,np.load(path/'teaching-commands.npz') as commands,torch.no_grad():
                for obs,target in zip(trace['policy_observation'],np.clip(commands['raw'],-1.,1.)):
                    actual=student.policy.latent_actions(torch.from_numpy(obs)[None])[0].numpy()
                    same_state.append(float(np.sqrt(np.mean((actual-target)**2))))
            common=min(len(pref),len(original));differences=[]
            for a,b in zip(pref[:common],original[:common]):
                differences.append(float(np.linalg.norm(np.asarray(a['aligned_balance']['com_world'])-b['aligned_balance']['com_world'])))
            drift=next((pref[i]['time'] for i,value in enumerate(differences) if value>.05),None)
            summary={'case':case,'seed':seed,'sign':sign,'used_in_fit':source['useful_recovery_example'],
                'path':str(out),'planned_path':str(path),'physical_fall':m['physical_fall'],'invalid_transition':m['invalid_transition'],
                'pre_fall_seconds':end,'final_stable_tail_seconds':tail_seconds,
                'useful_recovery_criterion':not m['physical_fall'] and not m['invalid_transition'] and end>=16.-1e-8 and tail_seconds>=2.-1e-8,
                'first_com_5cm_from_planned_trajectory_seconds':drift,
                'same_recorded_state_command_rms_mean':float(np.mean(same_state)),
                'same_recorded_state_intervention_command_rms_mean':float(np.mean(same_state[70:180])),
                'same_state_command_rms':same_state,'com_distance_to_planned_m':differences,
                'trace_sha256':sha256(out/'traces.npz'),
                'scope':'A successful searched trajectory, fitting its actions, reproducing it in closed loop and generalizing are different questions. Different trajectory alone is not failure.'}
            (folder/'report.json').write_text(json.dumps(summary,indent=2)+'\n');reports.append(summary)
            print(json.dumps({k:summary[k] for k in ('case','used_in_fit','pre_fall_seconds','useful_recovery_criterion','same_recorded_state_intervention_command_rms_mean')}),flush=True)
    finally:norm.close()
    report={'completed':True,'checkpoint_sha256':result['checkpoint_sha256'],'cases':reports,
        'elapsed_seconds':time.monotonic()-started,'scope':'Fixed-endpoint diagnostic; does not change physical acceptance or select intermediate checkpoints.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
