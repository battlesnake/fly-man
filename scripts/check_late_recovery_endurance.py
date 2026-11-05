"""Extend matched existing development recordings; no training or selection."""
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from human_fly.imitation import Student
from human_fly.stage0 import load_components,record_episode,sha256,source_manifest
from human_fly.balance import stable


def main():
    assert os.environ.get('HUMAN_FLY_DEVICE')=='cpu' and torch.version.cuda is None
    torch.set_num_threads(2);started=time.monotonic()
    root=Path('artifacts/verification/late-recovery-endurance-20261103');root.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,root/'source.py');shutil.copy2('ops/late-recovery-endurance-20261103.md',root/'spec.md')
    variants=(('readout','configs/readout-recovery-candidate.json','impact-readout-supervised-20261102'),
        ('original','configs/retained-controller.json','qualified-imitation-20261031/300k'))
    env,norm,_,config=load_components('zero',False,40,'full');results=[]
    try:
        for who,pinpath,oldroot in variants:
            pin=json.loads(Path(pinpath).read_text());assert sha256(Path(pin['checkpoint']))==pin['checkpoint_sha256']
            student=Student(pin['checkpoint'],backend='compiled')
            for scenario in ('calm','back-shove'):
                old=Path('artifacts/recovery')/oldroot/'expanded-development/candidate'/scenario
                manifest=json.loads((old/'manifest.json').read_text())
                assert manifest['checkpoint_sha256']==pin['checkpoint_sha256']
                current=root/who/scenario;current.mkdir(parents=True)
                manifest.update(source_manifest('full'));manifest.update(config=config,seeds=list(range(110,120)),
                    scope='30 s extension of existing development trials; no learning or model selection.')
                (current/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
                for seed in range(110,120):
                    if time.time()>float(os.environ['HUMAN_FLY_JOB_DEADLINE_EPOCH'])-60:raise TimeoutError('No new recording within shutdown margin')
                    out=current/f'seed-{seed}'
                    m=record_episode(env,norm,student,'student',seed,out,1500,0,False,cycle_frame=1,
                        disturbance_config=manifest['disturbances'],continue_after_failure=True,aligned_balance=True)
                    m['scenario']=scenario;(out/'metrics.json').write_text(json.dumps(m,indent=2)+'\n')
                    previous=json.loads((old/f'seed-{seed}/metrics.json').read_text())
                    with np.load(old/f'seed-{seed}/traces.npz') as short,np.load(out/'traces.npz') as long:
                        for key in ('qpos','qvel','act','policy_action','state_time'):
                            assert len(long[key])>=len(short[key]),(who,scenario,seed,key)
                            np.testing.assert_array_equal(long[key][:len(short[key])],short[key],err_msg=f'{who}/{scenario}/{seed}/{key}')
                    if previous['physical_fall']:assert m['physical_fall']==previous['physical_fall']
                    rows=json.loads((out/'telemetry.json').read_text())
                    end=m['physical_fall']['time'] if m['physical_fall'] else m['simulation_seconds']
                    pre=[r for r in rows if r['time']<=end+1e-9];tail=[]
                    for r in reversed(pre):
                        if m['physical_fall'] or m['invalid_transition'] or not stable(r['aligned_balance']):break
                        tail.append(r['time'])
                    duration=tail[0]-tail[-1] if tail else 0.
                    row={'controller':who,'scenario':scenario,'seed':seed,'path':str(out),
                        'source_16s':str(old/f'seed-{seed}'),'common_prefix_exact':True,
                        'physical_fall':m['physical_fall'],'invalid_transition':m['invalid_transition'],
                        'pre_fall_seconds':end,'recorded_seconds':m['simulation_seconds'],
                        'survived_16s':bool(not previous['physical_fall'] and not previous['invalid_transition']),
                        'survived_30s':bool(not m['physical_fall'] and not m['invalid_transition'] and end>=30.-1e-8),
                        'late_fall':bool(m['physical_fall'] and m['physical_fall']['time']>16.+1e-8),
                        'final_stable_tail_seconds':duration,
                        'mean_forward_speed_mps':float(np.mean([r['aligned_balance']['com_velocity_world'][0] for r in pre])),
                        'trace_sha256':sha256(out/'traces.npz')}
                    results.append(row);(root/'rows.json').write_text(json.dumps(results,indent=2)+'\n')
                    print(json.dumps({k:v for k,v in row.items() if k not in ('source_16s','trace_sha256')}),flush=True)
    except BaseException as error:
        (root/'failure.json').write_text(json.dumps({'error':repr(error),'completed_recordings':len(results)},indent=2)+'\n');raise
    finally:norm.close()
    summary={}
    for who,_,_ in variants:
        summary[who]={}
        for scenario in ('calm','back-shove'):
            selected=[r for r in results if r['controller']==who and r['scenario']==scenario]
            summary[who][scenario]={'trials':len(selected),
                **{key:sum(r[key] for r in selected) for key in ('survived_16s','survived_30s','late_fall')},
                'survivors_with_two_second_stable_tail':sum(r['survived_30s'] and r['final_stable_tail_seconds']>=2.-1e-8 for r in selected),
                'invalid':sum(r['invalid_transition'] is not None for r in selected)}
    report={'completed':True,'summary':summary,'rows':results,'elapsed_seconds':time.monotonic()-started,
        'scope':'Longer observation of existing controllers, no fitting, model promotion or untouched final-test use.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
