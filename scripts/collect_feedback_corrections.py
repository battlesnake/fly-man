"""One fixed student-state aggregation stage; only physically admitted teacher labels."""
from dataclasses import asdict
from datetime import datetime
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from human_fly.feedback_fit import ROOT,VERSION
from human_fly.feedback_rollout import rollout
from human_fly.free_teacher import Measurement
from human_fly.imitation import checkpoint_policy
from human_fly.runtime import ZONE
from human_fly.stage0 import sha256
from human_fly.teacher_distillation import TeacherWorld,pulse,state
from scripts.train_feedback_fit import verify_qualification


def save_packet(folder,packet):
    folder.mkdir(parents=True,exist_ok=False)
    metadata={k:v for k,v in packet.items() if k not in ('integration_state','measurement')}
    np.savez_compressed(folder/'state.npz',integration_state=packet['integration_state'],**asdict(packet['measurement']))
    (folder/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    with np.load(folder/'state.npz') as a:
        restored={**metadata,'integration_state':a['integration_state'].copy(),
                  'measurement':Measurement(**{k:a[k].copy() for k in asdict(packet['measurement'])})}
    return restored


def qualify_restore(world,folder):
    world.reset(10);world.step(world.teacher_action())
    packet=save_packet(folder,world.packet());before=world.observe().copy();action=world.teacher_action()
    world.step(action);expected=state(world.model,world.data).copy()
    measured=asdict(world.measurement)
    world.restore(packet);np.testing.assert_array_equal(before,world.observe())
    np.testing.assert_array_equal(action,world.teacher_action())
    world.step(action);np.testing.assert_array_equal(expected,state(world.model,world.data))
    for k,v in measured.items():np.testing.assert_array_equal(v,getattr(world.measurement,k))
    result=dict(passed=True,physical_decisions=3,serialized_packet_and_cache_exact=True,
                teacher_action_and_native_continuation_exact=True,production_data=False)
    (folder/'report.json').write_text(json.dumps(result,indent=2)+'\n');return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(1);qualification=verify_qualification()
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    stage=json.loads((args.checkpoint.parent/'result.json').read_text())
    assert not (args.checkpoint.parent/'failure.json').exists()
    assert stage['completed_stage'] and stage['target']==2048 and not stage['completed_endpoint']
    assert sha256(args.checkpoint)==stage['checkpoint_sha256']
    assert saved['algorithm']==VERSION and saved['supervised_updates']==2048 and saved['production']
    assert saved['qualification_sha256']==qualification
    folder=ROOT/'corrections';folder.mkdir(exist_ok=False);start=time.monotonic()
    report=dict(completed=False,admission_passed=False,checkpoint=str(args.checkpoint),checkpoint_sha256=sha256(args.checkpoint),
                created_at=datetime.now(ZONE).isoformat(),students=[],branches=[],physical_decisions=0,admitted_rows=0,
                source_sha256={p:sha256(Path(p)) for p in (__file__,'human_fly/feedback_rollout.py','human_fly/teacher_distillation.py')})
    world=None
    try:
        world=TeacherWorld();report['engineering_qualification']=qualify_restore(world,folder/'restore-qualification')
        first=world.decisions;teacher_first=world.teacher_calls
        actor=checkpoint_policy(saved,backend='compiled');actor.eval()
        def student(x):
            with torch.inference_mode():return actor(torch.from_numpy(x)[None])[0].numpy()
        xs=[];ys=[]
        for seed in range(20,36):
            world.reset(seed,disturbance=pulse(seed))
            metric,packets=rollout(world,student,2.,folder/f'student-{seed}',snapshot_times=(.3,.7,1.1,1.5))
            report['students'].append(metric)
            if metric['invalid']:raise ValueError('Student collection stopped at an invalid physical transition')
            assert len(packets)<=4
            for elapsed,packet in packets:
                key=f'branch-{seed}-{round(elapsed*100):03}'
                packet=save_packet(folder/(key+'-start'),packet);world.restore(packet)
                metric,_=rollout(world,lambda x:world.teacher_action(),1.5,folder/key,minimum_progress=.9,lateral_limit=.5)
                metric['source_student_seconds']=elapsed;metric['source_packet']=str(folder/(key+'-start'))
                report['branches'].append(metric)
                if metric['invalid'] and metric['invalid']['reason']=='native_numerical_guard':
                    raise ValueError('Teacher branch stopped at an invalid physical transition')
                if metric['passed']:
                    path=folder/key/'traces.npz'
                    with np.load(path) as a:
                        assert len(a['x'])==75 and not a['tail_held'].any()
                        xs.append(a['x'].copy());ys.append(a['y'].copy())
                    metric['labels_sha256']=sha256(path)
                print(json.dumps(dict(seed=seed,branch_seconds=elapsed,passed=metric['passed'],invalid=metric['invalid'],
                                     minimum_height=metric['minimum_pelvis_height_m'],forward=metric['forward_progress_m'])),flush=True)
            (folder/'progress.json').write_text(json.dumps(report,indent=2)+'\n')
        students=sum(x['decisions'] for x in report['students']);branches=sum(x['decisions'] for x in report['branches'])
        assert students<=2800 and branches<=9600 and len(report['branches'])<=64
        assert world.decisions-first==students+branches
        if not xs:raise ValueError('No physically admitted correction branches; fixed mixture cannot proceed')
        np.savez_compressed(folder/'admitted.npz',x=np.concatenate(xs),y=np.concatenate(ys))
        report.update(completed=True,admission_passed=True,admitted_rows=sum(len(x) for x in xs),
                      data_sha256=sha256(folder/'admitted.npz'),physical_decisions=world.decisions-first,
                      student_decisions=students,teacher_branch_decisions=branches,teacher_calls=world.teacher_calls-teacher_first,
                      admitted_branches=sum(x['passed'] for x in report['branches']),elapsed_seconds=time.monotonic()-start,
                      scope='Fixed training-state aggregation, not development selection or learned recovery.')
    except BaseException as exc:
        report['error']=repr(exc)
        if world is not None:report['all_decisions_including_engineering']=world.decisions
        (folder/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:
        (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        if world is not None:world.close()


if __name__=='__main__':main()
