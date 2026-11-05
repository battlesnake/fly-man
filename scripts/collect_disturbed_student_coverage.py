"""Pushed student-state coverage; only qualified four-second teacher branches."""
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np
import torch

from human_fly.feedback_fit import ROOT as BANK
from human_fly.feedback_rollout import rollout
from human_fly.imitation import checkpoint_policy
from human_fly.student_coverage_fit import ROOT as PILOT,VERSION,TARGET
from human_fly.runtime import ZONE
from human_fly.stage0 import sha256
from human_fly.teacher_distillation import TeacherWorld,state,pulse
from scripts.collect_feedback_corrections import save_packet
from scripts.train_student_coverage import qualification,verify_runtime_result

OUTPUT=Path('artifacts/teaching/disturbed-student-coverage-20261105')
SEEDS=tuple(range(21,36,2))
OFFSETS=(.02,.20,.60,1.20)


def main():
    torch.set_num_threads(1);qualified=qualification()
    segment=PILOT/'training-resume-1';result=json.loads((segment/'result.json').read_text())
    assert result['completed_endpoint'] and result['supervised_updates']==TARGET
    assert not (segment/'failure.json').exists();verify_runtime_result(result,segment)
    checkpoint=Path(result['checkpoint']);assert sha256(checkpoint)==result['checkpoint_sha256']
    review=json.loads((PILOT/'development/report.json').read_text())
    assert review['completed'] and not review['admission_passed'] and review['checkpoint_sha256']==sha256(checkpoint)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert saved['algorithm']==VERSION and saved['qualification_sha256']==qualified and saved['production']
    packet_report=BANK/'corrections/restore-qualification/report.json'
    packet_check=json.loads(packet_report.read_text())
    assert packet_check['passed'] and packet_check['serialized_packet_and_cache_exact']
    teacher_bank=json.loads((BANK/'teacher-bank.json').read_text())
    for seed in SEEDS:
        entry=next(c for c in teacher_bank['cases'] if c['seed']==seed)
        assert entry['admitted'] and entry['pulse']==pulse(seed)
    OUTPUT.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(completed=False,admission_passed=False,created_at=datetime.now(ZONE).isoformat(),
                provider_checkpoint=str(checkpoint),provider_checkpoint_sha256=sha256(checkpoint),
                provider_status='Rejected endpoint, frozen state provider only; not a learning initializer.',
                qualification_sha256=qualified,packet_qualification_sha256=sha256(packet_report),
                teacher_bank_sha256=sha256(BANK/'teacher-bank.json'),students=[],branches=[],
                potential_snapshots=32,physical_decisions=0,student_calls=0,teacher_calls=0,optimizer_updates=0,
                source_sha256={p:sha256(Path(p)) for p in (__file__,'human_fly/feedback_rollout.py',
                  'human_fly/teacher_distillation.py','scripts/collect_feedback_corrections.py')})
    world=None;xs=[];ys=[]
    try:
        actor=checkpoint_policy(saved,backend='compiled').eval()
        original={k:v.clone() for k,v in actor.state_dict().items()};del saved
        def student(x):
            report['student_calls']+=1
            with torch.inference_mode():return actor(torch.from_numpy(x)[None])[0].numpy()
        world=TeacherWorld()
        for seed in SEEDS:
            disturbance=pulse(seed);end=disturbance['start']+disturbance['duration']
            times=tuple(round(end+offset,8) for offset in OFFSETS);assert max(times)<4.
            world.reset(seed,disturbance=disturbance);before=world.teacher_calls;folder=OUTPUT/f'student-{seed}'
            trial,packets=rollout(world,student,4.,folder,snapshot_times=times)
            trial['pulse_end_seconds']=end
            trial['fall_after_pulse_end_seconds']=None if trial['first_failure_time'] is None else trial['first_failure_time']-end
            trial['snapshot_offsets_after_pulse']=[round(elapsed-end,8) for elapsed,_ in packets]
            assert world.teacher_calls==before,'No teacher in student-controlled trajectory'
            trial['snapshot_times']=[elapsed for elapsed,_ in packets]
            trial['trace_sha256']=sha256(folder/'traces.npz');report['students'].append(trial)
            (folder/'metrics.json').write_text(json.dumps(trial,indent=2)+'\n')
            if trial['invalid']:raise ValueError('Invalid frozen-student transition; data diagnostic stopped')
            with np.load(folder/'traces.npz') as a:
                source_x=a['x'].copy();source_state=a['integration_state'].copy()
            assert len(packets)<=4
            for elapsed,packet in packets:
                index=round(elapsed/.02);key=f'branch-{seed}-{round(elapsed*100):03}'
                packet=save_packet(OUTPUT/(key+'-start'),packet);world.restore(packet)
                np.testing.assert_array_equal(world.observe(),source_x[index])
                np.testing.assert_array_equal(state(world.model,world.data),source_state[index])
                item,_=rollout(world,lambda x:world.teacher_action(),4.,OUTPUT/key)
                item.update(source_student_seconds=elapsed,source_pulse_end_seconds=end,post_pulse_offset=round(elapsed-end,8),source_packet=str(OUTPUT/(key+'-start')),
                            source_observation_and_state_exact=True,
                            source_packet_sha256={name:sha256(OUTPUT/(key+'-start')/name)
                                                  for name in ('state.npz','metadata.json')})
                item['trace_sha256']=sha256(OUTPUT/key/'traces.npz');report['branches'].append(item)
                if item['invalid'] and item['invalid']['reason']=='native_numerical_guard':
                    raise ValueError('Invalid teacher physics; data diagnostic stopped')
                with np.load(OUTPUT/key/'traces.npz') as a:assert not np.any(a['force']),'Post-pulse teacher branch must have zero applied push'
                if item['passed']:
                    item['admitted_row_start']=sum(len(x) for x in xs)
                    with np.load(OUTPUT/key/'traces.npz') as a:
                        assert len(a['x'])==200 and not a['tail_held'].any()
                        assert np.isfinite(a['x']).all() and np.isfinite(a['y']).all()
                        xs.append(a['x'].copy());ys.append(a['y'].copy())
                    item['admitted_rows']=200
                (OUTPUT/key/'metrics.json').write_text(json.dumps(item,indent=2)+'\n')
                assert world.decisions<=11000
            print(json.dumps(dict(seed=seed,student_passed=trial['passed'],snapshots=len(packets),
                  admitted=sum(x['passed'] for x in report['branches'] if x['seed']==seed),
                  physical_decisions=world.decisions)),flush=True)
            (OUTPUT/'progress.json').write_text(json.dumps(report,indent=2)+'\n')
        for k,v in actor.state_dict().items():assert torch.equal(v,original[k])
        source_steps=sum(x['decisions'] for x in report['students'])
        branch_steps=sum(x['decisions'] for x in report['branches'])
        assert source_steps<=2200 and branch_steps<=8800 and world.decisions==source_steps+branch_steps<=11000
        assert report['student_calls']==source_steps
        admitted=sum(x['passed'] for x in report['branches']);covered=sorted({x['seed'] for x in report['branches'] if x['passed']})
        invalid=sum(x['invalid'] is not None for x in report['students']+report['branches'])
        if xs:
            np.savez_compressed(OUTPUT/'admitted.npz',x=np.concatenate(xs),y=np.concatenate(ys))
            report['data_sha256']=sha256(OUTPUT/'admitted.npz')
        for path,digest in report['source_sha256'].items():assert sha256(Path(path))==digest
        assert sha256(checkpoint)==report['provider_checkpoint_sha256']
        report.update(completed=True,admission_passed=admitted>=24 and len(covered)>=6 and invalid==0,
                      student_passes=sum(x['passed'] for x in report['students']),snapshots=len(report['branches']),
                      missing_snapshots=32-len(report['branches']),admitted_branches=admitted,
                      admitted_rows=sum(len(x) for x in xs),covered_seeds=covered,invalid_trials=invalid,
                      physical_decisions=world.decisions,student_decisions=source_steps,teacher_branch_decisions=branch_steps,
                      teacher_calls=world.teacher_calls,actor_unchanged=True,elapsed_seconds=time.monotonic()-started,
                      scope='Training-only data qualification, not learned recovery or admission of the frozen provider.')
    except BaseException as exc:
        report['error']=repr(exc)
        if world is not None:report['physical_decisions']=world.decisions;report['teacher_calls']=world.teacher_calls
        (OUTPUT/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:
        (OUTPUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        if world is not None:world.close()


if __name__=='__main__':main()
