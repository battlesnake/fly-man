"""Eight matched calm training controls; no repeated pushes or teacher inference."""
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np
import torch

from human_fly.feedback_rollout import rollout
from human_fly.imitation import checkpoint_policy
from human_fly.runtime import ZONE
from human_fly.stage0 import sha256
from human_fly.teacher_distillation import TeacherWorld
from human_fly.student_coverage_fit import VERSION,TARGET
from scripts.train_student_coverage import qualification,verify_runtime_result

SOURCE=Path('artifacts/teaching/disturbed-student-coverage-20261105')
OUTPUT=Path('artifacts/verification/pushed-source-calm-20261105')


def main():
    torch.set_num_threads(1);qualified=qualification();source=json.loads((SOURCE/'report.json').read_text())
    assert source['completed'] and source['invalid_trials']==0 and not source['admission_passed']
    checkpoint=Path(source['provider_checkpoint']);assert sha256(checkpoint)==source['provider_checkpoint_sha256']
    result=json.loads((checkpoint.parent/'result.json').read_text());verify_runtime_result(result,checkpoint.parent)
    assert result['completed_endpoint'] and result['supervised_updates']==TARGET
    assert not (checkpoint.parent/'failure.json').exists()
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert saved['algorithm']==VERSION and saved['production'] and saved['qualification_sha256']==qualified
    assert [c['seed'] for c in source['students']]==list(range(21,36,2))
    OUTPUT.mkdir(parents=True,exist_ok=False);started=time.monotonic();world=None
    report=dict(completed=False,created_at=datetime.now(ZONE).isoformat(),source_report_sha256=sha256(SOURCE/'report.json'),
        provider_checkpoint_sha256=sha256(checkpoint),qualification_sha256=qualified,source_sha256=sha256(Path(__file__)),
        trials=[],comparisons=[],physical_decisions=0,actor_calls=0,teacher_calls=0,optimizer_updates=0)
    try:
        actor=checkpoint_policy(saved,backend='compiled').eval();original={k:v.clone() for k,v in actor.state_dict().items()};del saved
        def policy(x):
            report['actor_calls']+=1
            with torch.inference_mode():return actor(torch.from_numpy(x)[None])[0].numpy()
        world=TeacherWorld()
        for pushed in source['students']:
            seed=pushed['seed'];world.reset(seed);folder=OUTPUT/f'calm-{seed}'
            calm,_=rollout(world,policy,4.,folder);report['trials'].append(calm)
            if calm['invalid']:raise ValueError('Invalid calm diagnostic; stopped')
            assert world.teacher_calls==0 and world.decisions<=2200
            path=Path(pushed['path'])/'traces.npz';assert sha256(path)==pushed['trace_sha256']
            with np.load(folder/'traces.npz') as a,np.load(path) as b:
                assert not np.any(a['force'])
                prefix=b['time']<=pushed['pulse']['start']+1e-8;n=int(prefix.sum())
                np.testing.assert_array_equal(a['time'][:n],b['time'][prefix])
                np.testing.assert_array_equal(a['integration_state'][:n],b['integration_state'][prefix])
                commands=min(n,len(a['y']),len(b['y']))
                np.testing.assert_array_equal(a['y'][:commands],b['y'][:commands])
            calm['trace_sha256']=sha256(folder/'traces.npz');(folder/'metrics.json').write_text(json.dumps(calm,indent=2)+'\n')
            report['comparisons'].append(dict(seed=seed,calm_passed=calm['passed'],pushed_passed=pushed['passed'],
                calm_fall_time=calm['first_failure_time'],pushed_fall_time=pushed['first_failure_time'],
                calm_forward_m=calm['forward_progress_m'],pushed_forward_m=pushed['forward_progress_m'],
                calm_lateral_m=calm['lateral_displacement_m'],pushed_lateral_m=pushed['lateral_displacement_m'],
                pulse=pushed['pulse'],matched_state_prefix_frames=n,matched_action_prefix_rows=commands,
                full_state_and_action_prefix_exact=True))
            print(json.dumps(report['comparisons'][-1]),flush=True)
        for key,value in actor.state_dict().items():assert torch.equal(value,original[key])
        assert world.decisions==report['actor_calls']==sum(c['decisions'] for c in report['trials'])<=2200
        assert sha256(checkpoint)==report['provider_checkpoint_sha256']
        report.update(completed=True,physical_decisions=world.decisions,calm_passes=sum(c['passed'] for c in report['trials']),
            pushed_passes=source['student_passes'],actor_unchanged=True,invalid_trials=0,elapsed_seconds=time.monotonic()-started,
            scope='Training-only causal attribution control; no actor/data promotion, optimizer, teacher calls or new selection gate.')
    except BaseException as exc:
        report['error']=repr(exc)
        if world is not None:report['physical_decisions']=world.decisions;report['teacher_calls']=world.teacher_calls
        (OUTPUT/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n');raise
    finally:
        (OUTPUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        if world is not None:world.close()


if __name__=='__main__':main()
