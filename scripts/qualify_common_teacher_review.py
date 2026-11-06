"""24 new engineering decisions; no repeated adapter or production evaluation."""
import json,time,traceback
from pathlib import Path
import numpy as np
import torch
from human_fly.common_teacher_review import TeacherReviewWorld,record_teacher_case
from human_fly.common_native_review import Mechanics,raw_input
from human_fly.teacher_distillation import state
from human_fly.common_review_batch import digest
from human_fly.sequence_bank import write_json

ROOT=Path('artifacts/verification/common-teacher-review-20261106')
SOURCES=['human_fly/common_teacher_review.py','scripts/qualify_common_teacher_review.py',
 'scripts/review_common_teacher.py','tests/test_common_teacher_review.py','ops/common-teacher-baseline-20261106.md']

def main():
    assert digest('ops/work-paused.md')=='19069f4efa4b58da85d696c3fdb3223ee6189177ab4ca613faa7d607f1884850','Pause changed before qualification'
    ROOT.mkdir(parents=True,exist_ok=False);start=time.monotonic();world=None
    report=dict(passed=False,physical_decisions=0,production_cases=0,optimizer_updates=0)
    try:
        torch.set_num_threads(1)
        old=Path('artifacts/verification/common-native-review-20261106/report.json')
        q=json.loads(old.read_text());assert q['passed']
        for p,h in q['source_sha256'].items():assert digest(p)==h,p
        assert digest(old.parent/'cases.json')==q['cases_sha256']
        world=TeacherReviewWorld()
        case=dict(id='teacher-engineering',pair=-1,condition='lateral',source_seed=12,source_index=137,
                  rng_seed=61106600,pulses=[dict(start_tick=2,duration_ticks=5,body='thoracic1',force=[0.,30.,0.])])
        world.set_case(case);initial=state(world.model,world.data);raw=raw_input(world)
        Mechanics(world).sample(world)
        np.testing.assert_array_equal(initial,state(world.model,world.data))
        np.testing.assert_array_equal(raw,raw_input(world))
        actions=[];poses=[]
        for _ in range(12):
            actions.append(world.teacher_action().copy());world.step(actions[-1]);poses.append(world.data.qpos.copy())
            report['physical_decisions']+=1
        final=state(world.model,world.data)
        np.savez_compressed(ROOT/'direct.npz',actions=actions,qpos=poses,final=final)
        result=record_teacher_case(world,case,ROOT/'recorded',horizon_ticks=12,engineering=True)
        report['physical_decisions']+=result['decisions']
        assert result['decisions']==result['teacher_calls']==12
        assert result['invalid'] is None and result['teacher_chart_error'] is None
        assert result['post_fall_held_ticks']==0 and result['fitting_rows']==0 and result['privileged_teacher']
        with np.load(ROOT/'recorded/traces.npz') as a:
            np.testing.assert_array_equal(a['action'],actions)
            np.testing.assert_array_equal(a['qpos'][1:],poses)
            np.testing.assert_array_equal(a['final_integration_state'],final)
            np.testing.assert_allclose(a['force'].sum(0)*.02,[0.,3.,0.],rtol=0,atol=1e-12)
            np.testing.assert_allclose(a['foot_load_time'],a['time'][1:]-.002,rtol=0,atol=1e-12)
        report.update(passed=True,exact_actions_qpos_final=True,diagnostics_noninterfering=True,
          exact_teacher_and_decision_counts=True,solver_load_lag_verified=True,force_impulse_verified=True,
          prior_qualification_sha256=digest(old),cases_sha256=q['cases_sha256'],
          prior_source_sha256=q['source_sha256'],source_sha256={p:digest(p) for p in SOURCES},
          pause_sha256={p:digest(p) for p in ('ops/work-paused.md','ops/gpu-hold.md')})
    except BaseException as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc());raise
    finally:
        if world is not None:world.close()
        report['elapsed_seconds']=time.monotonic()-start;write_json(ROOT/'report.json',report)
        print(json.dumps(report),flush=True)
if __name__=='__main__':main()
