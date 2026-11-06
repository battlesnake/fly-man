"""Bounded privileged-teacher baseline on the existing 500 development cases."""
import argparse,json,os,signal,time,traceback
from datetime import datetime
from pathlib import Path
import torch
from human_fly.common_teacher_review import TeacherReviewWorld,record_teacher_case
from human_fly.common_evaluation import CONDITIONS,clustered_summary
from human_fly.common_review_batch import digest,completed_case
from human_fly.sequence_bank import write_json
from human_fly.work_window import ZONE,accepts_new_batch

QUAL=Path('artifacts/verification/common-teacher-review-20261106')
MATRIX=Path('artifacts/verification/common-native-review-20261106/cases.json')
ROOT=Path('artifacts/review/common-teacher-20261106')

def main():
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=1200);a=p.parse_args()
    if not 180<=a.seconds<=1200:raise ValueError('Bound teacher review segment')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU-only teacher review')
    q=json.loads((QUAL/'report.json').read_text());assert q['passed'] and q['physical_decisions']==24
    for k in ('source_sha256','prior_source_sha256'):
        for path,h in q[k].items():assert digest(path)==h,path
    assert digest(MATRIX)==q['cases_sha256']
    pause=q['pause_sha256']
    for path,h in pause.items():assert digest(path)==h,'Pause/hold changed before baseline'
    identity=dict(version='common-privileged-teacher-review-v1',cases_sha256=digest(MATRIX),
                  qualification_sha256=digest(QUAL/'report.json'),pause_sha256=pause,privileged_teacher=True)
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'identity.json').exists():assert json.loads((ROOT/'identity.json').read_text())==identity
    else:
        if list(ROOT.iterdir()):raise ValueError('Cannot adopt unidentified baseline')
        write_json(ROOT/'identity.json',identity)
    if (ROOT/'failure.json').exists() or (ROOT/'report.json').exists():raise ValueError('No failed or completed baseline replay')
    cases=json.loads(MATRIX.read_text())['cases'];assert len(cases)==500
    rows=[];todo=[]
    for case in cases:
        folder=ROOT/'cases'/case['id']
        if folder.exists():rows.append(completed_case(folder,case,identity))
        else:todo.append(case)
    def interrupted(signum,_):raise InterruptedError(f'Teacher review signal{signum}')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    started=time.monotonic();world=None
    try:
        torch.set_num_threads(1);world=TeacherReviewWorld()
        for case in todo:
            if time.monotonic()-started>=a.seconds-90 or not accepts_new_batch(datetime.now(ZONE)):break
            for path,h in pause.items():assert digest(path)==h,'Pause changed'
            folder=ROOT/'cases'/case['id'];result=record_teacher_case(world,case,folder)
            write_json(folder/'identity.json',identity);rows.append(result)
            write_json(ROOT/'progress.json',dict(completed_cases=len(rows),target_cases=500,last_case=case['id'],elapsed_seconds=time.monotonic()-started))
        summary=dict(complete=len(rows)==500,completed_cases=len(rows),target_cases=500,
          privileged_teacher=True,identity=identity,all_teacher_calls=sum(r['teacher_calls'] for r in rows),
          physical_decisions=sum(r['decisions'] for r in rows),optimizer_updates=0,fitting_rows=0,
          teacher_chart_cases=sum(r['teacher_chart_error'] is not None for r in rows),
          numerical_invalid_cases=sum(r['invalid'] is not None and r['invalid']['reason']=='native_numerical_guard' for r in rows),
          elapsed_seconds=time.monotonic()-started)
        if summary['complete']:
            summary['conditions']={c:clustered_summary([r for r in rows if r['case']['condition']==c]) for c in CONDITIONS}
            write_json(ROOT/'report.json',summary)
        else:summary['reason']='ordinary-deadline'
        write_json(ROOT/'segments'/(datetime.now(ZONE).strftime('%Y%m%dT%H%M%S%f')+'.json'),summary)
        print(json.dumps(summary),flush=True)
    except BaseException as exc:
        write_json(ROOT/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),completed_cases=len(rows)));raise
    finally:
        if world is not None:world.close()
if __name__=='__main__':main()
