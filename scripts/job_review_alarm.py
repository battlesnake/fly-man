"""Manifest-driven, bounded same-thread job review; never launches compute."""
import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import subprocess
import time

from human_fly.work_window import ZONE
from scripts.nightly_alarm import ROOT, CODEX, THREAD
from scripts.weighted_feedback_alarm import digest, process_matches


def checked_path(value):
    path = (ROOT/value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Job review paths must stay in the repository')
    return path


def reason(manifest, deadline):
    if digest(ROOT/'ops/work-paused.md') != manifest['pause_sha256']:
        return 'pause-marker-changed'
    if not process_matches(manifest['supervisor_pid'], manifest['start_ticks'], manifest['scope']):
        return 'owned-job-exited'
    if datetime.now(ZONE) >= deadline:
        return 'review-deadline'
    return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args();manifest=json.loads(checked_path(args.manifest).read_text())
    deadline=datetime.fromisoformat(manifest['deadline'])
    assert deadline.tzinfo and 0<(deadline-datetime.now(ZONE)).total_seconds()<=3600
    assert manifest['scope'].startswith('human-fly-')
    message=checked_path(manifest['message_file']).read_text()
    assert digest(checked_path(manifest['message_file']))==manifest['message_sha256']
    output=checked_path(manifest['result_file'])
    report=dict(process_matches=process_matches(manifest['supervisor_pid'],manifest['start_ticks'],manifest['scope']),
                pause_matches=digest(ROOT/'ops/work-paused.md')==manifest['pause_sha256'],
                reason=reason(manifest,deadline),deadline=deadline.isoformat(),scope=manifest['scope'])
    if args.dry_run:
        print(json.dumps(report));return
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if output.exists():return
        while report['reason'] is None:
            time.sleep(20);report['reason']=reason(manifest,deadline)
        report.update(time=datetime.now(ZONE).isoformat(),queued=False)
        if report['reason']!='pause-marker-changed':
            prompt=f"Scheduled job review ({report['time']}; {report['reason']}).\n\n"+message
            try:
                run=subprocess.run([CODEX,'queue','--resume','--thread',THREAD,'--message',prompt],cwd=ROOT,
                                   capture_output=True,text=True,timeout=60)
                report.update(returncode=run.returncode,stdout=run.stdout,stderr=run.stderr,queued=run.returncode==0)
            except subprocess.TimeoutExpired:
                report['error']='Queue timed out; delivery unknown; no automatic retry.'
        output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
