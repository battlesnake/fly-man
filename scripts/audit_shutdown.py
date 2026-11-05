"""Read-only end-of-batch audit; never signal unrelated or project processes."""
from datetime import datetime
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

from human_fly.runtime import ROOT, ZONE


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date',required=True,help='Runtime-log date prefix, YYYYMMDD')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--media',action='append',help='Artifact directory with a completed browser-check.json; may be repeated.')
    args=parser.parse_args()
    assert len(args.date)==8 and args.date.isdigit()
    if args.output.exists():raise FileExistsError(args.output)
    def sha(path):
        with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
    selected=json.loads((ROOT/'configs/retained-controller.json').read_text())
    assert sha(selected['checkpoint'])==selected['checkpoint_sha256']
    assert sha(selected['behavior_anchor']['path'])==selected['behavior_anchor']['sha256']
    with (ROOT/'artifacts/runtime/compute.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ancestors=set();pid=os.getpid()
    while pid>0 and pid not in ancestors:
        ancestors.add(pid)
        try:pid=int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[1])
        except (OSError,ValueError,IndexError):break
    workers=[]
    for directory in Path('/proc').glob('[0-9]*'):
        pid=int(directory.name)
        if pid in ancestors:continue
        try:
            argv=[x.decode(errors='replace') for x in (directory/'cmdline').read_bytes().split(b'\0') if x]
            cwd=(directory/'cwd').resolve()
        except (OSError,RuntimeError):continue
        if not argv:continue
        executable=Path(argv[0]).name
        python_worker=(executable.startswith('python') and
            (argv[0].startswith(str(ROOT/'.venv/')) or argv[0].startswith('/home/mark/tmp/human-fly/venv-cuda/')
             or any(x.startswith(('human_fly.','scripts.')) for x in argv[1:])))
        node_worker=executable=='node' and len(argv)>1 and argv[1].startswith('scripts/')
        chrome_worker=executable.startswith('chrome') and any(
            x.startswith('--user-data-dir=/home/mark/tmp/human-fly/tmp/') for x in argv[1:])
        if (cwd==ROOT and (python_worker or node_worker or executable=='ffmpeg')) or chrome_worker:
            workers.append({'pid':pid,'argv':argv})
    assert not workers,workers
    def command(argv):return subprocess.run(argv,capture_output=True,text=True,check=True,timeout=20).stdout.strip()
    listing=json.loads(command(['aira','confine','--list','--owner','human-fly','--json']))
    owned=[r for r in listing['data']['scopes'] if r.get('owner')=='human-fly'];assert not owned,owned
    compute=command(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'])
    hardware=command(['nvidia-smi','--query-gpu=timestamp,uuid,memory.used,utilization.gpu','--format=csv,noheader'])
    runtime=[]
    for file in sorted((ROOT/'artifacts/runtime').glob(args.date+'T*.jsonl')):
        rows=[json.loads(line) for line in file.read_text().splitlines()]
        assert rows[-1]['event']=='finish',(file,rows[-1])
        runtime.append({'path':str(file.relative_to(ROOT)),**rows[-1]})
    media={}
    for name in (args.media or ['three-viewer-learning-20261101','learning-review-20261101',
                 'three-viewer-exploration-20261101','exploration-review-20261101']):
        file=ROOT/'artifacts'/name/'browser-check.json';check=json.loads(file.read_text())
        assert check['passed'];media[name]={'browser_passed':True,'check_sha256':sha(file)}
    report={'time':datetime.now(ZONE).isoformat(),'retained_checkpoint':selected['checkpoint'],
        'retained_sha256_verified':selected['checkpoint_sha256'],
        'behavior_anchor_sha256_verified':selected['behavior_anchor']['sha256'],
        'rejected_new_branches':[p for p in selected['rejected_branches'] if args.date in p],
        'runtime_records':runtime,'all_runtime_supervisors_finished':True,'owned_scopes':owned,
        'matching_project_workers':workers,'compute_lock_available':True,
        'global_gpu_compute_process_count':len(compute.splitlines()) if compute else 0,
        'gpu_final_telemetry':hardware,'media':media,
        'scope':'Read-only shutdown evidence. Failed/interrupted runtime records are preserved with their actual finish reasons. No process was signalled.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('time','all_runtime_supervisors_finished','owned_scopes',
        'matching_project_workers','compute_lock_available','global_gpu_compute_process_count','gpu_final_telemetry')},indent=2))


if __name__=='__main__':main()
