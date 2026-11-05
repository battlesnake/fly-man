"""Live CPU-only selective accounting and actual timeout/watcher checks under AIRA."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from human_fly.runtime import ROOT,SCRATCH,GPU_UUID,own_cgroup,read_vram,run
from human_fly.process_telemetry import read_selective_process_vram
from scripts.prefix_review_alarm import runtime_outcome


def main():
    root=ROOT/'artifacts/verification/selective-runtime-20261104';root.mkdir(parents=True,exist_ok=False)
    for name in ('human_fly/runtime.py','human_fly/process_telemetry.py','scripts/prefix_review_alarm.py','scripts/check_selective_runtime.py','ops/coordinate-supervision-repair-20261104.md'):
        shutil.copy2(ROOT/name,root/Path(name).name)
    try:
        env=dict(os.environ,TMPDIR=str(SCRATCH),HUMAN_FLY_DEVICE='cpu',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with (root/'tests.log').open('x') as log:subprocess.run([str(ROOT/'.venv/bin/python'),'-B','-m','unittest','discover','-s','tests','-v'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        cgroup=own_cgroup();samples=[]
        for i in range(16):
            started=time.monotonic();used=read_selective_process_vram(cgroup,GPU_UUID)
            assert used==0;samples.append({'used_bytes':used,'seconds':time.monotonic()-started})
        assert read_vram(cgroup)==0
        before=set((ROOT/'artifacts/runtime').glob('*.jsonl'));marker=root/'child.pid'
        code="import subprocess,sys,time;from pathlib import Path;p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']);Path("+repr(str(marker))+").write_text(str(p.pid));time.sleep(30)"
        result=run(argparse.Namespace(seconds=1,gpu=False,verify_cpu=False,verify_cpu_selective=True,command=[sys.executable,'-c',code]))
        assert result==124
        child=int(marker.read_text());stat=Path(f'/proc/{child}/stat')
        assert not stat.exists() or stat.read_text().rsplit(')',1)[1].split()[0]=='Z'
        logs=set((ROOT/'artifacts/runtime').glob('*.jsonl'))-before;assert len(logs)==1
        path=logs.pop();assert runtime_outcome(path)=='training-supervision-ended'
        events=[json.loads(s) for s in path.read_text().splitlines()];assert events[-1]['reason']=='timeout'
        report={'passed':True,'samples':samples,'legacy_xml_agrees_zero':True,'actual_parent_child_timeout_cleanup':True,
            'actual_runtime_alarm_exit_detected':True,'runtime_record':str(path.relative_to(ROOT)),
            'scope':'CPU infrastructure qualification; CUDA-allocation probe still required before fresh learning.'}
        (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    except BaseException as e:
        (root/'failure.json').write_text(json.dumps({'error':repr(e)},indent=2)+'\n');raise


if __name__=='__main__':main()
