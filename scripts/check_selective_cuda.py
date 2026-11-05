"""Tiny live allocation proof for selective CPU accounting; no controller work."""
import gc
import json
import os
import re
from pathlib import Path
import subprocess
import time
import torch
from human_fly.runtime import ROOT,GPU_UUID,own_cgroup,read_vram,cgroup_pids,project_vram
from human_fly.process_telemetry import read_selective_process_vram,inventory,process_memory
from human_fly.cuda import configure_allocator


def main():
    root=ROOT/'artifacts/verification/selective-cuda-20261104';root.mkdir(parents=True,exist_ok=False)
    try:
        assert os.environ['HUMAN_FLY_DEVICE']=='cuda:0'
        limits=configure_allocator(torch);torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(128*1024**2/torch.cuda.get_device_properties(0).total_memory,0)
        value=torch.empty(16*1024**2,dtype=torch.uint8,device='cuda:0');value.fill_(1);torch.cuda.synchronize()
        group=own_cgroup();assert os.getpid() in cgroup_pids(group)
        text=subprocess.run(['nvidia-smi','-q','-d','PIDS','-i',GPU_UUID],capture_output=True,text=True,check=True,timeout=3).stdout
        sanitized=re.sub(r'(?m)^(\s*Name\s*:).*$',r'\1 [omitted]',text)
        (root/'process-format.txt').write_text(sanitized)
        def observed(query):
            try:
                used=query()
            except RuntimeError as error:
                assert str(error).startswith(('Unknown owned GPU memory','Unknown GPU memory for project processes:')),repr(error)
                return {'owned_memory_unavailable_refused':True,'used_bytes':None}
            assert used>=16*1024**2
            return {'owned_memory_unavailable_refused':False,'used_bytes':used}
        samples=[]
        for i in range(8):
            start=time.monotonic();selected=observed(lambda:read_selective_process_vram(group,GPU_UUID));seconds=time.monotonic()-start
            broad=observed(lambda:read_vram(group))
            assert selected['owned_memory_unavailable_refused']==broad['owned_memory_unavailable_refused']
            samples.append({'selective':selected,'xml':broad,'selective_query_seconds':seconds})
        raw=subprocess.run(['nvidia-smi','-q','-d','PIDS','-i',GPU_UUID],capture_output=True,text=True,check=True,timeout=3).stdout
        bus=inventory(subprocess.run(['nvidia-smi','--query-gpu=uuid,pci.bus_id','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=3).stdout,GPU_UUID)
        own=observed(lambda:process_memory(raw,{os.getpid()},bus))
        report={'passed':True,'samples':samples,'own_pid':os.getpid(),'own_process_detected':True,'own_accounting':own,
            'allocated_tensor_bytes':value.numel(),'framework_peak_reserved_bytes':torch.cuda.max_memory_reserved(),
            'framework_limit_bytes':128*1024**2,'scope':'Small CUDA telemetry probe only. WDDM unknown owned memory refuses CPU execution, never counts as zero. No policy or optimization.'}
        del value;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
        report['tensor_released_allocated_bytes']=torch.cuda.memory_allocated();assert report['tensor_released_allocated_bytes']==0
        (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    except BaseException as e:
        (root/'failure.json').write_text(json.dumps({'error':repr(e)},indent=2)+'\n');raise


if __name__=='__main__':main()
