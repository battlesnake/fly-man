"""Strict selective NVIDIA process accounting for CPU-only owned scopes.

Unlike --query-compute-apps, PIDS includes graphics. Unknown formats fail closed.
GPU training continues to use its independent whole-device memory upper bound.
"""
import csv
import re
import subprocess


def inventory(text,allowed_uuid):
    rows=list(csv.reader(text.strip().splitlines()))
    if len(rows)!=1 or len(rows[0])!=2 or rows[0][0].strip()!=allowed_uuid:
        raise RuntimeError('Selective CPU accounting requires exactly the authorized GPU')
    bus=rows[0][1].strip().lower()
    if not re.fullmatch(r'[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]',bus):
        raise RuntimeError('Invalid GPU PCI identity')
    return bus


def process_memory(text,owned_pids,bus):
    lines=[line.strip() for line in text.splitlines() if line.strip()]
    if not lines or lines[0]!='==============NVSMI LOG==============':
        raise RuntimeError('Unrecognized selective process log')
    gpu=[];attached=None;seen_processes=False;explicit_none=False;current=None;rows=[]
    for line in lines[1:]:
        if re.fullmatch(r'GPU [a-fA-F0-9:.]+',line):
            gpu.append(line[4:].lower());continue
        if line=='Processes':line='Processes :'
        match=re.fullmatch(r'([^:]+?)\s*:\s*(.*)',line)
        if not match:raise RuntimeError('Malformed selective process row')
        key,value=match[1].strip(),match[2].strip()
        if key in ('Timestamp','Driver Version','CUDA Version'):
            if seen_processes:raise RuntimeError('Unexpected header within process data')
        elif key=='Attached GPUs':
            if attached is not None or value!='1':raise RuntimeError('Missing/extra GPU inventory')
            attached=1
        elif key=='Processes':
            if seen_processes or len(gpu)!=1 or gpu[0]!=bus or value not in ('','None'):
                raise RuntimeError('Unrecognized or mismatched GPU process section')
            seen_processes=True;explicit_none=value=='None'
        else:
            if not seen_processes or explicit_none:raise RuntimeError('Process fields outside an active process section')
            if key in ('GPU Instance ID','Compute Instance ID','GPU instance ID','Compute instance ID'):
                if value!='N/A' and not value.isdecimal():raise RuntimeError('Invalid instance field')
                continue
            if key=='Process ID':
                if not value.isdecimal() or int(value)<=0:raise RuntimeError('Invalid GPU process PID')
                if current is not None:rows.append(current)
                current={'pid':int(value)};continue
            if current is None or key not in ('Type','Name','Used GPU Memory') or key in current:
                raise RuntimeError('Unknown, duplicate or misplaced GPU process field')
            current[key]=value
    if current is not None:rows.append(current)
    if attached!=1 or gpu!=[bus] or not seen_processes or (not explicit_none and not rows):
        raise RuntimeError('Incomplete process accounting')
    allocations={}
    for row in rows:
        if not all(key in row for key in ('Type','Name','Used GPU Memory')):
            raise RuntimeError('Incomplete GPU process row')
        if not re.fullmatch(r'[CGMO](?:\+[CGMO])*',row['Type']):
            raise RuntimeError('Unrecognized GPU resource type')
        if row['pid'] in owned_pids:
            match=re.fullmatch(r'(\d+) MiB',row['Used GPU Memory'])
            if not match:raise RuntimeError('Unknown owned GPU memory')
            allocations[row['pid']]=max(allocations.get(row['pid'],0),int(match[1])*1024**2)
    return sum(allocations.values())


def read_selective_process_vram(cgroup,allowed_uuid):
    from human_fly.runtime import cgroup_pids
    def query(command):
        return subprocess.run(command,capture_output=True,text=True,check=True,timeout=3).stdout
    bus=inventory(query(['nvidia-smi','--query-gpu=uuid,pci.bus_id','--format=csv,noheader,nounits']),allowed_uuid)
    text=query(['nvidia-smi','-q','-d','PIDS','-i',allowed_uuid])
    return process_memory(text,cgroup_pids(cgroup),bus)
