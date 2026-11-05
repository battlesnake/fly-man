"""CPU-only conversion and conservative small-batch allocation check."""
import json
from pathlib import Path
import shutil
from scripts.mjwarp_tools import load_warp, fixture, array_bytes, FIXTURE, sha, option_value, put_pinned_model

root=Path('artifacts/verification/mjwarp-cpu-preflight-v2-20261102')
root.mkdir(parents=True,exist_ok=False)
wp,mjw,versions=load_warp('cpu')
source,model,data,arrays=fixture()
wm, conversion=put_pinned_model(model,mjw,wp)
wd=mjw.put_data(model,data,nworld=1,**source['warp_capacities'])
model_bytes=array_bytes(wm,wp);data_bytes=array_bytes(wd,wp)
estimates={str(n):model_bytes+data_bytes*n for n in (1,4,16)}
assert max(estimates.values())<1_000_000_000,'Do not launch unbounded model/data allocations'
report={'passed':True,'versions':versions,'conversion_audit':conversion,'fixture_report_sha256':sha(FIXTURE/'report.json'),
    'model_sha256':source['model_sha256'],'fixture_sha256':source['fixture_sha256'],
    'model_array_bytes':model_bytes,'one_world_data_array_bytes':data_bytes,
    'conservative_array_bytes_by_world_count':estimates,'allocation_limit_bytes':1_000_000_000,
    'capacities':source['warp_capacities'],'cuda_devices':[],
    'effective_warp_options':{k:option_value(getattr(wm.opt,k),wp) for k in ('timestep','integrator','solver','iterations','tolerance')},
    'scope':'CPU conversion and array accounting only. GPU context, compiler, allocator overhead and throughput still require the guarded GPU probe.'}
(root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
for file in (__file__,'scripts/mjwarp_tools.py'):shutil.copy2(file,root/Path(file).name)
print(json.dumps(report),flush=True)
