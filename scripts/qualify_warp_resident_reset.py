"""Four-world resident reset qualification; eight GPU substeps, no learner."""
import dataclasses
import json
import os
from pathlib import Path
import signal
import time

from scripts.mjwarp_tools import load_warp, put_pinned_model, sha
from scripts.benchmark_mjwarp import AllocationBudget


def main():
    root=Path('artifacts/verification/warp-resident-reset-20261109/gpu')
    if os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED')!='0':
        raise RuntimeError('Night-only engineering path')
    qualification=json.loads(Path('artifacts/verification/warp-resident-reset-20261109/report.json').read_text())
    assert qualification['passed']
    for p,h in qualification['source_sha256'].items():assert sha(p)==h
    root.mkdir(exist_ok=False)
    started=time.monotonic()
    report=dict(status='starting',physical_substeps=0,attempted_physical_substeps=0,
        native_decisions=0,teacher_queries=0,optimizer_updates=0,inference_calls=0)
    def save():
        report['elapsed_seconds']=time.monotonic()-started
        path=root/'report.tmp';path.write_text(json.dumps(report,indent=2)+'\n');path.replace(root/'report.json')
    def interrupted(signum,frame):raise InterruptedError(f'Signal {signum}; preserve partial reset')
    for s in (signal.SIGINT,signal.SIGTERM):signal.signal(s,interrupted)
    save()
    try:
        wp,mjw,versions=load_warp('cuda:0')
        import mujoco
        import numpy as np
        import torch
        from human_fly.cuda import configure_allocator
        from human_fly.warp_batch import world_arrays
        from human_fly.warp_resident_reset import ResidentResetBank
        torch.set_num_threads(1)
        report['torch_allocator']=configure_allocator(torch,500_000_000)
        device=wp.get_device('cuda:0');guard=AllocationBudget(device.get_allocator(),1_000_000_000)
        wp.set_device_allocator(device,guard);wp.set_mempool_release_threshold(device,0)
        body=Path('artifacts/verification/free-root-20261104/model.mjb')
        source=Path('artifacts/verification/full-recurrent-mobility-20261107/native/continuous/initial')
        metadata=json.loads(source.with_suffix('.json').read_text())
        prep=json.loads(Path('artifacts/verification/free-mocap-data-20261104/report.json').read_text())
        assert sha(body)==prep['model_sha256'] and sha(source.with_suffix('.npz'))==metadata['arrays_sha256']
        model=mujoco.MjModel.from_binary_path(str(body));data=mujoco.MjData(model)
        assert (model.nq,model.nv,model.nu)==(86,85,700)
        with np.load(source.with_suffix('.npz')) as saved:
            mujoco.mj_setState(model,data,saved['integration_state'],mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(model,data)  # Cache refresh only, not native integration.
        wm,conversion=put_pinned_model(model,mjw,wp)
        wd=mjw.put_data(model,data,nworld=4,nconmax=128,njmax=512)
        wp.synchronize()
        q=wp.to_torch(wd.qpos);q[:,0]+=torch.arange(4,device=q.device)*.02
        torch.cuda.synchronize()
        mjw.fwd_position(wm,wd);mjw.fwd_velocity(wm,wd);wp.synchronize()
        fields={k:wp.to_torch(a) for k,a in world_arrays(wd,wp)}
        templates={k:t[:2].clone() for k,t in fields.items()}
        torch.cuda.synchronize()
        bank=ResidentResetBank(wp,mjw,wm,wd,templates,max_temporary_bytes=128_000_000)
        report.update(status='first_step',versions=versions,body_sha256=sha(body),source_sha256=metadata['arrays_sha256'],conversion=conversion,world_fields=len(fields))
        report['attempted_physical_substeps']+=4;save()
        mjw.step(wm,wd);wp.synchronize();report['physical_substeps']+=4;save()
        if bool(wp.to_torch(wd.overflow).any()):raise RuntimeError('Capacity overflow')
        before={k:t.clone() for k,t in fields.items()}
        payload={f.name:wp.to_torch(getattr(wd.contact,f.name)) for f in dataclasses.fields(wd.contact)
                 if isinstance(getattr(wd.contact,f.name),wp.array)}
        saved_payload={k:t.clone() for k,t in payload.items()}
        count=int(wp.to_torch(wd.nacon)[0]);owners=payload['worldid']
        untouched=(torch.arange(len(owners),device=owners.device)<count)&((owners==1)|(owners==3))
        if not bool(untouched.any()):raise RuntimeError('Fixture has no untouched-world contacts to check')
        report.update(status='reset',contacts_before=count,untouched_contacts=int(untouched.sum()));save()
        world=torch.tensor([0,2],device=q.device);choice=torch.tensor([1,0],device=q.device)
        report['reset']=bank.reset(world,choice)
        for k,t in fields.items():
            assert torch.equal(t[world],templates[k][choice]),'Restored field differs: '+k
            assert torch.equal(t[[1,3]],before[k][[1,3]]),'Untouched world differs: '+k
        # Verify every shared contact payload array at unaffected occupied slots.
        checked=[]
        for k,t in payload.items():
            if t.shape and t.shape[0]==len(owners):
                assert torch.equal(t[untouched],saved_payload[k][untouched]),'Untouched contact differs: '+k
                checked.append(k)
        expected_owners=saved_payload['worldid'].clone()
        removed=(torch.arange(len(owners),device=owners.device)<count)&((expected_owners==0)|(expected_owners==2))
        expected_owners[removed]=-1
        assert torch.equal(owners,expected_owners) and int(wp.to_torch(wd.nacon)[0])==count
        expected_time=wp.to_torch(wd.time).clone()+.002
        report.update(status='rebuild_step',all_world_fields_exact=True,untouched_contact_fields=checked)
        report['attempted_physical_substeps']+=4;save()
        mjw.step(wm,wd);wp.synchronize();report['physical_substeps']+=4
        assert not bool(wp.to_torch(wd.overflow).any())
        assert torch.allclose(wp.to_torch(wd.time),expected_time,rtol=0,atol=1e-6)
        for name in ('qpos','qvel','act'):assert bool(torch.isfinite(wp.to_torch(getattr(wd,name))).all())
        current_count=int(wp.to_torch(wd.nacon)[0]);current_owners=wp.to_torch(wd.contact.worldid)[:current_count]
        assert bool(((current_owners>=0)&(current_owners<4)).all())
        report.update(status='complete',passed=True,contacts_after_rebuild=current_count,
                      warp_peak_bytes=guard.peak,limitation='One-step reset isolation only; no sustained rollout, full-physics telemetry scaling or learner admission.')
        save()
    except BaseException as error:
        report.update(status='failed',passed=False,error=repr(error));save()
        (root/'failure.json').write_text(json.dumps(report,indent=2)+'\n');raise


if __name__=='__main__':main()
