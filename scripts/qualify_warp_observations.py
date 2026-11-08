"""Actual GPU cache/feature parity on saved engineering states, no integration."""
import json
import os
from pathlib import Path
import signal
import time

from scripts.mjwarp_tools import load_warp, put_pinned_model, sha
from scripts.benchmark_mjwarp import AllocationBudget


def main():
    if os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED')!='0':raise RuntimeError('Night-only qualification')
    root=Path('artifacts/verification/warp-observation-parity-20261109');root.mkdir(exist_ok=False)
    report=dict(status='starting',physical_substeps=0,native_steps=0,inference_calls=0,
                optimizer_updates=0,teacher_queries=0,atol=2e-5,rtol=2e-5)
    started=time.monotonic()
    def save():
        report['elapsed_seconds']=time.monotonic()-started
        p=root/'report.tmp';p.write_text(json.dumps(report,indent=2)+'\n');p.replace(root/'report.json')
    def interrupted(signum,frame):raise InterruptedError(f'Signal {signum}')
    for signum in (signal.SIGINT,signal.SIGTERM):signal.signal(signum,interrupted)
    save()
    try:
        wp,mjw,versions=load_warp('cuda:0')
        import numpy as np
        import mujoco
        import torch
        from human_fly.cuda import configure_allocator
        from human_fly.free_mocap import physical_state, normalize
        from human_fly.free_balance_features import BalanceFeatures
        from human_fly.warp_observations import refreshed_warp_batch
        from human_fly.batched_mechanics import refreshed_warp_measurements
        torch.set_num_threads(1)
        report['torch_allocator']=configure_allocator(torch,500_000_000)
        device=wp.get_device('cuda:0');guard=AllocationBudget(device.get_allocator(),1_000_000_000)
        wp.set_device_allocator(device,guard);wp.set_mempool_release_threshold(device,0)
        body=Path('artifacts/verification/free-root-20261104/model.mjb')
        prep_root=Path('artifacts/verification/free-mocap-data-20261104')
        prep=json.loads((prep_root/'report.json').read_text());assert sha(body)==prep['model_sha256']
        assert sha(prep_root/'normalization.npz')==prep['artifacts']['normalization.npz']
        with np.load(prep_root/'normalization.npz') as saved:mean,var=saved['mean'].copy(),saved['var'].copy()
        model=mujoco.MjModel.from_binary_path(str(body));helper=BalanceFeatures(model)
        folder=Path('artifacts/verification/full-recurrent-mobility-20261107/native')
        states=[];commands=[];expected=[];mechanics=[];sources={}
        for name in ('split-a/final','continuous/final','continuous/initial','split-a/final'):
            packet=folder/name;meta=json.loads(packet.with_suffix('.json').read_text())
            assert sha(packet.with_suffix('.npz'))==meta['arrays_sha256']
            sources[str(packet)]=meta['arrays_sha256']
            data=mujoco.MjData(model)
            with np.load(packet.with_suffix('.npz')) as saved:
                mujoco.mj_setState(model,data,saved['integration_state'],mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_fwdPosition(model,data);mujoco.mj_fwdVelocity(model,data)
            cmd=np.asarray(meta['command'],dtype=np.float32);commands.append(cmd)
            expected.append(np.r_[normalize(physical_state(model,data,prep['key_body_ids']),mean,var),cmd])
            features=helper.sample(data);d=helper.data
            mechanics.append(dict(com=d.subtree_com[helper.root].copy(),com_velocity=d.subtree_linvel[helper.root].copy(),
                linear_momentum=helper.mass*d.subtree_linvel[helper.root].copy(),angular_momentum=d.subtree_angmom[helper.root].copy(),
                upright=features[-2],pelvis_height=features[-1]))
            states.append(data)
        wm,conversion=put_pinned_model(model,mjw,wp)
        wd=mjw.put_data(model,states[0],nworld=4,nconmax=128,njmax=512)
        for name in ('qpos','qvel','act','ctrl','qacc_warmstart','xfrc_applied','qfrc_applied','time'):
            getattr(wd,name).assign(np.asarray([getattr(d,name) for d in states],dtype=np.float32))
        wp.synchronize()
        snapshots={k:wp.to_torch(getattr(wd,k)).clone() for k in ('qpos','qvel','act','time')}
        command=torch.tensor(np.asarray(commands),device='cuda');mean_t=torch.tensor(mean,dtype=torch.float32,device='cuda');var_t=torch.tensor(var,dtype=torch.float32,device='cuda')
        torch.cuda.synchronize()
        report.update(status='refresh',versions=versions,source_sha256=sources,body_sha256=sha(body),conversion=conversion);save()
        actual=refreshed_warp_batch(wp,mjw,wm,wd,prep['key_body_ids'],helper.root,mean_t,var_t,command)
        measured=refreshed_warp_measurements(wp,mjw,wm,wd,pelvis=helper.root,upper=helper.upper,floor=helper.floor,mass=helper.mass)
        torch.cuda.synchronize()
        output=actual.cpu().numpy();target=np.asarray(expected)
        outputs={k:v.cpu().numpy() for k,v in measured.items()}
        targets={k:np.asarray([row[k] for row in mechanics]) for k in mechanics[0]}
        np.savez_compressed(root/'comparison.npz',observation=output,expected_observation=target,
            **{'measured_'+k:v for k,v in outputs.items()},**{'expected_'+k:v for k,v in targets.items()})
        report['observation_max_abs_error']=float(np.max(np.abs(output-target)))
        report['mechanics_max_abs_error']={k:float(np.max(np.abs(v-targets[k]))) for k,v in outputs.items()};save()
        np.testing.assert_allclose(output,target,atol=2e-5,rtol=2e-5)
        for k,v in outputs.items():np.testing.assert_allclose(v,targets[k],atol=2e-5,rtol=2e-5)
        assert torch.equal(actual[:,-15:],command)
        assert all(torch.equal(wp.to_torch(getattr(wd,k)),v) for k,v in snapshots.items())
        report.update(status='complete',passed=True,integration_state_unchanged=True,commands_exact=True,
            warp_peak_bytes=guard.peak,limitation='Saved-state GPU feature parity only, not physics trajectory equivalence or production collector admission.');save()
    except BaseException as error:
        report.update(status='failed',passed=False,error=repr(error));save()
        (root/'failure.json').write_text(json.dumps(report,indent=2)+'\n');raise


if __name__=='__main__':main()
