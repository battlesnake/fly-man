"""Four-world resident collector integration, fixed controls and no learning."""
import json
import os
from pathlib import Path
import signal
import time

from scripts.mjwarp_tools import load_warp,put_pinned_model,sha
from scripts.benchmark_mjwarp import AllocationBudget


def main():
    if os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED') != '0':
        raise RuntimeError('Night-only engineering')
    for folder in ('artifacts/verification/warp-feature-precision-20261109',
                   'artifacts/verification/warp-task-backend-20261109'):
        receipt=json.loads((Path(folder)/'verified.json').read_text())
        assert receipt['passed']
        for name,digest in receipt['source_sha256'].items():assert sha(name)==digest
    reset_receipt=json.loads(Path('artifacts/verification/warp-resident-reset-20261109/gpu/verified.json').read_text())
    assert reset_receipt['passed']
    for name,digest in reset_receipt['input_sha256'].items():assert sha(name)==digest
    reset_declaration=json.loads(Path('artifacts/runtime/warp-resident-reset-20261109/declaration.json').read_text())
    for name,digest in reset_declaration['source_sha256'].items():assert sha(name)==digest
    root=Path('artifacts/verification/warp-task-backend-20261109/gpu')
    root.mkdir(exist_ok=False)
    started=time.monotonic();backend=None
    report=dict(status='starting',physical_substeps=0,attempted_physical_substeps=0,
                native_steps=0,learned_inference_calls=0,optimizer_updates=0,teacher_queries=0)
    def save():
        if backend is not None:
            report.update(physical_substeps=backend.completed_substeps,
                          attempted_physical_substeps=backend.attempted_substeps)
        report['elapsed_seconds']=time.monotonic()-started
        tmp=root/'report.tmp';tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(root/'report.json')
    def interrupted(signum,frame):raise InterruptedError(f'Signal {signum}')
    for s in (signal.SIGINT,signal.SIGTERM):signal.signal(s,interrupted)
    save()
    try:
        wp,mjw,versions=load_warp('cuda:0')
        import mujoco
        import numpy as np
        import torch
        from human_fly.cuda import configure_allocator
        from human_fly.free_balance_features import BalanceFeatures
        from human_fly.warp_batch import world_arrays
        from human_fly.warp_resident_reset import ResidentResetBank
        from human_fly.warp_task_backend import WarpTaskBackend
        from human_fly.batched_collector import Frontier,PolicyOutput,collect
        torch.set_num_threads(1)
        report['torch_allocator']=configure_allocator(torch,500_000_000)
        device=wp.get_device('cuda:0');guard=AllocationBudget(device.get_allocator(),1_000_000_000)
        wp.set_device_allocator(device,guard);wp.set_mempool_release_threshold(device,0)
        body=Path('artifacts/verification/free-root-20261104/model.mjb')
        prep_root=Path('artifacts/verification/free-mocap-data-20261104')
        prep=json.loads((prep_root/'report.json').read_text())
        assert sha(body)==prep['model_sha256']
        assert sha(prep_root/'normalization.npz')==prep['artifacts']['normalization.npz']
        with np.load(prep_root/'normalization.npz') as z:mean,var=z['mean'].copy(),z['var'].copy()
        model=mujoco.MjModel.from_binary_path(str(body));data=mujoco.MjData(model)
        helper=BalanceFeatures(model)
        source=Path('artifacts/verification/full-recurrent-mobility-20261107/native/continuous/initial')
        meta=json.loads(source.with_suffix('.json').read_text())
        assert sha(source.with_suffix('.npz'))==meta['arrays_sha256']
        with np.load(source.with_suffix('.npz')) as z:
            mujoco.mj_setState(model,data,z['integration_state'],mujoco.mjtState.mjSTATE_INTEGRATION)
        data.xfrc_applied[:]=0;data.qfrc_applied[:]=0
        mujoco.mj_fwdPosition(model,data);mujoco.mj_fwdVelocity(model,data)
        wm,conversion=put_pinned_model(model,mjw,wp)
        wd=mjw.put_data(model,data,nworld=4,nconmax=128,njmax=512)
        wp.synchronize()
        templates={k:wp.to_torch(a)[:1].clone() for k,a in world_arrays(wd,wp)}
        torch.cuda.synchronize()
        bank=ResidentResetBank(wp,mjw,wm,wd,templates,max_temporary_bytes=128_000_000)
        commands=torch.zeros((4,15),device='cuda');commands[:,0]=1;commands[:,12]=.5
        backend=WarpTaskBackend(wp,mjw,wm,wd,bank,key_ids=prep['key_body_ids'],pelvis=helper.root,
            upper=helper.upper,floor=helper.floor,mass=helper.mass,
            fall_geoms=[model.geom(k).id for k in ('r_pelvis','l_pelvis','sacrum','skull')],
            mean=torch.tensor(mean,device='cuda',dtype=torch.float32),
            variance=torch.tensor(var,device='cuda',dtype=torch.float32),commands=commands,
            horizons=torch.tensor([1,2,3,4],device='cuda'),choose_templates=lambda i:torch.zeros_like(i))
        original_reset=backend.reset;resets=[];pre_reset_values=[]
        def checked_reset(indices):
            before={k:wp.to_torch(getattr(wd,k)).clone() for k in ('qpos','qvel','act','time')}
            untouched=torch.ones(4,device='cuda',dtype=torch.bool);untouched[indices]=False
            pre_reset_values.append((indices.clone(),backend.observation[:,0].clone()))
            result=original_reset(indices)
            for k,v in before.items():
                assert torch.equal(wp.to_torch(getattr(wd,k))[untouched],v[untouched]),k
                assert torch.equal(wp.to_torch(getattr(wd,k))[indices],templates[k][torch.zeros_like(indices)]),k
            resets.append(indices.tolist())
            return result
        backend.reset=checked_reset
        frontier=Frontier(backend.observation,backend.ticks.clone(),torch.zeros(4,device='cuda',dtype=torch.int64))
        def fixed_controls(obs,memory):
            return PolicyOutput(torch.full((4,700),.1,device='cuda'),torch.zeros(4,device='cuda'),obs[:,0])
        report.update(status='collecting',versions=versions,conversion=conversion,body_sha256=sha(body),
                      source_sha256=meta['arrays_sha256']);save();collect_start=time.monotonic()
        rollout=collect(frontier,steps=3,action_size=700,max_retained_bytes=5_000_000,
                        policy=fixed_controls,value_fn=lambda obs:obs[:,0],backend=backend)
        torch.cuda.synchronize();report['collector_seconds']=time.monotonic()-collect_start
        assert backend.completed_substeps==120
        assert not rollout.data['terminated'].any(), 'Unexpected engineering fall'
        assert rollout.data['truncated'].tolist()==[[True,False,False,False],[True,True,False,False],[True,False,True,False]]
        assert resets==[[0],[0,1],[0,2]]
        assert rollout.frontier.ticks.tolist()==[0,1,0,3]
        assert rollout.frontier.episode_ids.tolist()==[3,1,1,0]
        for t,(indices,value) in enumerate(pre_reset_values):
            assert torch.equal(rollout.data['next_value'][t],value)
        assert all(torch.isfinite(x).all() for x in rollout.data.values() if x.is_floating_point())
        np.savez_compressed(root/'rollout.npz',**{k:v.cpu().numpy() for k,v in rollout.data.items()},
            final_observation=rollout.frontier.observation.cpu().numpy(),final_qpos=wd.qpos.numpy())
        report.update(status='complete',passed=True,resets=resets,retained_bytes=rollout.retained_bytes,
            warp_peak_bytes=guard.peak,constant_control_callbacks=3,final_ticks=rollout.frontier.ticks.tolist(),
            limitation='Small calm resident collector engineering only. No learned policy, PPO, perturbations, imitation reward, long-run telemetry, disk resume or daytime admission.')
        save()
    except BaseException as error:
        report.update(status='failed',passed=False,error=repr(error));save()
        (root/'failure.json').write_text(json.dumps(report,indent=2)+'\n');raise


if __name__=='__main__':main()
