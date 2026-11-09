"""Localize saved-state tendon precision differences without integrating physics.

Native tendon evaluation with GPU-derived geometry is a diagnostic hybrid, never
a training state or a substitute for the native reference.
"""
import json
import os
from pathlib import Path
import signal
import time

from scripts.mjwarp_tools import load_warp, put_pinned_model, sha
from scripts.benchmark_mjwarp import AllocationBudget


def main():
    if os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED') != '0':
        raise RuntimeError('Night-only diagnostic')
    root = Path('artifacts/verification/warp-tendon-attribution-20261109')
    root.mkdir(exist_ok=False)
    started = time.monotonic()
    report = dict(status='starting',physical_substeps=0,inference_calls=0,
                  optimizer_updates=0,qualification_passed=False)
    def save():
        report['elapsed_seconds'] = time.monotonic()-started
        tmp = root/'report.tmp'
        tmp.write_text(json.dumps(report,indent=2)+'\n')
        tmp.replace(root/'report.json')
    def interrupted(signum,frame):
        raise InterruptedError(f'Signal {signum}')
    for s in (signal.SIGINT,signal.SIGTERM):
        signal.signal(s,interrupted)
    save()
    try:
        wp,mjw,versions = load_warp('cuda:0')
        import mujoco
        import numpy as np
        import torch
        from human_fly.cuda import configure_allocator
        torch.set_num_threads(1)
        report['torch_allocator'] = configure_allocator(torch,500_000_000)
        device = wp.get_device('cuda:0')
        guard = AllocationBudget(device.get_allocator(),1_000_000_000)
        wp.set_device_allocator(device,guard)
        wp.set_mempool_release_threshold(device,0)
        body = Path('artifacts/verification/free-root-20261104/model.mjb')
        prep = json.loads(Path('artifacts/verification/free-mocap-data-20261104/report.json').read_text())
        assert sha(body) == prep['model_sha256']
        model = mujoco.MjModel.from_binary_path(str(body))
        folder = Path('artifacts/verification/full-recurrent-mobility-20261107/native')
        fields = ('qpos','qvel','act','ctrl','qacc_warmstart','xfrc_applied','qfrc_applied','time')
        states, sources = [], {}
        for name in ('split-a/final','continuous/final','continuous/initial'):
            packet = folder/name
            meta = json.loads(packet.with_suffix('.json').read_text())
            assert sha(packet.with_suffix('.npz')) == meta['arrays_sha256']
            sources[str(packet)] = meta['arrays_sha256']
            data = mujoco.MjData(model)
            with np.load(packet.with_suffix('.npz')) as z:
                mujoco.mj_setState(model,data,z['integration_state'],mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_fwdPosition(model,data)
            states.append(data)
        wm,conversion = put_pinned_model(model,mjw,wp)
        wd = mjw.put_data(model,states[0],nworld=3,nconmax=128,njmax=512)
        for name in fields:
            getattr(wd,name).assign(np.asarray([getattr(d,name) for d in states],dtype=np.float32))
        wp.synchronize()
        before = {k:getattr(wd,k).numpy().copy() for k in fields}
        mjw.fwd_position(wm,wd)
        wp.synchronize()
        geometry = {k:getattr(wd,k).numpy().copy() for k in
                    ('site_xpos','geom_xpos','geom_xmat','ten_length','actuator_length')}
        assert all(np.array_equal(getattr(wd,k).numpy(),v) for k,v in before.items())
        arrays = {**{'gpu_'+k:v for k,v in geometry.items()},
                  'native_length':np.asarray([d.actuator_length.copy() for d in states]),
                  'native_tendon':np.asarray([d.ten_length.copy() for d in states])}
        # Isolate the length path: mj_tendon consumes site/geom positions, radii,
        # wrap descriptors and qpos; mj_transmission applies the actuator gear.
        radius_model = mujoco.MjModel.from_binary_path(str(body))
        radius_model.geom_size[:] = model.geom_size.astype(np.float32)
        radius_model.wrap_prm[:] = model.wrap_prm.astype(np.float32)
        radius_model.actuator_gear[:] = model.actuator_gear.astype(np.float32)
        for mode,m in (('gpu_geometry',model),('gpu_geometry_and_parameters',radius_model)):
            lengths = []
            for i,source in enumerate(states):
                d = mujoco.MjData(m)
                for k in fields:
                    if k == 'time':d.time = float(np.float32(source.time))
                    else:getattr(d,k)[:] = getattr(source,k).astype(np.float32)
                mujoco.mj_fwdPosition(m,d)
                for k in ('site_xpos','geom_xpos','geom_xmat'):
                    getattr(d,k)[:] = geometry[k][i].reshape(getattr(d,k).shape)
                mujoco.mj_tendon(m,d)
                mujoco.mj_transmission(m,d)
                lengths.append(d.actuator_length.copy())
            arrays[mode+'_length'] = np.asarray(lengths)
        def stats(a):
            return dict(max_abs=float(np.abs(a).max()),rms=float(np.sqrt(np.mean(a*a))))
        gpu = geometry['actuator_length']
        native = arrays['native_length']
        residual = gpu-arrays['gpu_geometry_and_parameters_length']
        worst = np.unravel_index(np.argsort(np.abs(gpu-native),axis=None)[-20:][::-1],gpu.shape)
        details = []
        for world,act in zip(*worst):
            tendon = int(model.actuator_trnid[act,0])
            adr,num = int(model.tendon_adr[tendon]),int(model.tendon_num[tendon])
            details.append(dict(world=int(world),actuator=int(act),name=model.actuator(int(act)).name,
                tendon=tendon,wrap_types=model.wrap_type[adr:adr+num].tolist(),
                native=float(native[world,act]),gpu=float(gpu[world,act]),
                hybrid=float(arrays['gpu_geometry_and_parameters_length'][world,act]),
                residual=float(residual[world,act])))
        np.savez_compressed(root/'arrays.npz',**arrays)
        report.update(status='complete',analysis_complete=True,versions=versions,
            source_sha256=sources,body_sha256=sha(body),conversion=conversion,
            integration_state_unchanged=True,original_error=stats(gpu-native),
            geometry_effect=stats(arrays['gpu_geometry_length']-native),
            residual_after_gpu_geometry=stats(gpu-arrays['gpu_geometry_length']),
            residual_after_gpu_geometry_and_parameters=stats(residual),worst=details,
            warp_peak_bytes=guard.peak,
            limitation='Diagnostic cache substitutions only. Original parity failure remains failed; no production admission or physics trajectory claim.')
        save()
    except BaseException as error:
        report.update(status='failed',error=repr(error));save()
        (root/'failure.json').write_text(json.dumps(report,indent=2)+'\n')
        raise


if __name__ == '__main__':
    main()
