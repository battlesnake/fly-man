"""Shared, isolated helpers for the declared physics feasibility experiment."""
import dataclasses
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

SCRATCH=Path('/home/mark/tmp/human-fly/mjwarp-20261102')
FIXTURE=Path('artifacts/verification/mjwarp-native-fixture-20261102')


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def load_warp(device):
    if device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
    else:
        from human_fly.runtime import GPU_UUID
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == GPU_UUID
        assert os.environ.get('HUMAN_FLY_DEVICE') == 'cuda:0'
        # Must be set at process startup, before glibc caches loader paths.
        assert os.environ.get('LD_LIBRARY_PATH','').split(':')[0] == '/usr/lib/wsl/lib'
    os.environ['CUDA_CACHE_PATH']=str(SCRATCH/'driver-cache')
    (SCRATCH/'driver-cache').mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(SCRATCH/'packages'))
    versions={name:importlib.metadata.version(name) for name in ('mujoco','mujoco-warp','warp-lang')}
    assert versions=={'mujoco':'3.17.0','mujoco-warp':'3.17.0','warp-lang':'1.18.0'}
    import warp as wp
    wp.config.kernel_cache_dir=str(SCRATCH/'kernel-cache')
    wp.init()
    if device=='cpu':assert not wp.get_cuda_devices()
    else:
        assert device=='cuda:0' and len(wp.get_cuda_devices())==1
        assert 'RTX 5080' in wp.get_device(device).name
        assert wp.get_device(device).uuid == GPU_UUID
        libraries={line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if '/libcuda.so' in line}
        # The small WSL shim also loads its versioned driver from /usr/lib/wsl/drivers/.
        assert '/usr/lib/wsl/lib/libcuda.so' in libraries
        assert all(p.startswith('/usr/lib/wsl/') and Path(p).name.startswith('libcuda.so') for p in libraries), libraries
    import mujoco_warp as mjw
    wp.set_device(device)
    return wp,mjw,versions


def fixture():
    import mujoco
    import numpy as np
    report=json.loads((FIXTURE/'report.json').read_text())
    assert report['native_replay_exact']
    for name in ('model','fixture'):assert sha(report[name])==report[name+'_sha256']
    model=mujoco.MjModel.from_binary_path(report['model'])
    arrays=dict(np.load(report['fixture']))
    data=mujoco.MjData(model)
    mujoco.mj_setState(model,data,arrays['initial_state'],report['state_spec'])
    # Populate derived arrays required by the conversion. Verify explicitly
    # that doing so leaves the first native physics transition unchanged.
    mujoco.mj_forward(model,data)
    data.ctrl[:]=arrays['ctrl'][0];data.xfrc_applied[:]=arrays['xfrc_applied'][0]
    mujoco.mj_step(model,data)
    for key in ('qpos','qvel','act'):np.testing.assert_array_equal(getattr(data,key),arrays[key][1])
    mujoco.mj_setState(model,data,arrays['initial_state'],report['state_spec'])
    mujoco.mj_forward(model,data)
    return report,model,data,arrays


def array_bytes(value,wp):
    if isinstance(value,wp.array):return value.capacity
    if dataclasses.is_dataclass(value):
        return sum(array_bytes(getattr(value,f.name),wp) for f in dataclasses.fields(value))
    return 0


def option_value(value,wp):
    return value.numpy().tolist() if isinstance(value,wp.array) else int(value) if isinstance(value,int) else value


def put_pinned_model(model, mjw, wp):
    """Undo the converter's deliberate tolerance relaxation for this comparison."""
    import numpy as np
    original = float(model.opt.tolerance)
    converted = mjw.put_model(model)
    automatic = converted.opt.tolerance.numpy().copy()
    converted.opt.tolerance.fill_(original)
    np.testing.assert_array_equal(converted.opt.tolerance.numpy(), np.asarray([original], dtype=np.float32))
    assert float(model.opt.tolerance) == original
    assert int(converted.opt.iterations) == int(model.opt.iterations)
    assert int(converted.opt.solver) == int(model.opt.solver)
    assert int(converted.opt.integrator) == int(model.opt.integrator)
    return converted, {'native_tolerance': original, 'automatic_warp_tolerance': automatic.tolist(),
        'restored_float32_tolerance': converted.opt.tolerance.numpy().tolist(),
        'reason': 'Preserve declared native solver setting rather than silently accept put_model 1e-6 floor.'}
