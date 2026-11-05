"""Recorded teacher excitation in the free-root body; no learned-controller claim."""
from datetime import datetime
import json
from pathlib import Path
import time
from types import SimpleNamespace

import mujoco
import numpy as np

from human_fly.disturbances import FallMonitor
from human_fly.free_root import transfer
from human_fly.free_mocap import BODY, PREPARED
from human_fly.mocap_learning import MODEL, PREP
from human_fly.retarget import LANDMARKS
from human_fly.runtime import ZONE
from human_fly.stage0 import sha256

ROOT = Path('artifacts/verification/free-teacher-continuation-20261104')


def refresh(model, data):
    mujoco.mj_fwdPosition(model, data)
    mujoco.mj_fwdVelocity(model, data)


def snapshot(model, data):
    state = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    return state


def main():
    started = time.monotonic()
    qualification = json.loads((BODY.parent/'report.json').read_text())
    assert qualification['passed'] and sha256(MODEL) == qualification['source_sha256']
    assert sha256(BODY) == qualification['model_mjb_sha256']
    for name, digest in qualification['code_sha256'].items():
        assert sha256(Path(name)) == digest, name
    prepared = json.loads((PREPARED/'report.json').read_text())
    assert prepared['passed'] and sha256(PREP/'report.json') == prepared['old_teacher_report_sha256']
    sources = {x['seed']:x for x in json.loads((PREP/'report.json').read_text())['splits']['train']['sources']}
    for seed in (10, 11, 12, 13):
        assert sha256(Path(sources[seed]['path'])) == sources[seed]['sha256']
    old = mujoco.MjModel.from_xml_path(str(MODEL))
    model = mujoco.MjModel.from_binary_path(str(BODY))
    source, data = mujoco.MjData(old), mujoco.MjData(model)
    old_pelvis, pelvis = old.body('pelvis').id, model.body('pelvis').id
    marker_ids = [model.body(name).id for name in LANDMARKS]
    old_marker_ids = [old.body(name).id for name in LANDMARKS]
    assert abs(float(model.opt.timestep)*10-.02) < 1e-12
    ROOT.mkdir(parents=True, exist_ok=False)
    report = dict(completed=False, admission_passed=False,
                  created_at=datetime.now(ZONE).isoformat(), cases=[], physical_decisions=0,
                  learned_updates=0, actor_calls=0, body_sha256=sha256(BODY),
                  source_manifest_sha256=sha256(PREP/'report.json'),
                  code_sha256=sha256(Path(__file__)),
                  scope='Two-second recorded-excitation physical controls; not feedback, graph learning, mocap repertoire or recovery.')
    try:
        for seed in (10, 11, 12, 13):
            with np.load(sources[seed]['path']) as archive:
                states = archive['integration_state'].copy()
                controls = archive['applied_action'].copy()
                times = archive['state_time'].copy()
                np.testing.assert_array_equal(controls, archive['ctrl'][1:])
                assert not np.any(archive['pelvis_external_force'])
            assert controls.shape == (400, 700) and len(states) == 401
            np.testing.assert_allclose(np.diff(times), .02, atol=1e-9, rtol=0)
            assert np.isfinite(controls).all() and controls.min() >= 0 and controls.max() <= 1
            for begin in (100, 200):
                folder = ROOT/f'seed-{seed}-index-{begin}'
                folder.mkdir()
                mujoco.mj_resetData(old, source)
                mujoco.mj_setState(old, source, states[begin], mujoco.mjtState.mjSTATE_INTEGRATION)
                assert not np.any(source.xfrc_applied) and not np.any(source.qfrc_applied)
                transfer(old, source, model, data)
                initial_time = float(data.time)
                monitor = FallMonitor(SimpleNamespace(model=model, data=data, pelvis_id=pelvis))
                monitor.sample()
                arrays = {name:[] for name in ('time', 'integration_state', 'qpos', 'qvel', 'act',
                                              'model_markers', 'target_markers', 'controls', 'ncon')}
                first_failure = None
                invalid = None
                def record(index):
                    mujoco.mj_setState(old, source, states[index], mujoco.mjtState.mjSTATE_INTEGRATION)
                    refresh(old, source)
                    arrays['time'].append(float(data.time-initial_time))
                    arrays['integration_state'].append(snapshot(model, data))
                    for name in ('qpos','qvel','act'):
                        arrays[name].append(getattr(data, name).copy())
                    arrays['model_markers'].append(data.xpos[marker_ids].copy())
                    arrays['target_markers'].append(source.xpos[old_marker_ids].copy())
                    arrays['ncon'].append(data.ncon)
                record(begin)
                for step in range(175):
                    elapsed = float(data.time-initial_time)
                    if elapsed >= 2-1e-9 and (first_failure is None or elapsed >= first_failure+1.5-1e-9):
                        break
                    before = snapshot(model, data)
                    warning = data.warning.number.copy()
                    previous_time = float(data.time)
                    data.ctrl[:] = controls[begin+step]
                    assert not np.any(data.xfrc_applied) and not np.any(data.qfrc_applied)
                    mujoco.mj_step(model, data, nstep=10)
                    report['physical_decisions'] += 1
                    changes = data.warning.number-warning
                    valid = (abs(float(data.time)-previous_time-.02)<1e-8 and
                             np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all() and
                             np.isfinite(data.act).all() and np.max(np.abs(data.qvel))<500 and
                             not np.any(changes))
                    if not valid:
                        invalid = dict(attempted_step=step, warning_changes=changes.tolist())
                        np.savez_compressed(folder/'invalid.npz', before=before,
                                            after=snapshot(model, data), control=data.ctrl.copy())
                        break
                    refresh(model, data)
                    monitor.sample()
                    elapsed = float(data.time-initial_time)
                    if first_failure is None and (monitor.first is not None or data.xpos[pelvis,2]<.4):
                        first_failure = elapsed
                    arrays['controls'].append(data.ctrl.copy())
                    record(begin+step+1)
                actual = np.asarray(arrays['model_markers'])[:,0]
                target = np.asarray(arrays['target_markers'])[:,0]
                assert marker_ids[0] == pelvis and old_marker_ids[0] == old_pelvis
                horizon = np.asarray(arrays['time']) <= 2+1e-8
                expected_delta = target[horizon][-1,:2]-target[0,:2]
                expected_distance = float(np.linalg.norm(expected_delta))
                actual_delta = actual[horizon][-1,:2]-actual[0,:2]
                progress = float(actual_delta@expected_delta/max(expected_distance, 1e-12))
                error = float(np.sqrt(np.mean(np.sum((actual[horizon,:2]-target[horizon,:2])**2, axis=1))))
                minimum_height = float(actual[horizon,2].min())
                passed = (invalid is None and first_failure is None and arrays['time'][-1]>=2-1e-8 and
                          minimum_height>=.65 and expected_distance>=.8 and
                          progress>=.8*expected_distance and error<=.15)
                item = dict(seed=seed, source_index=begin, source_time_seconds=initial_time,
                            source=sources[seed], passed=bool(passed),
                            recorded_seconds=arrays['time'][-1], decisions=len(arrays['controls']),
                            first_failure_time=first_failure, physical_fall=monitor.first, invalid=invalid,
                            minimum_pelvis_height_m=minimum_height, source_horizontal_progress_m=expected_distance,
                            actual_progress_along_source_m=progress, horizontal_trajectory_rms_m=error,
                            solver_warm_start='zero at initial coordinate transfer only',
                            step_pose_writes=0, root_assistance=0, path=str(folder))
                np.savez_compressed(folder/'traces.npz', **{k:np.asarray(v) for k,v in arrays.items()},
                                    marker_names=list(LANDMARKS))
                (folder/'metrics.json').write_text(json.dumps(item, indent=2)+'\n')
                report['cases'].append(item)
                (ROOT/'report.json').write_text(json.dumps(report, indent=2)+'\n')
                print(json.dumps(item), flush=True)
        passed = sum(x['passed'] for x in report['cases'])
        report.update(completed=True, passing_cases=passed, admission_passed=passed>=6,
                      elapsed_seconds=time.monotonic()-started)
        assert report['physical_decisions'] <= 1400
    except BaseException as exc:
        report['error'] = repr(exc)
        (ROOT/'failure.json').write_text(json.dumps({'error':repr(exc)})+'\n')
        raise
    finally:
        (ROOT/'report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
