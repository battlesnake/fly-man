"""Training-only native transition archive and no-learning prediction baselines."""
from collections import defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import mujoco
import numpy as np

ROOT = Path('artifacts/dynamics/transition-audit-20261105')
BODY = Path('artifacts/verification/free-root-20261104/model.mjb')
BODY_SHA = '66068bdc0ef98c2cd774b307ff3c124c78d40ca18b16b5597c5223b568fcb106'
VALIDATION = (24, 25, 32)
SOURCES = (
    ('teacher', 'artifacts/repertoire/feedback-distillation-20261105/teacher-bank.json', 'cases', 16),
    ('motor-noise', 'artifacts/verification/noisy-teacher-control-20261105/report.json', 'noisy_trials', 8),
    ('calm-student', 'artifacts/teaching/current-student-coverage-20261105/report.json', 'students', 8),
    ('pushed-student', 'artifacts/teaching/disturbed-student-coverage-20261105/report.json', 'students', 8),
)


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    started = time.monotonic()
    ROOT.mkdir(parents=True, exist_ok=False)
    report = dict(completed=False, passed=False, new_physical_decisions=0, actor_calls=0,
                  teacher_calls=0, optimizer_updates=0, validation_seeds=list(VALIDATION),
                  imitation_labels_admitted=False, episodes=[], source_reports={}, baseline={})
    metrics = defaultdict(list)
    try:
        assert digest(BODY) == BODY_SHA
        model = mujoco.MjModel.from_binary_path(str(BODY))
        assert (model.nq, model.nv, model.nu) == (86, 85, 700)
        data = mujoco.MjData(model)
        feet = [model.body('calcn_'+side).id for side in ('r', 'l')]
        sources = json.loads(Path('artifacts/repertoire/student-coverage-fit-20261105/training-resume-1/result.json').read_text())['teacher_provenance']
        old_hashes = {r['path']:r['sha256'] for r in sources}
        transitions = 0
        for family, report_path, field, expected in SOURCES:
            parent = Path(report_path).parent
            source = json.loads(Path(report_path).read_text())
            assert source['completed'] and not (parent/'failure.json').exists()
            assert json.loads((parent/'pipeline-complete.json').read_text())['completed']
            cases = source[field]
            assert len(cases) == expected
            report['source_reports'][report_path] = digest(report_path)
            for case in cases:
                seed = case['seed']; assert 20 <= seed <= 35
                assert case.get('invalid') is None and case['step_pose_writes'] == case['root_assistance'] == 0
                trace_path = Path(case['path'])/'traces.npz'
                checksum = digest(trace_path)
                if family == 'teacher': assert checksum == old_hashes[str(trace_path)]
                if 'trace_sha256' in case: assert checksum == case['trace_sha256']
                with np.load(trace_path) as loaded:
                    a = {k: loaded[k].copy() for k in ('time', 'qpos', 'qvel', 'act', 'y', 'controls', 'force', 'force_body', 'force_time', 'integration_state')}
                n = len(a['y']); assert n == case['decisions'] and n > 10
                for key, shape in (('qpos',(n+1,86)), ('qvel',(n+1,85)), ('act',(n+1,700)),
                                   ('y',(n,700)), ('controls',(n,700)), ('force',(n,3)), ('time',(n+1,))):
                    assert a[key].shape == shape and np.isfinite(a[key]).all(), (trace_path,key)
                np.testing.assert_allclose(np.diff(a['time']), .02, rtol=0, atol=1e-8)
                np.testing.assert_allclose(a['force_time'], a['integration_state'][:-1,0], rtol=0, atol=1e-10)
                np.testing.assert_allclose(np.linalg.norm(a['qpos'][:,3:7],axis=1), 1., rtol=0, atol=1e-8)
                np.testing.assert_allclose(a['controls'], 1/(1+np.exp(-5*(a['y']-.5))), rtol=1e-6, atol=1e-8)
                expected_force = np.zeros_like(a['force'])
                pulse = case['pulse']
                if pulse:
                    active = (a['time'][:-1] >= pulse['start']-1e-9) & (a['time'][:-1] < pulse['start']+pulse['duration']-1e-9)
                    expected_force[active] = pulse['force']
                    assert np.all(a['force_body'][active] == model.body(pulse['body']).id)
                np.testing.assert_array_equal(a['force'], expected_force)
                actual_feet = []
                for q in a['qpos']:
                    data.qpos[:] = q; mujoco.mj_kinematics(model,data)
                    actual_feet.append(data.xpos[feet].copy())
                actual_feet = np.asarray(actual_feet)
                split = 'validation' if seed in VALIDATION else 'fit'
                fall = case['first_failure_time']
                prefall = np.ones(n+1,dtype=bool) if fall is None else a['time'] < fall-1e-9
                strata = np.array(['post-pulse' if pulse and t >= pulse['start']-1e-9 else
                                   'motor-noise' if family == 'motor-noise' else 'calm' for t in a['time'][:-1]])
                counts = {}
                for horizon in (1,5,10):
                    count = 0
                    for i in range(n+1-horizon):
                        if not prefall[i+horizon]: continue
                        q = a['qpos'][i].copy()
                        mujoco.mj_integratePos(model,q,a['qvel'][i],.02*horizon)
                        data.qpos[:] = q; mujoco.mj_kinematics(model,data)
                        target = actual_feet[i+horizon]
                        error = np.linalg.norm(data.xpos[feet]-target,axis=1).mean()
                        frozen = np.linalg.norm(actual_feet[i]-target,axis=1).mean()
                        velocity = np.linalg.norm(a['qvel'][i,:3]-a['qvel'][i+horizon,:3])
                        metrics[(split,str(strata[i]),horizon)].append((error,frozen,velocity))
                        count += 1
                    counts[str(horizon)] = count
                del a['integration_state']
                path = ROOT/f'{family}-{seed}.npz'
                np.savez_compressed(path, **a, heel_positions=actual_feet, prefall=prefall, stratum=strata)
                report['episodes'].append(dict(family=family,seed=seed,split=split,transitions=n,source=str(trace_path),
                    source_sha256=checksum,archive=str(path),archive_sha256=digest(path),first_failure_time=fall,
                    prefall_transitions=int(prefall[1:].sum()),baseline_intervals=counts,pulse=pulse))
                transitions += n
            print(json.dumps(dict(family=family,episodes=expected,total_transitions=transitions)),flush=True)
        for (split,stratum,horizon), values in metrics.items():
            v = np.asarray(values)
            report['baseline'][f'{split}/{stratum}/{horizon}'] = dict(intervals=len(v),horizon_seconds=.02*horizon,
                **{name:dict(median=float(np.median(v[:,i])),p90=float(np.quantile(v[:,i],.9)),maximum=float(v[:,i].max()))
                   for i,name in enumerate(('constant_qvel_heel_error_m','frozen_heel_error_m','constant_root_velocity_error_mps'))})
        assert len(report['episodes']) == 40
        fit_seeds = {e['seed'] for e in report['episodes'] if e['split']=='fit'}
        val_seeds = {e['seed'] for e in report['episodes'] if e['split']=='validation'}
        assert not fit_seeds & val_seeds and val_seeds == set(VALIDATION)
        report.update(completed=True,passed=True,body_sha256=BODY_SHA,transitions=transitions,
            created_at=datetime.now(ZoneInfo('Europe/Tallinn')).isoformat(),elapsed_seconds=time.monotonic()-started,
            source_sha256=digest(__file__),fit_seeds=sorted(fit_seeds),
            split_counts={name:dict(episodes=sum(e['split']==name for e in report['episodes']),
                transitions=sum(e['transitions'] for e in report['episodes'] if e['split']==name)) for name in ('fit','validation')},
            scope='Prediction-data preparation only; no learned model or controller. Heels are geometry, not loaded support; no contact labels.')
    except BaseException as exc:
        report['error'] = repr(exc)
        (ROOT/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n')
        raise
    finally:
        (ROOT/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__': main()
