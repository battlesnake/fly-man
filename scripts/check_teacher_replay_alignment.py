"""Sixteen scalar control intervals; reuse existing free-root error evidence."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import mujoco
import numpy as np

ROOT = Path('artifacts/verification/free-teacher-continuation-20261104')
SOURCE = Path('/home/mark/tmp/human-fly/sources/msgym/msgym/MS-Human-700/MS-Human-700.xml')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    qualification = json.loads(Path('artifacts/verification/free-root-20261104/report.json').read_text())
    assert digest(SOURCE) == qualification['source_sha256']
    prior = json.loads((ROOT/'report.json').read_text())
    assert prior['completed'] and len(prior['cases']) == 8
    model = mujoco.MjModel.from_xml_path(str(SOURCE))
    data = mujoco.MjData(model)
    report = dict(completed=False, created_at=datetime.now(ZoneInfo('Europe/Tallinn')).isoformat(),
                  source_sha256=digest(SOURCE), code_sha256=digest(__file__),
                  previous_report_sha256=digest(ROOT/'report.json'), cases=[],
                  physical_decisions=0, actor_calls=0, learned_updates=0,
                  scope='Original-body one-interval alignment/warm-start control; no new quaternion trajectory or learned recovery.')
    output = ROOT/'scalar-alignment.json'
    assert not output.exists()
    try:
        for case in prior['cases']:
            source = Path(case['source']['path'])
            assert digest(source) == case['source']['sha256']
            index = case['source_index']
            with np.load(source) as archive:
                state = archive['integration_state'][index].copy()
                control = archive['applied_action'][index].copy()
                expected = {name:archive[name][index+1].copy() for name in ('qpos','qvel','act')}
            for mode in ('saved', 'zero'):
                mujoco.mj_resetData(model, data)
                mujoco.mj_setState(model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
                if mode == 'zero':
                    data.qacc_warmstart[:] = 0
                previous = float(data.time)
                warnings = data.warning.number.copy()
                data.ctrl[:] = control
                assert not np.any(data.xfrc_applied) and not np.any(data.qfrc_applied)
                mujoco.mj_step(model, data, nstep=10)
                report['physical_decisions'] += 1
                assert abs(float(data.time)-previous-.02)<1e-8
                assert not np.any(data.warning.number-warnings)
                errors = {name:float(np.max(np.abs(getattr(data,name)-value))) for name,value in expected.items()}
                assert all(np.isfinite(value) for value in errors.values())
                report['cases'].append(dict(seed=case['seed'], source_index=index,
                                            warm_start=mode, maximum_errors=errors,
                                            arrays_exact=all(np.array_equal(getattr(data,name),value)
                                                             for name,value in expected.items())))
        report.update(completed=True, saved_start_exact=all(x['arrays_exact'] for x in report['cases']
                                                           if x['warm_start']=='saved'))
    except BaseException as exc:
        report['error'] = repr(exc)
        raise
    finally:
        output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
