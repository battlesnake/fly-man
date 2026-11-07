"""Audit saved first-segment command exposure without model or native imports."""
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from human_fly.mobility_curriculum import validate_program, velocity_at

ROOT = Path('artifacts/review/mobility-prefix-20261107')
SEGMENT = Path('artifacts/repertoire/mobility-20261107/segments/segment-0001')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def main():
    started = time.monotonic()
    ROOT.mkdir(parents=True, exist_ok=False)
    report = dict(passed=False, physical_decisions=0, actor_inferences=0, updates=0,
        source_sha256={p:sha(p) for p in ('scripts/audit_mobility_prefix.py',
            'human_fly/mobility_curriculum.py', 'ops/mobility-prefix-audit-20261107.md')},
        input_sha256={}, groups={}, episodes=[])
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        result = json.loads((SEGMENT/'result.json').read_text())
        verified = json.loads((SEGMENT/'verified.json').read_text())
        assert verified['passed'] and verified['result_sha256'] == sha(SEGMENT/'result.json')
        assert result['status'] == 'ordinary-deadline' and not result['failed']
        for name in ('result.json', 'verified.json'):
            report['input_sha256'][str(SEGMENT/name)] = sha(SEGMENT/name)
        spec_path = SEGMENT.parent.parent/'spec.json'
        spec = json.loads(spec_path.read_text())
        assert sha(spec_path) == result['spec_sha256']
        for p,h in spec['source_sha256'].items(): assert sha(p) == h,p
        report['input_sha256'][str(spec_path)] = sha(spec_path)
        errors, velocities = {}, {}
        total = falls = 0
        for folder in sorted((SEGMENT/'episodes').iterdir()):
            meta = json.loads((folder/'result.json').read_text())
            case = json.loads((folder/'case.json').read_text())['case']
            native = json.loads((folder/'final.json').read_text())
            program = native['mobility_program']; validate_program(program)
            assert program['phase'] == 'isolated' and meta['start_tick'] == 0 and meta['teacher_queries'] == 0
            assert meta['completed'] and sha(folder/'transitions.npz') == meta['transitions_sha256']
            for name in ('result.json', 'case.json', 'final.json', 'transitions.npz'):
                report['input_sha256'][str(folder/name)] = sha(folder/name)
            with np.load(folder/'transitions.npz', allow_pickle=False) as a:
                n = len(a['tick']); assert n == meta['transitions']
                np.testing.assert_array_equal(a['tick'], np.arange(1,n+1))
                np.testing.assert_array_equal(a['command'][:,12:14],
                    np.array([velocity_at(program,t) for t in range(n)]))
                np.testing.assert_array_equal(a['observation'][:,-15:], a['command'])
                np.testing.assert_array_equal(a['next_observation'][:,-15:], a['next_command'])
                actual = a['mechanics_after__com_velocity'].copy()
                assert np.isfinite(actual).all()
                error = np.linalg.norm(actual[:,:2]-a['command'][:,12:14],axis=1)
                terminated, truncated = bool(a['terminated'][-1]), bool(a['truncated'][-1])
                assert not a['terminated'][:-1].any() and not a['truncated'].any()
                assert meta['episode_ended'] == terminated
            label = f"{case['movement']}:{case['requested_speed']:.2f}"
            item = report['groups'].setdefault(label, dict(movement=case['movement'],
                requested_velocity=case['velocity'], starts=0, rows=0, falls=0, censored=0))
            item['starts'] += 1; item['rows'] += n; item['falls'] += int(terminated)
            item['censored'] += int(not terminated)
            errors.setdefault(label,[]).extend(error.tolist())
            velocities.setdefault(label,[]).append(actual)
            report['episodes'].append(dict(episode=case['episode'], source=case['seed'],
                source_index=case['index'], group=label, rows=n, observed_seconds=n*.02,
                terminated=terminated, right_censored=not terminated))
            total += n; falls += int(terminated)
        assert total == result['learning_decisions'] == 4070
        assert falls == result['counters']['falls'] == 83
        assert len(report['episodes']) == 84 and len(report['groups']) == 13
        for label,item in report['groups'].items():
            v=np.concatenate(velocities[label])
            item.update(mean_com_velocity=v.mean(0).tolist(),
                        mean_velocity_vector_error=float(np.mean(errors[label])),
                        learning_seconds=item['rows']*.02)
        with (ROOT/'rows.csv').open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=('group','starts','rows','falls','censored','mean_velocity_vector_error'))
            writer.writeheader()
            for label,item in report['groups'].items():
                writer.writerow(dict(group=label,**{k:item[k] for k in writer.fieldnames if k!='group'}))
        report.update(passed=True, learning_rows=total, completed_training_falls=falls,
            live_censored_episodes=1, stage='isolated', reached_transition_ramps=0,
            recorded_physical_decisions=result['counters']['physical_decisions'],
            recorded_excluded_tail_decisions=result['counters']['tail_decisions'],
            interpretation='Evolving-policy training exposure only; no endpoint selection, acquired skill or recovery claim.')
        for p,h in report['source_sha256'].items(): assert sha(p)==h,p
    except BaseException as exc:
        report['error']=repr(exc)
        write(ROOT/'failure.json',dict(error=repr(exc),automatic_retry=False))
        raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started
        write(ROOT/'report.json',report)
        print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','input_sha256','episodes')}))


if __name__=='__main__': main()
