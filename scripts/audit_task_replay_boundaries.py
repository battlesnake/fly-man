"""Read a declared fitting-only pilot subset; never collect or export RL rows."""
from collections import Counter
import json
import os
from pathlib import Path
import time

import numpy as np

from human_fly.sequence_bank import digest, write_json
from human_fly.task_replay_boundaries import classify

ROOT = Path('artifacts/verification/task-replay-boundaries-20261106')
BANK = Path('artifacts/teaching/common-sequences-20261106')
SOURCES = ['human_fly/task_replay_boundaries.py', 'scripts/audit_task_replay_boundaries.py',
           'tests/test_task_replay_boundaries.py', 'ops/task-replay-boundaries-20261106.md']


def main():
    started = time.monotonic()
    ROOT.mkdir(parents=True, exist_ok=False)
    result = dict(passed=False, episodes=[], new_physical_decisions=0, model_inferences=0,
                  optimizer_updates=0, rl_rows_exported=0, imitation_masks_changed=False)
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        manifest = json.loads((BANK/'manifest.json').read_text())
        for p, h in manifest['source_sha256'].items(): assert digest(p) == h, p
        pilot = json.loads((BANK/'pilot.json').read_text())
        assert pilot['complete'] and pilot['collection_admitted']
        selected, counts = [], Counter()
        for episode in range(128):
            folder = BANK/'episodes'/f'{episode:05d}'
            m = json.loads((folder/'metrics.json').read_text())
            if not m['admitted'] or counts[m['spec']['stratum']] < 2:
                selected.append((folder, m))
                if m['admitted']: counts[m['spec']['stratum']] += 1
        assert len(selected) == 11 and set(counts.values()) == {2} and len(counts) == 4
        result.update(source_sha256={p:digest(p) for p in SOURCES},
            bank_manifest_sha256=digest(BANK/'manifest.json'), pilot_sha256=digest(BANK/'pilot.json'),
            selection='First two admitted episodes per stratum plus all three rejected episodes in the closed 128-episode pilot')
        for folder, m in selected:
            assert m['completed'] and m['invalid'] is None and not (folder/'failure.json').exists()
            assert digest(folder/'sequence.npz') == m['sequence_sha256']
            with np.load(folder/'sequence.npz', allow_pickle=False) as a:
                n = len(a['raw_x'])
                assert a['raw_x'].shape == (n, 2304) and np.isfinite(a['raw_x']).all()
                assert a['executed_group'].shape == (n, 138) and np.isfinite(a['executed_group']).all()
                assert a['control_group'].shape == (n, 138)
                assert len(a['qpos']) == n+1 and m['decisions'] == n
                assert np.all(a['fit_mask'] == m['admitted'])
                plan = classify(a['time'], n, a['held'], first_fall=m['first_failure_time'],
                                complete=m['completed'], invalid=m['invalid'])
                assert np.all(a['raw_x'][:, 2289:] == a['raw_x'][0, 2289:])
                reason_counts = dict(Counter(plan['reason_by_decision']))
                result['episodes'].append(dict(episode=m['episode'], stratum=m['spec']['stratum'],
                    admitted_for_imitation=m['admitted'], first_failure_time=m['first_failure_time'],
                    physical_rows=n, structural_counts=reason_counts, terminal_candidates=sum(plan['terminal']),
                    metrics_sha256=digest(folder/'metrics.json'), sequence_sha256=m['sequence_sha256'],
                    stored_fields=list(a.files), command=a['raw_x'][0, 2289:].tolist()))
        totals = Counter()
        for row in result['episodes']: totals.update(row['structural_counts'])
        result.update(passed=True, structural_counts=dict(totals),
            physical_rows=sum(row['physical_rows'] for row in result['episodes']),
            reward_ready=False, final_next_input_saved=False,
            missing_reward_observables=['whole-body COM velocity', 'whole-body angular momentum', 'aligned torso upright metric'],
            interpretation='Interior successors exist. Last boundary lacks raw next input. Failed prefixes are physical evidence, never successful imitation labels. No full bank admission, reward reconstruction or RL learner is claimed.')
        for p,h in result['source_sha256'].items(): assert digest(p)==h,p
    except BaseException as exc:
        result['error'] = repr(exc)
        write_json(ROOT/'failure.json', dict(error=repr(exc)))
        raise
    finally:
        result['elapsed_seconds'] = time.monotonic()-started
        write_json(ROOT/'report.json', result)
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
