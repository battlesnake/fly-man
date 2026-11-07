"""Account for a fixed saved training prefix; no simulator or learned model imports."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RUN = Path('artifacts/task-learning/native-sac-20261107')
OUTPUT = Path('artifacts/verification/task-training-exposure-20261107')
SPEC_SHA = 'c1dadc9b4594ffda5ad2c27f9614cd0846d1767c88320af5a68734f5b30eb72e'
RESULT_SHAS = (
    'e9fb9e9db23c298c3ec0efac8246252c5568aa60019661cc63efa44858c26934',
    '18a86313b08a3ee1e72318f7ac4695f00e21e3cb0977c7e250b8d7c1a91194b8',
)
SOURCES = ('scripts/audit_task_training_exposure.py', 'ops/task-training-exposure-20261107.md')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    started = time.monotonic()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    report = dict(completed=False, new_physical_decisions=0, model_inferences=0,
                  optimizer_updates=0, inputs_sha256={}, source_sha256={p: digest(p) for p in SOURCES})

    def read(path):
        report['inputs_sha256'][str(path)] = digest(path)
        return json.loads(Path(path).read_text())

    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        spec = read(RUN / 'spec.json')
        assert digest(RUN / 'spec.json') == SPEC_SHA and spec['mode'] == 'production'
        for path, sha in spec['source_sha256'].items():
            assert digest(path) == sha, path
        report['training_source_sha256'] = spec['source_sha256']
        episodes, events = {}, {}
        segment_counts = []
        prior_result_sha = None
        for number, expected in enumerate(RESULT_SHAS, 1):
            segment = RUN / 'segments' / f'segment-{number:04d}'
            result = read(segment / 'result.json')
            verified = read(segment / 'verified.json')
            assert digest(segment / 'result.json') == expected == verified['result_sha256']
            assert verified['passed'] and verified['service']['ActiveState'] == 'inactive'
            assert verified['service']['Result'] == 'success' and verified['service']['ExecMainStatus'] == '0'
            assert verified['scope']['ran'] and verified['scope']['exit'] == 0
            assert verified['scope']['terminated_by'] == 'normal'
            assert result['status'] == 'ordinary-deadline' and not result['failed']
            assert result['spec_sha256'] == SPEC_SHA and result['previous_result_sha256'] == prior_result_sha
            assert result['teacher_queries'] == 0 and not result['cuda_used']
            prior_result_sha = expected
            event_path = segment / 'episodes.jsonl'
            report['inputs_sha256'][str(event_path)] = digest(event_path)
            for line in event_path.read_text().splitlines():
                event = json.loads(line)
                assert event['episode'] not in events
                events[event['episode']] = event
            count = 0
            for folder in sorted((segment / 'episodes').iterdir()):
                assert folder.is_dir() and not (folder / 'failure.json').exists()
                identity, receipt, final = (read(folder / name) for name in ('case.json', 'result.json', 'final.json'))
                case = identity['case']
                eid = case['episode']
                assert folder.name == f'{eid:06d}'
                assert receipt['completed'] and receipt['teacher_queries'] == 0
                assert receipt['transitions'] == receipt['end_tick'] - receipt['start_tick']
                assert receipt['physical_decisions'] == receipt['integration_attempts'] == receipt['transitions']
                assert final['tick'] == receipt['end_tick'] and final['ended'] == receipt['episode_ended']
                assert final['packet']['seed'] == case['seed'] and final['packet']['source_index'] == case['index']
                assert final['packet']['pulse'] == case['pulse']
                for path, sha in final['method_sha256'].items():
                    assert spec['source_sha256'][path] == sha
                path = folder / 'transitions.npz'
                sha = digest(path)
                assert sha == receipt['transitions_sha256']
                report['inputs_sha256'][str(path)] = sha
                with np.load(path, allow_pickle=False) as a:
                    fields = {k: a[k].copy() for k in ('tick', 'time', 'force_time', 'force', 'command', 'terminated', 'truncated')}
                n = receipt['transitions']
                assert all(len(v) == n for v in fields.values()) and n > 0
                np.testing.assert_array_equal(fields['tick'], np.arange(receipt['start_tick'] + 1, receipt['end_tick'] + 1))
                np.testing.assert_allclose(fields['time'], fields['tick'] * .02, rtol=0, atol=1e-8)
                np.testing.assert_allclose(fields['force_time'], (fields['tick'] - 1) * .02, rtol=0, atol=1e-8)
                expected_command = np.asarray(final['command'])
                np.testing.assert_array_equal(fields['command'], np.broadcast_to(expected_command, fields['command'].shape))
                np.testing.assert_array_equal(expected_command[12:14], case['velocity'])
                assert not fields['terminated'][:-1].any() and not fields['truncated'][:-1].any()
                assert bool(fields['terminated'][-1] or fields['truncated'][-1]) == receipt['episode_ended']
                if eid in episodes:
                    old = episodes[eid]
                    assert old['case'] == case and not old['ended'] and old['end_tick'] == receipt['start_tick']
                    restored = read(folder / 'restored.json')
                    prefix = Path(old['last_folder']) / 'final'
                    assert identity['restored_from'] == restored['snapshot'] == str(prefix)
                    assert restored['metadata_sha256'] == digest(prefix.with_suffix('.json'))
                    assert restored['arrays_sha256'] == old['final_arrays_sha256']
                    assert restored['start_tick'] == receipt['start_tick']
                    old['shards'] += 1
                    for k, v in fields.items(): old['fields'][k] = np.concatenate((old['fields'][k], v))
                else:
                    assert receipt['start_tick'] == 0 and identity['restored_from'] is None
                    episodes[eid] = dict(case=case, fields=fields, shards=1)
                episodes[eid].update(ended=receipt['episode_ended'], end_tick=receipt['end_tick'],
                    last_folder=str(folder), final_arrays_sha256=final['arrays_sha256'])
                count += n
            assert count == result['segment_learning_decisions']
            segment_counts.append(dict(segment=number, learning_rows=count,
                physical_decisions=result['segment_physical_decisions'],
                scope_seconds=verified['scope']['wall_us'] / 1e6,
                scope_peak_bytes=verified['scope']['peak_rss_bytes']))

        assert sorted(episodes) == list(range(144)) and sorted(events) == list(range(143))
        report['episodes'] = []
        for eid, e in sorted(episodes.items()):
            a, case = e['fields'], e['case']
            pulse = case['pulse']
            expected_force = np.zeros_like(a['force'])
            phase = np.full(len(a['tick']), 'calm', dtype='<U6')
            if pulse:
                before = a['force_time'] < pulse['start'] - 1e-9
                during = (a['force_time'] >= pulse['start'] - 1e-9) & (a['force_time'] < pulse['start'] + pulse['duration'] - 1e-9)
                phase[:] = 'after'; phase[before] = 'before'; phase[during] = 'during'
                expected_force[during] = pulse['force']
            np.testing.assert_array_equal(a['force'], expected_force)
            force_rows = int(np.any(a['force'] != 0, axis=1).sum())
            assert 0 <= force_rows <= 5
            if e['ended']:
                event = events[eid]
                assert event['terminated'] == bool(a['terminated'][-1])
                assert event['truncated'] == bool(a['truncated'][-1])
                assert event['time'] == float(a['time'][-1])
            else:
                assert eid == 143 and eid not in events
            report['episodes'].append(dict(episode=eid, source_seed=case['seed'], source_index=case['index'],
                speed=case['velocity'][0], pulse=bool(pulse), shards=e['shards'],
                learning_rows=len(a['tick']), learning_seconds=len(a['tick']) * .02,
                ended=e['ended'], terminated=bool(a['terminated'][-1]), truncated=bool(a['truncated'][-1]),
                force_rows=force_rows, delivered_impulse_ns=(a['force'].sum(0) * .02).tolist(),
                impulse_magnitude_ns=float(np.linalg.norm(a['force'], axis=1).sum() * .02),
                phase_rows=dict(Counter(phase.tolist())),
                completed_pulse_before_terminal=bool(pulse and force_rows == 5 and e['ended'])))

        records = report['episodes']
        total = sum(e['learning_rows'] for e in records)
        ended = sum(e['ended'] for e in records)
        falls = sum(e['terminated'] for e in records)
        assert total == 6823 == result['learning_decisions'] and ended == falls == 143
        tails = falls * spec['settings']['tail_ticks']
        assert tails == result['counters']['tail_decisions'] == 10725
        assert total + tails == result['counters']['physical_decisions'] == 17548
        assert sum(e['physical_decisions'] for e in segment_counts) == total + tails
        report['segment_counts'] = segment_counts
        report['counts'] = dict(learning_rows=total, unique_episodes=len(records), completed_episodes=ended,
            censored_live_prefixes=1, falls=falls, excluded_tail_decisions=tails, physical_decisions=total + tails,
            unique_source_index_pairs=len({(e['source_seed'], e['source_index']) for e in records}),
            source_families=len({e['source_seed'] for e in records}),
            continuation_episode_ids=[e['episode'] for e in records if e['shards'] > 1])
        report['strata'] = []
        for speed in (0., .5, 1.):
            for pulse in (False, True):
                es = [e for e in records if e['speed'] == speed and e['pulse'] == pulse]
                done = [e for e in es if e['ended']]
                report['strata'].append(dict(speed=speed, pulse=pulse, episodes=len(es), completed=len(done),
                    rows=sum(e['learning_rows'] for e in es),
                    completed_force_exposure=dict(none=sum(e['force_rows'] == 0 for e in done),
                        partial=sum(0 < e['force_rows'] < 5 for e in done), full=sum(e['force_rows'] == 5 for e in done)),
                    live_prefixes=[dict(episode=e['episode'], force_rows=e['force_rows']) for e in es if not e['ended']],
                    phase_rows={p: sum(e['phase_rows'].get(p, 0) for e in es) for p in ('calm', 'before', 'during', 'after')}))
        report['limitations'] = [
            'A fixed changing-policy training prefix, not an intermediate actor evaluation or selection.',
            'Rows describe collection; replay minibatch frequencies and independent information are not measured.',
            'Episodes share reset sources, commands and a changing learner; no causal recovery or architecture inference.',
            'Force exposure and delivered impulse do not establish successful recovery or useful contact responses.',
            'The unfinished episode is censored, not a pre-pulse fall. Full-fall tails remain excluded from learning.',
            'No active learning method, endpoint, normalization, source, retained pin or final test changed.']

        fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout='constrained')
        labels = [f"{s['speed']:g} m/s\n{'pulse' if s['pulse'] else 'calm'}" for s in report['strata']]
        values = [s['rows'] for s in report['strata']]
        axes[0].bar(labels, values, color=['#4477aa', '#ddaa33'] * 3)
        for i, v in enumerate(values): axes[0].text(i, v + 15, str(v), ha='center', fontsize=9)
        axes[0].set(title='Collected learning rows (6,823 total)', ylabel='Rows, not replay draws', ylim=(0, max(values) * 1.15))
        ps = [s for s in report['strata'] if s['pulse']]
        bottom = np.zeros(3)
        for kind, color in zip(('none', 'partial', 'full'), ('#aa4466', '#ddaa33', '#228833')):
            values = np.array([s['completed_force_exposure'][kind] for s in ps])
            axes[1].bar([f"{s['speed']:g} m/s" for s in ps], values, bottom=bottom, label=kind, color=color)
            bottom += values
        axes[1].set(title='Force delivered in completed pulse episodes', ylabel='Episodes (one live prefix excluded)')
        axes[1].legend(title='0 / 1–4 / 5 force rows')
        before = sum(s['phase_rows']['before'] for s in ps)
        during = sum(s['phase_rows']['during'] for s in ps)
        after = sum(s['phase_rows']['after'] for s in ps)
        bars = axes[2].bar(('Before', 'During', 'After'), (before, during, after), color=('#4477aa', '#ddaa33', '#228833'))
        axes[2].bar_label(bars)
        axes[2].set(title='Learning rows relative to scheduled pulse', ylabel='Rows (live prefix included)', ylim=(0, max(before, during, after) * 1.15))
        fig.suptitle('Saved training prefix only — no recovery claim, inference or new physics\n'
                     '143 completed falls + one live prefix; 10,725 fall-tail decisions excluded', fontsize=12)
        fig.savefig(OUTPUT / 'exposure.png', dpi=160)
        plt.close(fig)
        report['plot_sha256'] = digest(OUTPUT / 'exposure.png')
        for path, sha in report['source_sha256'].items(): assert digest(path) == sha
        for path, sha in report['training_source_sha256'].items(): assert digest(path) == sha
        report['completed'] = True
    except BaseException as exc:
        report['error'] = repr(exc)
        write(OUTPUT / 'failure.json', dict(error=repr(exc), no_automatic_repeat=True))
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - started
        write(OUTPUT / 'report.json', report)
        print(json.dumps({k: v for k, v in report.items() if k not in ('inputs_sha256', 'episodes')}, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
