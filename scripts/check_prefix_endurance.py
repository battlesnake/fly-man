"""Conditional final development check for the declared recovery-prefix pilot."""
import argparse
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import torch
from human_fly.balance import stable
from human_fly.endurance_review import decide, SCENARIOS, SEEDS
from human_fly.imitation import Student
from human_fly.stage0 import load_components, record_episode, sha256, source_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, required=True)
    args = parser.parse_args()
    pilot = args.training.parent
    assert pilot.parent==Path('artifacts/recovery') and pilot.name in ('prefix-stability-20261103','prefix-long-credit-20261103','prefix-wide-batch-20261104','prefix-coordinate-20261104','prefix-coordinate-temporal-20261104')
    label={'prefix-coordinate-temporal-20261104':'Persistent coordinated exploration','prefix-coordinate-20261104':'Eight coordinated corrections','prefix-long-credit-20261103':'Longer recovery credit','prefix-wide-batch-20261104':'Larger actor minibatches'}.get(pilot.name,'Recovery-state curriculum')
    assert os.environ.get('HUMAN_FLY_DEVICE') == 'cpu' and torch.version.cuda is None
    shared = json.loads((pilot/'initializer-review.json').read_text())
    assert shared['provisional_16s_and_nearby_passed'] and shared['endurance_gate_pending']
    assert not shared['qualified']
    result = json.loads((args.training/'result.json').read_text())
    assert result['completed_endpoint'] and result['steps'] == 262144
    checkpoint = Path(result['checkpoint'])
    assert sha256(checkpoint) == result['checkpoint_sha256'] == shared['checkpoint_sha256']
    reference_root = Path('artifacts/verification/late-recovery-endurance-20261103')
    reference = json.loads((reference_root/'report.json').read_text())
    assert reference['completed'] and json.loads((reference_root/'review-complete.json').read_text())['completed']
    reference_rows = [r for r in reference['rows'] if r['controller'] == 'readout']
    pin = json.loads(Path('configs/readout-recovery-candidate.json').read_text())
    assert sha256(Path(pin['checkpoint'])) == pin['checkpoint_sha256']
    assert decide(reference_rows, reference_rows)['passed']
    root = pilot/'endurance'
    root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, root/'source.py')
    shutil.copy2('human_fly/endurance_review.py', root/'decision-source.py')
    spec={'prefix-coordinate-temporal-20261104':'ops/coordinate-temporal-learning-20261104.md','prefix-coordinate-20261104':'ops/coordinate-recovery-learning-20261104.md','prefix-long-credit-20261103':'ops/prefix-long-credit-learning-20261103.md','prefix-wide-batch-20261104':'ops/wide-actor-batch-learning-20261104.md'}.get(pilot.name,'ops/recovery-prefix-learning-20261103.md')
    shutil.copy2(spec, root/'spec.md')
    torch.set_num_threads(2)
    started = time.monotonic()
    rows = []
    env, norm, _, config = load_components('zero', False, 40, 'full')
    student = Student(str(checkpoint), backend='compiled')
    try:
        for scenario in SCENARIOS:
            old = pilot/'expanded-development/candidate'/scenario
            manifest = json.loads((old/'manifest.json').read_text())
            assert manifest['checkpoint_sha256'] == result['checkpoint_sha256']
            reference_manifest = json.loads((reference_root/'readout'/scenario/'manifest.json').read_text())
            assert reference_manifest['checkpoint_sha256'] == pin['checkpoint_sha256'] == shared['baseline_checkpoint_sha256']
            for key in ('msgym_commit', 'body_commit', 'files', 'versions', 'disturbances', 'seeds'):
                assert manifest[key] == reference_manifest[key], key
            destination = root/'candidate'/scenario
            destination.mkdir(parents=True)
            manifest.update(source_manifest('full'))
            manifest.update(config=config, seeds=list(SEEDS), scope='Declared conditional 30-second development gate; no final tests.')
            (destination/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
            for seed in SEEDS:
                if time.time() > float(os.environ['HUMAN_FLY_JOB_DEADLINE_EPOCH'])-60:
                    raise TimeoutError('No new recording within shutdown margin')
                out = destination/f'seed-{seed}'
                metrics = record_episode(env, norm, student, 'student', seed, out, 1500, 0, False,
                    cycle_frame=1, disturbance_config=manifest['disturbances'],
                    continue_after_failure=True, aligned_balance=True)
                metrics['scenario'] = scenario
                (out/'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
                previous = json.loads((old/f'seed-{seed}/metrics.json').read_text())
                with np.load(old/f'seed-{seed}/traces.npz') as short, np.load(out/'traces.npz') as long:
                    for key in ('qpos', 'qvel', 'act', 'policy_action', 'state_time'):
                        assert len(long[key]) >= len(short[key])
                        np.testing.assert_array_equal(long[key][:len(short[key])], short[key])
                if previous['physical_fall']:
                    assert metrics['physical_fall'] == previous['physical_fall']
                telemetry = json.loads((out/'telemetry.json').read_text())
                end = metrics['physical_fall']['time'] if metrics['physical_fall'] else metrics['simulation_seconds']
                before = [r for r in telemetry if r['time'] <= end+1e-9]
                tail = []
                for r in reversed(before):
                    if metrics['physical_fall'] or metrics['invalid_transition'] or not stable(r['aligned_balance']):
                        break
                    tail.append(r['time'])
                row = {'controller': 'candidate', 'scenario': scenario, 'seed': seed, 'path': str(out),
                    'common_prefix_exact': True, 'source_16s': str(old/f'seed-{seed}'),
                    'physical_fall': metrics['physical_fall'], 'invalid_transition': metrics['invalid_transition'],
                    'pre_fall_seconds': end, 'recorded_seconds': metrics['simulation_seconds'],
                    'survived_30s': bool(not metrics['physical_fall'] and not metrics['invalid_transition'] and end >= 30.-1e-8),
                    'final_stable_tail_seconds': tail[0]-tail[-1] if tail else 0.,
                    'mean_forward_speed_mps': float(np.mean([r['aligned_balance']['com_velocity_world'][0] for r in before])),
                    'trace_sha256': sha256(out/'traces.npz')}
                rows.append(row)
                (root/'rows.json').write_text(json.dumps(rows, indent=2)+'\n')
                print(json.dumps(row), flush=True)
    except BaseException as error:
        (root/'failure.json').write_text(json.dumps({'error':repr(error), 'completed_recordings':len(rows)}, indent=2)+'\n')
        raise
    finally:
        norm.close()
    decision = decide(rows, reference_rows)
    report = {**decision, 'completed': True, 'checkpoint_sha256': result['checkpoint_sha256'],
        'reference_report_sha256': sha256(reference_root/'report.json'), 'rows': rows,
        'simulation_elapsed_seconds': time.monotonic()-started}
    (root/'report.json').write_text(json.dumps(report, indent=2)+'\n')

    def run(name, command):
        print(name, flush=True)
        with (root/(name+'.log')).open('x') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)

    for module in ('validate_balance', 'analyze_push_sequence', 'analyze_aligned_balance'):
        run(module, [sys.executable, '-u', '-B', '-m', 'scripts.'+module, str(root/'candidate')])
    index = {(r['scenario'], r['seed']):r for r in rows}
    old_index = {(r['scenario'], r['seed']):r for r in reference_rows}
    pushed = [r for r in rows if r['scenario'] == 'back-shove']
    chosen = {111:['User-reported delayed failure start']}
    difference = lambda r:r['pre_fall_seconds']-old_index['back-shove', r['seed']]['pre_fall_seconds']
    for row, reason in ((min(pushed,key=difference), 'Largest matched duration loss'),
                        (max(pushed,key=difference), 'Largest matched duration gain'),
                        (max(pushed,key=lambda r:r['final_stable_tail_seconds']), 'Longest final stable interval')):
        chosen.setdefault(row['seed'], []).append(reason)
    late = [r for r in pushed if r['physical_fall'] and r['pre_fall_seconds'] > 16.]
    if late:
        chosen.setdefault(min(late, key=lambda r:r['pre_fall_seconds'])['seed'], []).append('Delayed fall after 16 seconds')
    selected = []
    for seed, reasons in chosen.items():
        for run_label, row in ((label,index['back-shove',seed]),
                           ('Qualified supervised readout',old_index['back-shove',seed]),
                           ('Curriculum calm',index['calm',seed])):
            outcome = f"Fall at {row['pre_fall_seconds']:.2f} s." if row['physical_fall'] else 'No fall through 30 s.'
            selected.append({'path':row['path'], 'label':f"{run_label} · {row['scenario']} · {seed}",
                'group':'Conditional 30-second development review',
                'reason':'; '.join(reasons)+'. '+outcome+f" Final stable tail {row['final_stable_tail_seconds']:.2f} s. No extra-step claim."})
    slug={'prefix-coordinate-temporal-20261104':'prefix-coordinate-temporal-endurance-20261104','prefix-coordinate-20261104':'prefix-coordinate-endurance-20261104','prefix-long-credit-20261103':'prefix-long-credit-endurance-20261103','prefix-wide-batch-20261104':'prefix-wide-batch-endurance-20261104'}.get(pilot.name,'prefix-endurance-20261103')
    review = Path('artifacts')/(slug+'-review')
    review.mkdir(parents=True, exist_ok=False)
    viewer = Path('artifacts')/('three-viewer-'+slug)
    (review/'selected-runs.json').write_text(json.dumps(selected, indent=2)+'\n')
    table = ''.join(f'<tr><td>{who}</td><td>{scenario}</td><td>{s["survived_30s"]}/10</td><td>{s["survivors_with_two_second_stable_tail"]}/10</td><td>{s["mean_episode_forward_speed_mps"]:.3f}</td></tr>'
                    for who in ('baseline','candidate') for scenario,s in decision[who].items())
    link = lambda path:html.escape(os.path.relpath(path, review), quote=True)
    (review/'index.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Recovery curriculum · Longer evaluation</title><style>:root{{color-scheme:dark;font:16px/1.5 system-ui;background:#10171c;color:#e0e9eb}}body{{max-width:1100px;margin:auto;padding:24px}}a{{color:#91d7d4}}td,th{{padding:10px;border-bottom:1px solid #44606b}}</style>
<h1>Does recovery last?</h1><p>Additional 30-second development gates: <strong>{'PASS' if decision['passed'] else 'FAIL'}</strong>.</p>
<p><a href="{link(viewer/'index.html')}">Selected interactive comparisons and complete falls</a> · <a href="{link(root/'report.json')}">All measurements</a></p>
<table><tr><th>Controller</th><th>Condition</th><th>Survive 30 s</th><th>Survive with ≥2 s stable tail</th><th>Mean forward speed, m/s</th></tr>{table}</table>
<p>All candidate recordings reproduce their saved 16-second prefixes exactly. Reference recordings are reused without rerunning them. No final tests or automatic model promotion. Finite development performance is not proof of general robustness.</p></html>''')
    run('export-viewer', [sys.executable, '-u', '-B', '-m', 'human_fly.three_export', '--runs', str(review/'selected-runs.json'),
        '--output', str(viewer), '--body', 'full', '--hide-tendons', '--review', str(review/'index.html')])
    run('browser-viewer', ['node', 'scripts/check_fullbody_viewer.mjs', str(viewer)])
    assert json.loads((viewer/'browser-check.json').read_text())['passed']
    (pilot/'overall-review.json').write_text(json.dumps({
        'qualified':decision['passed'], 'shared_16s_and_nearby_passed':True,
        'endurance_passed':decision['passed'], 'checkpoint_sha256':result['checkpoint_sha256'],
        'endurance_evidence':str(root/'report.json'), 'viewer':str(viewer/'index.html'),
        'scope':'All declared development gates and actual viewer checks complete; no final tests or automatic promotion.'}, indent=2)+'\n')
    print(json.dumps(decision), flush=True)


if __name__ == '__main__':
    main()
