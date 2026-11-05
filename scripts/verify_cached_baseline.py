"""Check two opened development recordings after the observation-path change."""
import json
from pathlib import Path
import numpy as np
from human_fly.stage0 import record_episode, sha256, source_manifest


def verify(env, normalizer, student, config):
    root = Path('artifacts/verification/cached-zero-actor-20261102')
    root.mkdir(parents=True, exist_ok=False)
    original = Path('artifacts/recovery/qualified-imitation-20261031/300k/development')
    manifest = source_manifest('full')
    retained = json.loads(Path('configs/retained-controller.json').read_text())
    manifest.update(config=config, checkpoint=student.checkpoint,
        checkpoint_sha256=sha256(Path(student.checkpoint)), script_sha256=sha256(Path(__file__)))
    (root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (root/Path(__file__).name).write_text(Path(__file__).read_text())
    comparisons = []
    for scenario, seed in [('calm', 105), ('sequence-0.1', 104)]:
        saved = json.loads((original/scenario/'manifest.json').read_text())
        assert saved['checkpoint_sha256'] == retained['checkpoint_sha256']
        for key in ('msgym_commit', 'body_commit', 'files', 'versions'):
            assert saved[key] == manifest[key], key
        assert config == saved['config']
        out = root/scenario/f'seed-{seed}'
        metrics = record_episode(env, normalizer, student, 'student', seed, out, 800, 0, False,
            cycle_frame=1, disturbance_config=saved['disturbances'], continue_after_failure=True, aligned_balance=True)
        old = original/scenario/f'seed-{seed}/traces.npz'
        with np.load(old) as a, np.load(out/'traces.npz') as b:
            for key in ('qpos', 'qvel', 'act', 'policy_action', 'reference_target', 'state_time', 'external_wrench'):
                np.testing.assert_array_equal(a[key], b[key], err_msg=key)
            np.testing.assert_array_equal(a['policy_observation'], b['policy_observation'][:, :3601])
        comparisons.append({'scenario': scenario, 'seed': seed, 'control_frames': metrics['steps'],
            'native_state_and_actions_bit_identical': True, 'cached_trace_sha256': sha256(old),
            'converted_trace_sha256': sha256(out/'traces.npz')})
        print(json.dumps({'cached_baseline_verified': comparisons[-1]}), flush=True)
    report = {'comparisons': comparisons,
        'scope': 'Identity audit of already-opened development recordings using the zero initializer. No fitting, new evaluation seeds, or candidate selection.'}
    (root/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    return report
