"""Saved-state input audit only: no actor, training, or dynamics steps."""
from datetime import datetime
import argparse
import json
import os
from pathlib import Path
import shutil
import time

import mujoco
import numpy as np
import torch

from human_fly.stage0 import load_components, sha256, source_manifest
from human_fly.runtime import ZONE


KEEP = ('qpos', 'qvel', 'act', 'actuator_length', 'actuator_velocity', 'key_xpos')


def physical_vector(parts):
    """Draft world-frame physical schema; not a trained/normalized policy input."""
    fields = []
    for name in KEEP:
        values = np.asarray(parts[name]).reshape(-1)
        if name == 'qpos':
            # Pinned horizontal slide coordinates; keep height and all angles.
            values = np.delete(values, [0, 2])
        fields.append(values)
    result = np.concatenate(fields).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite physical observation')
    return result


def integration_state(model, data):
    kind = mujoco.mjtState.mjSTATE_INTEGRATION
    values = np.empty(mujoco.mj_stateSize(model, kind))
    mujoco.mj_getState(model, data, values, kind)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('artifacts/verification/reference-free-inputs-v2-20261104'))
    args = parser.parse_args()
    assert os.environ.get('HUMAN_FLY_DEVICE') == 'cpu' and torch.version.cuda is None
    torch.set_num_threads(2)
    started = time.monotonic()
    root = args.output
    root.mkdir(exist_ok=False)
    shutil.copy2(__file__, root / 'source.py')
    shutil.copy2('ops/reference-free-repertoire-20261104.md', root / 'spec.md')
    normalizer = None
    checks = []
    try:
        env, normalizer, _, _ = load_components('zero', False, 30, 'full')
        # Upstream initializes init_time/reference caches at reset, not construction.
        # This reset is preparation only; every audited physical state is restored.
        env.reset(seed=20261104)
        base = env.unwrapped
        for joint, address in (('pelvis_tz', 0), ('pelvis_tx', 2)):
            assert base.model.joint(joint).qposadr[0] == address
        fields = None
        traces = sorted(Path('artifacts/verification/mechanical-actor-20261104/zero').glob('*/*/traces.npz'))
        assert len(traces) == 4
        for path in traces:
            with np.load(path) as trace:
                for index in (0, 70, 150):
                    mujoco.mj_setState(base.model, base.data, trace['integration_state'][index], mujoco.mjtState.mjSTATE_INTEGRATION)
                    mujoco.mj_fwdPosition(base.model, base.data)
                    mujoco.mj_fwdVelocity(base.model, base.data)
                    before = integration_state(base.model, base.data)
                    raw, parts = base._get_obs()
                    expected = physical_vector(parts)
                    sizes = {k: int(np.asarray(v).size) for k, v in parts.items()}
                    if fields is None:
                        fields = sizes
                    assert sizes == fields and sum(sizes.values()) == 3601
                    np.testing.assert_array_equal(before, integration_state(base.model, base.data))
                    # Mutate only excluded conditioning and clock, then restore.
                    names = ('qpos_ref', 'xpos_ref', 'qpos_ref_future', 'key_xpos_ref', 'init_time')
                    saved = {name: getattr(base, name) for name in names}
                    saved_time = float(base.data.time)
                    try:
                        for mode in ('clock_shift', 'reference_nan', 'reference_offset'):
                            for name, value in saved.items():
                                setattr(base, name, value)
                            base.data.time = saved_time
                            if mode == 'clock_shift':
                                base.init_time = float(saved['init_time']) + 17.25
                                base.data.time = saved_time + 23.75
                            else:
                                for name in ('qpos_ref', 'xpos_ref', 'qpos_ref_future'):
                                    old = np.asarray(saved[name])
                                    setattr(base, name, np.full_like(old, np.nan) if mode == 'reference_nan' else old + np.arange(old.size).reshape(old.shape) + 7.)
                            altered, alternate_parts = base._get_obs()
                            np.testing.assert_array_equal(physical_vector(alternate_parts), expected)
                            if mode != 'clock_shift':
                                assert not np.array_equal(altered, raw)
                            checks.append({'trace': str(path), 'frame': index, 'intervention': mode, 'physical_input_exact': True})
                    finally:
                        for name, value in saved.items():
                            setattr(base, name, value)
                        base.data.time = saved_time
                    np.testing.assert_array_equal(before, integration_state(base.model, base.data))
        assert len(checks) == 36
        reference_fields = ('qpos_ref', 'qpos_ref_future', 'key_xpos_ref')
        report = {'passed': True, 'created_at': datetime.now(ZONE).isoformat(),
                  **source_manifest('full'), 'raw_field_sizes': fields,
                  'explicit_reference_values': sum(fields[k] for k in reference_fields),
                  'draft_physical_values': len(expected), 'kept_fields': list(KEEP),
                  'dropped_qpos_addresses': [0, 2], 'checks': checks,
                  'trace_sha256': {str(p): sha256(p) for p in traces},
                  'physical_steps': 0, 'learned_updates': 0,
                  'elapsed_seconds': time.monotonic() - started,
                  'scope': 'Raw physical input prototype independent of reference/clock mutations on 12 saved states. No policy, normalizer, goal command, mechanical feature integration or walking qualification.'}
        (root / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({k: report[k] for k in ('passed', 'raw_field_sizes', 'explicit_reference_values', 'draft_physical_values', 'physical_steps', 'elapsed_seconds', 'scope')}), flush=True)
    except BaseException as exc:
        (root / 'failure.json').write_text(json.dumps({'error': repr(exc), 'completed_checks': len(checks)}) + '\n')
        raise
    finally:
        if normalizer is not None:
            normalizer.close()


if __name__ == '__main__':
    main()
