"""New target routing on fitting snapshots; no integration or training."""
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from human_fly.free_teacher import reference_fields
from human_fly.runtime import ZONE
from human_fly.sequence_bank import digest, write_json
from human_fly.teacher_distillation import TeacherWorld, state
from human_fly.teacher_reference_edits import SpeedTransition, edited_reference_fields, edited_teacher_action
from scripts.search_balance_primitives import PINS, PAUSE_SHA

ROOT = Path('artifacts/verification/reference-speed-interface-20261106')
SOURCES = ['human_fly/teacher_reference_edits.py', 'tests/test_teacher_reference_edits.py',
           'scripts/qualify_reference_speed_interface.py', 'ops/reference-speed-interface-20261106.md',
           'human_fly/teacher_distillation.py', 'human_fly/free_teacher.py',
           'human_fly/observations.py', 'human_fly/stage0.py',
           '/home/mark/tmp/human-fly/sources/msgym/msgym/envs/imitation_trajectory.py']


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Qualification requires CUDA hidden')
    if digest('ops/work-paused.md') != PAUSE_SHA:
        raise RuntimeError('Pause state changed')
    ROOT.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(passed=False, physical_decisions=0, optimizer_updates=0, teacher_calls=0,
                  time=datetime.now(ZONE).isoformat(), source_sha256={p: digest(p) for p in SOURCES},
                  pin_sha256={p: digest(p) for p in PINS}, cases=[])
    write_json(ROOT/'started.json', report)
    world = None
    try:
        assert report['pin_sha256'] == PINS
        torch.set_num_threads(1)
        world = TeacherWorld()
        for seed, index in ((20, 183), (21, 209)):
            world.reset(seed, index)
            before = state(world.model, world.data)
            measured = asdict(world.measurement)
            student = world.observe().copy()
            count = world.normalization.obs_rms.count
            original = world.teacher_action()
            zero = edited_teacher_action(world, SpeedTransition())
            np.testing.assert_array_equal(original, zero)
            refs = reference_fields(world.base, world.data.time, world.initial_reference, world.trajectory)
            identity = edited_reference_fields(world.base, world.data.time, world.initial_reference,
                                               world.trajectory, world.origin_time, SpeedTransition())
            for a, b in zip(refs, identity):
                np.testing.assert_array_equal(a, b)
            raw = world.adapter.observe(world.data, world.measurement, *refs)
            prefix = len(raw)-6*85-refs[2].size
            effects = []
            actual_origin = world.origin_time
            for elapsed in (0., .5, 1., 1.8):
                if digest('ops/work-paused.md') != PAUSE_SHA:
                    raise RuntimeError('Pause state changed')
                world.origin_time = float(world.data.time)-elapsed
                plan = SpeedTransition(rate=.6)
                edited = edited_reference_fields(world.base, world.data.time, world.initial_reference,
                                                world.trajectory, world.origin_time, plan)
                changed = world.adapter.observe(world.data, world.measurement, *edited)
                np.testing.assert_array_equal(changed[:prefix], raw[:prefix])
                action = edited_teacher_action(world, plan)
                assert action.shape == (700,) and np.isfinite(action).all() and np.max(abs(action)) <= 1.000001
                if elapsed == 0.:
                    np.testing.assert_array_equal(action, original)
                effects.append(dict(elapsed=elapsed,
                    reference_max_delta=float(np.max(abs(changed[prefix:]-raw[prefix:]))),
                    action_max_delta=float(np.max(abs(action-original)))))
            world.origin_time = actual_origin
            assert any(x['reference_max_delta'] > 0 for x in effects)
            assert any(x['action_max_delta'] > 0 for x in effects)
            np.testing.assert_array_equal(state(world.model, world.data), before)
            np.testing.assert_array_equal(world.observe(), student)
            for key, value in measured.items():
                np.testing.assert_array_equal(getattr(world.measurement, key), value)
            assert world.normalization.obs_rms.count == count and not world.normalization.training
            report['cases'].append(dict(seed=seed, index=index, source=world.sources[seed],
                exact_identity=True, unchanged_plant_measurement_student=True, effects=effects))
        assert world.decisions == 0 and world.teacher_calls <= 20
        assert {p: digest(p) for p in SOURCES} == report['source_sha256']
        assert {p: digest(p) for p in PINS} == PINS
        report.update(passed=True, scope='Target routing only; no integration, acquisition, labels or recovery claim')
    except BaseException as exc:
        report['error'] = repr(exc)
        write_json(ROOT/'failure.json', dict(error=repr(exc)))
        raise
    finally:
        if world is not None:
            report.update(teacher_calls=world.teacher_calls, physical_decisions=world.decisions)
            world.close()
        report['elapsed_seconds'] = time.monotonic()-started
        write_json(ROOT/'report.json', report)
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
