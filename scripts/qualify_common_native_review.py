"""Seal prospective cases and verify new recorder, without endpoint selection."""
import argparse
import gc
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from human_fly.common_evaluation import cases, VERSION
from human_fly.common_native_review import ReviewWorld, load_actor, record_case, raw_input, Mechanics
from human_fly.sequence_bank import digest, write_json
from human_fly.teacher_distillation import state

OUTPUT = Path('artifacts/verification/common-native-review-20261106')
QUAL = Path('artifacts/verification/common-students-cuda-20261106')
PREP = Path('artifacts/repertoire/common-students-20261106/prepared')
SOURCES = ['human_fly/common_evaluation.py', 'human_fly/common_native_review.py',
           'scripts/qualify_common_native_review.py', 'tests/test_common_evaluation.py',
           'ops/common-student-physical-review-20261106.md', 'human_fly/teacher_distillation.py',
           'human_fly/free_mocap.py', 'human_fly/free_balance_features.py', 'human_fly/foot_feedback.py',
           'human_fly/steps.py', 'human_fly/balance.py', 'human_fly/sequence_bank.py',
           'human_fly/common_students.py', 'human_fly/evaluation_statistics.py']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    root = args.output; root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(passed=False, endpoint_trials=0, physical_decisions=0, cases=500, models={})
    world = None
    try:
        torch.set_num_threads(1)
        qualified = json.loads((QUAL/'report.json').read_text())
        assert qualified['passed']
        for p, h in qualified['source_sha256'].items(): assert digest(p) == h, p
        matrix = cases()
        write_json(root/'cases.json', dict(version=VERSION, horizon_seconds=30., cases=matrix,
                                         declared_before_endpoint_physics=True))
        world = ReviewWorld()
        # Pin source files without integrating any held-out development starts.
        report['development_sources'] = {str(s): world.sources[s] for s in range(40, 50)}
        for item in report['development_sources'].values():
            assert digest(item['path']) == item['sha256']
        for kind in ('mlp', 'gru', 'graph'):
            # Existing discarded engineering snapshots are useful for recorder
            # parity only; these weights never initialize any production actor.
            actor, _ = load_actor(QUAL/(kind+'-engineering-8.pt'), PREP/'normalization.npz')
            case = dict(id='engineering-'+kind, pair=-1, condition='lateral', source_seed=10,
                        source_index=100, rng_seed=61106500, pulses=[dict(start_tick=2,
                        duration_ticks=5, body='humerus_r', force=[0., 30., 0.])])
            world.set_case(case)
            initial = state(world.model, world.data)
            raw = raw_input(world)
            Mechanics(world).sample(world)
            np.testing.assert_array_equal(initial, state(world.model, world.data))
            np.testing.assert_array_equal(raw, raw_input(world))
            hidden, actions, states = None, [], []
            for _ in range(12):
                with torch.inference_mode(): action, hidden = actor.step(torch.from_numpy(raw_input(world))[None], hidden)
                actions.append(action[0].numpy().copy())
                world.step(actions[-1]); states.append(world.data.qpos.copy())
            report['physical_decisions'] += 12
            expected_final = state(world.model, world.data)
            result = record_case(world, actor, case, root/kind, horizon_ticks=12, engineering=True)
            report['physical_decisions'] += result['decisions']
            assert result['invalid'] is None and result['decisions'] == 12 and result['teacher_calls'] == 0
            with np.load(root/kind/'traces.npz') as trace:
                np.testing.assert_array_equal(trace['action'], actions)
                np.testing.assert_array_equal(trace['qpos'][1:], states)
                np.testing.assert_array_equal(trace['final_integration_state'], expected_final)
                np.testing.assert_allclose(trace['foot_load_time'], trace['time'][1:]-.002, rtol=0, atol=1e-12)
                np.testing.assert_allclose(trace['force'].sum(0)*.02, [0., 3., 0.], rtol=0, atol=1e-12)
            report['models'][kind] = dict(exact_action_qpos_final_parity=True,
                diagnostics_leave_live_state_unchanged=True, fresh_episode_hidden_reset=True, decisions=24)
            del actor; gc.collect()
        # Exercise the short-qualified actor and save any fall as engineering
        # evidence, not a performance trial. A no-fall case is reported honestly.
        actor, _ = load_actor(QUAL/'graph-engineering-8.pt', PREP/'normalization.npz')
        case = dict(id='engineering-fall', pair=-1, condition='calm', source_seed=11,
                    source_index=100, rng_seed=61106501, pulses=[])
        tail = record_case(world, actor, case, root/'fall', horizon_ticks=100, engineering=True)
        report['physical_decisions'] += tail['decisions']
        if tail['first_failure_time'] is not None and tail['invalid'] is None:
            assert abs(tail['recorded_seconds']-tail['first_failure_time']-1.5) < 1e-8
        report['engineering_fall'] = tail
        assert world.teacher_calls == 0
        report.update(passed=True, cases_sha256=digest(root/'cases.json'),
                      source_sha256={p: digest(p) for p in SOURCES},
                      qualification_sha256=digest(QUAL/'report.json'),
                      normalization_sha256=digest(PREP/'normalization.npz'),
                      production_weights=False)
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        if world is not None: world.close()
        report['elapsed_seconds'] = time.monotonic()-started
        write_json(root/'report.json', report)


if __name__ == '__main__': main()
