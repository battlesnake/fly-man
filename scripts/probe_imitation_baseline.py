"""Bounded fresh CPU cost/resume probe; all weights discarded from production."""
import argparse
import json
from pathlib import Path
import time
import traceback
import numpy as np
import torch
from human_fly.common_data_packing import digest
from human_fly.common_students import tensor_differences
from human_fly.imitation_baseline import load_data, make_learner, evaluate, SPLIT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(passed=False, engineering_only=True, physical_decisions=0, teacher_queries=0, gpu_used=False)
    started = time.monotonic()
    try:
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
        spec, raw, target = load_data()
        learner = make_learner(spec, raw, target, seed=81108001)
        selected = {name: rows[:8] for name,rows in spec['partitions'].items()}
        fixture_rows = selected['train'][:2]
        np.savez(args.output/'training-fixture.npz',
                 raw_x=np.stack([raw[r['offset']:r['offset']+r['rows']] for r in fixture_rows]),
                 teacher_group=np.stack([target[r['offset']:r['offset']+r['rows']] for r in fixture_rows]))
        report['training_fixture_sha256'] = digest(args.output/'training-fixture.npz')
        report['training_fixture_episodes'] = [r['episode'] for r in fixture_rows]
        report['diagnostic_episodes'] = {k:[r['episode'] for r in v] for k,v in selected.items()}
        report['before'] = {k:evaluate(learner.actor, raw,target,rows) for k,rows in selected.items()}
        updates_started = time.monotonic()
        for _ in range(32): learner.update()
        report['update_seconds'] = time.monotonic()-updates_started
        checkpoint = args.output/'discarded-engineering.pt'
        torch.save(learner.checkpoint(), checkpoint)
        expected_metrics = [learner.update() for _ in range(2)]
        expected = learner.checkpoint()
        restored = make_learner(spec,raw,target,seed=81108001)
        restored.restore(torch.load(checkpoint,weights_only=True))
        actual_metrics = [restored.update() for _ in range(2)]
        differences = tensor_differences(expected,restored.checkpoint())
        if differences or actual_metrics != expected_metrics: raise ValueError(str(differences or 'metric mismatch'))
        report['after'] = {k:evaluate(restored.actor,raw,target,rows) for k,rows in selected.items()}
        report.update(passed=True, actual_discarded_updates=36, endpoint_updates=34,
                      exact_disk_restore=True, full_partition_evaluation=False,
                      split_sha256=digest(SPLIT/'report.json'), checkpoint_sha256=digest(checkpoint),
                      source_sha256={p:digest(p) for p in ('human_fly/imitation_baseline.py', 'human_fly/common_fit.py',
                          'human_fly/common_students.py', __file__)},
                      scope='Cost and integration only. First eight episodes per partition are not full validation or selected model evidence.')
    except BaseException as e:
        report.update(error=repr(e), traceback=traceback.format_exc()); raise
    finally:
        report['elapsed_seconds'] = time.monotonic()-started
        (args.output/('report.json' if report['passed'] else 'failure.json')).write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)


if __name__ == '__main__': main()
