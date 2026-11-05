"""Method-specific native/optimizer check; reuse sealed v1 data and reset tests."""
import copy
from datetime import datetime
import json
from pathlib import Path
import shutil
import time

import torch

from human_fly.stage0 import sha256
from human_fly.runtime import ZONE
from scripts.train_mocap_repertoire import QUAL as PARENT, load_anchors
from scripts.train_mocap_repertoire_guarded import QUAL, GuardedLearner, METHOD
from scripts.qualify_mocap_learning import exact


def main():
    QUAL.mkdir(parents=True, exist_ok=False); started = time.monotonic(); torch.set_num_threads(2)
    parent = json.loads((PARENT/'report.json').read_text()); assert parent['passed']
    for path, digest in parent['source_sha256'].items(): assert sha256(Path(path)) == digest
    report = {'passed': False, 'method': METHOD, 'parent_qualification_sha256': sha256(PARENT/'report.json'),
              'created_at': datetime.now(ZONE).isoformat(), 'source_sha256': dict(parent['source_sha256'])}
    for path in ('human_fly/bounded_update.py', 'scripts/train_mocap_repertoire_guarded.py',
                 'scripts/qualify_mocap_bounded_learning.py'):
        report['source_sha256'][path] = sha256(Path(path))
    try:
        for name in ('initializer.pt', 'anchors.npz', 'normalization.npz'):
            assert sha256(PARENT/name) == parent['artifacts'][name]
            shutil.copy2(PARENT/name, QUAL/name)
        saved = torch.load(QUAL/'initializer.pt', map_location='cpu', weights_only=True)
        learner = GuardedLearner(saved, load_anchors(QUAL))
        for _ in range(4): learner.warmup()
        first = learner.optimize(learner.collect(128))
        assert first['accepted'] and first['distance'] <= .02
        middle = copy.deepcopy(learner.checkpoint()); torch.save(middle, QUAL/'engineering-128.pt')
        learner.restore(middle); batch = learner.collect(128); second = learner.optimize(batch)
        expected = copy.deepcopy(learner.checkpoint())
        learner.restore(torch.load(QUAL/'engineering-128.pt', map_location='cpu', weights_only=True))
        again = learner.collect(128); exact(batch, again)
        repeated = learner.optimize(again); exact(second, repeated); exact(expected, learner.checkpoint())
        assert learner.step == learner.returned == 256 and second['distance'] <= .02
        report.update(passed=True, artifacts={name: sha256(QUAL/name) for name in parent['artifacts']},
                      updates=[first, second], actual_native_decisions=384,
                      optimizer_rng_continuation_exact=True, engineering_weights_discarded=True,
                      elapsed_seconds=time.monotonic()-started,
                      scope='New bounded whole-batch optimizer qualification only. No new data prep or physical skill admission.')
        print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}), flush=True)
    except BaseException as exc:
        report['error'] = repr(exc); (QUAL/'failure.json').write_text(json.dumps({'error': repr(exc)})+'\n'); raise
    finally: (QUAL/'report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__': main()
