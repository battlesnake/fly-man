"""Native std-aware optimizer continuation and measured excitation spread."""
import copy
from datetime import datetime
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from human_fly.free_mocap import MotionEnv
from human_fly.mocap_learning import TRAIN_IDS
from human_fly.runtime import ZONE
from human_fly.stage0 import sha256
from scripts.qualify_mocap_learning import exact
from scripts.train_free_mocap import QUAL as PARENT
from scripts.train_mocap_repertoire import load_anchors
from scripts.train_broad_mocap import Learner, QUAL, VERSION, STD


def main():
    QUAL.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.set_num_threads(2)
    parent = json.loads((PARENT/'report.json').read_text())
    assert parent['passed']
    for path, digest in parent['source_sha256'].items():
        assert sha256(Path(path)) == digest, path
    sources = dict(parent['source_sha256'])
    for p in ('scripts/train_broad_mocap.py', 'scripts/review_broad_mocap.py',
              'scripts/qualify_broad_mocap.py', str(PARENT/'report.json')):
        sources[p] = sha256(Path(p))
    report = dict(passed=False, created_at=datetime.now(ZONE).isoformat(), version=VERSION,
                  source_sha256=sources, exploration_std=STD)
    try:
        for name, digest in parent['artifacts'].items():
            assert sha256(PARENT/name) == digest
            if name != 'initializer.pt':
                shutil.copy2(PARENT/name, QUAL/name)
        initial = torch.load(PARENT/'initializer.pt', map_location='cpu', weights_only=True)
        initial.update(algorithm=VERSION, exploration_std=STD)
        torch.save(initial, QUAL/'initializer.pt')
        learner = Learner(initial, load_anchors(QUAL))
        # Fresh initializer only; no failed actor or development inference.
        env = MotionEnv()
        observations = [env.reset(clip, 1., .237*env.references[clip].duration) for clip in TRAIN_IDS]
        rng = torch.Generator().manual_seed(1811)
        spread = []
        with torch.no_grad():
            mean = learner.actor.latent_actions(torch.from_numpy(np.asarray(observations)))
            noise = torch.randn((256, *mean.shape), generator=rng)
            for std in (.04, STD):
                raw = mean[None]+std*noise
                actions = learner.actor.expand_actions(raw.clamp(-1, 1).reshape(-1, 138)).reshape(256, 7, 700)
                excitation = torch.sigmoid(5*(actions-.5))
                spread.append(dict(std=std, raw_clipping_fraction=float((raw.abs()>1).float().mean()),
                                   mean_excitation_std=float(excitation.std(0).mean()),
                                   mean_excitation=float(excitation.mean())))
        for _ in range(4):
            learner.warmup()
        first = learner.optimize(learner.collect(128))
        assert first['distance'] <= .02
        middle = copy.deepcopy(learner.checkpoint())
        torch.save(middle, QUAL/'engineering-128.pt')
        learner.restore(middle)
        batch = learner.collect(128)
        second = learner.optimize(batch)
        expected = copy.deepcopy(learner.checkpoint())
        learner.restore(torch.load(QUAL/'engineering-128.pt', map_location='cpu', weights_only=True))
        repeated_batch = learner.collect(128)
        exact(batch, repeated_batch)
        exact(second, learner.optimize(repeated_batch))
        exact(expected, learner.checkpoint())
        assert learner.step == learner.returned == 256 and learner.std == STD
        try:
            learner.restore({**middle, 'exploration_std':.04})
            raise AssertionError('Wrong std was accepted')
        except ValueError:
            pass
        learner.restore(middle)
        full = learner.optimize(learner.collect(512))
        assert full['distance'] <= .02
        report.update(passed=True, artifacts={n:sha256(QUAL/n) for n in parent['artifacts']},
                      updates=[first, second, full], excitation_spread=spread,
                      actual_native_decisions=896, optimizer_rng_continuation_exact=True,
                      wrong_std_restore_refused=True, full_batch_checked=True,
                      engineering_weights_discarded=True, elapsed_seconds=time.monotonic()-started,
                      scope='New exploration/optimizer method only; prior body/reset/data qualification reused. No learned skill admission.')
        print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'}), flush=True)
    except BaseException as exc:
        report['error'] = repr(exc)
        (QUAL/'failure.json').write_text(json.dumps({'error':repr(exc)})+'\n')
        raise
    finally:
        (QUAL/'report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
