"""Actual native qualification of the separately versioned free-root learner."""
import copy
from datetime import datetime
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from human_fly.free_mocap import MotionEnv, PREPARED, BODY, VERSION, physical_state
from human_fly.mocap_learning import TRAIN_IDS, InvalidPhysics
from human_fly.runtime import ZONE
from human_fly.stage0 import sha256
from scripts.qualify_mocap_learning import exact
from scripts.train_mocap_repertoire import load_anchors
from scripts.train_free_mocap import Learner, RecordedEnv, QUAL
from scripts.train_mocap_repertoire_guarded import METHOD


def main():
    started = time.monotonic()
    QUAL.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    prepared = json.loads((PREPARED/'report.json').read_text())
    parent_path = Path('artifacts/verification/mocap-bounded-learning-20261104/report.json')
    parent = json.loads(parent_path.read_text())
    assert prepared['passed'] and parent['passed']
    sources = {**parent['source_sha256'], **prepared['source_sha256']}
    for path, digest in sources.items():
        assert sha256(Path(path)) == digest, path
    paths = ['scripts/train_free_mocap.py', 'scripts/review_free_mocap.py',
             'scripts/review_mocap_repertoire.py', 'scripts/qualify_free_mocap_learning.py',
             str(PREPARED/'report.json'), str(BODY), str(parent_path)]
    paths += [x['reference'] for x in prepared['clips']]
    paths += [str(PREPARED/n) for n in ('initializer.pt', 'anchors.npz', 'normalization.npz')]
    sources.update({p: sha256(Path(p)) for p in paths})
    report = dict(passed=False, created_at=datetime.now(ZONE).isoformat(), version=VERSION,
                  method=METHOD, source_sha256=sources, body_sha256=sha256(BODY))
    try:
        for name, digest in prepared['artifacts'].items():
            assert sha256(PREPARED/name) == digest
            shutil.copy2(PREPARED/name, QUAL/name)
        env = MotionEnv()
        resets = []
        for clip in TRAIN_IDS:
            for rate in (.9, 1.1):
                phase = .2*env.references[clip].duration
                observation = env.reset(clip, rate, phase)
                initial = env.snapshot()
                env.data.time += 100
                env.phase = env.reference.duration
                np.testing.assert_array_equal(observation, env.observe())
                env.data.time = 0
                env.phase = phase
                env.data.qpos[3:7] *= -1
                env.refresh(env.data)
                np.testing.assert_allclose(observation, env.observe(), atol=1e-6, rtol=0)
                env.reset(clip, rate, phase)
                np.testing.assert_array_equal(initial, env.snapshot())
                raw = physical_state(env.model, env.data, env.key_ids)
                clipped = float(np.mean(np.abs((raw-env.mean)/np.sqrt(env.var+1e-8)) > 10))
                assert clipped < .05
                assert env.critic_observe(observation).shape == (2477,)
                for _ in range(3):
                    env.step(np.zeros(700))
                assert abs(env.data.time-.06) < 1e-10
                resets.append(dict(clip=clip, rate=rate, exact_reset=True,
                                   teacher_clock_independent=True, quaternion_sign_independent=True,
                                   clipping_fraction=clipped, native_decisions=3))

        # Recorder must not change physics; also exercise its error serialization.
        recording = QUAL/'recorder-engineering'
        recording.mkdir()
        wrapped = RecordedEnv(recording)
        exact(env.reset('walk', 1., .2), wrapped.reset('walk', 1., .2))
        for _ in range(3):
            exact(env.step(np.zeros(700)), wrapped.step(np.zeros(700)))
            exact(env.snapshot(), wrapped.snapshot())
        def injected_failure(action):
            raise InvalidPhysics(wrapped.snapshot(), wrapped.snapshot(), np.zeros(8, dtype=int))
        wrapped.env.step = injected_failure
        try:
            wrapped.step(np.zeros(700))
            raise AssertionError('Expected injected exception')
        except InvalidPhysics:
            metadata = json.loads((recording/'failure-episode.json').read_text())
            assert metadata['clip'] == 'walk' and metadata['rate'] == 1.
            with np.load(recording/'failure-prefix.npz') as a:
                assert len(a['muscle_action']) == 4
        (recording/'INJECTED-ENGINEERING-ONLY.txt').write_text('Injected exception; no numerical fault occurred.\n')

        saved = torch.load(QUAL/'initializer.pt', map_location='cpu', weights_only=True)
        anchors = load_anchors(QUAL)
        learner = Learner(saved, anchors)
        with torch.no_grad():
            x = anchors[0][:2]
            silence = learner.actor(x, silence_readout=True)
            torch.testing.assert_close(silence[0], silence[1], atol=0, rtol=0)
            assert not torch.equal(learner.actor(x), silence)
        for _ in range(4):
            learner.warmup()
        first = learner.optimize(learner.collect(128))
        assert first['accepted'] and first['distance'] <= .02
        middle = copy.deepcopy(learner.checkpoint())
        torch.save(middle, QUAL/'engineering-128.pt')
        learner.restore(middle)
        batch = learner.collect(128)
        second = learner.optimize(batch)
        expected = copy.deepcopy(learner.checkpoint())
        learner.restore(torch.load(QUAL/'engineering-128.pt', map_location='cpu', weights_only=True))
        repeated_batch = learner.collect(128)
        exact(batch, repeated_batch)
        repeated = learner.optimize(repeated_batch)
        exact(second, repeated)
        exact(expected, learner.checkpoint())
        assert learner.step == learner.returned == 256 and second['distance'] <= .02
        assert expected['algorithm'] == VERSION and expected['optimizer_method'] == METHOD

        # Real review rollout on a training clip, only an untrained initializer.
        # This exercises API/trace/fall wiring, not candidate admission or selection.
        import scripts.review_free_mocap as wrapper
        wrapper.configure()
        assert wrapper.review.QUAL == QUAL and wrapper.review.VERSION == VERSION
        folder = QUAL/'review-engineering-training-walk'
        folder.mkdir()
        from human_fly.imitation import checkpoint_policy
        actor = checkpoint_policy(saved, backend='compiled').eval()
        trial = wrapper.review.rollout(actor, env, 'walk', 1., folder)
        assert trial['invalid'] is None
        with np.load(folder/'traces.npz') as a:
            assert a['qpos'].shape[1] == 86 and a['model_markers'].shape[1:] == (17, 3)
            review_decisions = len(a['actions'])

        report.update(passed=True, artifacts=prepared['artifacts'], reset_checks=resets,
                      updates=[first, second], actual_optimizer_decisions=384,
                      actual_reset_recorder_decisions=48, engineering_review_decisions=review_decisions,
                      optimizer_rng_continuation_exact=True, graph_silencing_checked=True,
                      recorder_physics_exact=True, injected_error_recording_checked=True,
                      review_trial=trial, engineering_weights_discarded=True,
                      elapsed_seconds=time.monotonic()-started,
                      scope='Native interface/optimizer/review engineering only; no learned skill or physical admission.')
        print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','reset_checks','review_trial')}), flush=True)
    except BaseException as exc:
        report['error'] = repr(exc)
        (QUAL/'failure.json').write_text(json.dumps({'error':repr(exc)})+'\n')
        raise
    finally:
        (QUAL/'report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
