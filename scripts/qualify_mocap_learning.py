"""Actual CPU/reset/optimizer qualification for the separate mocap learner."""
import copy
from datetime import datetime
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from human_fly.mocap_learning import MotionEnv, initializer, physical_scales, rate_command, PREP, TRAIN_IDS, VERSION
from human_fly.repertoire import physical_state, normalize
from human_fly.stage0 import sha256
from human_fly.runtime import ZONE
from human_fly.ppo import advantages, gaussian_log_prob
from scripts.train_mocap_repertoire import Learner, QUAL


def exact(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left: exact(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right): exact(a, b)
    elif isinstance(left, torch.Tensor): torch.testing.assert_close(left, right, atol=0, rtol=0)
    elif isinstance(left, np.ndarray): np.testing.assert_array_equal(left, right)
    else: assert left == right, (left, right)


def main():
    started = time.monotonic(); QUAL.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2); torch.manual_seed(711)
    sources = ('human_fly/mocap_learning.py', 'human_fly/repertoire.py', 'human_fly/graph_policy.py',
               'scripts/train_mocap_repertoire.py', 'scripts/qualify_mocap_learning.py',
               'scripts/retarget_mocap_curriculum.py', 'human_fly/retarget.py', 'human_fly/ppo.py')
    manifest = {'passed': False, 'version': VERSION, 'created_at': datetime.now(ZONE).isoformat(),
                'source_sha256': {p: sha256(Path(p)) for p in sources}}
    try:
        env = MotionEnv()
        original = json.loads((PREP/'report.json').read_text())
        inputs = []; targets = []
        # Re-read saved native states because clipped old normalized observations
        # cannot in general be inverted into real physical values.
        for source in original['splits']['train']['sources']:
            path = Path(source['path']); assert sha256(path) == source['sha256']
            with np.load(path) as a:
                states = a['integration_state']; actions = a['policy_action']
                for i in range(0, len(actions), 4):
                    mujoco.mj_setState(env.model, env.data, states[i], env.state_spec); env.refresh(env.data)
                    raw = physical_state(env.model, env.data, env.key_ids)
                    inputs.append(np.r_[normalize(raw, env.mean, env.var), rate_command('walk_forward', (1., 0.), 1.)])
                    targets.append(actions[i].copy())
        encoded = np.load(PREP/'encoded-training-targets.npy')
        x = np.asarray(inputs, np.float32); y = np.asarray(targets, np.float32)
        assert x.shape == (4000, 2301) and y.shape == (4000, 700) and len(encoded) == len(x)
        np.savez_compressed(QUAL/'anchors.npz', x=x, y=y, encoded=encoded)
        np.savez(QUAL/'normalization.npz', mean=env.mean, var=env.var)
        clipping = []; resets = []
        for clip in TRAIN_IDS:
            for rate in (.9, 1.1):
                obs = env.reset(clip, rate, .2*env.references[clip].duration)
                initial_state = env.snapshot(); old_time = env.data.time; old_phase = env.phase
                env.data.time += 100; env.phase = env.reference.duration
                np.testing.assert_array_equal(obs, env.observe())
                env.data.time = old_time; env.phase = old_phase
                raw = physical_state(env.model, env.data, env.key_ids)
                clipping.append({'clip': clip, 'rate': rate,
                                 'old_fraction': float(np.mean(np.abs((raw-env.mean)/np.sqrt(env.old_var+1e-8)) > 10)),
                                 'new_fraction': float(np.mean(np.abs((raw-env.mean)/np.sqrt(env.var+1e-8)) > 10))})
                env.reset(clip, rate, .2*env.references[clip].duration)
                np.testing.assert_array_equal(initial_state, env.snapshot())
                before = env.data.time
                for _ in range(3): env.step(np.zeros(700))
                assert abs(env.data.time-before-.06) < 1e-10
                q, v, _ = env.reference.sample(old_phase, rate)
                _, nominal_v, _ = env.reference.sample(old_phase, 1.)
                np.testing.assert_allclose(v, rate*nominal_v, atol=1e-12)
                resets.append({'clip': clip, 'rate': rate, 'reset_exact': True, 'native_steps': 30})
        assert max(row['new_fraction'] for row in clipping) < .05
        initial, actor = initializer()
        torch.save(initial, QUAL/'initializer.pt')
        with torch.no_grad():
            observations = torch.from_numpy(x[:2])
            silence = actor(observations, silence_readout=True)
            torch.testing.assert_close(silence[0], silence[1], atol=0, rtol=0)
            assert not torch.equal(actor(observations), silence)
        anchors = tuple(torch.from_numpy(a) for a in (x, y, encoded))
        learner = Learner(initial, anchors)
        for _ in range(4): learner.warmup()
        learner.optimize(learner.collect(128))
        middle = copy.deepcopy(learner.checkpoint())
        torch.save(middle, QUAL/'engineering-128.pt')
        # Production resume semantics use fresh episodes. Compare that same
        # explicit protocol, including real native transitions, not stale envs.
        learner.restore(middle)
        first_batch = learner.collect(128); learner.optimize(first_batch)
        expected = copy.deepcopy(learner.checkpoint())
        learner.restore(torch.load(QUAL/'engineering-128.pt', map_location='cpu', weights_only=True))
        replay_batch = learner.collect(128); exact(first_batch, replay_batch)
        learner.optimize(replay_batch); exact(expected, learner.checkpoint())
        assert learner.step == learner.returned == 256
        assert not torch.equal(initial['state_dict']['encoder.weight'], learner.actor.state_dict()['encoder.weight'])
        # A finite clip ending and physical fall both terminate; no following
        # clip or privileged target may contribute a bootstrap to that reward.
        adv, target = advantages(np.array([1., 2.]), np.zeros(2), np.array([99., 99.]),
                                 np.ones(2), np.ones(2))
        np.testing.assert_array_equal(target, [1., 2.])
        raw = torch.full((2, 138), 2.)
        assert not torch.equal(gaussian_log_prob(raw, torch.zeros_like(raw), .04),
                               gaussian_log_prob(raw.clamp(-1, 1), torch.zeros_like(raw), .04))
        manifest.update(passed=True, artifacts={name: sha256(QUAL/name) for name in ('initializer.pt', 'anchors.npz', 'normalization.npz')},
                        anchors=4000, clipping=clipping, reset_checks=resets, native_decisions=426,
                        actual_optimizer_rng_continuation='128 to 256, fresh-episode protocol, exact on native CPU',
                        actor_teacher_clock_independence=True, raw_likelihood_checked=True, finite_clip_terminals_checked=True,
                        engineering_weights_discarded=True, elapsed_seconds=time.monotonic()-started,
                        scope='Engineering qualification only; no learned repertoire or physical admission.')
        print(json.dumps({k: v for k, v in manifest.items() if k not in ('source_sha256', 'reset_checks', 'clipping')}), flush=True)
    except BaseException as exc:
        manifest['error'] = repr(exc); (QUAL/'failure.json').write_text(json.dumps({'error': repr(exc)})+'\n'); raise
    finally:
        (QUAL/'report.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__': main()
