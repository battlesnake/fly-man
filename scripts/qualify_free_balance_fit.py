"""Changed observation, native parity and optimizer/RNG qualification only."""
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from human_fly.free_balance_fit import FreeBalanceFit, BalanceWorld, load_actor, data, archive, QUAL, ARCHIVE, VERSION
from human_fly.feedback_fit import INITIAL
from human_fly.imitation import checkpoint_policy
from human_fly.teacher_distillation import state, pulse
from human_fly.stage0 import sha256
from scripts.qualify_feedback_fit import equal
from scripts.qualify_intrinsic_graph_fit import buffer_digests
from scripts.train_student_coverage import qualification as verify_base


def main():
    torch.set_num_threads(1)
    base = verify_base()
    bank, noise, noise_sha, student, student_sha, _ = data()
    QUAL.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(passed=False, production_weights=False, physical_decisions=0, actual_updates=0)
    world = None
    try:
        learner = FreeBalanceFit(bank, noise, noise_sha, student, student_sha)
        fresh = learner.checkpoint()
        old = checkpoint_policy(torch.load(INITIAL, map_location='cpu', weights_only=True), backend='compiled')
        buffers = buffer_digests(learner.actor)
        with torch.inference_mode():
            for source in (bank, noise, student):
                x = source[0][::max(1, len(source[0])//32)]
                equal(learner.actor(x), old(x[:, :2304].contiguous()))
        world = BalanceWorld()
        world.reset(20)
        _, ar = archive()
        offset = 0
        row_checks = 0
        for group, source in zip(('original', 'noisy', 'student'), (bank, noise, student)):
            for record in [r for r in ar['sources'] if r['group'] == group][:4]:
                with np.load(record['path']) as trace:
                    saved = trace['integration_state'][0].copy()
                mujoco.mj_setState(world.model, world.data, saved, mujoco.mjtState.mjSTATE_INTEGRATION)
                world.refresh()
                actual = world.observe()
                np.testing.assert_array_equal(actual, source[0][record['row_start']].numpy())
                np.testing.assert_array_equal(state(world.model, world.data), saved)
                row_checks += 1
        assert row_checks == 12
        native = []
        for seed in (20, 21):
            disturbance = pulse(seed)
            if disturbance:
                disturbance.update(start=.10, duration=.10)
            histories = []
            for mode in ('old', 'new'):
                world.reset(seed, disturbance=disturbance)
                states = [state(world.model, world.data)]
                actions = []
                for _ in range(20):
                    before = state(world.model, world.data)
                    observation = world.observe()
                    np.testing.assert_array_equal(state(world.model, world.data), before)
                    with torch.inference_mode():
                        x = torch.from_numpy(observation)[None]
                        action = (old(x[:, :2304].contiguous()) if mode == 'old' else learner.actor(x))[0].numpy()
                    actions.append(action.copy())
                    world.step(action)
                    report['physical_decisions'] += 1
                    states.append(state(world.model, world.data))
                histories.append((np.asarray(states), np.asarray(actions)))
            for a, b in zip(histories[0], histories[1]):
                np.testing.assert_array_equal(a, b)
            np.savez_compressed(QUAL/f'native-parity-{seed}.npz', integration_state=histories[1][0], actions=histories[1][1])
            native.append(dict(seed=seed, decision_pairs=20, pulse=disturbance, exact=True))
        assert world.teacher_calls == 0
        world.close(); world = None

        def update(item):
            row = item.update(); report['actual_updates'] += 1
            return row

        for phase in ('original', 'mixed'):
            if phase == 'mixed':
                boundary = learner.checkpoint(); boundary['supervised_updates'] = 2048
                learner.restore(boundary)
            for _ in range(8):
                row = update(learner)
                assert row['mixture_counts'] == ([128, 0, 0] if phase == 'original' else [64, 32, 32])
            split = learner.checkpoint()
            split_path = QUAL/f'engineering-{phase}.pt'
            torch.save(split, split_path)
            for _ in range(8): update(learner)
            expected = learner.checkpoint()
            restored = FreeBalanceFit(bank, noise, noise_sha, student, student_sha)
            restored.restore(torch.load(split_path, map_location='cpu', weights_only=True))
            equal(split, restored.checkpoint())
            for _ in range(8): update(restored)
            equal(expected, restored.checkpoint())
            assert buffer_digests(restored.actor) == buffers
        assert report['actual_updates'] == 48 and report['physical_decisions'] == 80
        assert buffer_digests(learner.actor) == buffers
        assert expected['state_dict']['encoder.weight'][:, 2304:].count_nonzero() > 0
        for key, value in fresh['state_dict'].items():
            if not key.startswith(('encoder.', 'decoder.')) and key not in ('raw_gain', 'bias'):
                equal(value, expected['state_dict'][key])
        for patch in (dict(algorithm='wrong'), dict(balance_archive_sha256='wrong'), dict(feature_version='wrong'),
                      dict(encoder_rule='ordinary-linear'), dict(student_report_sha256='wrong'), dict(fit_device='cuda:0')):
            try: restored.restore({**expected, **patch})
            except ValueError: pass
            else: raise AssertionError('Changed method/interface/data accepted')
        reloaded = load_actor(expected)
        with torch.inference_mode():
            x = bank[0][:8]
            equal(reloaded(x), learner.actor(x))
            normal = reloaded(x)
            silent = reloaded(x, silence_readout=True)
            assert float((normal-silent).abs().max()) > 1e-4
            equal(silent, silent[:1].expand_as(silent))
            changed = x.clone(); changed[:, 2304:] = 0
            response = float((normal-reloaded(changed)).abs().max())
            assert response > 1e-6
            full = load_actor(expected, backend='full')
            full_action = full(x)
            torch.testing.assert_close(full_action, normal, rtol=2e-5, atol=2e-6)
            full_error = float((full_action-normal).abs().max())
        sources = ['human_fly/free_balance_fit.py', 'scripts/train_free_balance_fit.py',
                   'scripts/review_free_balance_fit.py', 'scripts/check_free_balance_fit_launcher.py', __file__]
        report.update(passed=True, base_qualification_sha256=base,
                      archive_report_sha256=sha256(ARCHIVE/'report.json'),
                      archive_online_rows_exact=row_checks, initial_actions_exact=True, native_parity=native,
                      teacher_calls=0, original_optimizer_rng_resume_exact=True, mixed_optimizer_rng_resume_exact=True,
                      synthetic_counter_scope='Mixed phase at2048 after16 actual updates; all48 engineering updates discarded.',
                      new_columns_learn=True, new_feature_action_response=response, graph_silence_change=float((normal-silent).abs().max()),
                      full_compiled_max_error=full_error, fixed_graph_buffers_unchanged=True,
                      checkpoint_reload_exact=True, changed_method_refused=True, algorithm=VERSION,
                      source_sha256={p:sha256(Path(p)) for p in sources}, elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        report['error'] = repr(exc)
        (QUAL/'failure.json').write_text(json.dumps(dict(error=repr(exc)))+'\n')
        raise
    finally:
        if world is not None: world.close()
        (QUAL/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__': main()
