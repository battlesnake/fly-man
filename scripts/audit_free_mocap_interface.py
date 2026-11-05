"""Fresh quaternion input transmission; no learning or physical stepping."""
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np
import torch

from human_fly.free_mocap import MotionEnv, physical_state
from human_fly.imitation import checkpoint_policy
from human_fly.mocap_learning import TRAIN_IDS
from human_fly.runtime import ZONE
from human_fly.stage0 import sha256
from scripts.train_broad_mocap import QUAL, VERSION

ROOT = Path('artifacts/verification/free-mocap-interface-20261104')
FAMILIES = (
    ('pelvis_height', 0, 1), ('root_rotation_columns', 1, 7),
    ('child_position', 7, 86), ('root_linear_velocity', 86, 89),
    ('root_angular_velocity', 89, 92), ('child_velocity', 92, 171),
    ('muscle_activation', 171, 871), ('muscle_length', 871, 1571),
    ('muscle_velocity', 1571, 2271), ('relative_key_positions', 2271, 2289),
    ('skill_velocity_rate', 2289, 2304),
)


def summary(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError('Non-finite diagnostic values')
    return dict(rms=float(np.sqrt(np.mean(x*x))), median=float(np.median(x)),
                p95=float(np.quantile(x, .95)), maximum=float(np.max(x)))


def main():
    started = time.monotonic()
    torch.set_num_threads(2)
    qualification = json.loads((QUAL/'report.json').read_text())
    assert qualification['passed']
    for name, digest in qualification['source_sha256'].items():
        assert sha256(Path(name)) == digest, name
    for name, digest in qualification['artifacts'].items():
        assert sha256(QUAL/name) == digest, name
    saved = torch.load(QUAL/'initializer.pt', map_location='cpu', weights_only=True)
    assert saved['algorithm'] == VERSION and saved['step'] == saved['warmup_step'] == 0
    actor = checkpoint_policy(saved, backend='compiled').eval()
    assert actor.config['observation_dim'] == 2304 and actor.control_dim == 138
    before = {name: value.detach().clone() for name, value in actor.state_dict().items()}
    with np.load(QUAL/'anchors.npz') as archive:
        indices = np.linspace(0, len(archive['x'])-1, 512, dtype=np.int64)
        teacher = archive['x'][indices].copy()
    assert teacher.shape == (512, 2304) and len(np.unique(indices)) == 512
    env = MotionEnv()
    def forbid_step(*args, **kwargs):
        raise AssertionError('This diagnostic must not step physics')
    env.step = forbid_step
    probes, metadata, clipping = [], [], []
    for clip in TRAIN_IDS:
        for rate in (.9, 1., 1.1):
            for fraction in (.123, .367, .613, .839):
                probes.append(env.reset(clip, rate, fraction*env.references[clip].duration))
                raw = physical_state(env.model, env.data, env.key_ids)
                clipping.append(np.abs((raw-env.mean)/np.sqrt(env.var+1e-8)) > 10)
                metadata.append(dict(clip=clip, rate=rate, phase_fraction=fraction))
    probes = np.asarray(probes)
    assert probes.shape == (84, 2304)
    ROOT.mkdir(parents=True, exist_ok=False)
    report = dict(completed=False, created_at=datetime.now(ZONE).isoformat(),
                  qualification_sha256=sha256(QUAL/'report.json'),
                  initializer_sha256=sha256(QUAL/'initializer.pt'),
                  anchors_sha256=sha256(QUAL/'anchors.npz'),
                  code_sha256=sha256(Path(__file__)), physical_steps=0, learned_updates=0,
                  direction_seed=20261104, perturbation_units='Per-coordinate normalized units; family norms differ with width',
                  scope='Fresh initializer network sensitivity only; synthetic changes are not physical authority or skill evidence.',
                  reference_probes=metadata, datasets={})
    arrays = dict(teacher_indices=indices, teacher_observations=teacher,
                  reference_observations=probes, reference_preclip=np.asarray(clipping))
    rng = np.random.default_rng(20261104)
    try:
        with torch.no_grad():
            for label, observations in (('teacher', teacher), ('reference', probes)):
                x = torch.from_numpy(observations)
                signal = actor.encoder(x)
                features = actor.graph_features(x)
                commands = actor.latent_actions(x)
                actions = actor.expand_actions(commands)
                excitation = torch.sigmoid(5*(actions-.5))
                assert actions.shape == (len(x), 700)
                item = dict(rows=len(x), encoder_signal=summary(signal.numpy()),
                            encoder_abs_gt3_fraction=float((signal.abs()>3).float().mean()),
                            encoder_tanh_derivative=summary((1-signal.tanh().square()).numpy()),
                            graph_feature_std=summary(features.std(0).numpy()),
                            command_std=summary(commands.std(0).numpy()),
                            excitation_std=summary(excitation.std(0).numpy()), families=[])
                arrays[label+'_encoder_signal'] = signal.numpy()
                for family, first, last in FAMILIES:
                    weights = actor.encoder.weight[:, first:last]
                    row = dict(name=family, first=first, stop=last,
                               normalized_values=summary(np.abs(observations[:, first:last])),
                               abs_ge10_fraction=float(np.mean(np.abs(observations[:, first:last])>=10)),
                               zero_encoder_columns=int((weights.abs().sum(0)==0).sum()),
                               probes=[])
                    direction = torch.zeros_like(x)
                    direction[:, first:last] = torch.from_numpy(
                        rng.choice(np.array([-1., 1.], dtype=np.float32), size=(len(x), last-first)))
                    arrays[f'{label}_{family}_direction'] = direction[:, first:last].numpy()
                    for epsilon in (.01, .02):
                        plus = actor(x+epsilon*direction)
                        minus = actor(x-epsilon*direction)
                        response = ((plus-minus)/(2*epsilon)).square().mean(1).sqrt().numpy()
                        ex_plus = torch.sigmoid(5*(plus-.5))
                        ex_minus = torch.sigmoid(5*(minus-.5))
                        ex_response = ((ex_plus-ex_minus)/(2*epsilon)).square().mean(1).sqrt().numpy()
                        arrays[f'{label}_{family}_{epsilon}_action'] = response
                        arrays[f'{label}_{family}_{epsilon}_excitation'] = ex_response
                        row['probes'].append(dict(epsilon=epsilon, action_sensitivity=summary(response),
                                                  excitation_sensitivity=summary(ex_response)))
                    item['families'].append(row)
                report['datasets'][label] = item
        for name, value in actor.state_dict().items():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)
        np.savez_compressed(ROOT/'observations-and-responses.npz', **arrays)
        report.update(completed=True, parameters_unchanged=True,
                      elapsed_seconds=time.monotonic()-started)
        print(json.dumps({k:v for k,v in report.items() if k not in ('datasets', 'reference_probes')}), flush=True)
    except BaseException as exc:
        report['error'] = repr(exc)
        (ROOT/'failure.json').write_text(json.dumps({'error':repr(exc)})+'\n')
        raise
    finally:
        (ROOT/'report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
