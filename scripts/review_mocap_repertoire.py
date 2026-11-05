"""Review the fixed native seven-motion endpoint, retaining complete falls."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from human_fly.imitation import checkpoint_policy
from human_fly.mocap_learning import MotionEnv, InvalidPhysics, TRAIN_IDS, VERSION
from human_fly.retarget import LANDMARKS
from human_fly.stage0 import sha256
from human_fly.runtime import ZONE
from scripts.train_mocap_repertoire import QUAL, STEPS, WARMUP


def rollout(actor, env, clip, rate, out):
    observation = env.reset(clip, rate, 0.)
    arrays = {k: [] for k in ('time', 'qpos', 'qvel', 'act', 'model_markers', 'target_markers', 'integration_state', 'actions')}
    terms = []; invalid = None; first_failure = None
    duration = env.references[clip].duration/rate
    def snapshot():
        env.target_state()
        for key in ('qpos', 'qvel', 'act'): arrays[key].append(getattr(env.data, key).copy())
        arrays['time'].append(float(env.data.time)); arrays['integration_state'].append(env.snapshot())
        arrays['model_markers'].append(env.data.xpos[env.marker_ids].copy())
        arrays['target_markers'].append(env.target.xpos[env.marker_ids].copy())
    snapshot()
    while env.data.time < duration-1e-8 or (first_failure is not None and env.data.time < first_failure+1.5):
        with torch.no_grad(): action = actor(torch.from_numpy(observation)[None])[0].numpy()
        try: observation, reward, failed, finished = env.step(action)
        except InvalidPhysics as exc:
            invalid = {'time': float(env.data.time), 'reason': str(exc)}
            np.savez_compressed(out/'invalid.npz', before=exc.before, after=exc.after, warnings=exc.warnings)
            break
        arrays['actions'].append(action); snapshot()
        if first_failure is None: terms.append(env.last_terms.copy())
        if failed and first_failure is None: first_failure = float(env.data.time)
        if first_failure is not None and env.data.time >= first_failure+1.5: break
        if env.data.time > duration+1.52: break
    achieved = arrays['model_markers'][-1][0]-arrays['model_markers'][0][0]
    target = arrays['target_markers'][-1][0]-arrays['target_markers'][0][0]
    result = {'clip': clip, 'category': env.references[clip].item['category'], 'rate': rate,
              'duration': duration, 'recorded_seconds': float(env.data.time),
              'completed_motion': first_failure is None and invalid is None and env.data.time >= duration-1e-8,
              'first_failure_time': first_failure, 'physical_fall': env.monitor.first, 'invalid': invalid,
              'marker_rms_m': float(np.sqrt(np.mean([t['marker_rms_m']**2 for t in terms]))) if terms else None,
              'root_velocity_rms': float(np.sqrt(np.mean([t['root_velocity_mse'] for t in terms]))) if terms else None,
              'root_displacement_error_m': float(np.linalg.norm(achieved-target)),
              'actor_reference_queries': 0, 'step_pose_writes': 0, 'root_assistance': 0}
    np.savez_compressed(out/'traces.npz', **{k: np.asarray(v) for k, v in arrays.items()}, marker_names=list(LANDMARKS))
    (out/'metrics.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, required=True)
    args = parser.parse_args(); torch.set_num_threads(2); started = time.monotonic()
    result = json.loads((args.training/'result.json').read_text())
    assert result['completed_endpoint'] and result['steps'] == STEPS and result['warmup_steps'] == WARMUP
    assert not (args.training/'failure.json').exists()
    endpoint = Path(result['checkpoint']); assert sha256(endpoint) == result['checkpoint_sha256']
    output = args.training.parent/'development'; output.mkdir(exist_ok=False)
    report = {'completed': False, 'trials': [], 'created_at': datetime.now(ZONE).isoformat(), 'admission_passed': False}
    try:
        env = MotionEnv()
        for name, path in (('initializer', QUAL/'initializer.pt'), ('candidate', endpoint)):
            saved = torch.load(path, map_location='cpu', weights_only=True); assert saved['algorithm'] == VERSION
            if name == 'candidate': assert saved['qualification_sha256'] == sha256(QUAL/'report.json')
            actor = checkpoint_policy(saved, backend='compiled'); actor.eval()
            cases = [(clip, rate, 'trained-clip development-rate') for clip in TRAIN_IDS for rate in (.93, 1.07)]
            if name == 'candidate':
                cases += [(clip, 1., 'untrained held-out source diagnostic') for clip, ref in env.references.items() if ref.item['split'] == 'development']
            for clip, rate, scope in cases:
                folder = output/f'{name}-{clip}-{rate:.2f}'; folder.mkdir()
                trial = rollout(actor, env, clip, rate, folder)
                trial.update(actor=name, scope=scope, path=str(folder), checkpoint_sha256=sha256(path))
                report['trials'].append(trial); print(json.dumps(trial), flush=True)
                (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        original = [x for x in report['trials'] if x['actor'] == 'initializer']
        candidate = [x for x in report['trials'] if x['actor'] == 'candidate' and x['clip'] in TRAIN_IDS]
        before = sum(x['completed_motion'] for x in original); after = sum(x['completed_motion'] for x in candidate)
        rms = float(np.median([x['marker_rms_m'] for x in candidate if x['marker_rms_m'] is not None]))
        initial_rms = float(np.median([x['marker_rms_m'] for x in original if x['marker_rms_m'] is not None]))
        passed = after >= 12 and after > before and rms < .15 and rms < initial_rms and not any(x['invalid'] for x in candidate)
        report.update(completed=True, admission_passed=bool(passed), candidate_completions=after, initializer_completions=before,
                      median_marker_rms_m=rms, initializer_median_marker_rms_m=initial_rms,
                      checkpoint_sha256=sha256(endpoint), elapsed_seconds=time.monotonic()-started,
                      scope='Short native clip execution only; no robust locomotion, transitions, recovery or final-test claim.')
    except BaseException as exc:
        (output/'failure.json').write_text(json.dumps({'error': repr(exc)})+'\n'); raise
    finally: (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__': main()
