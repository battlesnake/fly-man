"""Current-reference feasibility and matched activation-reset diagnostics only."""
from datetime import datetime
import json
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy.optimize import lsq_linear
import torch

from human_fly.free_mocap import MotionEnv, ChildCoordinates, PREPARED, BODY
from human_fly.mocap_learning import TRAIN_IDS, InvalidPhysics
from human_fly.runtime import ZONE
from human_fly.stage0 import sha256

ROOT = Path('artifacts/verification/free-mocap-reset-audit-20261104')


def main():
    ROOT.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    env = MotionEnv()
    model, data = env.model, env.data
    saved = torch.load(PREPARED/'initializer.pt', map_location='cpu', weights_only=True)
    groups = saved['config']['muscle_groups']
    grouped = np.zeros((700, len(groups)))
    for i, members in enumerate(groups):
        grouped[members, i] = 1
    assert len(groups) == 138 and np.all(grouped.sum(1) == 1)
    coords = ChildCoordinates(model)
    minimum = float(1/(1+np.exp(7.5)))
    maximum = float(1/(1+np.exp(-2.5)))
    report = dict(completed=False, created_at=datetime.now(ZONE).isoformat(), cases=[],
                  body_sha256=sha256(BODY), references_sha256=sha256(PREPARED/'report.json'),
                  code_sha256=sha256(Path(__file__)), physical_decisions=0, actor_calls=0, learned_updates=0,
                  scope='Instantaneous force fitting and matched .30s open-loop holds; no action labels, teacher or recovery qualification.')
    try:
        for clip in TRAIN_IDS:
            for fraction in (.237, .487, .713):
                phase = env.references[clip].duration*fraction
                env.reset(clip, 1., phase)
                q, v = env.reference.sample(phase, 1.)
                h = 1e-5
                _, va = env.reference.sample(phase-h, 1.)
                _, vb = env.reference.sample(phase+h, 1.)
                acceleration = (vb-va)/(2*h)
                mujoco.mj_forward(model, data)
                moment = np.zeros((model.nu, model.nv))
                for i in range(model.nu):
                    start = int(data.moment_rowadr[i])
                    stop = start+int(data.moment_rownnz[i])
                    moment[i, data.moment_colind[start:stop]] = data.actuator_moment[start:stop]
                data.act[:] = 0
                mujoco.mj_fwdActuation(model, data)
                bias = data.actuator_force.copy()
                data.act[:] = 1
                mujoco.mj_fwdActuation(model, data)
                gain = data.actuator_force.copy()-bias
                probe = np.linspace(minimum, maximum, 700)
                data.act[:] = probe
                mujoco.mj_fwdActuation(model, data)
                np.testing.assert_allclose(moment.T@(bias+gain*probe), data.qfrc_actuator, atol=1e-8, rtol=1e-9)
                data.qacc[:] = acceleration
                mujoco.mj_inverse(model, data)
                required = data.qfrc_inverse.copy()
                chain = np.zeros((model.nv, 6+len(coords.independent)))
                chain[:6, :6] = np.eye(6)
                for i in range(len(coords.independent)):
                    unit = np.eye(len(coords.independent))[i]
                    _, derivative = coords.expand(q[coords.independent], unit)
                    chain[:, 6+i] = derivative
                matrix = chain.T@(moment.T*gain)
                target = chain.T@(required-moment.T@bias)
                weights = 1/np.maximum(np.linalg.norm(matrix[6:], axis=1), 1.)
                full = matrix[6:]*weights[:, None]
                target_scaled = target[6:]*weights
                fits = {}
                activations = {}
                for label, transform in (('individual', np.eye(700)), ('grouped', grouped)):
                    a = full@transform
                    n = a.shape[1]
                    fit = lsq_linear(np.vstack([a, .001*np.eye(n)]), np.r_[target_scaled, np.zeros(n)],
                                     bounds=(minimum, maximum), method='trf', lsq_solver='lsmr',
                                     max_iter=60, lsmr_tol=1e-6)
                    activation = transform@fit.x
                    activations[label] = activation
                    residual = chain.T@(moment.T@(bias+gain*activation)-required)
                    fits[label] = dict(solver_success=bool(fit.success), iterations=fit.nit,
                                       optimality=float(fit.optimality), scaled_child_residual=float(np.linalg.norm(full@activation-target_scaled)),
                                       child_force_residual=float(np.linalg.norm(residual[6:])),
                                       activation_mean=float(activation.mean()), activation_max=float(activation.max()))
                folder = ROOT/f'{clip}-{fraction:.3f}'
                folder.mkdir()
                excitation = activations['grouped']
                action = np.clip(.5+np.log(excitation/(1-excitation))/5, -1, 1)
                np.testing.assert_allclose(1/(1+np.exp(-5*(action-.5))), excitation, atol=1e-12)
                item = dict(clip=clip, phase_fraction=fraction, phase=phase, fits=fits,
                            required_root_force_N=float(np.linalg.norm(required[:3])),
                            required_root_torque_Nm=float(np.linalg.norm(required[3:6])),
                            contacts=int(data.ncon), muscle_root_map_max=float(np.abs(matrix[:6]).max()), branches=[])
                np.savez_compressed(folder/'fit.npz', qpos=q, qvel=v, qacc=acceleration,
                                    required_force=required, individual_activation=activations['individual'],
                                    grouped_activation=excitation, action=action)
                for label, activation in (('uniform', np.full(700, .15)), ('fitted', excitation)):
                    env.reset(clip, 1., phase)
                    data.act[:] = activation
                    env.refresh(data)
                    states = [env.snapshot()]
                    rows = []
                    invalid = None
                    for i in range(15):
                        try:
                            _, reward, failed, finished = env.step(action)
                        except InvalidPhysics as exc:
                            invalid = str(exc)
                            np.savez_compressed(folder/(label+'-invalid.npz'), before=exc.before, after=exc.after, warnings=exc.warnings)
                            break
                        report['physical_decisions'] += 1
                        states.append(env.snapshot())
                        rows.append(dict(seconds=float(data.time), failed=failed, finished=finished,
                                         pelvis_height_m=float(data.xpos[env.pelvis_id, 2]), **env.last_terms))
                    np.savez_compressed(folder/(label+'-states.npz'), integration_state=np.asarray(states), action=action)
                    item['branches'].append(dict(label=label, invalid=invalid, observations=rows, fall=env.monitor.first))
                report['cases'].append(item)
                (ROOT/'report.json').write_text(json.dumps(report, indent=2)+'\n')
                print(json.dumps({k:v for k,v in item.items() if k!='branches'}), flush=True)
        report.update(completed=True, elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        report['error'] = repr(exc)
        (ROOT/'failure.json').write_text(json.dumps({'error':repr(exc)})+'\n')
        raise
    finally:
        (ROOT/'report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
