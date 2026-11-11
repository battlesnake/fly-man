"""P2 acceptance: the Warp training backend against native physics (Warp CPU device
by default; --device cuda:0 only inside the GPU window).

Native: the review world from training source 10 (index 120) with a 60 N
lateral push on thoracic1 at ticks 5-14, driven by graph-bal2x for --steps
decisions; raw inputs, actions and forces are recorded. Warp: the same initial
state in 2 worlds (world 0 with the same push schedule, world 1 calm) replays
the native actions open-loop. Reported: initial raw-input error (must be at
float32 level), per-step raw-input drift of world 0, and whether world 1 (calm)
differs only after the push starts (it must be identical to world 0 before
tick 5)."""
import argparse
import json

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cpu')
    p.add_argument('--steps', type=int, default=30)
    a = p.parse_args()
    from scripts.mjwarp_tools import load_warp, put_pinned_model
    wp, mjw, versions = load_warp(a.device)
    import mujoco
    import torch
    from human_fly.common_native_review import ReviewWorld, raw_input
    from human_fly.free_balance_features import BalanceFeatures
    from human_fly.teacher_distillation import state
    from human_fly.warp_batch import world_arrays
    from human_fly.warp_resident_reset import ResidentResetBank
    from human_fly.warp_training_backend import WarpTrainingBackend
    from scripts.eval_student import load_student
    from scripts.ppo_finetune import pre_tanh
    torch.set_num_threads(4)
    dev = 'cuda' if a.device.startswith('cuda') else 'cpu'

    student = load_student('artifacts/claude/bc/graph-bal2x/checkpoint.pt')
    gi = student.group_index.numpy()
    world = ReviewWorld()
    T = a.steps
    force = np.zeros((T+10, 3)); force[5:15, 1] = 60.
    world.scheduled_force, world.scheduled_bodies = force, ['thoracic1']*len(force)
    world.reset(10, index=120, disturbance=None)
    initial = state(world.model, world.data)
    raws, actions = [], []
    for _ in range(T):
        raw = raw_input(world)
        with torch.inference_mode():
            u = pre_tanh(student, torch.from_numpy(raw)[None])[0].numpy()
        action = np.clip(np.tanh(u)[gi].astype(np.float64), -1, 1)
        raws.append(raw); actions.append(action)
        world.step(action)
    raws.append(raw_input(world))

    model = world.model
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, initial, mujoco.mjtState.mjSTATE_INTEGRATION)
    data.xfrc_applied[:] = 0
    mujoco.mj_fwdPosition(model, data); mujoco.mj_fwdVelocity(model, data)
    wm, conversion = put_pinned_model(model, mjw, wp)
    wd = mjw.put_data(model, data, nworld=2, nconmax=256, njmax=1024)
    wp.synchronize()
    templates = {k: wp.to_torch(v)[:1].clone() for k, v in world_arrays(wd, wp)}
    bank = ResidentResetBank(wp, mjw, wm, wd, templates, max_temporary_bytes=256_000_000)
    helper = BalanceFeatures(model)
    thoracic = model.body('thoracic1').id
    sched = torch.zeros((2, T+10, 3), device=dev); sched[0] = torch.tensor(force, dtype=torch.float32)
    bodies = torch.full((2, T+10), thoracic, device=dev, dtype=torch.int64)
    commands = torch.tensor(np.repeat(world.command[None], 2, 0), device=dev, dtype=torch.float32)
    backend = WarpTrainingBackend(
        wp, mjw, wm, wd, bank, key_ids=list(world.key_ids), pelvis=helper.root, upper=helper.upper,
        floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev), commands=commands,
        horizons=torch.full((2,), 1500, device=dev, dtype=torch.int64),
        choose_templates=lambda i: torch.zeros_like(i), force=sched, force_body=bodies,
        choose_schedules=lambda i: (sched[i], bodies[i]))
    obs = backend.observation.cpu().numpy()
    scale = np.maximum(np.abs(raws[0]), 1.)
    report = dict(versions=versions, device=a.device,
                  initial_max_rel_error=float(np.max(np.abs(obs[0]-raws[0])/scale)),
                  initial_worlds_identical=bool(np.array_equal(obs[0], obs[1])))
    drift, split = [], None
    for t in range(T):
        act = torch.tensor(np.repeat(actions[t][None], 2, 0), device=dev, dtype=torch.float32)
        obs, _, term, trunc = backend.step(act)
        obs = obs.cpu().numpy()
        if term.any() or trunc.any():
            report['warp_fall'] = dict(step=t+1, worlds=torch.nonzero(term).flatten().tolist(),
                                       native_fell=world.first_failure is not None)
            break
        rel = np.abs(obs[0]-raws[t+1])/np.maximum(np.abs(raws[t+1]), 1.)
        drift.append((float(np.median(rel)), float(np.percentile(rel, 90)), float(rel.max()),
                      float(abs(obs[0][0]-raws[t+1][0]))))
        if split is None and not np.array_equal(obs[0], obs[1]):
            split = t
    report.update(drift_median_p90_max_heighterr={k+1: ['%.1e' % x for x in drift[k]] for k in range(0, len(drift), max(1, len(drift)//10))},
                  push_world_diverges_at_step=split,
                  expected_divergence_step=5,
                  pelvis_height_native=float(raws[-1][0]), pelvis_height_warp=float(obs[0][0]))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
