"""Gate B of the GPU night plan: a deterministic CommonStudent on fixed disturbance
cases in batched Warp physics, for comparison with the same cases in native
physics (scripts/eval_student.py --train-mirrors).

Cases: development disturbance schedules moved to training sources
(source_seed - 30, as in balance_teacher_sweep), first --pairs pairs of each
condition, plus calm. One world per case: its start state is the native review
world's reset for that case and its force schedule is the case schedule. Each
world runs until it falls or --ticks decisions (default 1500 = 30 s).
Output: rows.jsonl (id, condition, fall time or null) and summary.json.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

CASES = Path('artifacts/verification/common-native-review-20261106/cases.json')


def mirror_cases(conditions, pairs):
    cases = json.loads(CASES.read_text())['cases']
    out = []
    for c in cases:
        if c['condition'] in conditions and c['pair'] < pairs:
            c = dict(c, source_seed=c['source_seed']-30, id='train-'+c['id'])
            assert 10 <= c['source_seed'] < 40
            out.append(c)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--conditions', default='calm,wind,lateral,back')
    p.add_argument('--pairs', type=int, default=10)
    p.add_argument('--ticks', type=int, default=1500)
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from scripts.mjwarp_tools import load_warp, put_pinned_model
    wp, mjw, versions = load_warp(a.device)
    import mujoco
    import torch
    from human_fly.common_native_review import ReviewWorld, schedule
    from human_fly.free_balance_features import BalanceFeatures
    from human_fly.teacher_distillation import state
    from human_fly.warp_batch import world_arrays
    from human_fly.warp_resident_reset import ResidentResetBank
    from human_fly.warp_training_backend import WarpTrainingBackend
    from scripts.eval_student import load_student
    from scripts.ppo_finetune import pre_tanh
    torch.set_num_threads(a.threads)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    heartbeat = None
    if cuda:
        from human_fly.vram_heartbeat import Heartbeat
        heartbeat = Heartbeat(torch)
    cases = mirror_cases(a.conditions.split(','), a.pairs)
    n = len(cases)
    world = ReviewWorld()
    model = world.model
    helper = BalanceFeatures(model)
    wm, _ = put_pinned_model(model, mjw, wp)
    T = a.ticks+10
    forces = np.zeros((n, T, 3)); bodies = np.zeros((n, T), np.int64)
    template_arrays, first = None, None
    for i, c in enumerate(cases):
        world.set_case(c)
        f, b = world.scheduled_force, world.scheduled_bodies
        L = min(len(f), T)
        forces[i, :L] = f[:L]
        bodies[i, :] = model.body('thoracic1').id
        bodies[i, :L] = [model.body(x).id for x in b[:L]]
        d = mujoco.MjData(model)
        mujoco.mj_setState(model, d, state(model, world.data), mujoco.mjtState.mjSTATE_INTEGRATION)
        d.xfrc_applied[:] = 0
        mujoco.mj_fwdPosition(model, d); mujoco.mj_fwdVelocity(model, d)
        one = mjw.put_data(model, d, nworld=1, nconmax=128, njmax=512)
        wp.synchronize()
        arrays = {k: wp.to_torch(v).clone() for k, v in world_arrays(one, wp)}
        template_arrays = {k: [v] for k, v in arrays.items()} if template_arrays is None else \
            {k: template_arrays[k]+[arrays[k]] for k in arrays}
        first = first or d
    templates = {k: torch.cat(v) for k, v in template_arrays.items()}
    wd = mjw.put_data(model, first, nworld=n, nconmax=128, njmax=512)
    wp.synchronize()
    bank = ResidentResetBank(wp, mjw, wm, wd, templates, max_temporary_bytes=512_000_000)
    bank.reset(torch.arange(n, device=dev), torch.arange(n, device=dev))
    commands = torch.tensor(np.repeat(np.asarray(world.command, np.float32)[None], n, 0), device=dev)
    F = torch.tensor(forces, dtype=torch.float32, device=dev); B = torch.tensor(bodies, device=dev)
    backend = WarpTrainingBackend(
        wp, mjw, wm, wd, bank, key_ids=list(world.key_ids), pelvis=helper.root, upper=helper.upper,
        floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev), commands=commands,
        horizons=torch.full((n,), a.ticks, device=dev, dtype=torch.int64),
        choose_templates=lambda i: i.clone(), force=F, force_body=B,
        choose_schedules=lambda i: (F[i], B[i]))
    student = load_student(a.student).to(dev)
    gi = student.group_index.to(dev)
    fall = [None]*n
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    obs = backend.observation
    started = time.monotonic()
    for t in range(a.ticks):
        with torch.no_grad():
            action = torch.tanh(pre_tanh(student, obs))[:, gi]
        obs, _, term, trunc = backend.step(action.clamp(-1, 1))
        for i in torch.nonzero(term & alive).flatten().tolist():
            fall[i] = round((t+1)*.02, 2)
        alive &= ~term
        if not alive.any() or trunc.any():
            break
        if term.any():
            # A fallen world's outcome is fixed: restart it (ignored from now on) so
            # post-fall physics cannot trip the backend's numerical guards.
            backend.reset(torch.nonzero(term).flatten())
            obs = backend.observation
    rows = [dict(id=c['id'], condition=c['condition'], fall=fall[i]) for i, c in enumerate(cases)]
    with (a.out/'rows.jsonl').open('w') as f:
        for r in rows:
            f.write(json.dumps(r)+'\n')
    summary = {}
    for r in rows:
        s = summary.setdefault(r['condition'], dict(n=0, survivors=0))
        s['n'] += 1; s['survivors'] += r['fall'] is None
    summary['_meta'] = dict(versions=versions, device=a.device, seconds=round(time.monotonic()-started, 1),
                            decisions=int(n*(t+1)))
    (a.out/'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    if heartbeat is not None:
        heartbeat.close()


if __name__ == '__main__':
    main()
