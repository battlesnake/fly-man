"""Batched PPO of a CommonStudent in MuJoCo Warp (GPU night plan, tier T2 / P6).

Same objective and policy parametrisation as scripts/ppo_finetune.py (native CPU):
Gaussian in pre-tanh 138-group space around the student's mean, executed as
tanh -> 700 muscles through the fixed group map, task reward v1 (batched_task),
a privileged critic that also sees the applied external force, an anchor term to
the initial student, and an adaptive per-kind disturbance curriculum (episode_spec
on training sources 10-39). Physics is the Warp training backend; start states
are native training-source states (templates) chosen at random on reset.

Use --device cpu (Warp CPU device) for daytime smoke tests; --device cuda:0 only
under `human_fly.runtime --gpu --gpu-telemetry inproc` inside the night window.
Checkpoints: ppo.pt (resumable: policy, critic, optimisers, curriculum,
iteration, steps) and student-<iteration>.pt in eval_student format.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

TRAIN_SOURCES = tuple(range(10, 40))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--worlds', type=int, default=8)
    p.add_argument('--steps', type=int, default=32, help='decisions per world per iteration')
    p.add_argument('--templates', type=int, default=16, help='native training start states')
    p.add_argument('--horizon', type=int, default=1000)
    p.add_argument('--lr', type=float, default=5e-6)
    p.add_argument('--critic-lr', type=float, default=3e-4)
    p.add_argument('--critic-warmup', type=int, default=8)
    p.add_argument('--log-std', type=float, default=-3.)
    p.add_argument('--anchor', type=float, default=1.)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=1024)  # 4096 OOMs the 2 GB torch cap in the actor update (night 12 Nov)
    p.add_argument('--target-kl', type=float, default=.02)
    p.add_argument('--clip', type=float, default=.2)
    p.add_argument('--gamma', type=float, default=.99)
    p.add_argument('--lam', type=float, default=.95)
    p.add_argument('--adaptive', type=float, default=.5, help='target fall fraction per disturbance kind')
    p.add_argument('--adaptive-rate', type=float, default=.05)
    p.add_argument('--difficulty', type=float, default=.5, help='initial per-kind difficulty')
    p.add_argument('--seed', type=int, default=81112001)
    p.add_argument('--seconds', type=float, default=600., help='wall budget for this process')
    p.add_argument('--deadline', type=float, default=float('inf'), help='absolute stop time, unix seconds (night window; unaffected by queueing)')
    p.add_argument('--iterations', type=int, default=10**9)
    p.add_argument('--save-minutes', type=float, default=15.)
    p.add_argument('--warp-limit', type=float, default=4.5e9, help='Warp allocator cap, bytes (cuda)')
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    started = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)

    from scripts.mjwarp_tools import load_warp, put_pinned_model
    wp, mjw, versions = load_warp(a.device)
    import mujoco
    import torch
    from torch import nn
    from human_fly.batched_collector import Frontier, PolicyOutput, collect
    from human_fly.common_native_review import ReviewWorld
    from human_fly.free_balance_features import BalanceFeatures
    from human_fly.teacher_distillation import state
    from human_fly.warp_batch import world_arrays
    from human_fly.warp_resident_reset import ResidentResetBank
    from human_fly.warp_training_backend import WarpTrainingBackend
    from scripts.eval_student import load_student
    from scripts.ppo_finetune import Policy, Critic, pre_tanh, episode_spec
    torch.set_num_threads(a.threads)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    heartbeat = None
    if cuda:
        from human_fly.vram_heartbeat import Heartbeat
        from scripts.benchmark_mjwarp import AllocationBudget
        heartbeat = Heartbeat(torch)
        limit = int(os.environ.get('HUMAN_FLY_TORCH_LIMIT_BYTES', '2000000000'))
        torch.cuda.set_per_process_memory_fraction(min(limit, 2_000_000_000)/torch.cuda.get_device_properties(0).total_memory, 0)
        wdev = wp.get_device(a.device)
        guard = AllocationBudget(wdev.get_allocator(), int(a.warp_limit))
        wp.set_device_allocator(wdev, guard); wp.set_mempool_release_threshold(wdev, 0)
    rng = np.random.default_rng(a.seed)

    # ---- native world: model, key bodies, command, training start templates
    world = ReviewWorld()
    model = world.model
    helper = BalanceFeatures(model)
    zero_force = np.zeros((a.horizon+200, 3))
    world.scheduled_force, world.scheduled_bodies = zero_force, ['thoracic1']*len(zero_force)
    wm, conversion = put_pinned_model(model, mjw, wp)
    starts, template_arrays = [], None
    for k in range(a.templates):
        seed, index = int(rng.choice(TRAIN_SOURCES)), int(rng.integers(50, 301))
        world.reset(seed, index=index, disturbance=None)
        d = mujoco.MjData(model)
        mujoco.mj_setState(model, d, state(model, world.data), mujoco.mjtState.mjSTATE_INTEGRATION)
        d.xfrc_applied[:] = 0
        mujoco.mj_fwdPosition(model, d); mujoco.mj_fwdVelocity(model, d)
        one = mjw.put_data(model, d, nworld=1, nconmax=128, njmax=512)
        wp.synchronize()
        arrays = {name: wp.to_torch(v).clone() for name, v in world_arrays(one, wp)}
        template_arrays = {n: [v] for n, v in arrays.items()} if template_arrays is None else \
            {n: template_arrays[n]+[arrays[n]] for n in arrays}
        starts.append((seed, index))
        if k == 0:
            first = d
    templates = {n: torch.cat(v) for n, v in template_arrays.items()}
    template_bytes = sum(v.numel()*v.element_size() for v in templates.values())
    n = a.worlds
    wd = mjw.put_data(model, first, nworld=n, nconmax=128, njmax=512)
    wp.synchronize()
    bank = ResidentResetBank(wp, mjw, wm, wd, templates, max_temporary_bytes=512_000_000)
    # Spread the initial worlds over the templates.
    initial = torch.arange(n, device=dev) % a.templates
    bank.reset(torch.arange(n, device=dev), initial)

    names = [model.body(i).name for i in range(model.nbody)]
    kinds = {k: a.difficulty for k in ('wind', 'jab', 'shove')}
    world_kind = ['calm']*n

    def schedules(indices):
        forces, bodies = [], []
        for i in indices.tolist():
            kind, force, body = episode_spec(rng, dict(kinds), a.horizon)
            world_kind[i] = str(kind)
            forces.append(force); bodies.append([names.index(b) for b in body])
        return (torch.tensor(np.asarray(forces), dtype=torch.float32, device=dev),
                torch.tensor(np.asarray(bodies), dtype=torch.int64, device=dev))

    f0, b0 = schedules(torch.arange(n))
    commands = torch.tensor(np.repeat(np.asarray(world.command, np.float32)[None], n, 0), device=dev)
    backend = WarpTrainingBackend(
        wp, mjw, wm, wd, bank, key_ids=list(world.key_ids), pelvis=helper.root, upper=helper.upper,
        floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev), commands=commands,
        horizons=torch.full((n,), a.horizon, device=dev, dtype=torch.int64),
        choose_templates=lambda i: torch.randint(0, a.templates, i.shape, device=dev),
        force=f0, force_body=b0, choose_schedules=schedules)

    # ---- learner
    student = load_student(a.init).to(dev)
    anchor = load_student(a.init).to(dev).eval()
    for q in anchor.parameters():
        q.requires_grad_(False)
    policy, critic = Policy(student, a.log_std).to(dev), Critic(student).to(dev)
    gi = student.group_index.to(dev)
    popt = torch.optim.Adam(policy.parameters(), lr=a.lr)
    copt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)
    it, total = 0, 0
    ckpt = a.out/'ppo.pt'
    if ckpt.exists():
        s = torch.load(ckpt, map_location=dev, weights_only=False)
        policy.load_state_dict(s['policy']); critic.load_state_dict(s['critic'])
        popt.load_state_dict(s['popt']); copt.load_state_dict(s['copt'])
        it, total, kinds = s['iteration'], s['steps'], s['kinds']
        for g in popt.param_groups:  # --lr governs a resumed run (night restart at half rate)
            g['lr'] = a.lr
    else:
        (a.out/'config.json').write_text(json.dumps(dict({k: str(v) for k, v in vars(a).items()},
                                                         versions=versions, starts=starts), indent=1))

    class Wrapped:
        """Collector sees 138-group pre-tanh actions and raw+force observations."""
        def _obs(self, raw):
            return torch.cat((raw, backend.force[backend.rows, backend.ticks.clamp_max(backend.force.shape[1]-1)]), 1)

        def step(self, u):
            obs, r, term, trunc = backend.step(torch.tanh(u)[:, gi])
            return self._obs(obs), r, term, trunc

        def reset(self, indices):
            backend.reset(indices)
            return self._obs(backend.observation)[indices]

    env = Wrapped()
    finished = []
    original_reset = env.reset

    def tracking_reset(indices):
        for i in indices.tolist():
            finished.append((world_kind[i], bool(backend.ticks[i] < a.horizon)))
        return original_reset(indices)
    env.reset = tracking_reset

    def act(obs, memory):
        with torch.no_grad():
            m = policy.mean(obs[:, :2304])
            std = policy.log_std.exp()
            u = m+std*torch.randn_like(m)
            logp = torch.distributions.Normal(m, std).log_prob(u).sum(-1)
            v = critic(obs[:, :2304], obs[:, 2304:])
        return PolicyOutput(u, logp, v)

    def value_fn(obs):
        with torch.no_grad():
            return critic(obs[:, :2304], obs[:, 2304:])

    frontier = Frontier(env._obs(backend.observation), backend.ticks.clone(), torch.zeros(n, device=dev, dtype=torch.int64))
    log = (a.out/'metrics.jsonl').open('a')
    last_save = time.monotonic()

    def save(tag):
        torch.save(dict(policy=policy.state_dict(), critic=critic.state_dict(), popt=popt.state_dict(),
                        copt=copt.state_dict(), iteration=it, steps=total, kinds=kinds), ckpt.with_suffix('.tmp'))
        os.replace(ckpt.with_suffix('.tmp'), ckpt)
        sd = {k: v.detach().cpu() for k, v in policy.student.state_dict().items()}
        torch.save(dict(learner=dict(config=policy.student.config, state_dict=sd), iteration=it, steps=total),
                   a.out/f'student-{tag}.pt')

    try:
        while it < a.iterations and time.monotonic()-started < a.seconds and time.time() < a.deadline:
            t0 = time.monotonic()
            finished.clear()
            rollout = collect(frontier, steps=a.steps, action_size=138, max_retained_bytes=8_000_000_000,
                              policy=act, value_fn=value_fn, backend=env, gamma=a.gamma, lam=a.lam)
            frontier = rollout.frontier
            if cuda:
                torch.cuda.synchronize()
            collect_s = time.monotonic()-t0
            d = rollout.data
            obs = d['observation'].reshape(-1, d['observation'].shape[-1])
            u, old = d['action'].reshape(-1, 138), d['log_prob'].reshape(-1)
            adv, ret = d['advantage'].reshape(-1), d['return'].reshape(-1)
            nadv = (adv-adv.mean())/(adv.std()+1e-8)
            m_total = len(obs); total += m_total
            stats = dict(pl=0., vl=0., anchor=0., kl=0., clipfrac=0., k=0)
            stop = False
            t1 = time.monotonic()
            for _ in range(a.epochs):
                order = torch.randperm(m_total, device=dev)
                for s0 in range(0, m_total, a.minibatch):
                    idx = order[s0:s0+a.minibatch]
                    value = critic(obs[idx, :2304], obs[idx, 2304:])
                    vloss = .5*((value-ret[idx])/100.).square().mean()
                    copt.zero_grad(); vloss.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 1.); copt.step()
                    stats['vl'] += float(vloss)
                    if it >= a.critic_warmup and not stop:
                        m = policy.mean(obs[idx, :2304])
                        dist = torch.distributions.Normal(m, policy.log_std.exp())
                        logp = dist.log_prob(u[idx]).sum(-1)
                        ratio = (logp-old[idx]).exp()
                        surrogate = torch.min(ratio*nadv[idx], ratio.clamp(1-a.clip, 1+a.clip)*nadv[idx]).mean()
                        with torch.no_grad():
                            m0 = pre_tanh(anchor, obs[idx, :2304])
                        anchor_loss = (m-m0).square().mean()
                        loss = -surrogate+a.anchor*anchor_loss
                        popt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(policy.parameters(), .5); popt.step()
                        with torch.no_grad():
                            kl = float(((ratio-1)-(logp-old[idx])).mean())
                        stats['kl'] += kl; stats['clipfrac'] += float(((ratio-1).abs() > a.clip).float().mean())
                        stats['pl'] += float(-surrogate); stats['anchor'] += float(anchor_loss)
                        stop = kl > a.target_kl
                    stats['k'] += 1
            update_s = time.monotonic()-t1
            it += 1
            by = {}
            for kind, fell in finished:
                g = by.setdefault(kind, [0, 0]); g[0] += 1; g[1] += fell
            for kind, (count, fell) in by.items():
                if kind in kinds:
                    kinds[kind] = float(np.clip(kinds[kind]*np.exp(a.adaptive_rate*(a.adaptive*count-fell)), .05, 3.))
            k = max(stats.pop('k'), 1)
            row = dict(iteration=it, steps=total, decisions_per_s=round(m_total/collect_s, 1),
                       collect_s=round(collect_s, 2), update_s=round(update_s, 2),
                       reward_per_step=float(d['reward'].mean()), episodes={kk: v for kk, v in by.items()},
                       difficulty={kk: round(v, 3) for kk, v in kinds.items()},
                       **{kk: round(v/k, 5) for kk, v in stats.items()},
                       substeps=backend.completed_substeps, wall=round(time.monotonic()-started))
            if cuda:
                free, total_mem = torch.cuda.mem_get_info()
                row.update(device_used_gb=round((total_mem-free)/1e9, 3), warp_peak_gb=round(guard.peak/1e9, 3),
                           torch_peak_gb=round(torch.cuda.max_memory_allocated()/1e9, 3))
            if it == 1:
                row.update(template_gb=round(template_bytes/1e9, 3))
            log.write(json.dumps(row)+'\n'); log.flush()
            print(json.dumps(row), flush=True)
            if time.monotonic()-last_save > 60*a.save_minutes:
                save(f'{it:05d}'); last_save = time.monotonic()
    finally:
        save(f'{it:05d}')
        if heartbeat is not None:
            heartbeat.close()


if __name__ == '__main__':
    main()
