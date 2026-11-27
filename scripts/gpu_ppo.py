"""Batched PPO of a CommonStudent in MuJoCo Warp (GPU night plan, tier T2: the base policy).

Policy parametrisation as scripts/ppo_finetune.py (native CPU): Gaussian in pre-tanh 138-group space
around the student's mean, executed as tanh -> 700 muscles through the fixed group map; task reward v1
(batched_task); a privileged critic that also sees the applied external force; a weak anchor to the
initial student. Physics is the Warp training backend; start states are native training-source states
(sources 10-39, index 50..300; templates chosen at random on reset).

Disturbances follow the common review matrix's rules (scripts/review_sampler: calm, wind, lateral, back,
mixed, mixed by --mix), with fresh seeds, over the review's 30 s horizon. Each world's first episode starts
part-way through its schedule (random offset, shorter horizon) so the worlds do not all reset together;
those episodes are logged as "stagger" and left out of the tripwire.

Update machinery of scripts/gpu_tracker.py (T1): full-rollout actor step with an adaptive KL region
(default; --no-full-batch-update for the per-minibatch KL stop), --resume-log-std, STOP file, tripwire.
Tripwire: rolling fell fractions of calm and wind episodes (--guard-episodes each), counted from iteration
--guard-warmup+1 of this process (default ceil(horizon/steps): until then the ended episodes lean towards falls);
if either fell count exceeds its limit (--guard-calm-rate, --guard-wind-rate) by more than --guard-z binomial
standard deviations, the run writes REGRESSED ("guard:<iteration>:<ratio>", ratio = largest rate/limit) and
STOP and ends.

--device cpu (Warp CPU device) for daytime smoke tests; --device cuda:0 only under
`human_fly.runtime --gpu --gpu-telemetry inproc` inside the night window.
Checkpoints: ppo.pt (resumable: policy, critic, optimisers, iteration, steps), its snapshot ppo-<iteration>.pt
(rollback point), student-<iteration>.pt (eval_student.load_student format, so
`eval_review_tracker --tracker zero --init student-<iteration>.pt` evaluates it natively), and one saves.jsonl
row per save (iteration, guard_rate = the tripwire ratio, calm and wind windows).
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np

TRAIN_SOURCES = tuple(range(10, 40))


def main():
    from scripts.review_sampler import CONDITIONS, DEFAULT_MIX, Tripwire, episode, parse_mix
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--worlds', type=int, default=8)
    p.add_argument('--steps', type=int, default=32, help='decisions per world per iteration')
    p.add_argument('--templates', type=int, default=16, help='native training start states')
    p.add_argument('--horizon', type=int, default=1500, help='episode ticks (the review: 1500 = 30 s)')
    p.add_argument('--mix', default=DEFAULT_MIX, help='episode share per review condition')
    p.add_argument('--no-stagger', action='store_true', help='start every world at tick 0 of a full episode')
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--critic-lr', type=float, default=3e-4)
    p.add_argument('--critic-warmup', type=int, default=8)
    p.add_argument('--log-std', type=float, default=math.log(.35), help='exploration log-std (default sigma 0.35, T1 §18)')
    p.add_argument('--resume-log-std', type=float, default=None, help='set the exploration log-std after loading ppo.pt')
    p.add_argument('--anchor', type=float, default=.1)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=512,
                   help='1024 OOMs the 2 GB torch cap in the actor update (HUMAN_FLY_TORCH_LIMIT_BYTES); 4096 did on 12 Nov')
    p.add_argument('--target-kl', type=float, default=.02)
    p.add_argument('--clip', type=float, default=.2)
    p.add_argument('--gamma', type=float, default=.99, help='0.995: a 4 s credit horizon (wind falls come at about 17 s)')
    p.add_argument('--lam', type=float, default=.95)
    p.add_argument('--full-batch-update', action=argparse.BooleanOptionalAction, default=True,
                   help='one actor step per epoch on the gradient of the whole rollout, then a KL check on a fixed subset '
                        'with an adaptive step size (gpu_tracker); --no-full-batch-update: per-minibatch steps with a KL stop')
    # Coarse collapse detectors, not the adoption rule (the orchestrator's native check wants 0 calm events): the
    # stochastic policy at sigma 0.35 has never been measured on calm or wind, so the limits leave room above it.
    p.add_argument('--guard-calm-rate', type=float, default=.15, help='tripwire: fell fraction of calm episodes')
    p.add_argument('--guard-wind-rate', type=float, default=.6,
                   help='tripwire: fell fraction of wind episodes (deterministic graph-bal2x: v1 31/100, v2 selection 8/20)')
    p.add_argument('--guard-episodes', type=int, default=100, help='tripwire: episodes per kind in the rolling window ("0" disables)')
    p.add_argument('--guard-z', type=float, default=2.5,
                   help='tripwire: trips when a window\'s fell count exceeds limit*n by more than this many binomial '
                        'standard deviations (0: the plain rate > limit rule)')
    p.add_argument('--guard-warmup', type=int, default=None,
                   help='tripwire: iterations after this process starts whose ended episodes are not counted (default '
                        'ceil(horizon/steps): falls end early, and survivors of the first full episodes, which start '
                        'staggered over the first horizon, end up to two horizons in)')
    p.add_argument('--seed', type=int, default=81112001)
    p.add_argument('--restart', type=int, default=0,
                   help='mixed into the seed (the orchestrator passes its attempt number, so a rollback does not '
                        'replay the same templates, disturbances and exploration noise)')
    p.add_argument('--seconds', type=float, default=600., help='wall budget for this process')
    p.add_argument('--deadline', type=float, default=float('inf'), help='absolute stop time, unix seconds (night window; unaffected by queueing)')
    p.add_argument('--iterations', type=int, default=10**9)
    p.add_argument('--save-minutes', type=float, default=15.)
    p.add_argument('--warp-limit', type=float, default=4.5e9, help='Warp allocator cap, bytes (cuda)')
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    started = time.monotonic()
    mix = parse_mix(a.mix)
    assert 1 <= a.horizon <= 1500, 'the backend allows horizons of 1..1500 ticks'
    warmup = a.guard_warmup if a.guard_warmup is not None else -(-a.horizon//a.steps)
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
    from scripts.ppo_finetune import Policy, Critic, pre_tanh
    torch.set_num_threads(a.threads)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    heartbeat = guard = None
    if cuda:
        from human_fly.vram_heartbeat import Heartbeat
        from scripts.benchmark_mjwarp import AllocationBudget
        heartbeat = Heartbeat(torch)
        limit = int(os.environ.get('HUMAN_FLY_TORCH_LIMIT_BYTES', '2000000000'))
        torch.cuda.set_per_process_memory_fraction(min(limit, 2_000_000_000)/torch.cuda.get_device_properties(0).total_memory, 0)
        wdev = wp.get_device(a.device)
        guard = AllocationBudget(wdev.get_allocator(), int(a.warp_limit))
        wp.set_device_allocator(wdev, guard); wp.set_mempool_release_threshold(wdev, 0)
    rng = np.random.default_rng([a.seed, a.restart])
    torch.manual_seed(int(rng.integers(2**62)))  # exploration noise (torch.randn) differs per restart too

    # ---- native world: model, key bodies, command, training start templates
    world = ReviewWorld()
    model = world.model
    helper = BalanceFeatures(model)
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
    bank.reset(torch.arange(n, device=dev), torch.arange(n, device=dev) % a.templates)

    body_id = {model.body(i).name: i for i in range(model.nbody)}
    world_kind = ['calm']*n
    staggered = [False]*n  # this world's current episode is its staggered first one

    def schedules(indices, offsets=None):
        forces, bodies = [], []
        for j, i in enumerate(indices.tolist()):
            o = 0 if offsets is None else int(offsets[j])
            world_kind[i], force, body = episode(rng, mix, o)
            staggered[i] = o > 0
            forces.append(force); bodies.append([body_id[b] for b in body])
        return (torch.tensor(np.asarray(forces), dtype=torch.float32, device=dev),
                torch.tensor(np.asarray(bodies), dtype=torch.int64, device=dev))

    offsets = np.zeros(n, np.int64) if a.no_stagger else rng.integers(0, a.horizon, n)
    f0, b0 = schedules(torch.arange(n), offsets)
    commands = torch.tensor(np.repeat(np.asarray(world.command, np.float32)[None], n, 0), device=dev)

    def choose(indices):
        backend.horizons[indices] = a.horizon  # every episode after the staggered first one is a full one
        return torch.randint(0, a.templates, indices.shape, device=dev)

    backend = WarpTrainingBackend(
        wp, mjw, wm, wd, bank, key_ids=list(world.key_ids), pelvis=helper.root, upper=helper.upper,
        floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev), commands=commands,
        horizons=torch.tensor(a.horizon-offsets, device=dev, dtype=torch.int64),
        choose_templates=choose, force=f0, force_body=b0, choose_schedules=schedules)

    # ---- learner
    student = load_student(a.init).to(dev)
    anchor = load_student(a.init).to(dev).eval()
    for q in anchor.parameters():
        q.requires_grad_(False)
    policy, critic = Policy(student, a.log_std).to(dev), Critic(student).to(dev)
    params = list(policy.parameters())
    gi = student.group_index.to(dev)
    popt = torch.optim.Adam(params, lr=a.lr)
    copt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)
    it, total = 0, 0
    ckpt = a.out/'ppo.pt'
    if ckpt.exists():
        s = torch.load(ckpt, map_location=dev, weights_only=False)
        if s.get('sampler') != 'review':
            raise ValueError(f'{ckpt} is not a review-sampler gpu_ppo state (the old curriculum trainer saved "kinds")')
        policy.load_state_dict(s['policy']); critic.load_state_dict(s['critic'])
        popt.load_state_dict(s['popt']); copt.load_state_dict(s['copt'])
        it, total = s['iteration'], s['steps']
        if a.resume_log_std is not None:
            policy.log_std.data.fill_(a.resume_log_std)
        for g in popt.param_groups:  # --lr governs a resumed run (night restart at half rate)
            g['lr'] = a.lr
    else:
        (a.out/'config.json').write_text(json.dumps(dict({k: str(v) for k, v in vars(a).items()},
                                                         versions=versions, starts=starts), indent=1))

    finished = []  # (condition, fell, staggered) per episode ended in this iteration

    class Wrapped:
        """Collector sees 138-group pre-tanh actions and raw+force observations."""
        def _obs(self, raw):
            return torch.cat((raw, backend.force[backend.rows, backend.ticks.clamp_max(backend.force.shape[1]-1)]), 1)

        def step(self, u):
            obs, r, term, trunc = backend.step(torch.tanh(u)[:, gi])
            for i in torch.nonzero(term | trunc).flatten().tolist():
                finished.append((world_kind[i], bool(term[i]), staggered[i]))
            return self._obs(obs), r, term, trunc

        def reset(self, indices):
            backend.reset(indices)
            return self._obs(backend.observation)[indices]

    env = Wrapped()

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
    trip = Tripwire(a.guard_calm_rate, a.guard_wind_rate, max(a.guard_episodes, 1), z=a.guard_z)
    lr_mult, reverted = 1., 0  # --full-batch-update: adaptive trust region on the actor rate
    first_it = it
    # iteration of the latest save (the final save skips a repeat; a resumed state's iteration is saved already)
    saved = [it if ckpt.exists() else None]

    def save(tag):
        saved[0] = it
        torch.save(dict(policy=policy.state_dict(), critic=critic.state_dict(), popt=popt.state_dict(),
                        copt=copt.state_dict(), iteration=it, steps=total, sampler='review'), ckpt.with_suffix('.tmp'))
        os.replace(ckpt.with_suffix('.tmp'), ckpt)
        shutil.copyfile(ckpt, a.out/f'ppo-{tag}.pt')  # rollback point (orchestrator)
        sd = {k: v.detach().cpu() for k, v in policy.student.state_dict().items()}
        torch.save(dict(learner=dict(config=policy.student.config, state_dict=sd), init=a.init, iteration=it, steps=total),
                   a.out/f'student-{tag}.pt')
        ratio, detail = trip.rate()
        with (a.out/'saves.jsonl').open('a') as f:
            f.write(json.dumps(dict(iteration=it, guard_rate=ratio, guard=detail))+'\n')

    try:
        while (it < a.iterations and time.monotonic()-started < a.seconds and time.time() < a.deadline
               and not (a.out/'STOP').exists()):  # STOP: the orchestrator found a regression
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
            stats = dict(pl=0., vl=0., anchor=0., kl=0., clipfrac=0.)
            counts = dict(critic=0, actor=0)  # the actor counts only the steps taken (the KL stop ends them early)
            stop = False
            t1 = time.monotonic()

            def critic_step(idx):
                vloss = .5*((critic(obs[idx, :2304], obs[idx, 2304:])-ret[idx])/100.).square().mean()
                copt.zero_grad(); vloss.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 1.); copt.step()
                stats['vl'] += float(vloss.detach()); counts['critic'] += 1

            def actor_terms(idx):
                m = policy.mean(obs[idx, :2304])
                logp = torch.distributions.Normal(m, policy.log_std.exp()).log_prob(u[idx]).sum(-1)
                ratio = (logp-old[idx]).exp()
                surrogate = torch.min(ratio*nadv[idx], ratio.clamp(1-a.clip, 1+a.clip)*nadv[idx]).mean()
                with torch.no_grad():
                    m0 = pre_tanh(anchor, obs[idx, :2304])
                anchor_loss = (m-m0).square().mean()
                with torch.no_grad():
                    kl = ((ratio-1)-(logp-old[idx])).mean()
                    clipfrac = ((ratio-1).abs() > a.clip).float().mean()
                return -surrogate+a.anchor*anchor_loss, surrogate, anchor_loss, kl, clipfrac

            def subset_kl(idx):
                with torch.no_grad():
                    total_kl = 0.
                    for s0 in range(0, len(idx), a.minibatch):
                        chunk = idx[s0:s0+a.minibatch]
                        logp = torch.distributions.Normal(policy.mean(obs[chunk, :2304]), policy.log_std.exp()).log_prob(u[chunk]).sum(-1)
                        total_kl += float(((logp-old[chunk]).exp()-1-(logp-old[chunk])).sum())
                return total_kl/len(idx)

            kl_idx = torch.randperm(m_total, device=dev)[:4096]  # fixed for the iteration (full-batch update)
            for _ in range(a.epochs):
                order = torch.randperm(m_total, device=dev)
                if a.full_batch_update:
                    for s0 in range(0, m_total, a.minibatch):
                        critic_step(order[s0:s0+a.minibatch])
                    if it >= a.critic_warmup and not stop:
                        backup = [q.detach().clone() for q in params]
                        popt.zero_grad()
                        for s0 in range(0, m_total, a.minibatch):
                            idx = order[s0:s0+a.minibatch]
                            loss, surrogate, anchor_loss, kl, clipfrac = actor_terms(idx)
                            (loss*len(idx)/m_total).backward()
                            w = len(idx)/m_total
                            stats['clipfrac'] += w*float(clipfrac); stats['pl'] += w*float(-surrogate.detach())
                            stats['anchor'] += w*float(anchor_loss.detach())
                        nn.utils.clip_grad_norm_(params, .5); popt.step(); counts['actor'] += 1
                        kl = subset_kl(kl_idx)  # after the step: the policy that would be kept
                        stats['kl'] += kl
                        if kl > 1.5*a.target_kl:  # overshoot: undo the step and trust a smaller one next time
                            for q, b in zip(params, backup):
                                q.data.copy_(b)
                            lr_mult = max(lr_mult/2, 1/32); reverted += 1
                        elif kl < .5*a.target_kl:
                            lr_mult = min(1., lr_mult*1.25)
                        for g_ in popt.param_groups:
                            g_['lr'] = a.lr*lr_mult
                        stop = kl > a.target_kl
                    continue
                for s0 in range(0, m_total, a.minibatch):
                    idx = order[s0:s0+a.minibatch]
                    critic_step(idx)
                    if it >= a.critic_warmup and not stop:
                        loss, surrogate, anchor_loss, kl, clipfrac = actor_terms(idx)
                        popt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, .5); popt.step()
                        counts['actor'] += 1
                        stats['kl'] += float(kl); stats['clipfrac'] += float(clipfrac)
                        stats['pl'] += float(-surrogate.detach()); stats['anchor'] += float(anchor_loss.detach())
                        stop = float(kl) > a.target_kl
            update_s = time.monotonic()-t1
            it += 1
            by = {c: dict(n=0, fell=0, survived=0) for c in (*CONDITIONS, 'stagger')}
            for kind, fell, stag in finished:
                g = by['stagger' if stag else kind]
                g['n'] += 1; g['fell'] += fell; g['survived'] += not fell
            if it-first_it > warmup:  # before: episode ends not yet in a steady state (biased towards falls)
                trip.add({k: (by[k]['n'], by[k]['fell']) for k in ('calm', 'wind')})
            ratio, detail = trip.rate()
            kc, ka = max(counts['critic'], 1), max(counts['actor'], 1)
            row = dict(iteration=it, steps=total, decisions_per_s=round(m_total/collect_s, 1),
                       wall_decisions_per_s=round(m_total/(collect_s+update_s), 1),
                       collect_s=round(collect_s, 2), update_s=round(update_s, 2),
                       reward_per_step=float(d['reward'].mean()), episodes={k: v for k, v in by.items() if v['n']},
                       std=float(policy.log_std.detach().exp().mean()), actor_steps=counts['actor'], lr_mult=lr_mult, reverted=reverted,
                       **{kk: round(v/(kc if kk == 'vl' else ka), 5) for kk, v in stats.items()},
                       guard_rate=None if ratio is None else round(ratio, 4), guard=detail,
                       substeps=backend.completed_substeps, wall=round(time.monotonic()-started))
            if cuda:
                free, total_mem = torch.cuda.mem_get_info()
                row.update(device_used_gb=round((total_mem-free)/1e9, 3), warp_peak_gb=round(guard.peak/1e9, 3),
                           torch_peak_gb=round(torch.cuda.max_memory_allocated()/1e9, 3))
            if it == 1:
                row.update(template_gb=round(template_bytes/1e9, 3))
            log.write(json.dumps(row)+'\n'); log.flush()
            print(json.dumps(row), flush=True)
            if a.guard_episodes and trip.tripped():
                try:  # exclusive: a native-evaluation failure reported first keeps its (earlier) rollback point
                    fd = os.open(a.out/'REGRESSED', os.O_WRONLY | os.O_CREAT | os.O_EXCL)
                    os.write(fd, f'guard:{it}:{ratio:.3f}'.encode()); os.close(fd)
                except FileExistsError:
                    pass
                (a.out/'STOP').touch()
                print(json.dumps(dict(tripwire='calm/wind', iteration=it, ratio=round(ratio, 4), guard=detail)), flush=True)
                break
            if time.monotonic()-last_save > 60*a.save_minutes:
                save(f'{it:05d}'); last_save = time.monotonic()
    finally:
        if saved[0] != it:
            save(f'{it:05d}')
        if heartbeat is not None:
            heartbeat.close()


if __name__ == '__main__':
    main()
