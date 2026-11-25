"""Motion-tracker PPO in batched Warp physics (GPU night plan, tier T1).

Policy: human_fly.reference_features.ReferenceStudent around graph-bal2x (the
fly-graph student plus zero-initialised reference inputs, so step 0 is exactly
the balance-trained walker). Episodes start at a random frame of a training
clip (reference-state initialisation from the clip bank, scripts/build_clip_bank)
and last until the clip's end, a fall, or a mean marker error above
--max-error metres (early termination). Reward: imitation_reward (pelvis-relative
heading-frame markers, joints, pelvis velocity and height, alive). Optional small
random pushes (episode_spec at --push-difficulty). PPO in pre-tanh 138-group
space as in ppo_finetune/gpu_ppo, with a weak anchor to the initial student.

--device cpu for daytime smoke tests; cuda:0 only under human_fly.runtime --gpu.
Checkpoints: ppo.pt (resumable), its snapshot ppo-<iteration>.pt and tracker-<iteration>.pt.
A STOP file in --out ends the run after the current iteration (with a final save).
Training tripwire (13 Nov: at reference x300 the teacher walk collapsed within ~15 min,
before any native evaluation of a save finished): if the --guard-clip episodes lost or
fallen over the latest iterations (at least --guard-episodes of them) exceed --guard-rate,
the run writes REGRESSED ("guard:<iteration>:<rate>") and STOP and ends. Healthy runs lose
about 3 % of teacher-walk episodes (12 Nov, x30). Each save appends its iteration and the
rolling rate to saves.jsonl, which the orchestrator uses to pick the rollback point.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np


def load_bank(path, dev):
    import torch
    z = np.load(path)
    ranges = json.loads(str(z['ranges']))
    t = {k: torch.tensor(z[k], device=dev) for k in ('pose', 'yaw', 'joints')}
    return z, ranges, t


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', default='artifacts/claude/bc/graph-bal2x/checkpoint.pt')
    p.add_argument('--bank', default='/home/mark/tmp/human-fly/claude/clip-bank/bank.npz')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--worlds', type=int, default=8)
    p.add_argument('--steps', type=int, default=32)
    p.add_argument('--templates', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--ref-lr-scale', type=float, default=30., help='learning-rate multiplier for the reference layer')
    p.add_argument('--critic-lr', type=float, default=3e-4)
    p.add_argument('--critic-warmup', type=int, default=8)
    p.add_argument('--log-std', type=float, default=-3.)
    p.add_argument('--anchor', type=float, default=.1)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=1024)  # 4096 OOMs the 2 GB torch cap in the actor update (night 12 Nov)
    p.add_argument('--target-kl', type=float, default=.02)
    p.add_argument('--clip', type=float, default=.2)
    p.add_argument('--gamma', type=float, default=.98)
    p.add_argument('--lam', type=float, default=.95)
    p.add_argument('--max-error', type=float, default=.4)
    p.add_argument('--push-difficulty', type=float, default=.3)
    p.add_argument('--vel-gate', default='', help='LO,HI,HOLD: fade the reference input to zero as the reference-error velocity norm rises from LO to HI, '
                   'kept at its lowest value of the last HOLD ticks (eval_tracker --gate-on vel); stored in the saves, so evaluations apply it')
    p.add_argument('--back-push-share', type=float, default=0.,
                   help='fraction of episodes whose pushes are replaced by one review-matrix back push (thoracic1, +x, 30-90 N, 30-60 ticks, '
                        'starting at tick 100-150); the default pushes are 9-27 N, so the tracker never trained against the strength the gate uses')
    p.add_argument('--seed', type=int, default=81112101)
    p.add_argument('--seconds', type=float, default=600.)
    p.add_argument('--deadline', type=float, default=float('inf'), help='absolute stop time, unix seconds (night window; unaffected by queueing)')
    p.add_argument('--iterations', type=int, default=10**9)
    p.add_argument('--save-minutes', type=float, default=15.)
    p.add_argument('--warp-limit', type=float, default=4.5e9)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--ref-mode', choices=('absolute', 'error'), default='absolute',
                   help='reference input: the reference frames, or reference minus current pose (zero on track)')
    p.add_argument('--guard-clip', default='teacher_walk', help='tripwire clip ("" disables the tripwire)')
    p.add_argument('--guard-rate', type=float, default=.15, help='tripwire: lost-or-fell fraction of guard-clip episodes')
    p.add_argument('--guard-episodes', type=int, default=100, help='tripwire: episodes in the rolling window')
    p.add_argument('--guard-warmup', type=int, default=50,
                   help='tripwire: iterations after this process starts before it may fire (14 Nov: all worlds reset '
                        'together on a start, so the first episodes to end are the quick failures; a successful walk '
                        'lasts up to 1500 ticks, ~47 iterations; every resume tripped 5 iterations in)')
    p.add_argument('--obs-clamp', type=float, default=10.,
                   help='clip of the student\'s normalised physical inputs (trained at 10; 3 keeps off-walk states from saturating it)')
    p.add_argument('--resume-log-std', type=float, default=None,
                   help='set the exploration log-std after loading ppo.pt (a seeded arm can explore wider than its parent)')
    p.add_argument('--walk-start-share', type=float, default=None,
                   help='probability that an episode starts on the guard clip (default: uniform over templates, which gave '
                        'the teacher walk 74-83 %% of the ticks on 14 Nov; 0.035 gives about 20 %%)')
    p.add_argument('--full-batch-update', action='store_true',
                   help='one actor step per epoch on the gradient accumulated over the whole rollout, then a KL check on a fixed '
                        'subset (the per-minibatch KL stop allowed 2-3.5 noise-dominated actor steps per iteration on 14 Nov)')
    p.add_argument('--exclude-clips', default='', help='comma list of bank clips never used as starts (e.g. dance_steps)')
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
    from human_fly.reference_features import (FUTURE, HEADING, REF_DIM, ReferenceStudent, imitation_reward,
                                              policy_features, pose)
    from human_fly.warp_batch import world_arrays
    from human_fly.warp_resident_reset import ResidentResetBank
    from human_fly.warp_training_backend import WarpTrainingBackend
    from scripts.eval_student import load_student
    from scripts.ppo_finetune import episode_spec, pre_tanh
    torch.set_num_threads(a.threads)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    heartbeat = guard = None
    if cuda:
        from human_fly.vram_heartbeat import Heartbeat
        from scripts.benchmark_mjwarp import AllocationBudget
        heartbeat = Heartbeat(torch)
        torch.cuda.set_per_process_memory_fraction(2_000_000_000/torch.cuda.get_device_properties(0).total_memory, 0)
        wdev = wp.get_device(a.device)
        guard = AllocationBudget(wdev.get_allocator(), int(a.warp_limit))
        wp.set_device_allocator(wdev, guard); wp.set_mempool_release_threshold(wdev, 0)
    rng = np.random.default_rng(a.seed)

    z, ranges, table = load_bank(a.bank, dev)
    world = ReviewWorld()
    model = world.model
    helper = BalanceFeatures(model)
    wm, _ = put_pinned_model(model, mjw, wp)
    # Reference-state initialisation frames: every 2nd frame, leaving room for the future window.
    tail = max(FUTURE)+5
    excluded = {c for c in a.exclude_clips.split(',') if c}
    assert excluded <= {r['clip'] for r in ranges}, f'unknown clips in --exclude-clips: {excluded}'
    assert not a.guard_clip or (a.guard_clip in {r['clip'] for r in ranges} and a.guard_clip not in excluded), \
        f'--guard-clip {a.guard_clip!r} must be a training clip that is not excluded'
    candidates = [(f, r['end']) for r in ranges if r['clip'] not in excluded
                  for f in range(r['start'], r['end']-tail-10, 2)]
    pick = rng.choice(len(candidates), size=min(a.templates, len(candidates)), replace=False)
    starts = [candidates[i] for i in sorted(pick)]
    template_arrays, first = None, None
    for f, _ in starts:
        d = mujoco.MjData(model)
        d.qpos[:], d.qvel[:], d.act[:] = z['qpos'][f], z['qvel'][f], z['act']
        mujoco.mj_fwdPosition(model, d); mujoco.mj_fwdVelocity(model, d)
        one = mjw.put_data(model, d, nworld=1, nconmax=128, njmax=512)
        wp.synchronize()
        arrays = {k: wp.to_torch(v).clone() for k, v in world_arrays(one, wp)}
        template_arrays = {k: [v] for k, v in arrays.items()} if template_arrays is None else \
            {k: template_arrays[k]+[arrays[k]] for k in arrays}
        first = first or d
    templates = {k: torch.cat(v) for k, v in template_arrays.items()}
    start_row = torch.tensor([f for f, _ in starts], device=dev)
    end_row = torch.tensor([e for _, e in starts], device=dev)
    n = a.worlds
    wd = mjw.put_data(model, first, nworld=n, nconmax=128, njmax=512)
    wp.synchronize()
    bank = ResidentResetBank(wp, mjw, wm, wd, templates, max_temporary_bytes=512_000_000)
    start_weights = None
    if a.walk_start_share is not None:
        assert a.guard_clip, '--walk-start-share needs --guard-clip'
        is_guard = torch.tensor([any(r['clip'] == a.guard_clip and r['start'] <= f < r['end'] for r in ranges) for f, _ in starts],
                                device=dev)
        assert 0 < int(is_guard.sum()) < len(starts), 'the guard clip needs templates, and so does the rest'
        start_weights = torch.where(is_guard, a.walk_start_share/is_guard.sum(), (1-a.walk_start_share)/(~is_guard).sum())

    def draw(shape):
        if start_weights is None:
            return torch.randint(0, len(starts), shape, device=dev)
        return torch.multinomial(start_weights, shape.numel(), replacement=True).reshape(shape)

    chosen = draw(torch.Size([n])) if start_weights is not None else torch.arange(n, device=dev) % len(starts)
    bank.reset(torch.arange(n, device=dev), chosen)
    names = [model.body(i).name for i in range(model.nbody)]

    def schedules(indices):
        forces, bodies = [], []
        for _ in indices.tolist():
            _, force, body = episode_spec(rng, a.push_difficulty, 1500)
            if a.back_push_share and rng.random() < a.back_push_share:
                force[:], body = 0., ['thoracic1']*len(body)
                t0 = int(rng.integers(100, 151)); force[t0:t0+int(rng.integers(30, 61)), 0] = rng.uniform(30, 90)
            forces.append(force[:1510]); bodies.append([names.index(b) for b in body[:1510]])
        return (torch.tensor(np.asarray(forces), dtype=torch.float32, device=dev),
                torch.tensor(np.asarray(bodies), dtype=torch.int64, device=dev))

    def choose(indices):
        c = draw(indices.shape)
        chosen[indices] = c
        backend.horizons[indices] = (end_row[c]-start_row[c]-tail).clamp(1, 1500)
        return c

    f0, b0 = schedules(torch.arange(n))
    commands = torch.tensor(np.repeat(np.asarray(world.command, np.float32)[None], n, 0), device=dev)
    horizons = (end_row[chosen]-start_row[chosen]-tail).clamp(1, 1500)
    backend = WarpTrainingBackend(
        wp, mjw, wm, wd, bank, key_ids=list(world.key_ids), pelvis=helper.root, upper=helper.upper,
        floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev), commands=commands,
        horizons=horizons, choose_templates=choose, force=f0, force_body=b0, choose_schedules=schedules)
    marker_ids = torch.tensor(world.marker_ids, device=dev)
    xpos, xmat, qpos, qvel = (wp.to_torch(getattr(wd, k)) for k in ('xpos', 'xmat', 'qpos', 'qvel'))
    floor = float(z['floor'])
    future = torch.tensor(FUTURE, device=dev)

    def sim_state():
        yaw, feats = pose(xpos[:, marker_ids].float(), xmat[:, helper.root].reshape(n, 9).float(), qvel[:, :3].float(), floor)
        return yaw, feats, qpos[:, 7:].float()

    def reference_rows():
        base = start_row[chosen]+backend.ticks
        return torch.minimum(base[:, None]+future[None], end_row[chosen][:, None]-1)

    def ref_input(yaw, feats, joints):
        if a.ref_mode == 'error':
            return policy_features(table['pose'], table['yaw'], table['joints'], reference_rows(), yaw, feats, joints)
        return policy_features(table['pose'], table['yaw'], table['joints'], reference_rows(), yaw)

    # Reference-input normalisation from the bank itself (heading difference 0).
    all_rows = torch.arange(len(table['yaw']), device=dev)
    rows = torch.minimum(all_rows[:, None]+future[None], torch.tensor(len(all_rows)-1, device=dev))
    bank_ref = policy_features(table['pose'], table['yaw'], table['joints'], rows, table['yaw'][all_rows])
    ref_mean, ref_scale = bank_ref.mean(0), bank_ref.std(0).clamp_min(1e-2)
    if a.ref_mode == 'error':
        # Errors are centred on zero. Provisional scale: the reference's own spread, heading 0.1 rad
        # (the bank has no heading spread: 1e-2 would amplify 100x). A fresh run replaces it with
        # the errors' own spread in its first rollout (reference layer still zero, so that rollout
        # is unaffected): the provisional scale left errors several times too large (CPU check:
        # first actor update KL 8 against 0.4 with absolute inputs).
        ref_mean = torch.zeros_like(ref_mean)
        ref_scale[HEADING] = .1
    rescale = a.ref_mode == 'error'

    student = load_student(a.init, a.obs_clamp)
    tracker = ReferenceStudent(student, ref_mean.cpu(), ref_scale.cpu()).to(dev)
    anchor = load_student(a.init, a.obs_clamp).to(dev).eval()  # same input clip: the anchor must not pull back to the saturating policy
    for q in anchor.parameters():
        q.requires_grad_(False)
    log_std = nn.Parameter(torch.full((138,), a.log_std, device=dev))
    gi = student.group_index.to(dev)

    class TrackerCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(2304+REF_DIM+3, 512), nn.Tanh(), nn.Linear(512, 256), nn.Tanh(), nn.Linear(256, 1))

        def forward(self, raw, ref, force):
            x = torch.cat((torch.clamp((raw[:, :2289]-student.mean)/student.scale, -10, 10), raw[:, 2289:],
                           torch.clamp((ref-ref_mean)/ref_scale, -10, 10), force/100.), 1)
            return 10.*self.net(x)[:, 0]

    critic = TrackerCritic().to(dev)
    # The zero-initialised reference layer learns at --ref-lr-scale times the base rate: at 1e-5
    # rate its weights grew to only ~3e-5 mean |w| in 56 CPU steps (graph encoder: 0.03).
    ref_params = list(tracker.ref_encoder.parameters())
    rest = [q for q in tracker.parameters() if all(q is not r for r in ref_params)]+[log_std]
    params = rest+ref_params
    popt = torch.optim.Adam([dict(params=rest, lr=a.lr), dict(params=ref_params, lr=a.lr*a.ref_lr_scale)])
    copt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)
    it, total = 0, 0
    ckpt = a.out/'ppo.pt'
    if ckpt.exists():
        s = torch.load(ckpt, map_location=dev, weights_only=False)
        assert s.get('ref_mode', 'absolute') == a.ref_mode, f"ppo.pt was trained with --ref-mode {s.get('ref_mode', 'absolute')}"
        assert s.get('obs_clamp', 10.) == a.obs_clamp, f"ppo.pt was trained with --obs-clamp {s.get('obs_clamp', 10.)}"
        tracker.load_state_dict(s['tracker']); critic.load_state_dict(s['critic']); log_std.data.copy_(s['log_std'])
        popt.load_state_dict(s['popt']); copt.load_state_dict(s['copt'])
        it, total = s['iteration'], s['steps']
        if a.resume_log_std is not None:
            log_std.data.fill_(a.resume_log_std)
        if 'vel_gate' in s:
            want = dict(zip(('lo', 'hi', 'hold'), (float(a.vel_gate.split(',')[0]), float(a.vel_gate.split(',')[1]), int(a.vel_gate.split(',')[2])))) if a.vel_gate else None
            if s['vel_gate'] != want:
                print(f"warning: ppo.pt was trained with vel_gate {s['vel_gate']}, now {want}", flush=True)
        rescale = False  # the saved tracker carries its scale
        ref_scale.copy_(tracker.ref_scale)  # the critic normalises with the same scale
        for g, lr in zip(popt.param_groups, (a.lr, a.lr*a.ref_lr_scale)):  # --lr governs a resumed run
            g['lr'] = lr
    else:
        (a.out/'config.json').write_text(json.dumps(dict({k: str(v) for k, v in vars(a).items()}, versions=versions,
                                                         ranges=ranges, templates=len(starts)), indent=1))
    R = REF_DIM

    def split(obs):
        return obs[:, :2304], obs[:, 2304:2304+R], obs[:, 2304+R:]

    stats_ep = []

    gate_cfg = None
    if a.vel_gate:
        glo, ghi, ghold = a.vel_gate.split(',')
        gate_cfg = dict(lo=float(glo), hi=float(ghi), hold=int(ghold))
        assert ghold.isdigit() and gate_cfg['hold'] >= 1 and gate_cfg['hi'] > gate_cfg['lo'], a.vel_gate
        assert a.ref_mode == 'error', '--vel-gate acts on error-mode reference features'
        gate_hist = torch.ones(n, max(gate_cfg['hold']-1, 1), device=dev)  # last HOLD-1 gate values per world

    class Env:
        def obs(self):
            yaw, feats, joints = sim_state()
            force = backend.force[backend.rows, backend.ticks.clamp_max(backend.force.shape[1]-1)]
            ref = ref_input(yaw, feats, joints)
            if gate_cfg:  # velocity block of the first future frame is columns 51:54 (eval_tracker --gate-on vel)
                now = ((gate_cfg['hi']-ref[:, 51:54].norm(dim=1))/(gate_cfg['hi']-gate_cfg['lo'])).clamp(0., 1.)
                self.gate_now = now
                g = now if gate_cfg['hold'] == 1 else torch.minimum(now, gate_hist.min(1).values)
                ref = ref*g[:, None]
            return torch.cat((backend.observation, ref, force), 1)

        def step(self, u):
            _, _, fell, trunc = backend.step(torch.tanh(u)[:, gi])
            yaw, feats, joints = sim_state()
            row = torch.minimum(start_row[chosen]+backend.ticks, end_row[chosen]-1)
            r, terms, err = imitation_reward(feats, joints, table['pose'][row], table['joints'][row], fell)
            lost = (err > a.max_error) & ~fell
            term = fell | lost
            trunc = trunc & ~term
            r = torch.where(lost, torch.full_like(r, -1.), r)
            backend.needs_reset = term | trunc
            done = torch.nonzero(term | trunc).flatten().tolist()
            for i in done:
                stats_ep.append((int(chosen[i]), bool(fell[i]), bool(lost[i]), int(backend.ticks[i])))
            self.last_err = err
            out = self.obs()
            if gate_cfg and gate_cfg['hold'] > 1:  # push this tick's gate value, once per tick
                gate_hist.copy_(torch.cat((gate_hist[:, 1:], self.gate_now[:, None]), 1))
            return out, r.to(torch.float32), term, trunc

        def reset(self, indices):
            backend.reset(indices)
            if gate_cfg:
                gate_hist[indices] = 1.
            out = self.obs()
            if gate_cfg and gate_cfg['hold'] > 1:  # the first tick's gate value belongs to the history too (eval_tracker appends it at t=0)
                gate_hist[indices, -1] = self.gate_now[indices]
            return out[indices]

    env = Env()

    def mean_of(raw, ref):
        return tracker.pre_tanh(raw, ref)

    def act(obs, memory):
        with torch.no_grad():
            raw, ref, force = split(obs)
            m = mean_of(raw, ref)
            std = log_std.exp()
            u = m+std*torch.randn_like(m)
            logp = torch.distributions.Normal(m, std).log_prob(u).sum(-1)
            v = critic(raw, ref, force)
        return PolicyOutput(u, logp, v)

    def value_fn(obs):
        with torch.no_grad():
            return critic(*split(obs))

    first_obs = env.obs()
    if gate_cfg and gate_cfg['hold'] > 1:
        gate_hist[:, -1] = env.gate_now
    frontier = Frontier(first_obs, backend.ticks.clone(), torch.zeros(n, device=dev, dtype=torch.int64))
    log = (a.out/'metrics.jsonl').open('a')
    last_save = time.monotonic()
    guard_hist = []  # (episodes, lost or fell) of the guard clip per iteration
    lr_mult, reverted = 1., 0  # --full-batch-update: adaptive trust region on the actor rates
    first_it = it

    def guard_rate():
        seen = bad = 0
        for gn, gb in reversed(guard_hist):
            seen += gn; bad += gb
            if seen >= a.guard_episodes:
                return bad/seen, seen
        return None, seen

    def save(tag):
        torch.save(dict(tracker=tracker.state_dict(), critic=critic.state_dict(), log_std=log_std.detach(),
                        popt=popt.state_dict(), copt=copt.state_dict(), iteration=it, steps=total, ref_mode=a.ref_mode,
                        obs_clamp=a.obs_clamp, vel_gate=gate_cfg), ckpt.with_suffix('.tmp'))
        os.replace(ckpt.with_suffix('.tmp'), ckpt)
        shutil.copyfile(ckpt, a.out/f'ppo-{tag}.pt')  # rollback point (orchestrator: teacher walk lost)
        torch.save(dict(init=a.init, tracker={k: v.detach().cpu() for k, v in tracker.state_dict().items()},
                        iteration=it, steps=total, ref_mode=a.ref_mode, obs_clamp=a.obs_clamp, vel_gate=gate_cfg), a.out/f'tracker-{tag}.pt')
        rate, gn = guard_rate()
        with (a.out/'saves.jsonl').open('a') as f:
            f.write(json.dumps(dict(iteration=it, guard_rate=rate, guard_episodes=gn))+'\n')

    clip_names = {i: next(r['clip'] for r in ranges if r['start'] <= f < r['end']) for i, (f, _) in enumerate(starts)}
    try:
        while (it < a.iterations and time.monotonic()-started < a.seconds and time.time() < a.deadline
               and not (a.out/'STOP').exists()):  # STOP: the orchestrator found a regression
            t0 = time.monotonic()
            stats_ep.clear()
            rollout = collect(frontier, steps=a.steps, action_size=138, max_retained_bytes=8_000_000_000,
                              policy=act, value_fn=value_fn, backend=env, gamma=a.gamma, lam=a.lam)
            frontier = rollout.frontier
            if cuda:
                torch.cuda.synchronize()
            collect_s = time.monotonic()-t0
            d = rollout.data
            if rescale:
                e = d['observation'][..., 2304:2304+REF_DIM].reshape(-1, REF_DIM)
                measured = e.std(0).clamp_min(1e-3)
                ref_scale.copy_(measured); tracker.ref_scale.copy_(measured)
                rescale = False
                print(json.dumps(dict(error_scale_median=float(measured.median()), error_scale_max=float(measured.max()))),
                      flush=True)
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
                raw, ref, force = split(obs[idx])
                vloss = .5*((critic(raw, ref, force)-ret[idx])/10.).square().mean()
                copt.zero_grad(); vloss.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 1.); copt.step()
                stats['vl'] += float(vloss.detach()); counts['critic'] += 1

            def actor_terms(idx):
                raw, ref, force = split(obs[idx])
                m = mean_of(raw, ref)
                logp = torch.distributions.Normal(m, log_std.exp()).log_prob(u[idx]).sum(-1)
                ratio = (logp-old[idx]).exp()
                surrogate = torch.min(ratio*nadv[idx], ratio.clamp(1-a.clip, 1+a.clip)*nadv[idx]).mean()
                with torch.no_grad():
                    m0 = pre_tanh(anchor, raw)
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
                        raw, ref, force = split(obs[chunk])
                        logp = torch.distributions.Normal(mean_of(raw, ref), log_std.exp()).log_prob(u[chunk]).sum(-1)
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
                        for g_, base_lr in zip(popt.param_groups, (a.lr, a.lr*a.ref_lr_scale)):
                            g_['lr'] = base_lr*lr_mult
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
            it += 1
            by = {}
            for c, fell, lost, ticks in stats_ep:
                g = by.setdefault(clip_names[c], dict(n=0, fell=0, lost=0, ticks=0))
                g['n'] += 1; g['fell'] += fell; g['lost'] += lost; g['ticks'] += ticks
            kc, ka = max(counts['critic'], 1), max(counts['actor'], 1)
            row = dict(iteration=it, steps=total, decisions_per_s=round(m_total/collect_s, 1), collect_s=round(collect_s, 2),
                       update_s=round(time.monotonic()-t1, 2), reward_per_step=float(d['reward'].mean()),
                       marker_err=round(float(env.last_err.mean()), 4), episodes=by,
                       std=float(log_std.exp().mean()), ref_weight=float(tracker.ref_encoder.weight.abs().mean()),
                       actor_steps=counts['actor'], lr_mult=lr_mult, reverted=reverted,
                       **{kk: round(v/(kc if kk == 'vl' else ka), 5) for kk, v in stats.items()},
                       wall=round(time.monotonic()-started))
            if cuda:
                free, tot = torch.cuda.mem_get_info()
                row.update(device_used_gb=round((tot-free)/1e9, 3), warp_peak_gb=round(guard.peak/1e9, 3))
            g = by.get(a.guard_clip, dict(n=0, fell=0, lost=0))
            guard_hist.append((g['n'], g['lost']+g['fell']))
            rate, gn = guard_rate()  # not n: n is the world count used by the physics closures
            row['guard_rate'] = None if rate is None else round(rate, 4)
            log.write(json.dumps(row)+'\n'); log.flush()
            print(json.dumps(row), flush=True)
            if a.guard_clip and rate is not None and rate > a.guard_rate and it-first_it >= a.guard_warmup:
                try:  # exclusive: a native-evaluation failure reported first keeps its (earlier) rollback point
                    fd = os.open(a.out/'REGRESSED', os.O_WRONLY | os.O_CREAT | os.O_EXCL)
                    os.write(fd, f'guard:{it}:{rate:.3f}'.encode()); os.close(fd)
                except FileExistsError:
                    pass
                (a.out/'STOP').touch()
                print(json.dumps(dict(tripwire=a.guard_clip, iteration=it, rate=round(rate, 4), episodes=gn)), flush=True)
                break
            if time.monotonic()-last_save > 60*a.save_minutes:
                save(f'{it:05d}'); last_save = time.monotonic()
    finally:
        save(f'{it:05d}')
        if heartbeat is not None:
            heartbeat.close()


if __name__ == '__main__':
    main()
