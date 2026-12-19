"""Native-CPU PPO fine-tuning of a walking CommonStudent under random disturbances.

Exact native physics (the acceptance simulator), persistent worker processes,
starts from training sources 10-39 only (development evaluation uses 40-49).
Policy: Gaussian in pre-tanh 138-group space around the student's own mean,
executed as tanh -> 700 muscles via the fixed group map, so likelihoods are exact
(the tanh Jacobian cancels in the PPO ratio). Critic is a separate MLP that also
sees the currently applied external force (privileged, training only).
An anchor term keeps the policy mean near the imitation policy.
"""
import argparse
import copy
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

DT = .02
TRAIN_SOURCES = tuple(range(10, 40))


# ----------------------------------------------------------------- disturbances
def episode_spec(rng, difficulty, horizon):
    kind = rng.choice(['calm', 'wind', 'jab', 'shove'], p=[.2, .3, .25, .25])
    force = np.zeros((horizon+200, 3))
    bodies = ['thoracic1']*len(force)
    # A dict gives each disturbance kind its own difficulty (adaptive curriculum).
    d = float(difficulty.get(kind, 1.) if isinstance(difficulty, dict) else difficulty)
    if kind == 'wind':
        sigma, cap = rng.uniform(.3, 1.)*5*d, 15*d
        eta = np.zeros(2)
        start = int(rng.integers(10, 60))
        for t in range(start, horizon):
            eta = np.clip(.98*eta+sigma*np.sqrt(1-.98**2)*rng.standard_normal(2), -cap, cap)
            force[t, :2] = eta
    elif kind in ('jab', 'shove'):
        t = int(rng.integers(50, 150))
        while t < horizon-60:
            if kind == 'jab':
                duration = int(rng.integers(5, 11))
                angle = rng.uniform(-np.pi, np.pi)
                strength = rng.uniform(20, 140)*d
                body = str(rng.choice(['humerus_r', 'humerus_l', 'thoracic1']))
            else:
                duration = int(rng.integers(20, 61))
                angle = rng.uniform(-np.pi, np.pi) if rng.random() < .5 else rng.normal(0, .3)
                strength = rng.uniform(30, 90)*d
                body = 'thoracic1'
            force[t:t+duration, :2] = strength*np.array([np.cos(angle), np.sin(angle)])
            bodies[t:t+duration] = [body]*duration
            t += duration+int(rng.integers(100, 250))
    return kind, force, bodies


# --------------------------------------------------------------------- reward
HEAD_ACC, HEAD_RATE = 4., 2.  # m/s^2 (calm-walking teacher head RMS ~4.4), rad/s


def head_cost(acc, rate):
    """Head-in-space stabilisation (vestibulocollic / gaze stabilisation in
    humans): horizontal head acceleration and pitch/roll rate, scaled, clipped.
    Yaw is free (looking where to go is intentional)."""
    return min((np.linalg.norm(acc[:2])/HEAD_ACC)**2+(np.linalg.norm(rate[:2])/HEAD_RATE)**2, 10.)


def reward(mech, controls, fallen, goal=(1., 0.)):
    scaled = np.abs((mech['com_velocity'][:2]-goal)/.5)
    huber = np.where(scaled <= 1, .5*scaled**2, scaled-.5).sum()
    excess = max(0., np.linalg.norm(mech['angular_momentum'])/10-1)
    if fallen:
        return -10.
    return (.2 + .8-.4*min(huber, 10.) + .3*np.clip(mech['upright'], 0, 1)
            + .2*np.clip((mech['pelvis_height']-.5)/.4, 0, 1) - .005*np.mean(controls**2) - .04*min(excess**2, 25.))


# ---------------------------------------------------------------------- models
class Policy(nn.Module):
    """Wraps a CommonStudent MLP: mean in pre-tanh group space, learned log-std."""
    def __init__(self, student, log_std):
        super().__init__()
        if student.kind not in ('mlp', 'graph'):
            raise ValueError('PPO wrapper supports the stateless MLP and graph students')
        if student.kind == 'graph' and (student.core.impact_decoder is not None or student.core.stability_decoder is not None
                                        or student.core.coordinate_decoder is not None):
            raise ValueError('Common graph student must have only its base decoder')
        self.student = student
        self.log_std = nn.Parameter(torch.full((138,), float(log_std)))

    def mean(self, raw):
        return pre_tanh(self.student, raw)


def pre_tanh(student, raw, memory=None, temporal=None):
    """Pre-tanh 138-group command; tanh of this equals the deterministic student."""
    x = student.normalize(raw)
    if student.kind == 'mlp':
        return student.core[:5](x)
    if getattr(student, 'temporal_mode', None) == 'causal_delta_v1' and temporal is None and memory is not None:
        from human_fly.common_students import causal_delta_from_memory
        temporal = causal_delta_from_memory(x, memory)
    readout = student.core.graph_features(x, temporal=temporal)
    return student.core.base_commands_pre_tanh(x, readout)


class Critic(nn.Module):
    def __init__(self, student):
        super().__init__()
        self.register_buffer('mean', student.mean.clone())
        self.register_buffer('scale', student.scale.clone())
        self.net = nn.Sequential(nn.Linear(2304+3, 512), nn.Tanh(), nn.Linear(512, 256), nn.Tanh(), nn.Linear(256, 1))

    def forward(self, raw, force):
        x = torch.cat((torch.clamp((raw[..., :2289]-self.mean)/self.scale, -10, 10), raw[..., 2289:], force/100.), -1)
        return 100.*self.net(x)[..., 0]  # returns are O(100); keep the net output O(1)


# --------------------------------------------------------------------- workers
def worker(index, pipe, checkpoint, seed, horizon, head_weight=0.):
    torch.set_num_threads(1)
    import sys
    sys.path.insert(0, os.getcwd())
    from human_fly.common_native_review import ReviewWorld, Mechanics, raw_input
    from human_fly.mocap_learning import InvalidPhysics
    from scripts.eval_student import load_student
    student = load_student(checkpoint)
    policy = Policy(student, -3.)
    world = ReviewWorld()
    group_index = student.group_index.numpy()
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    state = dict(difficulty=.3, ep=None)
    import mujoco
    head_id, head_res = world.model.body('head_neck').id, np.zeros(6)

    def new_episode():
        source = int(rng.choice(TRAIN_SOURCES))
        index = int(rng.integers(50, 301))
        kind, force, bodies = episode_spec(rng, state['difficulty'], horizon)
        world.scheduled_force, world.scheduled_bodies = force, bodies
        world.reset(source, index=index, disturbance=None)
        state['ep'] = dict(kind=kind, tick=0, ret=0., source=source, index=index)
        state['mech'] = Mechanics(world)
        state['head_v'] = None

    new_episode()
    while True:
        message = pipe.recv()
        if message is None:
            break
        weights, steps, state['difficulty'] = message
        policy.load_state_dict(weights)
        buf = {k: [] for k in ('raw', 'force', 'u', 'logp', 'reward', 'terminal', 'truncated', 'next_raw', 'next_force',
                               'head_acc', 'head_rate')}
        finished = []
        for _ in range(steps):
            raw = raw_input(world)
            body, applied = world.force()
            with torch.no_grad():
                m = policy.mean(torch.from_numpy(raw)[None])[0]
                std = policy.log_std.exp()
                u = m+std*torch.randn(138, generator=gen)
                logp = float(torch.distributions.Normal(m, std).log_prob(u).sum())
            action = np.tanh(u.numpy())[group_index].astype(np.float64)
            fallen, invalid = False, False
            try:
                _, info = world.step(np.clip(action, -1, 1))
                fallen = world.first_failure is not None
                mech = state['mech'].sample(world)
                r = reward(mech, info['control'], fallen)
                # The sampler's private copy has fresh kinematics and cvel.
                mujoco.mj_objectVelocity(world.model, state['mech'].balance.data, mujoco.mjtObj.mjOBJ_BODY, head_id, head_res, 0)
                hv, rate = head_res[3:].copy(), head_res[:3].copy()
                acc = np.zeros(3) if state['head_v'] is None else (hv-state['head_v'])/DT
                state['head_v'] = hv
                hc = head_cost(acc, rate)
                if not fallen:
                    r -= head_weight*hc
                buf['head_acc'].append(float(np.linalg.norm(acc[:2]))); buf['head_rate'].append(float(np.linalg.norm(rate[:2])))
            except InvalidPhysics:
                invalid, fallen, r = True, True, -10.
                buf['head_acc'].append(np.nan); buf['head_rate'].append(np.nan)
            ep = state['ep']
            ep['tick'] += 1
            ep['ret'] += r
            truncated = (not fallen) and ep['tick'] >= horizon
            buf['raw'].append(raw); buf['force'].append(applied.astype(np.float32)); buf['u'].append(u.numpy())
            buf['logp'].append(logp); buf['reward'].append(r); buf['terminal'].append(fallen); buf['truncated'].append(truncated)
            if truncated:
                buf['next_raw'].append(raw_input(world)); buf['next_force'].append(world.force()[1].astype(np.float32))
            else:
                buf['next_raw'].append(np.zeros(2304, np.float32)); buf['next_force'].append(np.zeros(3, np.float32))
            if fallen or truncated:
                finished.append(dict(kind=ep['kind'], seconds=ep['tick']*DT, fell=bool(fallen), invalid=invalid, ret=ep['ret']))
                new_episode()
        # Bootstrap value input for the rollout boundary (not terminal).
        tail_raw = raw_input(world)
        tail_force = world.force()[1].astype(np.float32)
        out = {k: np.asarray(v) for k, v in buf.items()}
        out.update(tail_raw=tail_raw, tail_force=tail_force, finished=finished)
        pipe.send(out)


# ---------------------------------------------------------------------- master
def gae(rewards, values, next_values, terminal, cut, gamma, lam):
    adv = np.zeros_like(rewards)
    last = 0.
    for t in reversed(range(len(rewards))):
        delta = rewards[t]+gamma*next_values[t]*(1-terminal[t])-values[t]
        last = delta+gamma*lam*(1-cut[t])*last
        adv[t] = last
    return adv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', required=True, help='CommonStudent checkpoint (eval_student format)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--steps', type=int, default=256, help='per worker per iteration')
    p.add_argument('--iterations', type=int, default=1000, help='final cumulative iteration target')
    p.add_argument('--critic-warmup', type=int, default=8)
    p.add_argument('--horizon', type=int, default=1000)
    p.add_argument('--lr', type=float, default=5e-6)
    p.add_argument('--target-kl', type=float, default=.02)
    p.add_argument('--critic-lr', type=float, default=3e-4)
    p.add_argument('--log-std', type=float, default=-3.)
    p.add_argument('--anchor', type=float, default=1.)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=512)
    p.add_argument('--gamma', type=float, default=.99)
    p.add_argument('--lam', type=float, default=.95)
    p.add_argument('--clip', type=float, default=.2)
    p.add_argument('--difficulty', default='0.3,1.0,300', help='start,end,iterations of linear ramp')
    p.add_argument('--seed', type=int, default=81109101)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seconds', type=float, default=1e9)
    p.add_argument('--save-every', type=int, default=25)
    p.add_argument('--adaptive', type=float, default=0.,
                   help='target fall fraction per disturbance kind (e.g. .5); 0 = fixed --difficulty ramp')
    p.add_argument('--adaptive-rate', type=float, default=.05, help='log-difficulty step per unit fall-rate error')
    p.add_argument('--head-weight', type=float, default=0., help='head-in-space stabilisation cost weight')
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    from scripts.eval_student import load_student
    a.out.mkdir(parents=True, exist_ok=True)
    student = load_student(a.init)
    anchor = load_student(a.init).eval()  # fresh load: the graph student's sparse CSR tensor cannot be deep-copied
    for q in anchor.parameters():
        q.requires_grad_(False)
    policy, critic = Policy(student, a.log_std), Critic(student)
    popt = torch.optim.Adam(policy.parameters(), lr=a.lr)
    copt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)
    it, total_steps = 0, 0
    ckpt = a.out/'ppo.pt'
    if ckpt.exists():
        s = torch.load(ckpt, map_location='cpu', weights_only=False)
        policy.load_state_dict(s['policy']); critic.load_state_dict(s['critic'])
        popt.load_state_dict(s['popt']); copt.load_state_dict(s['copt'])
        it, total_steps = s['iteration'], s['steps']
        print(json.dumps(dict(resumed=it, steps=total_steps)), flush=True)
    else:
        (a.out/'config.json').write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    d0, d1, dn = (float(x) for x in a.difficulty.split(','))
    # Per-kind difficulty, kept near the target fall fraction so survival discriminates.
    kinds = {k: d0 for k in ('wind', 'jab', 'shove')}
    if ckpt.exists() and 'kinds' in s:
        kinds = s['kinds']
    ctx = mp.get_context('spawn')
    pipes, procs = [], []
    for w in range(a.workers):
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=worker, args=(w, child, a.init, a.seed+1000*w+it, a.horizon, a.head_weight), daemon=True)
        proc.start(); pipes.append(parent); procs.append(proc)
    log = (a.out/'metrics.jsonl').open('a')
    started = time.monotonic()

    def save(tag=None):
        s = dict(policy=policy.state_dict(), critic=critic.state_dict(), popt=popt.state_dict(), copt=copt.state_dict(),
                 iteration=it, steps=total_steps, kinds=kinds)
        torch.save(s, ckpt.with_suffix('.tmp')); os.replace(ckpt.with_suffix('.tmp'), ckpt)
        if tag:
            student_state = {k: v.detach().cpu() for k, v in policy.student.state_dict().items()}
            torch.save(dict(learner=dict(config=policy.student.config, state_dict=student_state), iteration=it, steps=total_steps),
                       a.out/f'student-{tag}.pt')
    try:
        while it < a.iterations and time.monotonic()-started < a.seconds:
            difficulty = dict(kinds) if a.adaptive else d0+(d1-d0)*min(1., it/max(dn, 1))
            weights = {k: v.detach().clone() for k, v in policy.state_dict().items()}
            t0 = time.monotonic()
            for pipe in pipes:
                pipe.send((weights, a.steps, difficulty))
            batches = [pipe.recv() for pipe in pipes]
            collect = time.monotonic()-t0
            # Assemble per-worker trajectories, compute values and GAE.
            raws, forces, us, logps, advs, rets, finished = [], [], [], [], [], [], []
            with torch.no_grad():
                for b in batches:
                    raw = torch.from_numpy(b['raw']); force = torch.from_numpy(b['force'])
                    v = critic(raw, force).numpy()
                    nv = critic(torch.from_numpy(b['next_raw']), torch.from_numpy(b['next_force'])).numpy()
                    tail = float(critic(torch.from_numpy(b['tail_raw'])[None], torch.from_numpy(b['tail_force'])[None])[0])
                    term = b['terminal'].astype(np.float64); trunc = b['truncated'].astype(np.float64)
                    nxt = np.r_[v[1:], tail]
                    nxt = np.where(trunc > 0, nv, nxt)
                    cut = np.maximum(term, trunc)
                    adv = gae(b['reward'], v, nxt, term, cut, a.gamma, a.lam)
                    raws.append(raw); forces.append(force); us.append(torch.from_numpy(b['u']))
                    logps.append(torch.from_numpy(b['logp']).float()); advs.append(adv); rets.append(adv+v)
                    finished += b['finished']
            raw, force, u, old_logp = torch.cat(raws), torch.cat(forces), torch.cat(us), torch.cat(logps)
            adv = torch.from_numpy(np.concatenate(advs)).float(); ret = torch.from_numpy(np.concatenate(rets)).float()
            nadv = (adv-adv.mean())/(adv.std()+1e-8)
            n = len(raw); total_steps += n
            stats = dict(pl=0., vl=0., anchor=0., kl=0., clipfrac=0., k=0)
            t1 = time.monotonic()
            stop_policy = False
            for _ in range(a.epochs):
                order = torch.randperm(n)
                for s in range(0, n, a.minibatch):
                    idx = order[s:s+a.minibatch]
                    value = critic(raw[idx], force[idx])
                    vloss = .5*((value-ret[idx])/100.).square().mean()
                    copt.zero_grad(); vloss.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 1.); copt.step()
                    stats['vl'] += float(vloss)
                    if it >= a.critic_warmup and not stop_policy:
                        m = policy.mean(raw[idx])
                        dist = torch.distributions.Normal(m, policy.log_std.exp())
                        logp = dist.log_prob(u[idx]).sum(-1)
                        ratio = (logp-old_logp[idx]).exp()
                        surrogate = torch.min(ratio*nadv[idx], ratio.clamp(1-a.clip, 1+a.clip)*nadv[idx]).mean()
                        with torch.no_grad():
                            m0 = pre_tanh(anchor, raw[idx])
                        anchor_loss = (m-m0).square().mean()
                        loss = -surrogate+a.anchor*anchor_loss
                        popt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(policy.parameters(), .5); popt.step()
                        with torch.no_grad():
                            approx_kl = float(((ratio-1)-(logp-old_logp[idx])).mean())
                            stats['kl'] += approx_kl
                            stop_policy = approx_kl > a.target_kl
                            stats['clipfrac'] += float(((ratio-1).abs() > a.clip).float().mean())
                        stats['pl'] += float(-surrogate); stats['anchor'] += float(anchor_loss)
                    stats['k'] += 1
            update = time.monotonic()-t1
            it += 1
            k = max(stats.pop('k'), 1)
            by = {}
            for f in finished:
                g = by.setdefault(f['kind'], dict(n=0, fell=0, seconds=0.))
                g['n'] += 1; g['fell'] += f['fell']; g['seconds'] += f['seconds']
            if a.adaptive:
                for kind, g in by.items():
                    if kind in kinds:
                        kinds[kind] = float(np.clip(kinds[kind]*np.exp(a.adaptive_rate*(a.adaptive*g['n']-g['fell'])), .05, 3.))
            for g in by.values():
                g['seconds'] = round(g['seconds']/g['n'], 2)
            row = dict(iteration=it, steps=total_steps,
                       difficulty={k: round(v, 3) for k, v in difficulty.items()} if isinstance(difficulty, dict) else round(difficulty, 3),
                       reward_per_step=float(np.mean(np.concatenate([b['reward'] for b in batches]))),
                       episodes=by, invalid=sum(f['invalid'] for f in finished),
                       head_acc_rms=round(float(np.sqrt(np.nanmean(np.concatenate([b['head_acc'] for b in batches])**2))), 3),
                       head_rate_rms=round(float(np.sqrt(np.nanmean(np.concatenate([b['head_rate'] for b in batches])**2))), 3),
                       std=float(policy.log_std.exp().mean()), collect_s=round(collect, 1), update_s=round(update, 1),
                       **{key: round(v/k, 5) for key, v in stats.items()})
            log.write(json.dumps(row)+'\n'); log.flush()
            print(json.dumps(row), flush=True)
            if it % a.save_every == 0:
                save(tag=f'{it:05d}')
    finally:
        save(tag=f'{it:05d}')
        for pipe in pipes:
            try:
                pipe.send(None)
            except Exception:
                pass
        for proc in procs:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.kill()


if __name__ == '__main__':
    main()
