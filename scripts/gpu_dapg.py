"""Fast GPU Warp DAPG (Demo-Augmented Policy Gradient) for FlyWire CommonStudent.

Combines:
1. WarpFastBackend (CUDA-graphed 10-substep physics + single-sync fused refresh)
   and DenseCompiledGraph (TensorCore dense 2-hop FlyWire connectome, exact float32
   match to sparse ConnectomePolicy, saved in standard sparse-compatible format).
2. Full-horizon Critic Warmup (default 30 iterations x 64 steps = 1,920 ticks > 30 s
   horizon, 6 critic epochs during warmup) so V(s) ~ +280 converges before actor step 1.
3. DAPG co-training: removes the global (m - m0)^2 anchor that fought shove recovery
   on pushed states, replacing it with interleaved expert/DAgger BC minibatches on a
   compact 600 MB RAM bank so calm & wind stay rock-solid while PPO freely discovers
   multi-step/crossover/upper-body recovery on strong back & mixed shoves.
4. Activity-calibrated per-group exploration std in 138-group pre-tanh space.
"""
import os
import sys

# Ensure repo root is on sys.path and WSL CUDA driver library precedes system paths before importing torch/warp.
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
if __name__ == '__main__' and '--device' in sys.argv and os.path.exists('/usr/lib/wsl/lib'):
    _di = sys.argv.index('--device')
    if _di + 1 < len(sys.argv) and sys.argv[_di + 1].startswith('cuda'):
        _ld = os.environ.get('LD_LIBRARY_PATH', '')
        if _ld.split(':')[0] != '/usr/lib/wsl/lib':
            _env = dict(os.environ)
            _env['LD_LIBRARY_PATH'] = '/usr/lib/wsl/lib' + (f':{_ld}' if _ld else '')
            os.execve(sys.executable, [sys.executable, '-B', '-m', 'scripts.gpu_dapg', *sys.argv[1:]], _env)

import argparse
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np

TRAIN_SOURCES = tuple(range(10, 40))


def load_graph_student(path: str, arithmetic: str = 'dense', obs_clamp: float = 10.0):
    import torch
    from scipy import sparse
    from human_fly.common_students import CommonStudent
    from human_fly.connectome import PROCESSED

    saved = torch.load(path, map_location='cpu', weights_only=False)
    learner = saved.get('learner', saved)
    config = dict(learner['config'])
    config.pop('version', None)
    config.pop('wiring_sha256', None)
    config['graph_arithmetic'] = arithmetic if config['kind'] == 'graph' else 'sparse'
    sd = learner['state_dict']
    matrix = sparse.load_npz(PROCESSED / 'incoming_l2.npz') if config['kind'] == 'graph' else None
    mean = sd['mean'].numpy()
    variance = sd['scale'].numpy() ** 2
    actor = CommonStudent(mean=mean, variance=variance, matrix=matrix, **config)
    actor.load_state_dict(sd)
    actor.obs_clamp = float(obs_clamp)
    actor.train()
    return actor


class CompactBCBank:
    """Memory-lean (~600 MB) stratified float16 expert+DAgger bank for DAPG co-training.

    Explicitly drops Linux file page cache via POSIX_FADV_DONTNEED while sampling
    from the 7.5 GB bc-cache .npy files so cgroup memory.current stays lean and
    never triggers synchronous kernel direct-reclaim stalls.
    """

    @staticmethod
    def _drop_cache(path: Path):
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass

    def __init__(self, cache_dir: Path, extra_dirs: list[str], total_rows: int, mean: np.ndarray, scale: np.ndarray, seed: int):
        import torch
        self.rng = np.random.default_rng(seed)
        self.mean = torch.from_numpy(mean.astype(np.float32))
        self.scale = torch.from_numpy(scale.astype(np.float32))

        base_rows = total_rows // 3 if extra_dirs else total_rows
        extra_target = total_rows - base_rows

        px, py = cache_dir / 'train_x.npy', cache_dir / 'train_y.npy'
        src_x = np.load(px, mmap_mode='r')
        src_y = np.load(py, mmap_mode='r')
        n_src = len(src_x)
        # Sample 16 contiguous chunks instead of 40k scattered page faults, dropping page cache after each!
        n_blocks = 16
        per_block = max(1, min(base_rows, n_src) // n_blocks)
        bx, by = [], []
        for _ in range(n_blocks):
            s0 = int(self.rng.integers(0, max(1, n_src - per_block)))
            bx.append(np.array(src_x[s0:s0 + per_block], dtype=np.float16, copy=True))
            by.append(np.array(src_y[s0:s0 + per_block], dtype=np.float32, copy=True))
            self._drop_cache(px)
            self._drop_cache(py)
        del src_x, src_y
        self._drop_cache(px)
        self._drop_cache(py)
        xs = [np.concatenate(bx)]
        ys = [np.concatenate(by)]
        del bx, by

        if extra_dirs and extra_target > 0:
            files = [f for d in extra_dirs for f in sorted(Path(d).glob('*.npz'))]
            self.rng.shuffle(files)
            ex_x, ex_y, collected = [], [], 0
            per_file_cap = max(64, (extra_target * 2) // max(len(files), 1))
            for fi, f in enumerate(files):
                with np.load(f) as d:
                    n = len(d['raw'])
                    if n == 0:
                        continue
                    take = min(n, per_file_cap)
                    sel = self.rng.choice(n, size=take, replace=False) if take < n else np.arange(n)
                    raw = d['raw'][sel].copy()
                    raw[:, :2289] = np.clip((raw[:, :2289] - mean) / scale, -10.0, 10.0)
                    ex_x.append(raw.astype(np.float16))
                    ex_y.append(d['label'][sel].astype(np.float32))
                    collected += len(sel)
                if fi % 16 == 0:
                    self._drop_cache(f)
                if collected >= extra_target:
                    break
            if ex_x:
                xs.append(np.concatenate(ex_x)[:extra_target])
                ys.append(np.concatenate(ex_y)[:extra_target])

        self.x = np.concatenate(xs)
        self.y = np.concatenate(ys)

    def sample(self, batch_size: int, device):
        import torch
        idx = self.rng.integers(0, len(self.x), size=batch_size)
        xb = torch.from_numpy(self.x[idx]).to(device, non_blocking=True).float()
        xb[:, :2289] = xb[:, :2289] * self.scale.to(device) + self.mean.to(device)
        yb = torch.from_numpy(self.y[idx]).to(device, non_blocking=True)
        return xb, yb


def main():
    from scripts.review_sampler import CONDITIONS, Tripwire, episode, parse_mix

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--worlds', type=int, default=256)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--templates', type=int, default=64)
    p.add_argument('--horizon', type=int, default=1500)
    p.add_argument('--mix', default='calm:0.12,wind:0.23,lateral:0.22,back:0.25,mixed:0.18')
    p.add_argument('--no-stagger', action='store_true')
    p.add_argument('--lr', type=float, default=1.5e-6)
    p.add_argument('--critic-lr', type=float, default=3e-4)
    p.add_argument('--critic-warmup', type=int, default=30)
    p.add_argument('--sigma', type=float, default=0.18, help='base exploration std in pre-tanh 138-group space')
    p.add_argument('--bc-cache', type=Path, default=Path('/home/mark/tmp/human-fly/claude/bc-cache'))
    p.add_argument('--bc-extra', nargs='*', default=[])
    p.add_argument('--bc-rows', type=int, default=131072)
    p.add_argument('--bc-batch', type=int, default=256)
    p.add_argument('--bc-weight', type=float, default=1.5, help='DAPG expert BC loss weight per actor step')
    p.add_argument('--calm-anchor', type=float, default=0.02, help='anchor weight ONLY on unpushed upright frames (0 on shoves)')
    p.add_argument('--fall-penalty', type=float, default=20.0, help='terminal fall penalty magnitude (default 20, v1 was 10)')
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=256)
    p.add_argument('--pause-ms', type=float, default=8.0, help='synchronized VMBus/WDDM idle sleep ms after each step/minibatch')
    p.add_argument('--substep-pause-ms', type=float, default=3.0, help='synchronized idle sleep ms every 5 physics substeps')
    p.add_argument('--substep-chunk', type=int, default=5, help='physics substeps per micro-burst (1..10)')
    p.add_argument('--target-kl', type=float, default=0.02)
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--gamma', type=float, default=0.995)
    p.add_argument('--lam', type=float, default=0.95)
    p.add_argument('--guard-calm-rate', type=float, default=0.12)
    p.add_argument('--guard-wind-rate', type=float, default=0.55)
    p.add_argument('--guard-episodes', type=int, default=80)
    p.add_argument('--guard-z', type=float, default=2.5)
    p.add_argument('--seed', type=int, default=82112801)
    p.add_argument('--seconds', type=float, default=3600.0)
    p.add_argument('--deadline', type=float, default=float('inf'))
    p.add_argument('--iterations', type=int, default=10**9)
    p.add_argument('--save-minutes', type=float, default=12.0)
    p.add_argument('--warp-limit', type=float, default=4.5e9)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--use-cuda-graph', action='store_true', help='DISABLED by default: monolithic CUDA graphs lock up WDDM desktop on WSL2')
    a = p.parse_args()

    started = time.monotonic()
    mix = parse_mix(a.mix)
    warmup_guard = -(-a.horizon // a.steps)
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
    from human_fly.warp_fast_backend import WarpFastBackend
    from human_fly.warp_resident_reset import ResidentResetBank
    from scripts.ppo_finetune import Critic, pre_tanh
    from scripts.train_bc import loss_terms as bc_loss_terms

    torch.set_num_threads(a.threads)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    heartbeat = guard = None
    if cuda:
        from human_fly.vram_heartbeat import Heartbeat
        from scripts.benchmark_mjwarp import AllocationBudget
        heartbeat = Heartbeat(torch)
        limit = int(os.environ.get('HUMAN_FLY_TORCH_LIMIT_BYTES', '2200000000'))
        torch.cuda.set_per_process_memory_fraction(
            min(limit, 2_200_000_000) / torch.cuda.get_device_properties(0).total_memory, 0
        )
        wdev = wp.get_device(a.device)
        guard = AllocationBudget(wdev.get_allocator(), int(a.warp_limit))
        wp.set_device_allocator(wdev, guard)
        wp.set_mempool_release_threshold(wdev, 0)

    rng = np.random.default_rng(a.seed)
    torch.manual_seed(int(rng.integers(2**62)))

    world = ReviewWorld()
    model = world.model
    helper = BalanceFeatures(model)
    wm, _ = put_pinned_model(model, mjw, wp)
    starts, template_arrays, first = [], None, None
    for k in range(a.templates):
        seed, index = int(rng.choice(TRAIN_SOURCES)), int(rng.integers(50, 301))
        world.reset(seed, index=index, disturbance=None)
        d = mujoco.MjData(model)
        mujoco.mj_setState(model, d, state(model, world.data), mujoco.mjtState.mjSTATE_INTEGRATION)
        d.xfrc_applied[:] = 0
        mujoco.mj_fwdPosition(model, d)
        mujoco.mj_fwdVelocity(model, d)
        one = mjw.put_data(model, d, nworld=1, nconmax=128, njmax=512)
        wp.synchronize()
        arrays = {name: wp.to_torch(v).clone() for name, v in world_arrays(one, wp)}
        template_arrays = {n: [v] for n, v in arrays.items()} if template_arrays is None else {
            n: template_arrays[n] + [arrays[n]] for n in arrays
        }
        starts.append((seed, index))
        first = first or d

    templates = {n: torch.cat(v) for n, v in template_arrays.items()}
    n = a.worlds
    wd = mjw.put_data(model, first, nworld=n, nconmax=128, njmax=512)
    wp.synchronize()
    bank = ResidentResetBank(wp, mjw, wm, wd, templates, max_temporary_bytes=512_000_000)
    bank.reset(torch.arange(n, device=dev), torch.arange(n, device=dev) % a.templates)

    body_id = {model.body(i).name: i for i in range(model.nbody)}
    world_kind = ['calm'] * n
    staggered = [False] * n

    def schedules(indices, offsets=None):
        forces, bodies = [], []
        for j, i in enumerate(indices.tolist()):
            o = 0 if offsets is None else int(offsets[j])
            world_kind[i], force, body = episode(rng, mix, o)
            staggered[i] = o > 0
            forces.append(force)
            bodies.append([body_id[b] for b in body])
        return (
            torch.tensor(np.asarray(forces), dtype=torch.float32, device=dev),
            torch.tensor(np.asarray(bodies), dtype=torch.int64, device=dev),
        )

    offsets = np.zeros(n, np.int64) if a.no_stagger else rng.integers(0, a.horizon, n)
    f0, b0 = schedules(torch.arange(n), offsets)
    commands = torch.tensor(np.repeat(np.asarray(world.command, np.float32)[None], n, 0), device=dev)

    def choose(indices):
        backend.horizons[indices] = a.horizon
        return torch.randint(0, a.templates, indices.shape, device=dev)

    from human_fly.gentle_gpu import GentleGpuPacer
    pacer = GentleGpuPacer(
        torch, wp,
        enabled=cuda,
        pause_ms=a.pause_ms,
        substep_pause_ms=a.substep_pause_ms,
    )

    backend = WarpFastBackend(
        wp, mjw, wm, wd, bank,
        key_ids=list(world.key_ids), pelvis=helper.root, upper=helper.upper,
        floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev),
        commands=commands,
        horizons=torch.tensor(a.horizon - offsets, device=dev, dtype=torch.int64),
        choose_templates=choose, force=f0, force_body=b0, choose_schedules=schedules,
        use_cuda_graph=False,
        pacer=pacer,
        substep_chunk=a.substep_chunk,
    )

    arith = 'dense' if cuda else 'sparse'
    student = load_graph_student(a.init, arithmetic=arith).to(dev)
    anchor = load_graph_student(a.init, arithmetic='sparse').to(dev).eval()
    for q in anchor.parameters():
        q.requires_grad_(False)

    bc_bank = None
    bc_weights = torch.full((700,), 700 / (2 * 600), device=dev)
    bc_weights[:100] = 700 / (2 * 100)
    if a.bc_weight > 0 and a.bc_cache.exists():
        bc_bank = CompactBCBank(
            a.bc_cache, a.bc_extra, a.bc_rows,
            student.mean.cpu().numpy(), student.scale.cpu().numpy(), a.seed + 7,
        )
        # Calibrate per-group exploration std from active muscle modulation on the expert bank
        with torch.no_grad():
            probe_x, _ = bc_bank.sample(min(2048, len(bc_bank.x)), dev)
            probe_m = pre_tanh(anchor, probe_x)
            # Excitation sensitivity: d(sigmoid(5*(tanh(m)-0.5)))/dm, averaged across expert states
            act_a = torch.tanh(probe_m)
            exc = torch.sigmoid(5.0 * (act_a - 0.5))
            sens = (5.0 * exc * (1.0 - exc) * (1.0 - act_a.square())).mean(0)
            rel_scale = (sens / sens.median().clamp_min(1e-3)).sqrt().clamp(0.45, 1.45)
            init_std = a.sigma * rel_scale
    else:
        init_std = torch.full((138,), a.sigma, device=dev)

    log_std = nn.Parameter(init_std.log().clone())
    critic = Critic(student).to(dev)
    params = list(student.parameters())  # keep log_std fixed at calibrated exploration schedule
    gi = student.group_index.to(dev)
    popt = torch.optim.Adam(params, lr=a.lr)
    copt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)

    it, total = 0, 0
    ckpt = a.out / 'ppo.pt'
    if ckpt.exists():
        s = torch.load(ckpt, map_location=dev, weights_only=False)
        student.load_state_dict(s['student'], strict=False)
        log_std.data.copy_(s['log_std'])
        critic.load_state_dict(s['critic'])
        popt.load_state_dict(s['popt'])
        copt.load_state_dict(s['copt'])
        it, total = s['iteration'], s['steps']
        for g in popt.param_groups:
            g['lr'] = a.lr
    else:
        (a.out / 'config.json').write_text(json.dumps(
            dict({k: str(v) for k, v in vars(a).items()}, versions=versions, cuda_graph=backend._use_cuda_graph),
            indent=2,
        ))

    finished = []
    extra_fall_pen = float(a.fall_penalty - 10.0)

    class Wrapped:
        def _obs(self, raw):
            return torch.cat((raw, backend.force[backend.rows, backend.ticks.clamp_max(backend.force.shape[1] - 1)]), 1)

        def step(self, u):
            obs, r, term, trunc = backend.step(torch.tanh(u)[:, gi])
            if extra_fall_pen != 0.0:
                r = torch.where(term, r - extra_fall_pen, r)
            done = torch.nonzero(term | trunc).flatten().tolist()
            for i in done:
                finished.append((world_kind[i], bool(term[i]), staggered[i]))
            return self._obs(obs), r, term, trunc

        def reset(self, indices):
            backend.reset(indices)
            return self._obs(backend.observation)[indices]

    env = Wrapped()

    def act(obs, memory):
        with torch.no_grad():
            m = pre_tanh(student, obs[:, :2304])
            std = log_std.exp()
            u = m + std * torch.randn_like(m)
            logp = torch.distributions.Normal(m, std).log_prob(u).sum(-1)
            v = critic(obs[:, :2304], obs[:, 2304:])
        return PolicyOutput(u, logp, v)

    def value_fn(obs):
        with torch.no_grad():
            return critic(obs[:, :2304], obs[:, 2304:])

    frontier = Frontier(env._obs(backend.observation), backend.ticks.clone(), torch.zeros(n, device=dev, dtype=torch.int64))
    log = (a.out / 'metrics.jsonl').open('a')
    last_save = time.monotonic()
    trip = Tripwire(a.guard_calm_rate, a.guard_wind_rate, max(a.guard_episodes, 1), z=a.guard_z)
    lr_mult, reverted = 1.0, 0
    first_it = it
    saved_last = [it if ckpt.exists() else None]

    def save(tag):
        saved_last[0] = it
        if heartbeat is not None:
            heartbeat.beat()
        sd_cpu = {k: v.detach().cpu() for k, v in student.state_dict().items()}
        cr_cpu = {k: v.detach().cpu() for k, v in critic.state_dict().items()}
        # Copy optimizer states to CPU first and disable slow zlib compression on random floats (~0.2s vs ~21s!)
        popt_s = popt.state_dict()
        popt_cpu = {
            'param_groups': popt_s['param_groups'],
            'state': {
                k: {sk: (sv.detach().cpu() if torch.is_tensor(sv) else sv) for sk, sv in v.items()}
                for k, v in popt_s['state'].items()
            },
        }
        copt_s = copt.state_dict()
        copt_cpu = {
            'param_groups': copt_s['param_groups'],
            'state': {
                k: {sk: (sv.detach().cpu() if torch.is_tensor(sv) else sv) for sk, sv in v.items()}
                for k, v in copt_s['state'].items()
            },
        }
        if heartbeat is not None:
            heartbeat.beat()
        torch.save(
            dict(student=sd_cpu, log_std=log_std.detach().cpu(), critic=cr_cpu,
                 popt=popt_cpu, copt=copt_cpu, iteration=it, steps=total, sampler='dapg'),
            ckpt.with_suffix('.tmp'),
            _use_new_zipfile_serialization=False,
        )
        os.replace(ckpt.with_suffix('.tmp'), ckpt)
        if heartbeat is not None:
            heartbeat.beat()
        save_cfg = dict(student.config, graph_arithmetic='sparse')
        torch.save(
            dict(learner=dict(config=save_cfg, state_dict=sd_cpu), init=a.init, iteration=it, steps=total),
            a.out / f'student-{tag}.pt',
            _use_new_zipfile_serialization=False,
        )
        if heartbeat is not None:
            heartbeat.beat()
        ratio, detail = trip.rate()
        with (a.out / 'saves.jsonl').open('a') as f:
            f.write(json.dumps(dict(iteration=it, guard_rate=ratio, guard=detail)) + '\n')

    try:
        while (it < a.iterations and time.monotonic() - started < a.seconds
               and time.time() < a.deadline and not (a.out / 'STOP').exists()):
            t0 = time.monotonic()
            finished.clear()
            student.eval()
            rollout = collect(
                frontier, steps=a.steps, action_size=138, max_retained_bytes=8_000_000_000,
                policy=act, value_fn=value_fn, backend=env, gamma=a.gamma, lam=a.lam,
            )
            frontier = rollout.frontier
            if cuda:
                torch.cuda.synchronize()
            if heartbeat is not None:
                heartbeat.beat()
            collect_s = time.monotonic() - t0

            d = rollout.data
            obs = d['observation'].reshape(-1, d['observation'].shape[-1])
            u, old = d['action'].reshape(-1, 138), d['log_prob'].reshape(-1)
            adv, ret = d['advantage'].reshape(-1), d['return'].reshape(-1)
            nadv = (adv - adv.mean()) / (adv.std() + 1e-8)
            m_total = len(obs)
            total += m_total
            stats = dict(pl=0.0, vl=0.0, bc=0.0, anchor=0.0, kl=0.0, clipfrac=0.0)
            counts = dict(critic=0, actor=0)
            stop = False
            t1 = time.monotonic()
            student.train()

            c_epochs = 6 if it < a.critic_warmup else a.epochs
            for ep in range(c_epochs):
                order = torch.randperm(m_total, device=dev)
                n_chunks = -(-m_total // a.minibatch)
                for ci, s0 in enumerate(range(0, m_total, a.minibatch), 1):
                    if (ci - 1) % 4 == 0:
                        pacer.mark_start()
                    idx = order[s0:s0 + a.minibatch]
                    vloss = 0.5 * ((critic(obs[idx, :2304], obs[idx, 2304:]) - ret[idx]) / 100.0).square().mean()
                    copt.zero_grad()
                    vloss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    copt.step()
                    stats['vl'] += float(vloss.detach())
                    counts['critic'] += 1
                    if ci % 4 == 0 or ci == n_chunks:
                        pacer.sync_and_yield(substep=True)
                if heartbeat is not None:
                    heartbeat.beat()

            if it >= a.critic_warmup:
                kl_idx = torch.randperm(m_total, device=dev)[:2048]
                std = log_std.detach().exp()
                for _ in range(a.epochs):
                    if stop:
                        break
                    order = torch.randperm(m_total, device=dev)
                    backup = [q.detach().clone() for q in params]
                    popt.zero_grad()
                    for s0 in range(0, m_total, a.minibatch):
                        pacer.mark_start()
                        idx = order[s0:s0 + a.minibatch]
                        raw_b, frc_b = obs[idx, :2304], obs[idx, 2304:]
                        m = pre_tanh(student, raw_b)
                        logp = torch.distributions.Normal(m, std).log_prob(u[idx]).sum(-1)
                        ratio = (logp - old[idx]).exp()
                        surr = torch.min(ratio * nadv[idx], ratio.clamp(1.0 - a.clip, 1.0 + a.clip) * nadv[idx]).mean()
                        # Calm-only anchor: zero penalty during external shoves!
                        unpushed = (frc_b.norm(dim=1) < 0.5).float()
                        if a.calm_anchor > 0.0 and float(unpushed.sum()) > 0:
                            with torch.no_grad():
                                m0 = pre_tanh(anchor, raw_b)
                            anc = ((m - m0).square().mean(1) * unpushed).mean()
                        else:
                            anc = m.new_tensor(0.0)
                        w = len(idx) / m_total
                        loss_chunk = (-surr + a.calm_anchor * anc) * w
                        loss_chunk.backward()
                        with torch.no_grad():
                            stats['clipfrac'] += w * float(((ratio - 1.0).abs() > a.clip).float().mean())
                            stats['pl'] += w * float(-surr.detach())
                            stats['anchor'] += w * float(anc.detach())
                        pacer.sync_and_yield(substep=False)

                    # Interleaved DAPG BC gradient on verified expert/DAgger states
                    if bc_bank is not None and a.bc_weight > 0.0:
                        pacer.mark_start()
                        xb, yb = bc_bank.sample(a.bc_batch, dev)
                        act_mse, exc_mse = bc_loss_terms(student, xb, yb, bc_weights)
                        bc_loss = act_mse + exc_mse
                        (a.bc_weight * bc_loss).backward()
                        stats['bc'] += float(bc_loss.detach())
                        pacer.sync_and_yield(substep=False)

                    nn.utils.clip_grad_norm_(params, 0.5)
                    popt.step()
                    counts['actor'] += 1
                    if heartbeat is not None:
                        heartbeat.beat()

                    with torch.no_grad():
                        total_kl = 0.0
                        for s0 in range(0, len(kl_idx), a.minibatch):
                            pacer.mark_start()
                            ch = kl_idx[s0:s0 + a.minibatch]
                            lp = torch.distributions.Normal(pre_tanh(student, obs[ch, :2304]), std).log_prob(u[ch]).sum(-1)
                            total_kl += float(((lp - old[ch]).exp() - 1.0 - (lp - old[ch])).sum())
                            pacer.sync_and_yield(substep=True)
                        kl = total_kl / len(kl_idx)
                    stats['kl'] += kl
                    if kl > 1.5 * a.target_kl:
                        for q, b in zip(params, backup):
                            q.data.copy_(b)
                        lr_mult = max(lr_mult / 2.0, 1.0 / 32.0)
                        reverted += 1
                    elif kl < 0.5 * a.target_kl:
                        lr_mult = min(1.0, lr_mult * 1.25)
                    for g_ in popt.param_groups:
                        g_['lr'] = a.lr * lr_mult
                    stop = kl > a.target_kl

            update_s = time.monotonic() - t1
            it += 1
            by = {c: dict(n=0, fell=0, survived=0) for c in (*CONDITIONS, 'stagger')}
            for kind, fell, stag in finished:
                g = by['stagger' if stag else kind]
                g['n'] += 1
                g['fell'] += fell
                g['survived'] += not fell
            if it - first_it > warmup_guard:
                trip.add({k: (by[k]['n'], by[k]['fell']) for k in ('calm', 'wind')})
            ratio, detail = trip.rate()
            kc, ka = max(counts['critic'], 1), max(counts['actor'], 1)
            row = dict(
                iteration=it, steps=total,
                decisions_per_s=round(m_total / collect_s, 1),
                wall_decisions_per_s=round(m_total / (collect_s + update_s), 1),
                collect_s=round(collect_s, 2), update_s=round(update_s, 2),
                reward_per_step=round(float(d['reward'].mean()), 4),
                mean_ret=round(float(ret.mean()), 2),
                episodes={k: v for k, v in by.items() if v['n']},
                actor_steps=counts['actor'], lr_mult=round(lr_mult, 4), reverted=reverted,
                pacer=pacer.stats(),
                **{kk: round(v / (kc if kk == 'vl' else ka), 5) for kk, v in stats.items()},
                guard_rate=None if ratio is None else round(ratio, 4), guard=detail,
                wall=round(time.monotonic() - started),
            )
            if cuda:
                free, total_mem = torch.cuda.mem_get_info()
                row.update(
                    device_used_gb=round((total_mem - free) / 1e9, 3),
                    warp_peak_gb=round(guard.peak / 1e9, 3),
                    torch_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
                )
            log.write(json.dumps(row) + '\n')
            log.flush()
            print(json.dumps(row), flush=True)

            if a.guard_episodes and trip.tripped():
                (a.out / 'REGRESSED').write_text(f'guard:{it}:{ratio:.3f}')
                (a.out / 'STOP').touch()
                print(json.dumps(dict(tripwire='calm/wind', iteration=it, ratio=round(ratio, 4), guard=detail)), flush=True)
                break
            if time.monotonic() - last_save > 60 * a.save_minutes:
                save(f'{it:05d}')
                last_save = time.monotonic()
    finally:
        if saved_last[0] != it:
            save(f'{it:05d}')
        if heartbeat is not None:
            heartbeat.close()


if __name__ == '__main__':
    main()
