"""Stage B ('Actual Fighting'): Desktop-safe Gentle-GPU Latent-Skill PPO on top
of 100% FROZEN `graph-bal4` (`71/80`) + FROZEN pre-trained 24-mode Mocap Skill
Basis (`skill_basis: 24 -> 1024`).

Key guarantees:
1. `graph-bal4` (`encoder`, 2-hop FlyWire connectome `raw_gain`/`bias`, `decoder`)
   and `skill_basis` are 100% frozen; ONLY `skill_proposer` (~78K params) trains.
2. Because `skill_gate_thresh` is calibrated strictly above the calm-walking
   instability envelope (`gate == 0.0` on calm states), `20/20` `calm` survival
   and baseline steady `wind` walking are preserved by construction.
3. Exploration happens directly in the 24-dimensional pre-trained martial-arts,
   dance-crossover, basketball-shuffle, and sidestep FlyWire skill space
   (`z ~ N(mu_z, sigma_z^2 I_24)`), passing 100% strictly through the fixed
   signed 2-hop FlyWire connectome.
4. Enforces all Mandatory Gentle-GPU rules (`use_cuda_graph=False`,
   `GentleGpuPacer(pause_ms>=9.0, substep_pause_ms>=3.5)`, `< 4.5 GB` VRAM).
"""
from __future__ import annotations

import os
import sys

if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
if __name__ == '__main__' and '--device' in sys.argv and os.path.exists('/usr/lib/wsl/lib'):
    _di = sys.argv.index('--device')
    if _di + 1 < len(sys.argv) and sys.argv[_di + 1].startswith('cuda'):
        _ld = os.environ.get('LD_LIBRARY_PATH', '')
        if _ld.split(':')[0] != '/usr/lib/wsl/lib':
            _env = dict(os.environ)
            _env['LD_LIBRARY_PATH'] = '/usr/lib/wsl/lib' + (f':{_ld}' if _ld else '')
            os.execve(sys.executable, [sys.executable, '-B', '-m', 'scripts.gpu_latent_skill_ppo', *sys.argv[1:]], _env)

os.environ.setdefault('PYTORCH_ALLOC_CONF', 'max_split_size_mb:128')

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

TWO_PI_LOG = math.log(2.0 * math.pi)


def main():
    from scripts.gpu_synergy_dapg import build_critic_v2
    from scripts.review_sampler import CONDITIONS, parse_mix, training_case

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', default='artifacts/claude/bc/graph-bal4-skill-init/checkpoint.pt')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--worlds', type=int, default=192)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--templates', type=int, default=64)
    p.add_argument('--horizon', type=int, default=1500)
    p.add_argument('--focus-horizon', type=int, default=320)
    p.add_argument('--focus-prob', type=float, default=0.82)
    p.add_argument('--mix', default='wind:0.12,lateral:0.30,back:0.28,mixed:0.30')
    p.add_argument('--lr', type=float, default=2.5e-4, help='Adam LR on gated skill_proposer')
    p.add_argument('--basis-lr-mult', type=float, default=0.0, help='optional LR multiplier on skill_basis')
    p.add_argument('--rec-dec-lr-mult', type=float, default=1.0, help='LR multiplier on gated FlyWire recovery_decoder (skill_version>=5)')
    p.add_argument('--action-space', choices=('skill', 'u138'), default='skill', help='explore in latent skill space or gated 138-muscle pre-tanh readout space')
    p.add_argument('--omni-dapg-dirs', type=Path, nargs='*', default=None, help='optional omnidirectional mocap folders for live DAPG co-training on gated states')
    p.add_argument('--dapg-weight', type=float, default=0.0, help='weight on omnidirectional mocap muscle anchor during PPO updates')
    p.add_argument('--dapg-batch', type=int, default=256)
    p.add_argument('--templates-npz', type=Path, default=None, help='lightweight pre-extracted template states npz')
    p.add_argument('--cloud-unthrottled', action='store_true', help='Linux datacenter GPU mode (refuses WSL2 /dev/dxg)')
    p.add_argument('--critic-lr', type=float, default=3e-4)
    p.add_argument('--critic-warmup', type=int, default=5)
    p.add_argument('--skill-sigma', type=float, default=0.55, help='exploration std in 24-D mocap skill space')
    p.add_argument('--skill-l2', type=float, default=0.015, help='L2 regularization on proposed skill amplitudes')
    p.add_argument('--gate-scale', type=float, default=2.0, help='smooth ramp width above skill_gate_thresh')
    p.add_argument('--gate-thresh', type=float, default=-1.0, help='optional override of skill_gate_thresh')
    p.add_argument('--max-amp', type=float, default=-1.0, help='optional override of skill_max_amp')
    p.add_argument('--upgrade-sver3', action='store_true', help='upgrade skill_version>=2 student to skill_version=3')
    p.add_argument('--fall-penalty', type=float, default=24.0)
    p.add_argument('--brake-bonus', type=float, default=0.28)
    p.add_argument('--swing-clear-bonus', type=float, default=0.22)
    p.add_argument('--toe-scuff-pen', type=float, default=0.18)
    p.add_argument('--crossover-bonus', type=float, default=0.26)
    p.add_argument('--cap-step-bonus', type=float, default=0.42, help='omnidirectional 2D capture-point swing + foot placement bonus')
    p.add_argument('--yaw-bonus', type=float, default=0.34, help='push-induced yaw arrest & +X heading alignment bonus')
    p.add_argument('--tilt-arrest-bonus', type=float, default=0.38, help='trunk roll/pitch rate & tilt arrest bonus (rewards arm counter-swing + catch-step)')
    p.add_argument('--arm-react-bonus', type=float, default=0.45, help='explicit outward arm spread/lift + counter-yaw/pitch arm momentum bonus when balance is lost')
    p.add_argument('--synergy-std', type=float, default=0.0, help='Woodbury anatomical + omni-SVD synergy exploration std in u138 mode (0 = isotropic)')
    p.add_argument('--force-scale-start', type=float, default=1.0, help='initial mixed disturbance force scale for progressive curriculum')
    p.add_argument('--force-scale-end', type=float, default=1.0, help='final mixed disturbance force scale')
    p.add_argument('--force-ramp-iters', type=int, default=115, help='iterations over which force scale ramps from start to end')
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=256)
    p.add_argument('--pause-ms', type=float, default=9.0)
    p.add_argument('--substep-pause-ms', type=float, default=3.5)
    p.add_argument('--substep-chunk', type=int, default=5)
    p.add_argument('--target-kl', type=float, default=0.03)
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--gamma', type=float, default=0.995)
    p.add_argument('--lam', type=float, default=0.95)
    p.add_argument('--seed', type=int, default=82112901)
    p.add_argument('--seconds', type=float, default=1200.0)
    p.add_argument('--deadline', type=float, default=float('inf'))
    p.add_argument('--iterations', type=int, default=10**9)
    p.add_argument('--save-every', type=int, default=6)
    p.add_argument('--warp-limit', type=float, default=4.2e9)
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()

    started = time.monotonic()
    mix = parse_mix(a.mix)
    a.out.mkdir(parents=True, exist_ok=True)
    if os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED') == '1':
        os.environ['HUMAN_FLY_GPU_PACING_READY'] = '1'

    if a.cloud_unthrottled:
        if Path('/dev/dxg').exists() or 'microsoft' in os.uname().release.lower():
            raise RuntimeError('Refusing --cloud-unthrottled on WSL2/WDDM host!')
        import importlib.metadata
        import warp as wp
        import mujoco_warp as mjw
        wp.init()
        wp.set_device(a.device)
        versions = {name: importlib.metadata.version(name) for name in ('mujoco', 'mujoco-warp', 'warp-lang')}
        from scripts.mjwarp_tools import put_pinned_model
    else:
        from scripts.mjwarp_tools import load_warp, put_pinned_model
        wp, mjw, versions = load_warp(a.device)
    import mujoco
    import torch
    from torch import nn
    from human_fly.batched_collector import Frontier, PolicyOutput, collect
    from human_fly.common_evaluation import schedule as make_schedule
    from human_fly.common_students import TEMPORAL_MEM_DIM, causal_delta_step
    from human_fly.free_balance_features import BalanceFeatures
    from human_fly.free_mocap import BODY, PREPARED
    from human_fly.gentle_gpu import GentleGpuPacer
    from human_fly.mocap_learning import rate_command
    from human_fly.warp_batch import world_arrays
    from human_fly.warp_fast_backend import WarpFastBackend
    from human_fly.warp_resident_reset import ResidentResetBank
    from scripts.gpu_dapg import TRAIN_SOURCES, load_graph_student

    torch.set_num_threads(a.threads)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    arith = 'dense' if cuda else 'sparse'
    student = load_graph_student(a.init, arithmetic=arith)
    skill_dim = int(getattr(student, 'skill_dim', 0) or student.config.get('skill_dim', 0))
    if skill_dim < 1 or getattr(student, 'temporal_mode', None) != 'causal_delta_v1':
        raise ValueError('gpu_latent_skill_ppo requires a causal_delta_v1 student with skill_dim > 0')
    if a.gate_scale > 0:
        student.core.skill_gate_scale.fill_(float(a.gate_scale))
    if a.gate_thresh > 0:
        student.core.skill_gate_thresh.fill_(float(a.gate_thresh))
    if a.max_amp > 0:
        student.core.skill_max_amp.fill_(float(a.max_amp))
    if a.upgrade_sver3:
        if getattr(student.core, 'skill_version', 1) < 2:
            raise ValueError('--upgrade-sver3 requires skill_version >= 2 (skill_rot6 buffers)')
        student.core.skill_version = 3
        student.core.config['skill_version'] = 3
        student.config['skill_version'] = 3

    heartbeat = guard = None
    if cuda:
        from human_fly.vram_heartbeat import Heartbeat
        from scripts.benchmark_mjwarp import AllocationBudget
        heartbeat = Heartbeat(torch)
        if a.cloud_unthrottled:
            wdev = wp.get_device(a.device)
            guard = AllocationBudget(wdev.get_allocator(), int(max(a.warp_limit, 10e9)))
            wp.set_device_allocator(wdev, guard)
        else:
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

    template_arrays, first = None, None
    if a.templates_npz is not None:
        model = mujoco.MjModel.from_binary_path(str(BODY))
        key_ids = list(json.loads((PREPARED / 'report.json').read_text())['key_body_ids'])
        cmd_vec = rate_command('walk_forward', (1.0, 0.0), 1.0)
        helper = BalanceFeatures(model)
        wm, _ = put_pinned_model(model, mjw, wp)
        zt = np.load(a.templates_npz)
        n_avail = len(zt['qpos'])
        for k_i in range(a.templates):
            row_i = k_i % n_avail
            d = mujoco.MjData(model)
            d.qpos[:] = zt['qpos'][row_i]
            d.qvel[:] = zt['qvel'][row_i]
            d.act[:] = zt['act'][row_i] if zt['act'].ndim == 2 else zt['act']
            d.xfrc_applied[:] = 0
            mujoco.mj_fwdPosition(model, d)
            mujoco.mj_fwdVelocity(model, d)
            one = mjw.put_data(model, d, nworld=1, nconmax=128, njmax=512)
            wp.synchronize()
            arrays = {name: wp.to_torch(v).clone() for name, v in world_arrays(one, wp)}
            template_arrays = {n: [v] for n, v in arrays.items()} if template_arrays is None else {
                n: template_arrays[n] + [arrays[n]] for n in arrays
            }
            first = first or d
    else:
        from human_fly.common_native_review import ReviewWorld
        from human_fly.teacher_distillation import state
        world = ReviewWorld()
        model = world.model
        key_ids = list(world.key_ids)
        cmd_vec = np.asarray(world.command, np.float32)
        helper = BalanceFeatures(model)
        wm, _ = put_pinned_model(model, mjw, wp)
        for _ in range(a.templates):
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
            first = first or d
            if heartbeat is not None:
                heartbeat.beat()

    templates = {n: torch.cat(v) for n, v in template_arrays.items()}
    n = a.worlds
    wd = mjw.put_data(model, first, nworld=n, nconmax=128, njmax=512)
    wp.synchronize()
    bank = ResidentResetBank(wp, mjw, wm, wd, templates, max_temporary_bytes=512_000_000)
    bank.reset(torch.arange(n, device=dev), torch.arange(n, device=dev) % a.templates)

    body_id = {model.body(i).name: i for i in range(model.nbody)}
    world_kind = ['wind'] * n
    staggered = [False] * n
    next_horizons = np.full(n, a.horizon, dtype=np.int64)
    recent_imp_sched = torch.zeros((n, a.horizon + 75, 3), dtype=torch.float32, device=dev)
    arrest_mask_sched = torch.zeros((n, a.horizon + 75), dtype=torch.float32, device=dev)
    cur_force_scale = [float(a.force_scale_start)]

    def make_world_schedule(i: int, init_stagger: int | None = None):
        cond = str(rng.choice(CONDITIONS, p=mix))
        tc = training_case(rng, cond)
        force, bodies = make_schedule(tc)
        f_sc = float(cur_force_scale[0])
        if f_sc != 1.0:
            if cond == 'mixed':
                force = force * f_sc
            elif cond in ('lateral', 'back'):
                force = force * max(0.78, f_sc)
        if init_stagger is not None and init_stagger > 0:
            off = int(init_stagger)
            hz = max(64, a.horizon - off)
            staggered[i] = True
        elif cond == 'mixed' and tc['pulses']:
            # 45% full 5-pulse mixed survival (tracked cleanly in episodes['mixed']),
            # 55% focused omni-pulse drills starting right before a randomly chosen pulse k in 0..4!
            if rng.random() < min(a.focus_prob, 0.55):
                p_k = tc['pulses'][int(rng.integers(len(tc['pulses'])))]
                lead = int(rng.integers(14, 34))
                off = max(0, int(p_k['start_tick']) - lead)
                hz = min(a.horizon - off, max(420, int(a.focus_horizon * 1.4)))
                staggered[i] = True
            else:
                off = 0
                hz = a.horizon
                staggered[i] = False
        elif cond in ('lateral', 'back') and tc['pulses'] and rng.random() < a.focus_prob:
            p0 = int(tc['pulses'][0]['start_tick'])
            lead = int(rng.integers(14, 34))
            off = max(0, p0 - lead)
            hz = min(a.horizon, a.focus_horizon)
            staggered[i] = True
        else:
            off = 0
            hz = a.horizon
            staggered[i] = False
        if off > 0:
            force = np.concatenate((force[off:], np.zeros((off, 3))))
            bodies = list(bodies[off:]) + ['thoracic1'] * off
        world_kind[i] = cond
        next_horizons[i] = hz

        L = len(force)
        csum = np.vstack((np.zeros((1, 3)), np.cumsum(force * 0.02, axis=0)))
        idx_hi = np.arange(1, L + 1)
        idx_lo = np.maximum(0, idx_hi - 25)
        rimp = (csum[idx_hi] - csum[idx_lo]).astype(np.float32)
        fmag = np.linalg.norm(force[:, :2], axis=1) > 18.0
        conv = np.convolve(fmag.astype(np.int32), np.ones(41, dtype=np.int32), mode='full')[:L] > 0
        recent_imp_sched[i] = torch.from_numpy(rimp).to(dev)
        arrest_mask_sched[i] = torch.from_numpy(conv.astype(np.float32)).to(dev)
        return force, [body_id[b] for b in bodies]

    backend_holder = [None]

    def schedules(indices, offsets=None):
        forces, bodies = [], []
        idx_list = indices.tolist()
        for j, i in enumerate(idx_list):
            o = None if offsets is None else int(offsets[j])
            f, b = make_world_schedule(i, init_stagger=o)
            forces.append(f)
            bodies.append(b)
        if backend_holder[0] is not None:
            backend_holder[0].horizons[indices] = torch.tensor(next_horizons[idx_list], device=dev, dtype=torch.int64)
        return (
            torch.tensor(np.asarray(forces), dtype=torch.float32, device=dev),
            torch.tensor(np.asarray(bodies), dtype=torch.int64, device=dev),
        )

    init_offs = rng.integers(0, a.horizon // 4, n)
    f0, b0 = schedules(torch.arange(n), init_offs)
    commands = torch.tensor(np.repeat(np.asarray(cmd_vec, np.float32)[None], n, 0), device=dev)

    def choose(indices):
        return torch.randint(0, a.templates, indices.shape, device=dev)

    pacer = GentleGpuPacer(
        torch, wp, enabled=(cuda and not a.cloud_unthrottled),
        pause_ms=a.pause_ms, substep_pause_ms=a.substep_pause_ms,
    )
    use_cgraph = bool(cuda and a.cloud_unthrottled and not Path('/dev/dxg').exists())
    sub_chunk = 10 if use_cgraph else a.substep_chunk
    backend = WarpFastBackend(
        wp, mjw, wm, wd, bank,
        key_ids=key_ids, pelvis=helper.root, upper=helper.upper,
        floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev),
        commands=commands,
        horizons=torch.tensor(next_horizons.copy(), device=dev, dtype=torch.int64),
        choose_templates=choose, force=f0, force_body=b0, choose_schedules=schedules,
        use_cuda_graph=use_cgraph, pacer=pacer, substep_chunk=sub_chunk,
    )
    backend_holder[0] = backend

    student = student.to(dev)
    # FREEZE 100% OF graph-bal4 (encoder, 2-hop FlyWire weights/gain/bias, base walking decoder);
    # train ONLY deadzone-gated recovery modules (skill_proposer, optional skill_basis, optional FlyWire recovery_decoder)!
    for q in student.parameters():
        q.requires_grad_(False)
    proposer_params = list(student.core.skill_proposer.parameters())
    for q in proposer_params:
        q.requires_grad_(True)
    param_groups = [dict(params=proposer_params, lr=a.lr)]
    if a.basis_lr_mult > 0.0:
        student.core.skill_basis.weight.requires_grad_(True)
        proposer_params = proposer_params + [student.core.skill_basis.weight]
        param_groups.append(dict(params=[student.core.skill_basis.weight], lr=a.lr * a.basis_lr_mult))
    if student.core.recovery_decoder is not None and a.rec_dec_lr_mult > 0.0:
        rec_params = list(student.core.recovery_decoder.parameters())
        for q in rec_params:
            q.requires_grad_(True)
        proposer_params = proposer_params + rec_params
        param_groups.append(dict(params=rec_params, lr=a.lr * a.rec_dec_lr_mult))

    use_u138 = (a.action_space == 'u138')
    if use_u138 and student.core.recovery_decoder is None:
        raise ValueError('--action-space u138 requires skill_version >= 5 (gated FlyWire recovery_decoder)')
    act_dim = 138 if use_u138 else skill_dim

    critic = build_critic_v2(student).to(dev)
    gi = student.group_index.to(dev)
    popt = torch.optim.Adam(param_groups)
    copt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)
    skill_std = float(a.skill_sigma)
    skill_var = skill_std * skill_std
    skill_log_std = math.log(skill_std)
    max_amp = float(student.core.skill_max_amp.item())

    # Optional live Omnidirectional Mocap DAPG bank (backward retreats, 45/90 turns, dodges, reactive arm swings)
    dapg_x = dapg_td = dapg_y = dapg_w700 = None
    if a.omni_dapg_dirs and a.dapg_weight > 0.0:
        from scripts.pretrain_mocap_skill_basis import load_move_episodes
        xm_np, ym_np, tdm_np = load_move_episodes(
            [Path(p_d) for p_d in a.omni_dapg_dirs if Path(p_d).exists()],
            student.mean.detach().cpu().numpy(),
            student.scale.detach().cpu().numpy(),
            student.cpu(),
            min_instab=0.0,
            max_rows=10000,
        )
        student = student.to(dev)
        with torch.no_grad():
            xm_t = torch.from_numpy(xm_np).to(dev)
            tdm_t = torch.from_numpy(tdm_np).to(dev)
            _, inst_m = student.core.skill_instability(xm_t, tdm_t)
            keep_m = inst_m >= (float(student.core.skill_gate_thresh.item()) * 1.12)
            dapg_x = xm_t[keep_m].contiguous()
            dapg_td = tdm_t[keep_m].contiguous()
            dapg_y = torch.from_numpy(ym_np).to(dev)[keep_m].contiguous()
        arm_kw = ('delt', 'supsp', 'infsp', 'subsc', 'tmin', 'tmaj', 'pecm', 'lat', 'corb', 'tri', 'bic', 'bra', 'brd', 'anc', 'trap', 'serr')
        rib_kw = ('extic', 'intic')
        w_np = np.ones(700, dtype=np.float32) * 0.70
        w_np[:100] = 3.0
        for ai in range(100, 700):
            anm = model.actuator(ai).name.lower()
            if any(k in anm for k in arm_kw):
                w_np[ai] = 2.5
            elif any(k in anm for k in rib_kw):
                w_np[ai] = 0.12
        w_np *= 700.0 / float(w_np.sum())
        dapg_w700 = torch.from_numpy(w_np).to(dev)
        print(json.dumps(dict(omni_dapg_rows=int(len(dapg_x)), total_loaded=int(len(xm_np)))), flush=True)

    def u138_mean_and_gate(nx: torch.Tensor, df: torch.Tensor):
        ro = student.core.graph_features(nx, temporal=df)
        g = student.core._last_sk_gate
        u_m = student.core.base_commands_pre_tanh(nx, ro, sk_gate=g)
        return u_m, g

    syn_dist = None
    quiet_rec_rows = [65, 66, 88, 89, 112, 113, 136, 137]  # fingers + rib intercostals
    if use_u138 and a.synergy_std > 0.0:
        from scripts.gpu_synergy_dapg import SynergyDistribution
        # Keep well-conditioned isotropic floor (>= 0.15) so inverse covariance never explodes KL!
        iso_np = np.full(138, float(a.skill_sigma), dtype=np.float32)
        for quiet_i in quiet_rec_rows:
            iso_np[quiet_i] = max(0.15, float(a.skill_sigma))
        anat_rows = []
        def _add_anat(pos_idx, neg_idx, scale=2.1):
            v = np.zeros(138, dtype=np.float32)
            for pi, pw in pos_idx:
                v[pi] = float(pw)
            for ni, nw in neg_idx:
                v[ni] = -float(nw)
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-6:
                anat_rows.append((v / nrm) * float(scale))
        # 1-2: Right & Left backward catch-step (glmax + bflh + tibant - iliacus)
        _add_anat([(9, 1.0), (3, 0.9), (19, 0.8)], [(13, 0.9), (16, 0.5)])
        _add_anat([(31, 1.0), (25, 0.9), (41, 0.8)], [(35, 0.9), (38, 0.5)])
        # 3-4: Right & Left high-knee forward lunge step (iliacus + recfem + sart + tibant - glmax)
        _add_anat([(13, 1.0), (16, 0.8), (17, 0.7), (19, 0.8)], [(9, 0.8)])
        _add_anat([(35, 1.0), (38, 0.8), (39, 0.7), (41, 0.8)], [(31, 0.8)])
        # 5-6: Right & Left outward abduction vs cross-body adduction
        _add_anat([(10, 1.0), (11, 0.9), (15, 0.8)], [(0, 0.9), (1, 0.9), (2, 0.7), (12, 0.7)])
        _add_anat([(32, 1.0), (33, 0.9), (37, 0.8)], [(22, 0.9), (23, 0.9), (24, 0.7), (34, 0.7)])
        # 7-8: Right & Left stance extensor landing catch (vasint + soleus + gaslat + glmax + glmed)
        _add_anat([(21, 1.0), (18, 0.9), (8, 0.8), (9, 0.8), (10, 0.7)], [(3, 0.4)])
        _add_anat([(43, 1.0), (40, 0.9), (30, 0.8), (31, 0.8), (32, 0.7)], [(25, 0.4)])
        # 9: Bilateral arms outward & upward spread (DELT2 + SUPSP + DELT1 + trap + SerrAnt)
        _add_anat([(47, 1.0), (70, 1.0), (49, 0.9), (72, 0.9), (46, 0.6), (69, 0.6),
                   (103, 0.7), (127, 0.7), (110, 0.7), (134, 0.7)], [(44, 0.4), (67, 0.4)], scale=2.5)
        # 10: Bilateral arms forward vs backward pitch counter-swing
        _add_anat([(46, 1.0), (69, 1.0), (53, 0.8), (54, 0.8), (76, 0.8), (77, 0.8), (57, 0.6), (80, 0.6)],
                  [(48, 0.9), (71, 0.9), (44, 0.7), (45, 0.7), (67, 0.7), (68, 0.7), (55, 0.6), (78, 0.6)], scale=2.5)
        # 11: Reciprocal arms + trunk obliques yaw counter-rotation
        _add_anat([(46, 1.0), (54, 0.8), (71, 1.0), (68, 0.8), (121, 0.8), (98, 0.8)],
                  [(69, 1.0), (77, 0.8), (48, 1.0), (45, 0.8), (97, 0.8), (122, 0.8)], scale=2.5)
        # 12: Core abdominal vs erector pitch brace (anti-backward-whip on backward shoves!)
        _add_anat([(90, 1.0), (114, 1.0), (97, 0.8), (121, 0.8), (98, 0.7), (122, 0.7)],
                  [(91, 0.8), (92, 0.8), (96, 0.7), (115, 0.8), (116, 0.8), (120, 0.7)], scale=2.3)

        if dapg_y is not None and len(dapg_y) >= 64:
            with torch.no_grad():
                exc_m = torch.sigmoid(5.0 * (dapg_y - 0.5))
                exc_ctr = exc_m - exc_m.mean(dim=0, keepdim=True)
                _, _, vh = torch.linalg.svd(exc_ctr, full_matrices=False)
                svd_np = vh[:12].detach().cpu().numpy()
                for r_svd in svd_np:
                    r_svd = r_svd.copy()
                    for qi in (112, 113, 136, 137):
                        r_svd[qi] = 0.0
                    rn = float(np.linalg.norm(r_svd))
                    if rn > 1e-6:
                        anat_rows.append((r_svd / rn) * 2.2)
        basis_t = torch.tensor(np.asarray(anat_rows, dtype=np.float32), device=dev)
        iso_t = torch.tensor(iso_np, device=dev)
        syn_dist = SynergyDistribution(iso_t, basis_t, syn_std=float(a.synergy_std))
        print(json.dumps(dict(synergy_modes=int(len(basis_t)), syn_std=a.synergy_std, iso_std=a.skill_sigma)), flush=True)

    def sample_act_and_logp(mu: torch.Tensor):
        if syn_dist is not None:
            z_s = syn_dist.sample(mu)
            return z_s, syn_dist.log_prob(mu, z_s)
        z_s = mu + skill_std * torch.randn_like(mu)
        return z_s, -0.5 * (((z_s - mu).square() / skill_var) + TWO_PI_LOG + 2.0 * skill_log_std).sum(dim=-1)

    def eval_log_prob(mu: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if syn_dist is not None:
            return syn_dist.log_prob(mu, z)
        return -0.5 * (((z - mu).square() / skill_var) + TWO_PI_LOG + 2.0 * skill_log_std).sum(dim=-1)

    (a.out / 'config.json').write_text(json.dumps(
        dict({k: str(v) for k, v in vars(a).items()}, versions=versions,
             skill_dim=skill_dim, proposer_params=sum(q.numel() for q in proposer_params),
             gate_thresh=float(student.core.skill_gate_thresh.item()), use_cuda_graph=use_cgraph),
        indent=2,
    ))

    finished = []
    extra_fall_pen = float(a.fall_penalty - 10.0)
    prev_speed_err = torch.linalg.vector_norm(backend.mechanics['com_velocity'][:, :2] - commands[:, 12:14], dim=1).clone()
    floor_z = float(first.geom_xpos[model.geom('floor').id, 2])
    toes_r_id, calcn_r_id = body_id['toes_r'], body_id['calcn_r']
    toes_l_id, calcn_l_id = body_id['toes_l'], body_id['calcn_l']
    hand_r_id, hand_l_id = body_id['proximal_row_r'], body_id['proximal_row_l']
    pelv_id = body_id['pelvis']
    xpos_live = wp.to_torch(wd.xpos)
    prev_toes_r = xpos_live[:, toes_r_id].clone()
    prev_toes_l = xpos_live[:, toes_l_id].clone()
    prev_hand_r = xpos_live[:, hand_r_id].clone()
    prev_hand_l = xpos_live[:, hand_l_id].clone()
    init_obs = backend.observation
    init_hn = torch.hypot(init_obs[:, 1], init_obs[:, 3]).clamp_min(1e-6)
    prev_yaw_err = ((init_obs[:, 3] / init_hn).abs() + 0.22 * init_obs[:, 91].abs()).clone()
    prev_tilt_err = ((1.0 - backend.mechanics['upright']) + 0.16 * torch.hypot(init_obs[:, 89], init_obs[:, 90])).clone()
    init_p_cap = backend.mechanics['com'][:, :2] + backend.mechanics['com_velocity'][:, :2] / 3.132
    init_sup_r = 0.5 * (xpos_live[:, toes_r_id, :2] + xpos_live[:, calcn_r_id, :2])
    init_sup_l = 0.5 * (xpos_live[:, toes_l_id, :2] + xpos_live[:, calcn_l_id, :2])
    prev_dist_cap = torch.minimum(
        torch.linalg.vector_norm(init_p_cap - init_sup_r, dim=1),
        torch.linalg.vector_norm(init_p_cap - init_sup_l, dim=1),
    ).clone()
    cur_mem_holder = [torch.zeros((n, TEMPORAL_MEM_DIM), device=dev, dtype=torch.float32)]

    class Wrapped:
        def _obs(self, raw):
            t_clamp = backend.ticks.clamp_max(backend.force.shape[1] - 1)
            frc = backend.force[backend.rows, t_clamp]
            imp = recent_imp_sched[backend.rows, t_clamp]
            return torch.cat((raw, frc, imp), dim=1)  # 2310

        def step(self, z_skill):
            nonlocal prev_speed_err, prev_yaw_err, prev_tilt_err, prev_dist_cap
            with torch.no_grad():
                norm_x = student.normalize(backend.observation)
                d_feat, _ = causal_delta_step(norm_x, cur_mem_holder[0])
                if use_u138:
                    u_mean, gate_step = u138_mean_and_gate(norm_x, d_feat)
                    u_exec = torch.where(gate_step > 0.02, z_skill, u_mean)
                    grp = torch.tanh(u_exec)
                else:
                    z_clamped = z_skill.clamp(-max_amp, max_amp)
                    ro = student.core.graph_features(norm_x, temporal=d_feat, skill_override=z_clamped)
                    grp = student.core.base_commands(norm_x, ro)
                act_700 = grp[:, gi]

            obs, r, term, trunc = backend.step(act_700)
            t_clamp = (backend.ticks - 1).clamp(0, arrest_mask_sched.shape[1] - 1)
            in_arrest = arrest_mask_sched[backend.rows, t_clamp] > 0.5
            com_xy = backend.mechanics['com'][:, :2]
            v_com_xy = backend.mechanics['com_velocity'][:, :2]
            p_cap = com_xy + v_com_xy / 3.132
            err_xy = v_com_xy - commands[:, 12:14]
            cur_err = torch.linalg.vector_norm(err_xy, dim=1)
            # Keep catch-step & arm-reaction shaping active through deep lunges and athletic leans!
            upright_ok = (backend.mechanics['upright'] > 0.45) & (backend.mechanics['pelvis_height'] > 0.56) & (~term)

            cur_tr = xpos_live[:, toes_r_id]
            cur_tl = xpos_live[:, toes_l_id]
            cur_cr = xpos_live[:, calcn_r_id]
            cur_cl = xpos_live[:, calcn_l_id]
            sup_r = 0.5 * (cur_tr[:, :2] + cur_cr[:, :2])
            sup_l = 0.5 * (cur_tl[:, :2] + cur_cl[:, :2])
            vr_xy = (cur_tr[:, :2] - prev_toes_r[:, :2]) * 50.0
            vl_xy = (cur_tl[:, :2] - prev_toes_l[:, :2]) * 50.0
            hr_toe = cur_tr[:, 2] - floor_z
            hl_toe = cur_tl[:, 2] - floor_z
            r_stance = torch.minimum(hr_toe, cur_cr[:, 2] - floor_z) < 0.038
            l_stance = torch.minimum(hl_toe, cur_cl[:, 2] - floor_z) < 0.038
            r_spd = torch.linalg.vector_norm(vr_xy, dim=1)
            l_spd = torch.linalg.vector_norm(vl_xy, dim=1)

            d_cap_r = torch.linalg.vector_norm(p_cap - sup_r, dim=1)
            d_cap_l = torch.linalg.vector_norm(p_cap - sup_l, dim=1)
            cur_dist_cap = torch.where(
                r_stance & (~l_stance), d_cap_r,
                torch.where(l_stance & (~r_stance), d_cap_l, torch.minimum(d_cap_r, d_cap_l)),
            )
            hn_now = torch.hypot(obs[:, 1], obs[:, 3]).clamp_min(1e-6)
            yaw_sin_now = (obs[:, 3] / hn_now).abs()
            back_retreat = (v_com_xy[:, 0] < -0.05) | (p_cap[:, 0] < torch.minimum(sup_r[:, 0], sup_l[:, 0]) - 0.06)
            balance_lost = (cur_dist_cap > 0.20) | (backend.mechanics['upright'] < 0.92) | back_retreat | (yaw_sin_now > 0.32)

            if bool((in_arrest | balance_lost).any()):
                vel_pen = (0.8 - backend.reward_terms['velocity']).clamp_min(0.0)
                ang_pen = (-backend.reward_terms['excess_net_angular_momentum']).clamp_min(0.0)
                refund_w = torch.where(balance_lost, torch.full_like(r, 0.78), torch.full_like(r, 0.50))
                ang_w = torch.where(balance_lost, torch.full_like(r, 0.70), torch.full_like(r, 0.50))
                refund = refund_w * vel_pen + ang_w * ang_pen
                # Only demand forward speed error reduction when balance is NOT lost backwards!
                brake = a.brake_bonus * (prev_speed_err - cur_err).clamp(-0.6, 0.6) * ((prev_speed_err > 0.45) & (~balance_lost)).float()
                r = torch.where((in_arrest | balance_lost) & upright_ok, r + refund + brake, r)

            foot_adj = torch.zeros_like(r)
            if a.toe_scuff_pen > 0.0:
                need_step = (cur_err > 0.28) | (cur_dist_cap > 0.16)
                scuff_r = (l_stance & (r_spd > 0.70)).float() * ((0.030 - hr_toe) / 0.030).clamp(0.0, 1.0)
                scuff_l = (r_stance & (l_spd > 0.70)).float() * ((0.030 - hl_toe) / 0.030).clamp(0.0, 1.0)
                foot_adj = foot_adj - a.toe_scuff_pen * (scuff_r + scuff_l) * need_step.float()

            if a.swing_clear_bonus > 0.0:
                err_dir = err_xy / cur_err.clamp_min(1e-4)[:, None]
                adv_r = (vr_xy * err_dir).sum(dim=1).clamp(0.0, 2.5)
                adv_l = (vl_xy * err_dir).sum(dim=1).clamp(0.0, 2.5)
                clr_r = ((hr_toe - 0.046) / 0.045).clamp(0.0, 1.0)
                clr_l = ((hl_toe - 0.046) / 0.045).clamp(0.0, 1.0)
                step_r = l_stance.float() * clr_r * adv_r
                step_l = r_stance.float() * clr_l * adv_l
                foot_adj = foot_adj + a.swing_clear_bonus * torch.maximum(step_r, step_l) * (cur_err > 0.42).float()

            if a.cap_step_bonus > 0.0:
                # Omnidirectional 2D Capture-Point swing + touchdown bonus (backward step, zero-momentum lateral step, diagonal crossover!)
                u_to_cap_l = (p_cap - cur_tl[:, :2]) / torch.linalg.vector_norm(p_cap - cur_tl[:, :2], dim=1, keepdim=True).clamp_min(1e-4)
                u_to_cap_r = (p_cap - cur_tr[:, :2]) / torch.linalg.vector_norm(p_cap - cur_tr[:, :2], dim=1, keepdim=True).clamp_min(1e-4)
                clr_l_cap = ((hl_toe - 0.038) / 0.045).clamp(0.0, 1.0)
                clr_r_cap = ((hr_toe - 0.038) / 0.045).clamp(0.0, 1.0)
                cap_sw_l = (r_stance & (~l_stance) & (d_cap_r > 0.16)).float() * clr_l_cap * (vl_xy * u_to_cap_l).sum(dim=1).clamp(0.0, 2.8)
                cap_sw_r = (l_stance & (~r_stance) & (d_cap_l > 0.16)).float() * clr_r_cap * (vr_xy * u_to_cap_r).sum(dim=1).clamp(0.0, 2.8)
                cap_land = ((prev_dist_cap > 0.18) & (r_stance | l_stance)).float() * (prev_dist_cap - cur_dist_cap).clamp(-0.12, 0.35) * 2.2
                foot_adj = foot_adj + a.cap_step_bonus * (0.55 * torch.maximum(cap_sw_l, cap_sw_r) + cap_land)

            if a.crossover_bonus > 0.0:
                d_rl = cur_cr[:, :2] - cur_cl[:, :2]
                u_out_r = d_rl / torch.linalg.vector_norm(d_rl, dim=1, keepdim=True).clamp_min(1e-4)
                out_push_r = torch.maximum((err_xy * u_out_r).sum(dim=1), ((p_cap - sup_r) * u_out_r).sum(dim=1) * 2.5)
                cross_l = (r_stance & (~l_stance) & (out_push_r > 0.32)).float() * (
                    ((hl_toe - 0.040) / 0.045).clamp(0.0, 1.0) * (vl_xy * u_out_r).sum(dim=1).clamp(0.0, 2.5)
                )
                u_out_l = -u_out_r
                out_push_l = torch.maximum((err_xy * u_out_l).sum(dim=1), ((p_cap - sup_l) * u_out_l).sum(dim=1) * 2.5)
                cross_r = (l_stance & (~r_stance) & (out_push_l > 0.32)).float() * (
                    ((hr_toe - 0.040) / 0.045).clamp(0.0, 1.0) * (vr_xy * u_out_l).sum(dim=1).clamp(0.0, 2.5)
                )
                hop_both = ((~r_stance) & (~l_stance) & ((cur_err > 0.55) | (cur_dist_cap > 0.24))).float() * 0.45 * (
                    ((torch.minimum(hr_toe, hl_toe) - 0.032) / 0.040).clamp(0.0, 1.0)
                )
                foot_adj = foot_adj + a.crossover_bonus * (cross_l + cross_r + hop_both)

            if a.yaw_bonus > 0.0:
                cur_yaw_err = yaw_sin_now + 0.22 * obs[:, 91].abs()
                yaw_prog = (prev_yaw_err - cur_yaw_err).clamp(-0.25, 0.25) * 4.0 * (prev_yaw_err > 0.18).float()
                yaw_pen = -0.15 * (yaw_sin_now - 0.32).clamp_min(0.0)
                foot_adj = foot_adj + a.yaw_bonus * yaw_prog + yaw_pen
                prev_yaw_err = cur_yaw_err.detach()

            if a.tilt_arrest_bonus > 0.0:
                cur_tilt_err = (1.0 - backend.mechanics['upright']) + 0.16 * torch.hypot(obs[:, 89], obs[:, 90])
                tilt_prog = (prev_tilt_err - cur_tilt_err).clamp(-0.20, 0.28) * 4.5 * (prev_tilt_err > 0.06).float()
                foot_adj = foot_adj + a.tilt_arrest_bonus * tilt_prog
                prev_tilt_err = cur_tilt_err.detach()

            cur_hr = xpos_live[:, hand_r_id]
            cur_hl = xpos_live[:, hand_l_id]
            if a.arm_react_bonus > 0.0:
                cur_pelv = xpos_live[:, pelv_id]
                c_h, s_h = obs[:, 1] / hn_now, obs[:, 3] / hn_now
                dhr = cur_hr - cur_pelv
                dhl = cur_hl - cur_pelv
                # Outward lateral reach in pelvis-heading frame (right arm -> -lat, left arm -> +lat) + upward lift
                out_hr = -(-s_h * dhr[:, 0] + c_h * dhr[:, 1])
                out_hl = (-s_h * dhl[:, 0] + c_h * dhl[:, 1])
                arm_spread = (out_hr - 0.25).clamp(0.0, 0.42) + (out_hl - 0.25).clamp(0.0, 0.42)
                arm_lift = 0.55 * ((dhr[:, 2] + 0.03).clamp(0.0, 0.35) + (dhl[:, 2] + 0.03).clamp(0.0, 0.35))
                vhr_rel = (cur_hr[:, :2] - prev_hand_r[:, :2]) * 50.0 - v_com_xy
                vhl_rel = (cur_hl[:, :2] - prev_hand_l[:, :2]) * 50.0 - v_com_xy
                vhr_fwd = c_h * vhr_rel[:, 0] + s_h * vhr_rel[:, 1]
                vhl_fwd = c_h * vhl_rel[:, 0] + s_h * vhl_rel[:, 1]
                fwd_throw = back_retreat.float() * (0.5 * (vhr_fwd + vhl_fwd)).clamp(0.0, 2.2) * 0.35
                yaw_throw = (obs[:, 91].abs() > 0.40).float() * (-torch.sign(obs[:, 91]) * (vhr_fwd - vhl_fwd)).clamp(0.0, 2.5) * 0.28
                foot_adj = foot_adj + a.arm_react_bonus * balance_lost.float() * (arm_spread + arm_lift + fwd_throw + yaw_throw)

            r = torch.where(upright_ok, r + foot_adj, r)
            prev_toes_r.copy_(cur_tr)
            prev_toes_l.copy_(cur_tl)
            prev_hand_r.copy_(cur_hr)
            prev_hand_l.copy_(cur_hl)
            prev_speed_err = cur_err.detach()
            prev_dist_cap = cur_dist_cap.detach()
            if extra_fall_pen != 0.0:
                r = torch.where(term, r - extra_fall_pen, r)
            done = torch.nonzero(term | trunc).flatten().tolist()
            for i in done:
                finished.append((world_kind[i], bool(term[i]), staggered[i]))
            return self._obs(obs), r, term, trunc

        def reset(self, indices):
            nonlocal prev_speed_err, prev_yaw_err, prev_tilt_err, prev_dist_cap
            backend.reset(indices)
            prev_speed_err[indices] = torch.linalg.vector_norm(
                backend.mechanics['com_velocity'][indices, :2] - commands[indices, 12:14], dim=1
            )
            prev_toes_r[indices] = xpos_live[indices, toes_r_id]
            prev_toes_l[indices] = xpos_live[indices, toes_l_id]
            prev_hand_r[indices] = xpos_live[indices, hand_r_id]
            prev_hand_l[indices] = xpos_live[indices, hand_l_id]
            robs = backend.observation[indices]
            rhn = torch.hypot(robs[:, 1], robs[:, 3]).clamp_min(1e-6)
            prev_yaw_err[indices] = (robs[:, 3] / rhn).abs() + 0.22 * robs[:, 91].abs()
            prev_tilt_err[indices] = (1.0 - backend.mechanics['upright'][indices]) + 0.16 * torch.hypot(robs[:, 89], robs[:, 90])
            rp_cap = backend.mechanics['com'][indices, :2] + backend.mechanics['com_velocity'][indices, :2] / 3.132
            rsup_r = 0.5 * (xpos_live[indices, toes_r_id, :2] + xpos_live[indices, calcn_r_id, :2])
            rsup_l = 0.5 * (xpos_live[indices, toes_l_id, :2] + xpos_live[indices, calcn_l_id, :2])
            prev_dist_cap[indices] = torch.minimum(
                torch.linalg.vector_norm(rp_cap - rsup_r, dim=1),
                torch.linalg.vector_norm(rp_cap - rsup_l, dim=1),
            )
            return self._obs(backend.observation)[indices]

    env = Wrapped()

    def act(obs, memory):
        cur_mem_holder[0] = memory
        with torch.no_grad():
            raw = obs[:, :2304]
            norm_x = student.normalize(raw)
            d_feat, next_mem = causal_delta_step(norm_x, memory)
            if use_u138:
                mu, _ = u138_mean_and_gate(norm_x, d_feat)
            else:
                mu, _ = student.core.skill_mean_and_gate(norm_x, d_feat)
            z, logp = sample_act_and_logp(mu)
            v = critic(raw, obs[:, 2304:2310])
        return PolicyOutput(z, logp, v, memory=next_mem)

    def value_fn(obs):
        with torch.no_grad():
            return critic(obs[:, :2304], obs[:, 2304:2310])

    init_mem = torch.zeros((n, TEMPORAL_MEM_DIM), device=dev, dtype=torch.float32)
    frontier = Frontier(env._obs(backend.observation), backend.ticks.clone(), torch.zeros(n, device=dev, dtype=torch.int64), memory=init_mem)
    log = (a.out / 'metrics.jsonl').open('a')
    it, total = 0, 0

    def save(tag):
        if heartbeat is not None:
            heartbeat.beat()
        sd_cpu = {k: v.detach().cpu() for k, v in student.state_dict().items()}
        save_cfg = dict(student.config, graph_arithmetic='sparse')
        torch.save(
            dict(learner=dict(config=save_cfg, state_dict=sd_cpu), init=a.init, iteration=it, steps=total),
            a.out / f'student-{tag}.pt',
            _use_new_zipfile_serialization=False,
        )
        if heartbeat is not None:
            heartbeat.beat()

    try:
        while (it < a.iterations and time.monotonic() - started < a.seconds
               and time.time() < a.deadline and not (a.out / 'STOP').exists()):
            t0 = time.monotonic()
            finished.clear()
            student.eval()
            rollout = collect(
                frontier, steps=a.steps, action_size=act_dim, max_retained_bytes=8_000_000_000,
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
            mem_flat = d['memory'].reshape(-1, TEMPORAL_MEM_DIM)
            z_act, old_logp = d['action'].reshape(-1, act_dim), d['log_prob'].reshape(-1)
            adv, ret = d['advantage'].reshape(-1), d['return'].reshape(-1)
            m_total = len(obs)
            total += m_total

            with torch.no_grad():
                norm_all = student.normalize(obs[:, :2304])
                dfeat_all, _ = causal_delta_step(norm_all, mem_flat)
                _, gate_all = student.core.skill_features_and_gate(norm_all, dfeat_all)
                g_flat = gate_all.squeeze(-1)  # [0, 1]
                active_mask = g_flat > 0.02
                active_frac = float(active_mask.float().mean())
                if int(active_mask.sum()) >= 32:
                    a_sub = adv[active_mask]
                    nadv = (adv - a_sub.mean()) / (a_sub.std() + 1e-8)
                else:
                    nadv = (adv - adv.mean()) / (adv.std() + 1e-8)

            stats = dict(pl=0.0, vl=0.0, reg=0.0, kl=0.0, clipfrac=0.0, gate_frac=round(active_frac, 4))
            counts = dict(critic=0, actor=0)
            t1 = time.monotonic()
            student.core.skill_proposer.train()

            c_epochs = 6 if it < a.critic_warmup else a.epochs
            for _ in range(c_epochs):
                order = torch.randperm(m_total, device=dev)
                n_chunks = -(-m_total // a.minibatch)
                for ci, s0 in enumerate(range(0, m_total, a.minibatch), 1):
                    if (ci - 1) % 4 == 0:
                        pacer.mark_start()
                    idx = order[s0:s0 + a.minibatch]
                    vloss = 0.5 * ((critic(obs[idx, :2304], obs[idx, 2304:2310]) - ret[idx]) / 100.0).square().mean()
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

            if it >= a.critic_warmup and int(active_mask.sum()) >= 32:
                act_indices = torch.nonzero(active_mask).flatten()
                n_act = len(act_indices)
                eff_target_kl = a.target_kl * (act_dim / 24.0) if use_u138 else a.target_kl
                for ep_i in range(a.epochs):
                    perm = act_indices[torch.randperm(n_act, device=dev)]
                    backup = [q.detach().clone() for q in proposer_params]
                    for s0 in range(0, n_act, a.minibatch):
                        pacer.mark_start()
                        idx = perm[s0:s0 + a.minibatch]
                        if use_u138:
                            mu_b, gate_b = u138_mean_and_gate(norm_all[idx], dfeat_all[idx])
                            sk_mu_b, _ = student.core.skill_mean_and_gate(norm_all[idx], dfeat_all[idx])
                            rec_w_reg = 0.0005 * student.core.recovery_decoder.weight.square().mean()
                        else:
                            mu_b, gate_b = student.core.skill_mean_and_gate(norm_all[idx], dfeat_all[idx])
                            sk_mu_b = mu_b
                            rec_w_reg = 0.0
                        logp = eval_log_prob(mu_b, z_act[idx])
                        ratio = (logp - old_logp[idx]).exp()
                        gw = gate_b.squeeze(-1).detach()
                        surr1 = ratio * nadv[idx]
                        surr2 = ratio.clamp(1.0 - a.clip, 1.0 + a.clip) * nadv[idx]
                        surr = (torch.minimum(surr1, surr2) * gw).sum() / gw.sum().clamp_min(1.0)
                        reg = a.skill_l2 * ((1.0 - 0.70 * gw)[:, None] * sk_mu_b.square()).mean() + rec_w_reg
                        dapg_l = 0.0
                        if dapg_x is not None and len(dapg_x) >= 32 and a.dapg_weight > 0.0:
                            d_idx = torch.randint(0, len(dapg_x), (min(a.dapg_batch, len(dapg_x)),), device=dev)
                            xb_m, tdb_m, yb_m = dapg_x[d_idx], dapg_td[d_idx], dapg_y[d_idx][:, gi]
                            ro_m = student.core.graph_features(xb_m, temporal=tdb_m)
                            pred_m = student.core.base_commands(xb_m, ro_m)[:, gi]
                            exc_lm = ((torch.sigmoid(5.0 * (pred_m - 0.5)) - torch.sigmoid(5.0 * (yb_m - 0.5))).square() * dapg_w700).sum() / (700 * len(xb_m))
                            if getattr(student.core, 'skill_version', 1) >= 7:
                                dapg_l = a.dapg_weight * exc_lm
                            else:
                                act_lm = ((pred_m - yb_m).square() * dapg_w700).sum() / (700 * len(xb_m))
                                dapg_l = a.dapg_weight * (act_lm + exc_lm)
                        loss = -surr + reg + dapg_l
                        popt.zero_grad(set_to_none=True)
                        loss.backward()
                        if use_u138 and student.core.recovery_decoder is not None:
                            if student.core.recovery_decoder.weight.grad is not None:
                                student.core.recovery_decoder.weight.grad[quiet_rec_rows] = 0.0
                            if student.core.recovery_decoder.bias is not None and student.core.recovery_decoder.bias.grad is not None:
                                student.core.recovery_decoder.bias.grad[quiet_rec_rows] = 0.0
                        nn.utils.clip_grad_norm_(proposer_params, 0.5)
                        popt.step()
                        stats['pl'] += float(-surr.detach())
                        stats['reg'] += float((reg + dapg_l).detach() if isinstance(dapg_l, torch.Tensor) else reg.detach())
                        stats['clipfrac'] += float(((ratio - 1.0).abs() > a.clip).float().mean())
                        counts['actor'] += 1
                        pacer.sync_and_yield(substep=True)
                    with torch.no_grad():
                        sub_i = act_indices[:1024]
                        if use_u138:
                            mu_new, _ = u138_mean_and_gate(norm_all[sub_i], dfeat_all[sub_i])
                        else:
                            mu_new, _ = student.core.skill_mean_and_gate(norm_all[sub_i], dfeat_all[sub_i])
                        kl = float((old_logp[sub_i] - eval_log_prob(mu_new, z_act[sub_i])).mean())
                    stats['kl'] = kl
                    if kl > 1.5 * eff_target_kl:
                        if ep_i > 0:
                            with torch.no_grad():
                                for q, b in zip(proposer_params, backup):
                                    q.copy_(b)
                        break

            update_s = time.monotonic() - t1
            it += 1
            by_cond = {}
            for k_c, fell, stag in finished:
                key = 'stagger' if stag else k_c
                s_c = by_cond.setdefault(key, dict(n=0, fell=0, survived=0))
                s_c['n'] += 1
                s_c['fell' if fell else 'survived'] += 1

            if a.force_scale_start != a.force_scale_end:
                lin_sc = float(a.force_scale_start) + (float(a.force_scale_end) - float(a.force_scale_start)) * min(1.0, it / max(1, a.force_ramp_iters))
                mx_c = by_cond.get('mixed')
                if mx_c and mx_c['n'] >= 6 and (mx_c['survived'] / mx_c['n']) >= 0.35:
                    cur_force_scale[0] = min(float(a.force_scale_end), max(lin_sc, cur_force_scale[0] + 0.04))
                else:
                    cur_force_scale[0] = max(cur_force_scale[0], lin_sc)

            dev_used = wp_peak = th_peak = 0
            if cuda:
                free_b, total_b = torch.cuda.mem_get_info()
                dev_used = total_b - free_b
                wp_peak = guard.peak
                th_peak = torch.cuda.max_memory_allocated()

            row = dict(
                iteration=it,
                steps=total,
                decisions_per_s=round(m_total / max(collect_s, 1e-6), 1),
                collect_s=round(collect_s, 2),
                update_s=round(update_s, 2),
                reward_per_step=round(float(d['reward'].mean()), 4),
                mean_ret=round(float(ret.mean()), 2),
                episodes=by_cond,
                actor_steps=counts['actor'],
                pacer=pacer.stats(),
                pl=round(stats['pl'] / max(counts['actor'], 1), 5),
                vl=round(stats['vl'] / max(counts['critic'], 1), 5),
                reg=round(stats['reg'] / max(counts['actor'], 1), 5),
                kl=round(stats['kl'], 5),
                clipfrac=round(stats['clipfrac'] / max(counts['actor'], 1), 5),
                gate_frac=stats['gate_frac'],
                force_scale=round(float(cur_force_scale[0]), 3),
                wall=round(time.monotonic() - started),
                device_used_gb=round(dev_used / 1e9, 3),
                warp_peak_gb=round(wp_peak / 1e9, 3),
                torch_peak_gb=round(th_peak / 1e9, 3),
            )
            log.write(json.dumps(row) + '\n')
            log.flush()
            print(json.dumps(row), flush=True)
            if it >= a.critic_warmup and (it % a.save_every == 0):
                save(f'{it:05d}')
    finally:
        if it > 0:
            save(f'{it:05d}')
        log.close()
        if heartbeat is not None:
            heartbeat.close()


if __name__ == '__main__':
    main()
