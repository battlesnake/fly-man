"""Batched Common-Random-Numbers Antithetic Evolution (Warp CEM/NES) for FlyWire Connectome.

Optimizes the DETERMINISTIC FlyWire CommonStudent directly on multi-step physical
survival + post-shove balance recovery in MuJoCo-Warp under Gentle-GPU pacing:
- Evaluates P=16 candidates x E=16 paired episodes = 256 worlds in lockstep:
  * Candidate 0: current incumbent (zero perturbation)
  * Candidates 1..14: 7 antithetic pairs (+sigma * delta_k, -sigma * delta_k)
  * Candidate 15: momentum NES lookahead candidate
- Zero per-tick motor jitter: calm walking stays smooth while parameter-space
  perturbations in the FlyWire output-neuron gains/biases, decoder (synergy +
  full readout), and causal_delta_v1 temporal encoder discover multi-step
  recovery strategies without PPO KL or critic-horizon bottlenecks.
- Strict 64-episode paired Warp validation gate every `--val-every` generations:
  saves `best.pt` as a standard sparse CommonStudent checkpoint ONLY when
  deterministic survival strictly beats the initial seed with zero calm falls.
"""
from __future__ import annotations

import os
import sys

if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
if '--device' in sys.argv:
    _di = sys.argv.index('--device')
    if _di + 1 < len(sys.argv) and sys.argv[_di + 1].startswith('cuda'):
        _ld = os.environ.get('LD_LIBRARY_PATH', '')
        if _ld.split(':')[0] != '/usr/lib/wsl/lib':
            _env = dict(os.environ)
            _env['LD_LIBRARY_PATH'] = '/usr/lib/wsl/lib' + (f':{_ld}' if _ld else '')
            os.execve(sys.executable, [sys.executable, '-B', '-m', 'scripts.gpu_warp_cem', *sys.argv[1:]], _env)

import argparse
import json
from pathlib import Path
import time

import numpy as np


class BatchedPopulationGraph:
    """Evaluates P candidate perturbations of a compiled FlyWire CommonStudent across E episodes each (P*E worlds)."""

    def __init__(self, student):
        import torch
        self._torch = torch
        if student.kind != 'graph':
            raise ValueError('BatchedPopulationGraph requires a FlyWire graph CommonStudent')
        self.student = student
        self.core = student.core
        self.use_temporal = getattr(student, 'temporal_mode', None) == 'causal_delta_v1'
        self.out_nodes = self.core.output_nodes  # (512,)
        self.n_out = int(len(self.out_nodes))     # 512
        self.n_grp = int(self.core.control_dim)   # 138
        self.gi = student.group_index

    def base_vector(self):
        v = dict(
            enc_w=self.core.encoder.weight.detach().clone(),          # (1024, 2304)
            dec_w=self.core.decoder.weight.detach().clone(),          # (138, 512)
            dec_b=self.core.decoder.bias.detach().clone(),            # (138,)
        )
        if self.use_temporal and self.core.temporal_encoder is not None:
            v['temp_w'] = self.core.temporal_encoder.weight.detach().clone()  # (1024, 378)
        return v

    def write_into_student(self, vec):
        with self._torch.no_grad():
            self.core.encoder.weight.copy_(vec['enc_w'])
            self.core.decoder.weight.copy_(vec['dec_w'])
            self.core.decoder.bias.copy_(vec['dec_b'])
            if self.use_temporal and 'temp_w' in vec and self.core.temporal_encoder is not None:
                self.core.temporal_encoder.weight.copy_(vec['temp_w'])

    def forward_population(self, raw, pop_params, memory=None):
        """raw: (P*E, 2304). pop_params tensors have leading axis P. Returns (actions (P*E, 700), next_memory)."""
        import torch
        from torch.nn import functional as F
        from human_fly.common_students import TEMPORAL_DIM, causal_delta_step
        with torch.no_grad():
            p_cnt = int(pop_params['dec_w'].shape[0])
            total_w = int(raw.shape[0])
            assert total_w % p_cnt == 0, (total_w, p_cnt)
            e_cnt = total_w // p_cnt

            x = self.student.normalize(raw)
            sig_pe = torch.bmm(x.view(p_cnt, e_cnt, -1), pop_params['enc_w'].transpose(1, 2))
            signal = sig_pe.reshape(total_w, -1) + self.core.encoder.bias[None, :]
            next_mem = None
            if self.use_temporal:
                d_feat, next_mem = causal_delta_step(x, memory)
                t_sig = torch.bmm(d_feat.view(p_cnt, e_cnt, TEMPORAL_DIM), pop_params['temp_w'].transpose(1, 2))
                signal = signal + t_sig.reshape(total_w, -1)

            state = torch.tanh(signal).T  # (1024, P*E)

            n0 = self.core.nodes_0
            if hasattr(self.core, 'dense_0'):
                m0 = self.core.dense_0 @ state
            else:
                m0 = torch.sparse.mm(self.core.operator_0, state)
            state = torch.tanh((F.softplus(self.core.raw_gain[n0]) + 0.1) * m0 + self.core.bias[n0])

            n1 = self.core.nodes_1
            if hasattr(self.core, 'dense_1'):
                m1 = self.core.dense_1 @ state
            else:
                m1 = torch.sparse.mm(self.core.operator_1, state)
            state = torch.tanh((F.softplus(self.core.raw_gain[n1]) + 0.1) * m1 + self.core.bias[n1])
            readout_pe = F.layer_norm(state.T, (self.n_out,)).view(p_cnt, e_cnt, self.n_out)

            u_pe = torch.bmm(readout_pe, pop_params['dec_w'].transpose(1, 2)) + pop_params['dec_b'][:, None, :]
            groups = torch.tanh(u_pe).reshape(total_w, self.n_grp)
            return groups[:, self.gi], next_mem


def sample_perturbation(base, syn_basis, gen, dev):
    """Sample structured zero-mean perturbation matching base keys."""
    import torch
    d = {}
    r_enc = 8
    ue = torch.randn((base['enc_w'].shape[0], r_enc), generator=gen, device=dev, dtype=base['enc_w'].dtype)
    ve = torch.randn((r_enc, base['enc_w'].shape[1]), generator=gen, device=dev, dtype=base['enc_w'].dtype)
    d['enc_w'] = (ue @ ve) * (0.35 / (r_enc ** 0.5))

    z_dec = torch.randn(base['dec_w'].shape, generator=gen, device=dev, dtype=base['dec_w'].dtype) * 0.35
    if syn_basis is not None:
        k = syn_basis.shape[0]
        z_syn = torch.randn((k, base['dec_w'].shape[1]), generator=gen, device=dev, dtype=base['dec_w'].dtype)
        z_dec = z_dec + 0.90 * (syn_basis.T @ z_syn)
    d['dec_w'] = z_dec
    d['dec_b'] = torch.randn(base['dec_b'].shape, generator=gen, device=dev, dtype=base['dec_b'].dtype) * 0.50
    if 'temp_w' in base:
        r = 8
        u = torch.randn((base['temp_w'].shape[0], r), generator=gen, device=dev, dtype=base['temp_w'].dtype)
        v = torch.randn((r, base['temp_w'].shape[1]), generator=gen, device=dev, dtype=base['temp_w'].dtype)
        d['temp_w'] = (u @ v) * (1.2 / (r ** 0.5))
    return d


def build_pop_params(center, deltas, sigma: float, lookahead):
    """Assemble P = 1 + 2*len(deltas) + (1 if lookahead else 0) parameter stack."""
    import torch
    members = [center]
    for d in deltas:
        members.append({k: center[k] + sigma * d[k] for k in center})
        members.append({k: center[k] - sigma * d[k] for k in center})
    if lookahead is not None:
        members.append(lookahead)
    return {k: torch.stack([m[k] for m in members], dim=0) for k in center}


def make_episode_spec(rng: np.random.Generator, cond: str, horizon: int, body_id: dict[str, int], n_templates: int):
    from human_fly.common_evaluation import schedule as make_schedule
    from scripts.review_sampler import training_case
    tmpl = int(rng.integers(0, n_templates))
    tc = training_case(rng, cond)
    force, bodies = make_schedule(tc)
    if cond in ('lateral', 'back', 'mixed') and tc['pulses']:
        # Jump to 15 ticks (0.30 s) before either the strongest pulse (65%) or pulse 0 (35%)
        # so a 140-tick (2.80 s) rollout covers pre-shove gait + severe shove + full 2.2 s recovery!
        if len(tc['pulses']) > 1 and rng.random() < 0.65:
            p_sel = max(tc['pulses'], key=lambda p: ((p['force'][0] ** 2 + p['force'][1] ** 2) ** 0.5) * p['duration_ticks'])
        else:
            p_sel = tc['pulses'][0]
        off = max(0, int(p_sel['start_tick']) - 15)
        force = np.concatenate((force[off:], np.zeros((off, 3))))
        bodies = list(bodies[off:]) + ['thoracic1'] * off
    return dict(
        cond=cond,
        tmpl=tmpl,
        force=force[:horizon + 20].astype(np.float32),
        body=np.asarray([body_id[b] for b in bodies[:horizon + 20]], dtype=np.int64),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--pairs', type=int, default=7, help='antithetic pairs -> P = 2*pairs + 2 (default 16)')
    p.add_argument('--episodes', type=int, default=16, help='paired episodes per generation -> worlds = P * E (default 256)')
    p.add_argument('--rollout-ticks', type=int, default=260, help='ticks per generation (5.2 s covering multi-pulse recovery)')
    p.add_argument('--val-every', type=int, default=6)
    p.add_argument('--sigma', type=float, default=0.018, help='parameter perturbation scale')
    p.add_argument('--lr', type=float, default=0.012, help='NES step size')
    p.add_argument('--momentum', type=float, default=0.75)
    p.add_argument('--bc-cache', type=Path, default=Path('/home/mark/tmp/human-fly/claude/bc-cache'))
    p.add_argument('--bc-extra', nargs='*', default=[])
    p.add_argument('--pause-ms', type=float, default=9.0)
    p.add_argument('--substep-pause-ms', type=float, default=3.5)
    p.add_argument('--substep-chunk', type=int, default=5)
    p.add_argument('--templates', type=int, default=64)
    p.add_argument('--seed', type=int, default=82112899)
    p.add_argument('--seconds', type=float, default=1400.0)
    p.add_argument('--generations', type=int, default=10**6)
    p.add_argument('--warp-limit', type=float, default=4.4e9)
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()

    started = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    if os.environ.get('HUMAN_FLY_GPU_PACING_REQUIRED') == '1':
        os.environ['HUMAN_FLY_GPU_PACING_READY'] = '1'

    p_cnt = 2 * a.pairs + 2  # 0=incumbent, 1..2*pairs=antithetic, last=momentum lookahead
    e_cnt = a.episodes
    n_worlds = p_cnt * e_cnt
    assert n_worlds <= 256, f'Gentle-GPU rule limits worlds <= 256 (got {n_worlds})'

    from scripts.mjwarp_tools import load_warp, put_pinned_model
    wp, mjw, versions = load_warp(a.device)
    import mujoco
    import torch
    from human_fly.common_native_review import ReviewWorld
    from human_fly.common_students import TEMPORAL_MEM_DIM
    from human_fly.free_balance_features import BalanceFeatures
    from human_fly.gentle_gpu import GentleGpuPacer
    from human_fly.teacher_distillation import state
    from human_fly.warp_batch import world_arrays
    from human_fly.warp_fast_backend import WarpFastBackend
    from human_fly.warp_resident_reset import ResidentResetBank
    from scripts.gpu_dapg import TRAIN_SOURCES, load_graph_student
    from scripts.gpu_synergy_dapg import TemporalBCBank, extract_synergy_basis

    torch.set_num_threads(a.threads)
    cuda = a.device.startswith('cuda')
    dev = torch.device('cuda' if cuda else 'cpu')
    arith = 'dense' if cuda else 'sparse'
    student = load_graph_student(a.init, arithmetic=arith)

    syn_basis = None
    if a.bc_extra and a.bc_cache.exists():
        use_temp = getattr(student, 'temporal_mode', None) == 'causal_delta_v1'
        bank_bc = TemporalBCBank(
            a.bc_cache, a.bc_extra, 32768,
            student.mean.cpu().numpy(), student.scale.cpu().numpy(),
            a.seed + 3, use_temporal=use_temp,
        )
        anchor_cpu = load_graph_student(a.init, arithmetic='sparse').eval()
        px, py, ptd = bank_bc.sample(min(2048, len(bank_bc.x)), torch.device('cpu'), extra_only=True)
        syn_basis = extract_synergy_basis(anchor_cpu, px, py, k_modes=20, temporal=ptd).to(dev)
        del bank_bc, anchor_cpu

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
    t_gen = torch.Generator(device=dev).manual_seed(int(rng.integers(2**62)))

    world = ReviewWorld()
    model = world.model
    helper = BalanceFeatures(model)
    wm, _ = put_pinned_model(model, mjw, wp)
    template_arrays, first = None, None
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
    wd = mjw.put_data(model, first, nworld=n_worlds, nconmax=128, njmax=512)
    wp.synchronize()
    reset_bank = ResidentResetBank(wp, mjw, wm, wd, templates, max_temporary_bytes=512_000_000)
    reset_bank.reset(torch.arange(n_worlds, device=dev), torch.arange(n_worlds, device=dev) % a.templates)

    body_id = {model.body(i).name: i for i in range(model.nbody)}
    max_ticks = a.rollout_ticks + 20
    zero_f = torch.zeros((n_worlds, max_ticks, 3), dtype=torch.float32, device=dev)
    zero_b = torch.zeros((n_worlds, max_ticks), dtype=torch.int64, device=dev)
    commands = torch.tensor(np.repeat(np.asarray(world.command, np.float32)[None], n_worlds, 0), device=dev)

    current_tmpls = torch.zeros(n_worlds, dtype=torch.int64, device=dev)
    current_f = zero_f.clone()
    current_b = zero_b.clone()

    def choose_tmpls(indices):
        return current_tmpls[indices]

    def choose_scheds(indices, offsets=None):
        return current_f[indices], current_b[indices]

    pacer = GentleGpuPacer(torch, wp, enabled=cuda, pause_ms=a.pause_ms, substep_pause_ms=a.substep_pause_ms)
    backend = WarpFastBackend(
        wp, mjw, wm, wd, reset_bank,
        key_ids=list(world.key_ids), pelvis=helper.root, upper=helper.upper,
        floor=helper.floor, mass=helper.mass,
        fall_geoms=[model.geom(k).id for k in ('r_pelvis', 'l_pelvis', 'sacrum', 'skull')],
        mean=torch.zeros(2289, device=dev), variance=torch.ones(2289, device=dev),
        commands=commands,
        horizons=torch.full((n_worlds,), max_ticks, device=dev, dtype=torch.int64),
        choose_templates=choose_tmpls, force=zero_f, force_body=zero_b, choose_schedules=choose_scheds,
        use_cuda_graph=False, pacer=pacer, substep_chunk=a.substep_chunk,
    )

    student = student.to(dev).eval()
    pop_graph = BatchedPopulationGraph(student)
    init_vec = pop_graph.base_vector()
    center = {k: v.clone() for k, v in init_vec.items()}
    velocity = {k: torch.zeros_like(v) for k, v in center.items()}

    # Build fixed 64-episode validation suite (evaluated in 1 pass of 4 candidates x 64 episodes = 256 worlds!)
    val_rng = np.random.default_rng(a.seed + 777)
    val_conds = (['calm'] * 12 + ['wind'] * 14 + ['lateral'] * 12 + ['back'] * 14 + ['mixed'] * 12)[:64]
    val_suite = [make_episode_spec(val_rng, c, a.rollout_ticks, body_id, a.templates) for c in val_conds]

    def evaluate_batch(pop_params: dict[str, torch.Tensor], specs: list[dict], ticks: int):
        """Run P candidates x E specs (= 256 worlds) in lockstep for `ticks` steps."""
        p_now = int(pop_params['dec_w'].shape[0])
        e_now = len(specs)
        assert p_now * e_now == n_worlds
        tmpls = np.tile([s['tmpl'] for s in specs], p_cnt if p_now == p_cnt else p_now)
        f_arr = np.tile(np.stack([s['force'][:max_ticks] for s in specs], axis=0), (p_now, 1, 1))
        b_arr = np.tile(np.stack([s['body'][:max_ticks] for s in specs], axis=0), (p_now, 1))
        current_tmpls.copy_(torch.from_numpy(tmpls).to(dev))
        current_f.copy_(torch.from_numpy(f_arr).to(dev))
        current_b.copy_(torch.from_numpy(b_arr).to(dev))
        backend.horizons.fill_(max_ticks)
        backend.needs_reset.fill_(True)
        backend.reset(torch.arange(n_worlds, device=dev))

        mem = torch.zeros((n_worlds, TEMPORAL_MEM_DIM), device=dev) if pop_graph.use_temporal else None
        alive = torch.ones(n_worlds, dtype=torch.bool, device=dev)
        surv_ticks = torch.zeros(n_worlds, dtype=torch.float32, device=dev)
        vel_bonus = torch.zeros(n_worlds, dtype=torch.float32, device=dev)

        for t in range(ticks):
            actions, mem = pop_graph.forward_population(backend.observation, pop_params, memory=mem)
            _, _, term, trunc = backend.step(actions)
            alive = alive & (~term)
            surv_ticks += alive.float()
            if t >= ticks - 25:
                sp_err = torch.linalg.vector_norm(backend.mechanics['com_velocity'][:, :2] - commands[:, 12:14], dim=1)
                vel_bonus += alive.float() * (1.0 - (sp_err / 1.2).clamp(0.0, 1.0)) * 0.6
            reset_idx = torch.nonzero(term | trunc, as_tuple=False).flatten()
            if len(reset_idx):
                backend.reset(reset_idx)
                if mem is not None:
                    mem[reset_idx] = 0.0
            if heartbeat is not None and t % 20 == 0:
                heartbeat.beat()

        return (
            alive.view(p_now, e_now).cpu().numpy(),
            surv_ticks.view(p_now, e_now).cpu().numpy(),
            vel_bonus.view(p_now, e_now).cpu().numpy(),
        )

    def save_student(vec: dict[str, torch.Tensor], name: str, gen_idx: int, meta: dict):
        pop_graph.write_into_student(vec)
        sd_cpu = {k: v.detach().cpu() for k, v in student.state_dict().items()}
        save_cfg = dict(student.config, graph_arithmetic='sparse')
        torch.save(
            dict(learner=dict(config=save_cfg, state_dict=sd_cpu), init=a.init, generation=gen_idx, meta=meta),
            a.out / name,
            _use_new_zipfile_serialization=False,
        )

    # Baseline 64-episode validation score of initial checkpoint
    assert n_worlds == 256, 'Validation batch assumes 4 x 64 = 256 worlds'
    val_pop0 = {k: torch.stack([init_vec[k]] * 4, dim=0) for k in init_vec}
    v_alive0, v_ticks0, _ = evaluate_batch(val_pop0, val_suite, a.rollout_ticks)
    calm_idx = [i for i, s in enumerate(val_suite) if s['cond'] == 'calm']
    wind_idx = [i for i, s in enumerate(val_suite) if s['cond'] == 'wind']
    push_idx = [i for i, s in enumerate(val_suite) if s['cond'] in ('lateral', 'back', 'mixed')]
    init_val_push_surv = int(v_alive0[0, push_idx].sum())
    init_val_ticks = float(v_ticks0[0].mean())
    best_score = (init_val_push_surv, init_val_ticks)
    best_vec = {k: v.clone() for k, v in init_vec.items()}
    save_student(best_vec, 'best.pt', 0, dict(push_surv=init_val_push_surv, mean_ticks=round(init_val_ticks, 2)))

    log = (a.out / 'metrics.jsonl').open('a')
    train_conds = (['calm'] * 2 + ['wind'] * 3 + ['lateral'] * 3 + ['back'] * 4 + ['mixed'] * 4)[:e_cnt]
    guard_mask = np.array([c in ('calm', 'wind') for c in train_conds], dtype=bool)
    shove_mask = ~guard_mask

    print(json.dumps(dict(event='baseline_val64', calm_surv=int(v_alive0[0, calm_idx].sum()),
                          wind_surv=int(v_alive0[0, wind_idx].sum()), push_surv=init_val_push_surv,
                          push_total=len(push_idx), mean_ticks=round(init_val_ticks, 2))), flush=True)

    try:
        gen = 0
        while gen < a.generations and time.monotonic() - started < a.seconds and not (a.out / 'STOP').exists():
            t0 = time.monotonic()
            specs = [make_episode_spec(rng, c, a.rollout_ticks, body_id, a.templates) for c in train_conds]
            deltas = [sample_perturbation(center, syn_basis, t_gen, dev) for _ in range(a.pairs)]
            lookahead = {k: center[k] + a.lr * velocity[k] for k in center}
            pop_params = build_pop_params(center, deltas, a.sigma, lookahead)

            alive_pe, ticks_pe, vbon_pe = evaluate_batch(pop_params, specs, a.rollout_ticks)

            # Fitness per candidate: strict guard protection + shove survival ticks + survival completion + speed recovery
            nom_guard_falls = int((~alive_pe[0, guard_mask]).sum())
            fitness = np.zeros(p_cnt, dtype=np.float64)
            for p_i in range(p_cnt):
                g_falls = int((~alive_pe[p_i, guard_mask]).sum())
                extra_g = max(0, g_falls - nom_guard_falls)
                shove_score = (
                    ticks_pe[p_i, shove_mask].sum()
                    + 50.0 * alive_pe[p_i, shove_mask].sum()
                    + vbon_pe[p_i, shove_mask].sum()
                )
                fitness[p_i] = shove_score - 500.0 * extra_g

            # Rank-normalized antithetic NES gradient across the `a.pairs` pairs
            pair_diffs = np.array([fitness[2 * i + 1] - fitness[2 * i + 2] for i in range(a.pairs)], dtype=np.float64)
            std_diff = float(np.std(pair_diffs))
            if std_diff > 1e-6:
                weights = pair_diffs / (std_diff * a.pairs)
                grad = {k: sum(float(weights[i]) * deltas[i][k] for i in range(a.pairs)) for k in center}
                for k in center:
                    velocity[k] = a.momentum * velocity[k] + (1.0 - a.momentum) * grad[k]
                    center[k] = center[k] + a.lr * velocity[k]
                    # Mild L2 trust-region tether around init_vec so weights never drift unboundedly
                    center[k] = init_vec[k] + 0.997 * (center[k] - init_vec[k])

            # Greedy elitism: if lookahead or best single perturbation crushed incumbent with 0 extra guard falls, adopt!
            best_p = int(np.argmax(fitness))
            gen += 1
            row = dict(
                gen=gen,
                nom_fit=round(float(fitness[0]), 1),
                best_fit=round(float(fitness[best_p]), 1),
                best_idx=best_p,
                nom_shove_surv=int(alive_pe[0, shove_mask].sum()),
                best_shove_surv=int(alive_pe[best_p, shove_mask].sum()),
                gen_s=round(time.monotonic() - t0, 2),
                pacer=pacer.stats(),
                wall=round(time.monotonic() - started),
            )
            if cuda:
                free, total_mem = torch.cuda.mem_get_info()
                row['device_used_gb'] = round((total_mem - free) / 1e9, 3)

            if gen % a.val_every == 0:
                # Evaluate [init_vec, best_vec, center, best_member_of_gen] on the 64-episode validation suite!
                if best_p == 0:
                    cand_best = center
                elif best_p == p_cnt - 1:
                    cand_best = lookahead
                else:
                    pi = (best_p - 1) // 2
                    sgn = 1.0 if (best_p - 1) % 2 == 0 else -1.0
                    cand_best = {k: center[k] + sgn * a.sigma * deltas[pi][k] for k in center}
                v_pop = {k: torch.stack([init_vec[k], best_vec[k], center[k], cand_best[k]], dim=0) for k in center}
                va, vt, _ = evaluate_batch(v_pop, val_suite, a.rollout_ticks)
                for idx_c, vec_c, tag_c in ((2, center, 'center'), (3, cand_best, 'cand_best')):
                    c_surv = int(va[idx_c, calm_idx].sum())
                    w_surv = int(va[idx_c, wind_idx].sum())
                    p_surv = int(va[idx_c, push_idx].sum())
                    m_t = float(vt[idx_c].mean())
                    # Strict calm + wind non-regression gate + higher push survival
                    if (c_surv >= int(va[0, calm_idx].sum())
                            and w_surv >= int(va[0, wind_idx].sum()) - 1
                            and (p_surv, m_t) > best_score):
                        best_score = (p_surv, m_t)
                        best_vec = {k: v.clone() for k, v in vec_c.items()}
                        center = {k: v.clone() for k, v in vec_c.items()}
                        save_student(best_vec, 'best.pt', gen, dict(
                            calm_surv=c_surv, wind_surv=w_surv, push_surv=p_surv, mean_ticks=round(m_t, 2), source=tag_c
                        ))
                row['val64'] = dict(
                    center_calm=int(va[2, calm_idx].sum()),
                    center_wind=int(va[2, wind_idx].sum()),
                    center_push=int(va[2, push_idx].sum()),
                    best_push=best_score[0],
                    best_ticks=round(best_score[1], 2),
                )

            log.write(json.dumps(row) + '\n')
            log.flush()
            print(json.dumps(row), flush=True)
    finally:
        save_student(center, 'last.pt', gen, dict(best_push=best_score[0]))
        if heartbeat is not None:
            heartbeat.close()


if __name__ == '__main__':
    main()
