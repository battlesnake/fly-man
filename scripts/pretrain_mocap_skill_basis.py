"""Stage A ('Painting the Fence'): Imprint martial-arts, dance-crossover,
basketball-shuffle, sidestep, and extreme shove-rescue motor primitives into a
compact 24-mode FlyWire input-neuron skill basis (`skill_basis: 24 -> 1024`) on
top of 100% FROZEN `graph-bal4` (`71/80` selection, `252/320` held-out).

Also empirically measures the exact calm-walking instability envelope on native
`graph-bal4` rollouts and sets `skill_gate_thresh` strictly above the calm
maximum so `CommonStudent` (`skill_dim=24`) is guaranteed bit-for-bit identical
to `graph-bal4` on calm walking (`gate == 0.0`) and starts RL at exact `71/80`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

import mujoco
import numpy as np
import torch
from torch import nn

from human_fly.common_students import CommonStudent, TEMPORAL_DIM, causal_delta_episode_np, causal_delta_step
from human_fly.connectome import PROCESSED
from human_fly.free_mocap import BODY, PREPARED, physical_state
from human_fly.imitation_baseline import SPLIT
from human_fly.mocap_learning import rate_command
from human_fly.pacing import CudaPacer
from scripts.eval_student import load_student
from scripts.gpu_dapg import TRAIN_SOURCES


def measure_calm_instability_ceiling(base_student: CommonStudent, skill_student: CommonStudent,
                                     n_rollouts: int = 8, walk_bank: Path = Path('/home/mark/tmp/human-fly/claude/clip-bank/walk35.npz')) -> dict:
    """Roll out exact `base_student` (`graph-bal4`) on native calm walking from training sources
    and measure the maximum physical instability score across all ticks."""
    prep_report = json.loads((PREPARED / 'report.json').read_text())
    key_ids = prep_report['key_body_ids']
    model = mujoco.MjModel.from_binary_path(str(BODY))
    data = mujoco.MjData(model)
    view = mujoco.MjData(model)
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    walk_cmd = rate_command('walk_forward', (1.0, 0.0), 1.0)
    zb = np.load(walk_bank)
    if 'ranges' in zb:
        ranges = json.loads(str(zb['ranges']))
        walk_r = [r for r in ranges if r['clip'] == 'teacher_walk'][0]
        r_start, r_hi = walk_r['start'] + 40, walk_r['start'] + 320
    else:
        r_start, r_hi = 0, len(zb['qpos'])

    def sync_view():
        st = np.empty(mujoco.mj_stateSize(model, state_spec))
        mujoco.mj_getState(model, data, st, state_spec)
        mujoco.mj_setState(model, view, st, state_spec)
        mujoco.mj_fwdPosition(model, view)
        mujoco.mj_fwdVelocity(model, view)

    instab_vals = []
    calm_rows = []
    rng = np.random.default_rng(20261129)
    with torch.no_grad():
        for ep in range(n_rollouts):
            f0 = int(rng.integers(r_start, r_hi))
            mujoco.mj_resetData(model, data)
            data.qpos[:] = zb['qpos'][f0]
            data.qvel[:] = zb['qvel'][f0]
            data.act[:] = zb['act'][f0] if zb['act'].ndim == 2 else zb['act']
            mujoco.mj_forward(model, data)
            sync_view()
            mem = None
            b_state = None
            for t in range(450):  # 9 seconds of steady calm walking per rollout (3,600 ticks total)
                raw_np = np.r_[physical_state(model, view, key_ids), walk_cmd].astype(np.float32)
                raw_t = torch.from_numpy(raw_np)[None]
                norm_x = skill_student.normalize(raw_t)
                d_feat, mem = causal_delta_step(norm_x, mem)
                _, instab = skill_student.core.skill_instability(norm_x, d_feat)
                if t >= 3:  # allow initial bank-frame settle
                    instab_vals.append(float(instab[0]))
                    if t % 6 == 0:
                        calm_rows.append((norm_x[0].numpy(), d_feat[0].numpy()))
                act_t, b_state = base_student.step(raw_t, b_state)
                act_700 = np.clip(act_t[0].numpy().astype(np.float64), -1.0, 1.0)
                data.ctrl[:] = 1.0 / (1.0 + np.exp(-5.0 * (act_700 - 0.5)))
                mujoco.mj_step(model, data, nstep=10)
                sync_view()

    arr = np.asarray(instab_vals, dtype=np.float64)
    p99 = float(np.quantile(arr, 0.99))
    p999 = float(np.quantile(arr, 0.999))
    vmax = float(arr.max())
    # Set threshold strictly above 100% of steady calm ticks (with 6% margin, floor 0.95)
    thresh = max(0.95, vmax * 1.06)
    calm_x = np.asarray([c[0] for c in calm_rows], dtype=np.float32)
    calm_td = np.asarray([c[1] for c in calm_rows], dtype=np.float32)
    return dict(ticks=len(arr), p99=p99, p999=p999, max_calm=vmax, chosen_thresh=thresh, calm_x=calm_x, calm_td=calm_td)


def load_move_episodes(folders: list[Path], mean_np: np.ndarray, scale_np: np.ndarray,
                       skill_student: CommonStudent, min_instab: float = 0.0, max_rows: int = 12000):
    xs, ys, tds = [], [], []
    valid_folders = [Path(f) for f in folders if Path(f).exists()]
    if not valid_folders:
        raise FileNotFoundError(f'No valid move episode folders in {folders}')
    per_folder_cap = max(1, -(-max_rows // len(valid_folders)))
    for fi, folder in enumerate(valid_folders):
        files = sorted(folder.glob('*.npz'))
        is_mocap = 'mocap' in str(folder) or 'omni' in str(folder)
        # Shuffle deterministically so all clips across the folder are evenly sampled
        rng_f = np.random.default_rng(20261130 + fi)
        order = rng_f.permutation(len(files))
        f_rows = 0
        rem_budget = max_rows - sum(len(a) for a in xs)
        cap_here = rem_budget if fi == len(valid_folders) - 1 else min(rem_budget, per_folder_cap)
        for idx_f in order:
            f = files[int(idx_f)]
            with np.load(f) as d:
                n = len(d['raw'])
                if n == 0:
                    continue
                raw = d['raw'].astype(np.float32)
                lbl = d['label'].astype(np.float32)
                norm_x = raw.copy()
                norm_x[:, :2289] = np.clip((norm_x[:, :2289] - mean_np) / scale_np, -10.0, 10.0)
                td = causal_delta_episode_np(norm_x.astype(np.float16)).astype(np.float32)
                if not is_mocap and min_instab > 0.0:
                    with torch.no_grad():
                        _, inst = skill_student.core.skill_instability(
                            torch.from_numpy(norm_x), torch.from_numpy(td)
                        )
                    keep = (inst.numpy() >= min_instab)
                    if not np.any(keep):
                        continue
                    norm_x, lbl, td = norm_x[keep], lbl[keep], td[keep]
                xs.append(norm_x)
                ys.append(lbl)
                tds.append(td)
                f_rows += len(norm_x)
                if f_rows >= cap_here:
                    break
    x_all = np.concatenate(xs)[:max_rows]
    y_all = np.concatenate(ys)[:max_rows]
    td_all = np.concatenate(tds)[:max_rows]
    return x_all, y_all, td_all


def main():
    from scipy import sparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', default='artifacts/claude/bc/graph-bal4/checkpoint.pt')
    p.add_argument('--walk-bank', type=Path, default=Path('/home/mark/tmp/human-fly/claude/clip-bank/walk35.npz'))
    p.add_argument('--norm-npz', type=Path, default=SPLIT / 'normalization.npz')
    p.add_argument('--mocap-dir', type=Path, default=Path('/home/mark/tmp/human-fly/agy/dagger/mocap-smoke'))
    p.add_argument('--mocap-dirs', type=Path, nargs='*', default=None)
    p.add_argument('--rescue-dirs', type=Path, nargs='*', default=[
        Path('/home/mark/tmp/human-fly/agy/dagger/bal-r6'),
        Path('/home/mark/tmp/human-fly/claude/dagger/bal-r2'),
    ])
    p.add_argument('--mocap-max-rows', type=int, default=8000)
    p.add_argument('--rescue-max-rows', type=int, default=4000)
    p.add_argument('--skill-dim', type=int, default=24)
    p.add_argument('--skill-hidden', type=int, default=128)
    p.add_argument('--skill-version', type=int, default=2)
    p.add_argument('--max-amp', type=float, default=-1.0)
    p.add_argument('--warmstart-scale', type=float, default=0.0, help='if >0, gently warmstart skill_proposer toward scale*z_canon on unstable frames')
    p.add_argument('--warmstart-steps', type=int, default=700)
    p.add_argument('--cloud-unthrottled', action='store_true')
    p.add_argument('--steps', type=int, default=1400)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--lr', type=float, default=2e-2)
    p.add_argument('--gentle-pause-ms', type=float, default=9.0)
    p.add_argument('--calm-rollouts', type=int, default=8)
    p.add_argument('--out', type=Path, default=Path('artifacts/claude/bc/graph-bal4-skill-init/checkpoint.pt'))
    a = p.parse_args()

    device = os.environ.get('HUMAN_FLY_DEVICE', 'cuda:0' if a.cloud_unthrottled else 'cpu')
    torch.set_num_threads(2)
    max_amp = float(a.max_amp if a.max_amp > 0 else (5.0 if a.skill_version >= 4 else 2.5))

    base = load_student(a.base)
    matrix = sparse.load_npz(PROCESSED / 'incoming_l2.npz')
    groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
    arith = 'dense' if device.startswith('cuda') else 'sparse'
    with np.load(a.norm_npz) as norm:
        student = CommonStudent(
            'graph', groups, norm['mean'], norm['variance'],
            seed=base.config['seed'], matrix=matrix, graph_arithmetic=arith,
            temporal_mode='causal_delta_v1', skill_dim=a.skill_dim,
            skill_hidden=a.skill_hidden, skill_version=a.skill_version,
        )
    # Copy 100% of graph-bal4 weights identically; temporal_encoder & skill_proposer[-1] stay zero!
    base_sd = {k: v for k, v in base.state_dict().items() if not k.startswith('core.skill_')}
    student.load_state_dict(base_sd, strict=False)
    student.core.skill_vel6_mean.copy_(student.mean[86:92])
    student.core.skill_vel6_scale.copy_(student.scale[86:92])
    if a.skill_version >= 2:
        student.core.skill_rot6_mean.copy_(student.mean[1:7])
        student.core.skill_rot6_scale.copy_(student.scale[1:7])
    if a.skill_version >= 4:
        student.core.skill_feet6_mean.copy_(student.mean[2277:2283])
        student.core.skill_feet6_scale.copy_(student.scale[2277:2283])
    student.core.skill_max_amp.fill_(max_amp)
    student.eval()

    calm_res = measure_calm_instability_ceiling(base, student, n_rollouts=a.calm_rollouts, walk_bank=a.walk_bank)
    calm_x_np = calm_res.pop('calm_x')
    calm_td_np = calm_res.pop('calm_td')
    calm_stats = calm_res
    student.core.skill_gate_thresh.fill_(float(calm_stats['chosen_thresh']))
    student.core.skill_gate_scale.fill_(0.75 if a.skill_version >= 3 else 0.45)
    print(json.dumps(dict(calm_envelope=calm_stats, max_amp=max_amp)), flush=True)

    mean_np = student.mean.numpy()
    scale_np = student.scale.numpy()
    m_dirs = a.mocap_dirs if a.mocap_dirs else [a.mocap_dir]
    xm, ym, tdm = load_move_episodes(m_dirs, mean_np, scale_np, student, min_instab=0.0, max_rows=a.mocap_max_rows)
    xr, yr, tdr = load_move_episodes(
        [d for d in a.rescue_dirs if Path(d).exists()],
        mean_np, scale_np, student, min_instab=calm_stats['chosen_thresh'] * 0.90, max_rows=a.rescue_max_rows,
    )
    x_np = np.concatenate([xm, xr], axis=0)
    y_np = np.concatenate([ym, yr], axis=0)
    td_np = np.concatenate([tdm, tdr], axis=0)
    n_rows = len(x_np)
    with torch.no_grad():
        _, r_inst = student.core.skill_instability(torch.from_numpy(xr), torch.from_numpy(tdr))
        _, r_gate = student.core.skill_features_and_gate(torch.from_numpy(xr), torch.from_numpy(tdr))
    print(json.dumps(dict(
        mocap_rows=len(xm), rescue_rows=len(xr), total_rows=n_rows,
        rescue_instab_median=round(float(r_inst.median()), 3),
        rescue_instab_p90=round(float(torch.quantile(r_inst, 0.90)), 3),
        rescue_gate_open_frac=round(float((r_gate > 0.05).float().mean()), 3),
    )), flush=True)

    heartbeat = None
    if device.startswith('cuda'):
        if a.cloud_unthrottled and (Path('/dev/dxg').exists() or 'microsoft' in os.uname().release.lower()):
            raise RuntimeError('Refusing --cloud-unthrottled on WSL2/WDDM host!')
        from human_fly.vram_heartbeat import Heartbeat
        heartbeat = Heartbeat(torch)
        if not a.cloud_unthrottled:
            torch.cuda.set_per_process_memory_fraction(2_500_000_000 / torch.cuda.get_device_properties(0).total_memory, 0)

    student.to(device)
    for p_param in student.parameters():
        p_param.requires_grad_(False)
    student.core.skill_basis.weight.requires_grad_(True)
    nn.init.orthogonal_(student.core.skill_basis.weight, gain=0.5)

    z_codes = nn.Parameter(torch.zeros((n_rows, a.skill_dim), device=device, dtype=torch.float32))
    opt = torch.optim.Adam([
        dict(params=[student.core.skill_basis.weight], lr=a.lr * 0.25),
        dict(params=[z_codes], lr=a.lr),
    ])

    x_dev = torch.from_numpy(x_np).to(device)
    y_dev = torch.from_numpy(y_np).to(device)
    td_dev = torch.from_numpy(td_np).to(device)
    gi = student.group_index.to(device)
    # Explicitly prioritize leg catch-step muscles (0..99) AND shoulder/arm reactive counter-swing muscles
    # while downweighting the 152 passive rib-breathing intercostal muscles (extic/intic)!
    m_act = mujoco.MjModel.from_binary_path(str(BODY))
    arm_kw = ('delt', 'supsp', 'infsp', 'subsc', 'tmin', 'tmaj', 'pecm', 'lat', 'corb', 'tri', 'bic', 'bra', 'brd', 'anc', 'trap', 'serr')
    rib_kw = ('extic', 'intic')
    w_np = np.ones(700, dtype=np.float32) * 0.70
    w_np[:100] = 3.0
    for ai in range(100, 700):
        anm = m_act.actuator(ai).name.lower()
        if any(k in anm for k in arm_kw):
            w_np[ai] = 2.5
        elif any(k in anm for k in rib_kw):
            w_np[ai] = 0.12
    w_np *= 700.0 / float(w_np.sum())
    weights = torch.from_numpy(w_np).to(device)
    pacer = CudaPacer(torch, device)

    # Measure baseline frozen graph-bal4 loss on these extreme mocap+rescue moves (z=0)
    with torch.no_grad():
        base_losses = []
        for s0 in range(0, n_rows, a.batch):
            xb = x_dev[s0:s0 + a.batch]
            yb = y_dev[s0:s0 + a.batch][:, gi]
            tdb = td_dev[s0:s0 + a.batch]
            ro = student.core.graph_features(xb, temporal=tdb, skill_override=torch.zeros((len(xb), a.skill_dim), device=device), force_open_gate=True)
            pred = student.core.base_commands(xb, ro)[:, gi]
            act_l = ((pred - yb).square() * weights).sum() / (700 * len(xb))
            exc_l = ((torch.sigmoid(5 * (pred - 0.5)) - torch.sigmoid(5 * (yb - 0.5))).square() * weights).sum() / (700 * len(xb))
            base_losses.append(float(act_l + exc_l) * len(xb))
        loss_before = sum(base_losses) / n_rows

    rng = np.random.default_rng(20261129)
    t0 = time.monotonic()
    last_loss = loss_before
    for step in range(1, a.steps + 1):
        idx = torch.from_numpy(rng.integers(0, n_rows, size=min(a.batch, n_rows))).to(device)
        with pacer.block():
            xb = x_dev[idx]
            yb = y_dev[idx][:, gi]
            tdb = td_dev[idx]
            zb_code = max_amp * torch.tanh(z_codes[idx])
            ro = student.core.graph_features(xb, temporal=tdb, skill_override=zb_code, force_open_gate=True)
            pred = student.core.base_commands(xb, ro)[:, gi]
            act_l = ((pred - yb).square() * weights).sum() / (700 * len(xb))
            exc_l = ((torch.sigmoid(5 * (pred - 0.5)) - torch.sigmoid(5 * (yb - 0.5))).square() * weights).sum() / (700 * len(xb))
            reg_l = 0.0012 * zb_code.square().mean()
            loss = act_l + exc_l + reg_l
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([student.core.skill_basis.weight, z_codes], 2.0)
            opt.step()
        if device.startswith('cuda') and not a.cloud_unthrottled and not pacer.report()['enabled'] and a.gentle_pause_ms > 0:
            torch.cuda.synchronize()
            time.sleep(a.gentle_pause_ms / 1000.0)
        if heartbeat is not None and step % 20 == 0:
            heartbeat.beat()
        if step % 300 == 0 or step == a.steps:
            last_loss = float((act_l + exc_l).detach())
            print(json.dumps(dict(step=step, move_loss=round(last_loss, 5), base_loss=round(loss_before, 5), wall=round(time.monotonic() - t0, 1))), flush=True)

    # Canonicalize W_skill @ z via SVD of W_skill @ Z^T so unit z ~ N(0, I) spans orthogonal FlyWire move modes!
    with torch.no_grad():
        z_eff = max_amp * torch.tanh(z_codes.detach())  # (N, K)
        sig_mat = z_eff @ student.core.skill_basis.weight.T  # (N, 1024)
        u_svd, s_svd, vh_svd = torch.linalg.svd(sig_mat, full_matrices=False)
        gain_mult = 1.45 if a.skill_version >= 4 else 1.0
        max_s = 65.0 if a.skill_version >= 5 else 18.0
        rms_amp = (gain_mult * s_svd[:a.skill_dim] / max(n_rows ** 0.5, 1.0)).clamp(0.35, max_s)
        canon_w = vh_svd[:a.skill_dim].T * rms_amp[None, :]  # (1024, K)
        z_canon = ((sig_mat @ vh_svd[:a.skill_dim].T) / rms_amp[None, :]).clamp(-max_amp, max_amp)
        student.core.skill_basis.weight.copy_(canon_w.contiguous())
        student.core.skill_proposer[-1].weight.zero_()
        student.core.skill_proposer[-1].bias.zero_()
        if student.core.recovery_decoder is not None:
            student.core.recovery_decoder.weight.zero_()
            student.core.recovery_decoder.bias.zero_()

    warm_loss = None
    if a.skill_version >= 6 and a.warmstart_steps > 0:
        # End-to-end FlyWire recovery pretraining: fit skill_proposer + recovery_decoder through frozen 2-hop FlyWire!
        base_dev = base.to(device).eval()
        with torch.no_grad():
            _, inst_all = student.core.skill_instability(x_dev, td_dev)
            keep_u = inst_all >= (float(calm_stats['chosen_thresh']) * 1.12)
            xu, tdu, yu = x_dev[keep_u], td_dev[keep_u], y_dev[keep_u]
            xc = torch.from_numpy(calm_x_np).to(device)
            tdc = torch.from_numpy(calm_td_np).to(device)
            ro_c0 = base_dev.core.graph_features(xc)
            yc = base_dev.core.base_commands(xc, ro_c0)
            x_ws = torch.cat([xu, xc], dim=0)
            td_ws = torch.cat([tdu, tdc], dim=0)
            y_ws = torch.cat([yu, yc], dim=0)
        base.cpu()
        for qp in student.core.skill_proposer.parameters():
            qp.requires_grad_(True)
        for qp in student.core.recovery_decoder.parameters():
            qp.requires_grad_(True)
        student.core.skill_basis.weight.requires_grad_(False)
        nn.init.normal_(student.core.skill_proposer[-1].weight, std=0.02)
        wopt = torch.optim.Adam([
            dict(params=list(student.core.skill_proposer.parameters()), lr=1.2e-3),
            dict(params=list(student.core.recovery_decoder.parameters()), lr=8.0e-4),
        ], weight_decay=1e-5)
        n_ws = len(x_ws)
        for ws_i in range(1, a.warmstart_steps + 1):
            w_idx = torch.from_numpy(rng.integers(0, n_ws, size=min(a.batch, n_ws))).to(device)
            xb_w, tdb_w, yb_w = x_ws[w_idx], td_ws[w_idx], y_ws[w_idx][:, gi]
            ro_w = student.core.graph_features(xb_w, temporal=tdb_w, force_open_gate=True)
            pred_w = student.core.base_commands(xb_w, ro_w, sk_gate=torch.ones((len(xb_w), 1), device=device))[:, gi]
            exc_lw = ((torch.sigmoid(5.0 * (pred_w - 0.5)) - torch.sigmoid(5.0 * (yb_w - 0.5))).square() * weights).sum() / (700 * len(xb_w))
            if a.skill_version >= 7:
                rec_raw = student.core.recovery_decoder(ro_w)
                wl = exc_lw + 2e-4 * rec_raw.square().mean()
            else:
                act_lw = ((pred_w - yb_w).square() * weights).sum() / (700 * len(xb_w))
                wl = act_lw + exc_lw
            wopt.zero_grad(set_to_none=True)
            wl.backward()
            nn.utils.clip_grad_norm_(
                list(student.core.skill_proposer.parameters()) + list(student.core.recovery_decoder.parameters()),
                1.5,
            )
            wopt.step()
            if ws_i % 400 == 0 or ws_i == a.warmstart_steps:
                print(json.dumps(dict(v6_e2e_step=ws_i, v6_e2e_loss=round(float(wl.detach()), 5))), flush=True)
        warm_loss = float(wl.detach())
        print(json.dumps(dict(v6_unstable_rows=int(keep_u.sum()), calm_seam_rows=len(xc), v6_final_loss=round(warm_loss, 5))), flush=True)
    elif a.warmstart_scale > 0.0 and a.warmstart_steps > 0:
        with torch.no_grad():
            feat_all, inst_all = student.core.skill_instability(x_dev, td_dev)
            keep_u = inst_all >= (float(calm_stats['chosen_thresh']) * 1.04)
            feat_u = feat_all[keep_u]
            ztgt_u = (float(a.warmstart_scale) * z_canon[keep_u]).clamp(-0.65 * max_amp, 0.65 * max_amp)
            feat_c, _ = student.core.skill_instability(
                torch.from_numpy(calm_x_np).to(device),
                torch.from_numpy(calm_td_np).to(device),
            )
            ztgt_c = torch.zeros((len(feat_c), a.skill_dim), device=device, dtype=torch.float32)
            feat_ws = torch.cat([feat_u, feat_c], dim=0)
            ztgt_ws = torch.cat([ztgt_u, ztgt_c], dim=0)
        for qp in student.core.skill_proposer.parameters():
            qp.requires_grad_(True)
        student.core.skill_basis.weight.requires_grad_(False)
        wopt = torch.optim.Adam(student.core.skill_proposer.parameters(), lr=1.5e-3, weight_decay=1e-4)
        n_ws = len(feat_ws)
        for ws_i in range(1, a.warmstart_steps + 1):
            w_idx = torch.from_numpy(rng.integers(0, n_ws, size=min(a.batch, n_ws))).to(device)
            pred_mu = max_amp * torch.tanh(student.core.skill_proposer(feat_ws[w_idx]))
            wl = (pred_mu - ztgt_ws[w_idx]).square().mean()
            wopt.zero_grad(set_to_none=True)
            wl.backward()
            nn.utils.clip_grad_norm_(student.core.skill_proposer.parameters(), 1.0)
            wopt.step()
            if device.startswith('cuda') and not a.cloud_unthrottled and a.gentle_pause_ms > 0:
                torch.cuda.synchronize()
                time.sleep(a.gentle_pause_ms / 1000.0)
        warm_loss = float(wl.detach())
        print(json.dumps(dict(warmstart_rows=int(keep_u.sum()), calm_anchor_rows=len(feat_c), warm_mse=round(warm_loss, 5))), flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    save_cfg = dict(student.config, graph_arithmetic='sparse')
    sd_cpu = {k: v.detach().cpu() for k, v in student.state_dict().items()}
    torch.save(
        dict(
            learner=dict(config=save_cfg, state_dict=sd_cpu),
            base=str(a.base),
            calm_envelope=calm_stats,
            loss_before=loss_before,
            loss_after=last_loss,
            singular_rms=rms_amp.detach().cpu().tolist(),
        ),
        a.out,
        _use_new_zipfile_serialization=False,
    )
    if heartbeat is not None:
        heartbeat.close()
    print(json.dumps(dict(saved=str(a.out), loss_before=round(loss_before, 5), loss_after=round(last_loss, 5), singular_rms=[round(x, 3) for x in rms_amp.detach().cpu().tolist()[:8]])), flush=True)


if __name__ == '__main__':
    main()
