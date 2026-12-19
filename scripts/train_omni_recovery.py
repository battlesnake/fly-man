"""Distill surviving omni-clip search demonstrations into sver=10 FlyWire CommonStudent."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

from human_fly.free_mocap import BODY
from scripts.gpu_dapg import load_graph_student


def build_muscle_weights(dev: torch.device) -> torch.Tensor:
    model = mujoco.MjModel.from_binary_path(str(BODY))
    arm_kw = (
        'delt', 'supsp', 'infsp', 'subsc', 'tmin', 'tmaj',
        'pecm', 'lat', 'corb', 'tri', 'bic', 'bra', 'brd', 'anc', 'trap', 'serr',
    )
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
    return torch.from_numpy(w_np).to(dev)


def upgrade_to_sver10(student):
    core = student.core
    core.skill_version = 10
    core.config['skill_version'] = 10
    student.config['skill_version'] = 10
    core.skill_gate_thresh.fill_(1.25)
    core.skill_gate_scale.fill_(0.35)
    core.recovery_decoder = nn.Sequential(
        nn.Linear(len(core.output_nodes), 256, bias=False),
        nn.SiLU(),
        nn.Linear(256, core.control_dim, bias=False),
    )
    nn.init.zeros_(core.recovery_decoder[-1].weight)
    return student


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', type=Path, default=Path('/home/mark/hf/best_j.pt'))
    p.add_argument('--data', type=Path, default=Path('/home/mark/hf/omni_rescue_train.npz'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--unfreeze-proposer', action='store_true')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=20261201)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    cuda = a.device.startswith('cuda')
    dev = torch.device(a.device if cuda else 'cpu')
    arith = 'dense' if cuda else 'sparse'

    student = load_graph_student(str(a.init), arithmetic=arith)
    student = upgrade_to_sver10(student).to(dev)
    gi = student.group_index.to(dev)
    bc_weights = build_muscle_weights(dev)

    with np.load(a.data) as z:
        raw_np = z['raw'].astype(np.float32)
        temp_np = z['temporal'].astype(np.float32)
        utgt_np = z['u_target'].astype(np.float32)
        is_resc_np = z['is_rescue'].astype(np.bool_)
        ep_id_np = z['ep_id'].astype(np.int32)

    raw_t = torch.from_numpy(raw_np)
    temp_t = torch.from_numpy(temp_np)
    utgt_t = torch.from_numpy(utgt_np)

    # Precompute base gates, readouts, and best_j base commands in chunks
    student.eval()
    n_all = len(raw_t)
    gates_all, readouts_all, ubase_all = [], [], []
    with torch.no_grad():
        for s0 in range(0, n_all, 1024):
            xb = student.normalize(raw_t[s0:s0 + 1024].to(dev))
            tb = temp_t[s0:s0 + 1024].to(dev)
            rd = student.core.graph_features(xb, temporal=tb)
            g = student.core._last_sk_gate[:, 0]
            ub = student.core.decoder(rd)
            if student.core.stability_decoder is not None:
                ub = ub + student.core.stability_decoder(rd)
            gates_all.append(g.cpu())
            readouts_all.append(rd.cpu())
            ubase_all.append(ub.cpu())

    gates_np = torch.cat(gates_all).numpy()
    readouts_t = torch.cat(readouts_all)
    ubase_t = torch.cat(ubase_all)

    active_mask = gates_np > 0.05
    resc_mask = active_mask & is_resc_np
    anc_mask = active_mask & (~is_resc_np)

    unique_eps = np.unique(ep_id_np[active_mask])
    rng = np.random.default_rng(a.seed)
    rng.shuffle(unique_eps)
    n_val_ep = max(1, int(round(0.1 * len(unique_eps))))
    val_eps = set(unique_eps[:n_val_ep].tolist())
    is_val = np.isin(ep_id_np, list(val_eps))

    resc_tr_idx = torch.from_numpy(np.flatnonzero(resc_mask & (~is_val))).to(dev)
    resc_va_idx = torch.from_numpy(np.flatnonzero(resc_mask & is_val)).to(dev)
    anc_tr_idx = torch.from_numpy(np.flatnonzero(anc_mask & (~is_val))).to(dev)
    anc_va_idx = torch.from_numpy(np.flatnonzero(anc_mask & is_val)).to(dev)

    print(
        f"Dataset active frames: rescue train={len(resc_tr_idx)} val={len(resc_va_idx)} | "
        f"anchor train={len(anc_tr_idx)} val={len(anc_va_idx)}",
        flush=True,
    )
    if len(resc_tr_idx) == 0:
        raise RuntimeError('No active rescue frames found!')

    # Keep cached tensors on GPU for fast batch indexing
    gates_dev = torch.from_numpy(gates_np).to(dev)
    readouts_dev = readouts_t.to(dev)
    ubase_dev = ubase_t.to(dev)
    utgt_dev = utgt_t.to(dev)
    if a.unfreeze_proposer:
        xnorm_dev = student.normalize(raw_t.to(dev))
        temp_dev = temp_t.to(dev)

    for q in student.parameters():
        q.requires_grad_(False)
    for q in student.core.recovery_decoder.parameters():
        q.requires_grad_(True)
    param_groups = [dict(params=list(student.core.recovery_decoder.parameters()), lr=a.lr)]
    if a.unfreeze_proposer:
        prop_p = list(student.core.skill_proposer.parameters()) + list(student.core.skill_basis.parameters())
        for q in prop_p:
            q.requires_grad_(True)
        param_groups.append(dict(params=prop_p, lr=a.lr * 0.25))

    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)

    def _forward_batch(idx):
        g = gates_dev[idx, None]
        if a.unfreeze_proposer:
            rd = student.core.graph_features(xnorm_dev[idx], temporal=temp_dev[idx])
            ub = student.core.decoder(rd)
            if student.core.stability_decoder is not None:
                ub = ub + student.core.stability_decoder(rd)
        else:
            rd = readouts_dev[idx]
            ub = ubase_dev[idx]
        u_rec = 4.0 * torch.tanh(student.core.recovery_decoder(rd) / 4.0)
        u_pred = ub + g * u_rec
        return u_pred, u_rec

    def _compute_losses(r_idx, a_idx):
        u_pred, u_rec = _forward_batch(r_idx)
        u_tgt = utgt_dev[r_idx]
        exc_p = torch.sigmoid(5.0 * (torch.tanh(u_pred)[:, gi] - 0.5))
        exc_t = torch.sigmoid(5.0 * (torch.tanh(u_tgt)[:, gi] - 0.5))
        exc_mse = ((exc_p - exc_t).square() * bc_weights).sum() / (700.0 * len(r_idx))
        u_mse = (u_pred - u_tgt).square().mean()
        loss_r = exc_mse + 0.15 * u_mse
        loss_a = loss_r.new_tensor(0.0)
        if len(a_idx) > 0:
            u_pa, u_ra = _forward_batch(a_idx)
            loss_a = 0.5 * u_ra.square().mean()
            if a.unfreeze_proposer:
                loss_a = loss_a + 0.5 * (u_pa - ubase_dev[a_idx]).square().mean()
        return loss_r + loss_a, exc_mse, u_mse, loss_a, u_rec

    b_resc = max(1, int(round(0.75 * a.batch)))
    b_anc = max(1, a.batch - b_resc)

    student.train()
    for step in range(1, a.steps + 1):
        r_idx = resc_tr_idx[torch.randint(0, len(resc_tr_idx), (b_resc,), device=dev)]
        a_idx = anc_tr_idx[torch.randint(0, len(anc_tr_idx), (b_anc,), device=dev)] if len(anc_tr_idx) > 0 else anc_tr_idx
        loss, exc_mse, u_mse, loss_a, u_rec = _compute_losses(r_idx, a_idx)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            [p for grp in param_groups for p in grp['params']], 1.0,
        )
        opt.step()
        sched.step()

        if step % 500 == 0 or step == a.steps:
            student.eval()
            with torch.no_grad():
                vr = resc_va_idx if len(resc_va_idx) > 0 else resc_tr_idx[:512]
                va = anc_va_idx if len(anc_va_idx) > 0 else anc_tr_idx[:256]
                if len(vr) > 2048:
                    vr = vr[:2048]
                if len(va) > 1024:
                    va = va[:1024]
                v_tot, v_exc, v_umse, v_anc, v_urec = _compute_losses(vr, va)
                print(
                    f"step={step:4d}/{a.steps} tr_loss={float(loss):.4f} (exc={float(exc_mse):.4f} u={float(u_mse):.4f} anc={float(loss_a):.4f}) | "
                    f"val_exc={float(v_exc):.4f} val_u={float(v_umse):.4f} val_anc={float(v_anc):.4f} | "
                    f"u_rec std={float(v_urec.std()):.3f} max={float(v_urec.abs().max()):.3f}",
                    flush=True,
                )
            student.train()

    a.out.parent.mkdir(parents=True, exist_ok=True)
    sd_cpu = {k: v.detach().cpu() for k, v in student.state_dict().items()}
    save_cfg = dict(student.config, graph_arithmetic='sparse')
    torch.save(
        dict(
            learner=dict(config=save_cfg, state_dict=sd_cpu),
            init=str(a.init),
            data=str(a.data),
            variant=('B_unfrozen_proposer' if a.unfreeze_proposer else 'A_frozen_backbone'),
        ),
        a.out,
        _use_new_zipfile_serialization=False,
    )
    print(json.dumps(dict(saved=str(a.out), variant=('B' if a.unfreeze_proposer else 'A'))), flush=True)


if __name__ == '__main__':
    main()
