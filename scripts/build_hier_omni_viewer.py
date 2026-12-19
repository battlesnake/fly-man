"""Build standalone 3D Walking Lab viewer showcasing the Stage 2 37-DOF Hierarchical RL Teacher
(`out_2b_v2/teacher-best_rate.pt`) side-by-side against the 73/80 `skill-v3` FlyWire student
on Heavy Showcase head punches/shoves, `mixed` multi-pulse disturbances, and 30s survivals.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import html
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from human_fly.common_evaluation import DT, HORIZON
from human_fly.common_native_review import ReviewWorld
from human_fly.measurements import AlignedBalanceSampler
from human_fly.muscle_mapper import MuscleMapper, extract_cpu_moment, extract_skeleton_structure
from human_fly.runtime import ROOT, ZONE
from human_fly.stage0 import sha256
from scripts.build_bal4_viewer import record_viewer_episode
from scripts.gpu_dapg import load_graph_student
from scripts.train_hier_omni_teacher import (
    ACT_DIM,
    _load_hier_ckpt,
    actions_to_qdes,
    build_default_pose_and_spans,
    compute_hier_obs,
)
from scripts.train_hybrid_teacher import is_recovery_state_v3
from scripts.train_standalone_teacher import _build_heavy_showcase_cases, _schedule_aux_v3

HIER_CKPT = '/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/hier_omni_r2/out_2b_v2/teacher-best_rate.pt'
CKPT_V3 = 'artifacts/claude/bc/graph-bal4-mocap-skill-v3/checkpoint.pt'
DEFAULT_SELECTION_REPORT = ROOT / 'artifacts/claude/eval/l4-v3-i090-v2-selection/report.json'


class HierViewerAdapter:
    """Adapter exposing `.step(raw_2304, hidden)` for hierarchical 37-DOF PD+MuscleMapper teachers."""

    def __init__(self, world: ReviewWorld, ck_path: Path):
        self.world = world
        self.dev = torch.device('cpu')
        self.ck, self.actor, self.obs_norm = _load_hier_ckpt(Path(ck_path), self.dev)
        self.algo = self.ck.get('algo', 'ppo_lattice')
        self.alpha = float(self.ck.get('alpha_smooth', 0.65))
        self.m_iters = int(self.ck.get('mapper_iters', 15))

        m = world.model
        self.struct = extract_skeleton_structure(m)
        self.mapper = MuscleMapper(self.struct, reg=1e-3, n_iters=self.m_iters, compensate_passive=True)
        q_def_np, pos_span_np, neg_span_np, half_rng_np = build_default_pose_and_spans(self.struct)
        self.q_def_t = torch.from_numpy(q_def_np)
        self.pos_span_t = torch.from_numpy(pos_span_np)
        self.neg_span_t = torch.from_numpy(neg_span_np)
        self.half_rng_t = torch.from_numpy(half_rng_np)
        self.indep_q_t = torch.from_numpy(self.struct.indep_qpos_idx)
        self.indep_d_t = torch.from_numpy(self.struct.indep_dof_idx)
        self.jnt_lo_t = torch.from_numpy(self.struct.jnt_lo)
        self.jnt_hi_t = torch.from_numpy(self.struct.jnt_hi)

        self.floor_z = float(m.geom_pos[m.geom('floor').id, 2])
        self.tr_id, self.cr_id = int(m.body('toes_r').id), int(m.body('calcn_r').id)
        self.tl_id, self.cl_id = int(m.body('toes_l').id), int(m.body('calcn_l').id)
        self.vel_cmd = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)

    def step(self, raw_2304: torch.Tensor, hidden=None):
        if hidden is None:
            rimp, _, body_oh = _schedule_aux_v3(
                self.world.scheduled_force, self.world.scheduled_bodies, dt=DT,
            )
            hidden = dict(
                a_filt=torch.zeros((1, ACT_DIM), dtype=torch.float32),
                in_rec=torch.zeros((1,), dtype=torch.bool),
                calm_streak=torch.zeros((1,), dtype=torch.float32),
                rimp=rimp,
                body_oh=body_oh,
            )

        t_cur = max(0, min(
            round((self.world.data.time - self.world.rollout_start) / DT),
            len(self.world.scheduled_force) - 1,
        ))
        frc = torch.from_numpy(self.world.scheduled_force[t_cur].astype(np.float32)).unsqueeze(0)
        imp = torch.from_numpy(hidden['rimp'][t_cur].astype(np.float32)).unsqueeze(0)
        boh = torch.from_numpy(hidden['body_oh'][t_cur].astype(np.float32)).unsqueeze(0)
        raw_t = torch.cat((raw_2304.float(), frc, imp, boh), dim=-1)

        v = self.world.view
        q_t = torch.from_numpy(v.qpos.astype(np.float32)).unsqueeze(0)
        qd_t = torch.from_numpy(v.qvel.astype(np.float32)).unsqueeze(0)
        al_t = torch.from_numpy(v.actuator_length.astype(np.float32)).unsqueeze(0)
        av_t = torch.from_numpy(v.actuator_velocity.astype(np.float32)).unsqueeze(0)
        jm_t = torch.from_numpy(extract_cpu_moment(self.world.model, v)).unsqueeze(0)
        xp = v.xpos
        fc4_t = torch.tensor([[
            xp[self.tr_id, 2] - self.floor_z,
            xp[self.cr_id, 2] - self.floor_z,
            xp[self.tl_id, 2] - self.floor_z,
            xp[self.cl_id, 2] - self.floor_z,
        ]], dtype=torch.float32)

        instab = is_recovery_state_v3(raw_t)
        ir_prev = hidden['in_rec']
        cs_prev = hidden['calm_streak']
        nxt_cs = torch.where(~instab, cs_prev + 1.0, torch.zeros_like(cs_prev))
        nxt_ir = torch.where(instab, torch.ones_like(ir_prev), ir_prev & (nxt_cs < 25.0))
        hidden['in_rec'] = nxt_ir
        hidden['calm_streak'] = torch.where(nxt_ir, nxt_cs, torch.zeros_like(nxt_cs))

        cue_mask = (~nxt_ir).float()
        obs163, _, _ = compute_hier_obs(
            raw_t, q_t, qd_t, self.indep_q_t, self.indep_d_t,
            self.q_def_t, self.half_rng_t, fc4_t, hidden['a_filt'], self.vel_cmd, cue_mask,
        )
        nobs = self.obs_norm(obs163)
        a_cmd = self.actor(nobs) if self.algo == 'fasttd3' else self.actor.mean_only(nobs)
        af_nxt = (1.0 - self.alpha) * hidden['a_filt'] + self.alpha * a_cmd.clamp(-1.0, 1.0)
        hidden['a_filt'] = af_nxt

        q_des = actions_to_qdes(
            af_nxt, self.q_def_t, self.pos_span_t, self.neg_span_t, self.jnt_lo_t, self.jnt_hi_t,
        )
        act_700 = self.mapper.pd_targets_to_actions(
            q_t, qd_t, al_t, av_t, jm_t, q_des, n_iters=self.m_iters,
        )
        return act_700, hidden


VIEWER_SPECS = [
    # Group 1: heavy-003-head_back_220N (30.0s spin recovery vs skill-v3)
    dict(
        slug='hier-heavy-003',
        case_id='heavy-003-head_back_220N',
        ckpt=HIER_CKPT,
        controller_type='hierarchical-37dof',
        algo='ppo_lattice',
        steps=4849664,
        group='1 · Heavy Back-of-Head Strike · +220 N × 0.12 s head_neck (heavy-003)',
        base_label='37-DOF Hier RL Teacher · heavy-003 (220 N head strike)',
        reason='First 30.00 s survival on Heavy Showcase: 220 N strike to back of skull triggers immediate 180° yaw spin, wide arm counter-fling (0.95 m span), and catch-stepping to stay upright for all 30 s.',
    ),
    dict(
        slug='v3-heavy-003',
        case_id='heavy-003-head_back_220N',
        ckpt=CKPT_V3,
        controller_type='graph',
        algo='ppo',
        steps=2949120,
        group='1 · Heavy Back-of-Head Strike · +220 N × 0.12 s head_neck (heavy-003)',
        base_label='Previous 73/80 skill-v3 · heavy-003 (220 N head strike)',
        reason='Baseline FlyWire skill-v3 under the identical 220 N head_neck strike for direct side-by-side comparison.',
    ),
    # Group 2: heavy-000-head_jab_240N
    dict(
        slug='hier-heavy-000',
        case_id='heavy-000-head_jab_240N',
        ckpt=HIER_CKPT,
        controller_type='hierarchical-37dof',
        algo='ppo_lattice',
        steps=4849664,
        group='2 · Heavy Frontal Head Jab · -240 N × 0.10 s head_neck (heavy-000)',
        base_label='37-DOF Hier RL Teacher · heavy-000 (-240 N head jab)',
        reason='240 N frontal jab to head_neck: 37-DOF Teacher throws arms wide (0.93 m span) and staggers backward 7.8 s before losing balance.',
    ),
    dict(
        slug='v3-heavy-000',
        case_id='heavy-000-head_jab_240N',
        ckpt=CKPT_V3,
        controller_type='graph',
        algo='ppo',
        steps=2949120,
        group='2 · Heavy Frontal Head Jab · -240 N × 0.10 s head_neck (heavy-000)',
        base_label='Previous 73/80 skill-v3 · heavy-000 (-240 N head jab)',
        reason='Baseline FlyWire skill-v3 under the identical -240 N head_neck jab.',
    ),
    # Group 3: heavy-009-shove_plus_head_hook
    dict(
        slug='hier-heavy-009',
        case_id='heavy-009-shove_plus_head_hook',
        ckpt=HIER_CKPT,
        controller_type='hierarchical-37dof',
        algo='ppo_lattice',
        steps=4849664,
        group='3 · Heavy Combo · -240 N Thorax + 268 N Head Hook (heavy-009)',
        base_label='37-DOF Hier RL Teacher · heavy-009 (shove + head hook)',
        reason='Sequential -240 N chest shove (0.24 s) followed by a 268 N diagonal head hook at 4.60 s: executes crossover (+0.40 m) and full yaw turn before second-hit knockout.',
    ),
    dict(
        slug='v3-heavy-009',
        case_id='heavy-009-shove_plus_head_hook',
        ckpt=CKPT_V3,
        controller_type='graph',
        algo='ppo',
        steps=2949120,
        group='3 · Heavy Combo · -240 N Thorax + 268 N Head Hook (heavy-009)',
        base_label='Previous 73/80 skill-v3 · heavy-009 (shove + head hook)',
        reason='Baseline FlyWire skill-v3 under the identical thorax shove + head hook combo.',
    ),
    # Group 4: mixed-001 (multi-pulse 12.44s vs skill-v3)
    dict(
        slug='hier-mixed-001',
        case_id='mixed-001',
        ckpt=HIER_CKPT,
        controller_type='hierarchical-37dof',
        algo='ppo_lattice',
        steps=4849664,
        group='4 · Multi-Pulse Mixed · +136 N Thorax Pulse 1 & Later Hits (mixed-001)',
        base_label='37-DOF Hier RL Teacher · mixed-001',
        reason='Survives Pulse 1 (+136 N thorax) and stays up past 12 s on multi-pulse mixed-001, more than doubling skill-v3 duration.',
    ),
    dict(
        slug='v3-mixed-001',
        case_id='mixed-001',
        ckpt=CKPT_V3,
        controller_type='graph',
        algo='ppo',
        steps=2949120,
        group='4 · Multi-Pulse Mixed · +136 N Thorax Pulse 1 & Later Hits (mixed-001)',
        base_label='Previous 73/80 skill-v3 · mixed-001',
        reason='Baseline FlyWire skill-v3 on mixed-001 (arrests Pulse 1, loses gait transition rhythm at 5.52 s).',
    ),
    # Group 5: mixed-000 (crossover +0.437m)
    dict(
        slug='hier-mixed-000',
        case_id='mixed-000',
        ckpt=HIER_CKPT,
        controller_type='hierarchical-37dof',
        algo='ppo_lattice',
        steps=4849664,
        group='5 · Diagonal Arm Shove + Crossover · humerus_l (mixed-000)',
        base_label='37-DOF Hier RL Teacher · mixed-000',
        reason='Visible crossover step (+0.437 m) and 0.93 m arm spread in response to 40.4 N·s left-arm blast.',
    ),
    dict(
        slug='v3-mixed-000',
        case_id='mixed-000',
        ckpt=CKPT_V3,
        controller_type='graph',
        algo='ppo',
        steps=2949120,
        group='5 · Diagonal Arm Shove + Crossover · humerus_l (mixed-000)',
        base_label='Previous 73/80 skill-v3 · mixed-000',
        reason='Baseline FlyWire skill-v3 on mixed-000.',
    ),
    # Group 6: mixed-091
    dict(
        slug='hier-mixed-091',
        case_id='mixed-091',
        ckpt=HIER_CKPT,
        controller_type='hierarchical-37dof',
        algo='ppo_lattice',
        steps=4849664,
        group='6 · User-Flagged Yaw Shove · humerus_r 33.2 N·s (mixed-091)',
        base_label='37-DOF Hier RL Teacher · mixed-091 (crossover + arm fling)',
        reason='Reacts to right-humerus yaw shove with crossover (+0.273 m) to test yaw correction.',
    ),
    # Group 7: mixed-051
    dict(
        slug='hier-mixed-051',
        case_id='mixed-051',
        ckpt=HIER_CKPT,
        controller_type='hierarchical-37dof',
        algo='ppo_lattice',
        steps=4849664,
        group='7 · User-Flagged Backward Chest Push · -125 N thoracic1 (mixed-051)',
        base_label='37-DOF Hier RL Teacher · mixed-051 (backward step attempt)',
        reason='Inspect backward-step reaction against the -125 N frontal chest push.',
    ),
    # Group 8: mixed-050
    dict(
        slug='hier-mixed-050',
        case_id='mixed-050',
        ckpt=HIER_CKPT,
        controller_type='hierarchical-37dof',
        algo='ppo_lattice',
        steps=4849664,
        group='8 · User-Flagged 2-Pulse Chest Shove · -141 N (mixed-050)',
        base_label='37-DOF Hier RL Teacher · mixed-050',
        reason='Inspect 2-pulse response when backward momentum drains velocity.',
    ),
    # Group 9: Pure 37-DOF 30s survivals
    dict(
        slug='hier-back-000',
        case_id='back-000',
        ckpt=HIER_CKPT,
        controller_type='hierarchical-37dof',
        algo='ppo_lattice',
        steps=4849664,
        group='9 · Pure 37-DOF 30 s Shove Survivals (back-000 & lateral-031)',
        base_label='37-DOF Hier RL Teacher · back-000',
        reason='Pure 37-DOF PD+MuscleMapper controller (zero best_j fallback) absorbing back shove for full 30.0 s.',
    ),
    dict(
        slug='hier-lateral-031',
        case_id='lateral-031',
        ckpt=HIER_CKPT,
        controller_type='hierarchical-37dof',
        algo='ppo_lattice',
        steps=4849664,
        group='9 · Pure 37-DOF 30 s Shove Survivals (back-000 & lateral-031)',
        base_label='37-DOF Hier RL Teacher · lateral-031',
        reason='Pure 37-DOF PD+MuscleMapper controller surviving lateral shove via crossover stepping (-0.327 m) for 30.0 s.',
    ),
]


def _format_label(base_label: str, run_entry: dict) -> str:
    pf = run_entry['metrics']['physical_fall']
    end_t = run_entry['times'][-1]
    disp_x = run_entry['metrics']['pelvis_displacement'][0]
    if pf is None:
        return f"{base_label} — SURVIVED {end_t:.2f} s ({disp_x:+.2f} m)"
    return f"{base_label} — Fell at {pf['time']:.2f} s ({disp_x:+.2f} m)"


def build_hier_review_html(
    review_path: Path,
    viewer_path: Path,
    runs: list[dict],
    muscles_viewer_path: Path | None = None,
):
    review_path.parent.mkdir(parents=True, exist_ok=True)
    viewer_rel = html.escape(os.path.relpath(viewer_path / 'index.html', review_path.parent), quote=True)
    muscles_btn = ''
    if muscles_viewer_path is not None:
        m_rel = html.escape(os.path.relpath(muscles_viewer_path / 'index.html', review_path.parent), quote=True)
        muscles_btn = (
            f' &nbsp; <a class="cta" style="background:#3b2328;border-color:#d96b70" '
            f'href="{m_rel}">▶ Open 4-Run 700-Muscle Close-Up Viewer (Dynamic Tendons)</a>'
        )
    rows_parts = []
    for r in runs:
        scen = r['group']
        pf = r['metrics']['physical_fall']
        out_str = f"<strong>Survived {r['times'][-1]:.2f} s</strong>" if pf is None else f"Fell at {pf['time']:.2f} s"
        ctrl = r['metrics'].get('controller_type', 'graph')
        rows_parts.append(
            f"<tr><td>{html.escape(scen)}</td><td><code>{html.escape(ctrl)}</code></td>"
            f"<td>{html.escape(r['label'])}</td><td>{out_str}</td>"
            f"<td>{r['metrics']['pelvis_displacement'][0]:+.2f} m</td></tr>"
        )
    rows_html = ''.join(rows_parts)
    review_path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Stage 3 Hierarchical 37-DOF Teacher vs 73/80 FlyWire Viewer</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:1200px;margin:2.5rem auto;padding:0 1.2rem;background:#0d141b;color:#e1ecf2}}a{{color:#7be1ca}}h1,h2{{letter-spacing:-.02em}}table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem;font-size:.92rem}}th,td{{text-align:left;padding:.6rem .75rem;border-bottom:1px solid #2a3c49}}.cta{{display:inline-block;padding:.65rem 1.1rem;background:#234e49;border:1px solid #5cc9b4;border-radius:8px;color:#ddfff7;text-decoration:none;font-weight:600;margin:.25rem 0}}</style>
<h1>Human Fly · Stage 3 Hierarchical 37-DOF RL Teacher vs <code>73/80 skill-v3</code></h1>
<p><a class="cta" href="{viewer_rel}">▶ Open 15-Run Interactive 3D Replay Viewer (Skeletal + Force Arrows + Mechanics)</a>{muscles_btn}</p>
<p>Side-by-side replays comparing our pure <strong>37-DOF PD + MuscleMapper FISTA Teacher</strong> (<code>out_2b_v2/teacher-best_rate.pt</code>, zero <code>best_j</code> fallback) against the previous <code>73/80 skill-v3</code> FlyWire student on <code>Heavy Showcase</code> head strikes/shoves, <code>mixed</code> multi-pulse cases, and pure 30 s survivals (all strictly on <code>selection</code> / scripted showcase cases).</p>
<h2>Phase 2A &amp; Phase 2B Selection Summary (<code>out_2b_v2/teacher-best_rate.pt</code>)</h2>
<table><thead><tr><th>Benchmark / Condition</th><th>Phase 2A Peak (<code>out_2a_ppo_v4 it=23</code>)</th><th>Phase 2B (<code>out_2b_v2 it=74</code>)</th><th>Notes</th></tr></thead><tbody>
<tr><td><code>calm</code> (n=20)</td><td><strong>14/20</strong> (mean 21.27 s)</td><td>5/20 (mean 13.62 s)</td><td>Pure 37-DOF locomotion w/o <code>best_j</code></td></tr>
<tr><td><code>back</code> (n=20)</td><td>—</td><td><strong>6/20</strong> (mean 13.93 s)</td><td>Up to 30.0 s full recovery</td></tr>
<tr><td><code>lateral</code> (n=20)</td><td>—</td><td><strong>3/20</strong> (mean 10.22 s)</td><td>Crossover steps (<code>-0.327 m</code>)</td></tr>
<tr><td><code>wind</code> (n=20)</td><td>0/20 (1.29 s)</td><td>0/20 (4.21 s)</td><td>+2.92 s duration gain</td></tr>
<tr><td><code>mixed</code> (n=20)</td><td>0/20 (2.67 s)</td><td>0/20 (3.43 s)</td><td><code>mixed-001</code> 12.44 s, <code>xover=+0.437 m</code>; 4.9% 11 s rate in train</td></tr>
<tr><td><strong>Heavy Showcase</strong> (n=10)</td><td>—</td><td><strong>1/10</strong> (<code>heavy-003</code> <strong>30.00 s</strong>)</td><td><code>heavy-000</code> 7.82 s, <code>heavy-009</code> 3.62 s (arm fling 0.95 m)</td></tr>
</tbody></table>
<h2>Recorded Runs in the 3D Viewer</h2>
<table><thead><tr><th>Scenario Group</th><th>Controller</th><th>Run</th><th>Recorded Outcome</th><th>Net Forward Disp</th></tr></thead><tbody>{rows_html}</tbody></table>
</html>
""")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', type=Path, default=ROOT / 'artifacts/verification/common-native-review-v2-20261127/cases.json')
    p.add_argument('--selection-report', type=Path, default=DEFAULT_SELECTION_REPORT)
    p.add_argument('--output', type=Path, default=ROOT / 'artifacts/three-viewer-hier-omni-20261207')
    p.add_argument('--review', type=Path, default=ROOT / 'artifacts/hier-omni-review-20261207/index.html')
    p.add_argument('--muscles-output', type=Path, default=ROOT / 'artifacts/three-viewer-hier-omni-muscles-20261207')
    p.add_argument('--hide-tendons', action='store_true')
    p.add_argument('--horizon-ticks', type=int, default=HORIZON)
    p.add_argument('--slugs', nargs='*', default=None)
    p.add_argument('--skip-review', action='store_true')
    args = p.parse_args()

    started = time.perf_counter()
    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    sel_ids = {r['id'] for r in json.loads(args.selection_report.read_text())['rows']}
    all_cases = json.loads(args.cases.read_text())['cases']
    sel_cases = [c for c in all_cases if c['id'] in sel_ids]
    calm_sel = [c for c in sel_cases if c['condition'] == 'calm']
    cases_by_id = {c['id']: c for c in sel_cases}
    for hc in _build_heavy_showcase_cases(calm_sel):
        cases_by_id[hc['id']] = hc

    world = ReviewWorld()
    m = world.model
    sampler = AlignedBalanceSampler(SimpleNamespace(model=m, data=world.data, pelvis_id=m.body('pelvis').id))
    scene = mujoco.MjvScene(m, maxgeom=10000)
    option, camera = mujoco.MjvOption(), mujoco.MjvCamera()
    if args.hide_tendons:
        option.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False

    specs = [dict(s, label=s['base_label']) for s in VIEWER_SPECS if (not args.slugs or s['slug'] in args.slugs)]
    actors = {}
    runs = []
    geometry_data = None
    for spec in specs:
        ckpt = spec['ckpt']
        if ckpt not in actors:
            if spec['controller_type'] == 'hierarchical-37dof':
                actors[ckpt] = HierViewerAdapter(world, Path(ckpt))
            else:
                actors[ckpt] = load_graph_student(ckpt, arithmetic='sparse').eval()
        run_entry, geometry_data = record_viewer_episode(
            world, sampler, scene, option, camera,
            actors[ckpt], cases_by_id[spec['case_id']], spec, args.output, geometry_data,
            hide_tendons=bool(args.hide_tendons), horizon_ticks=args.horizon_ticks,
        )
        run_entry['metrics']['controller_type'] = spec['controller_type']
        run_entry['label'] = _format_label(spec['base_label'], run_entry)
        ep_metrics = Path(args.output / 'episodes' / spec['slug'] / 'metrics.json')
        ep_metrics.write_text(json.dumps(run_entry['metrics'], indent=2) + '\n')
        runs.append(run_entry)

    if not args.skip_review:
        build_hier_review_html(args.review, args.output, runs, muscles_viewer_path=args.muscles_output)

    payload = dict(
        geometry=geometry_data,
        runs=runs,
        three_version='0.180.0',
        body_variant='full',
        tendons_hidden=bool(args.hide_tendons),
    )
    template = (ROOT / 'web/viewer/index.html').read_text()
    template = template.replace(
        '<h1>Walking lab</h1><p class="intro">Watch the gait. Follow the push. Inspect where tracking breaks.</p>',
        '<h1>Walking lab · Stage 3 37-DOF Hierarchical Teacher vs 73/80 Skill-v3</h1>'
        '<p class="intro">Compare 37-DOF arm flings, spins &amp; catch-steps against 73/80 skill-v3 on Heavy head hits &amp; mixed shoves.</p>',
    )
    template = template.replace(
        '<option value="load">Foot loads</option>',
        '<option value="load" selected>Foot loads</option>',
    )
    template = template.replace(
        '../review/index.html',
        html.escape(os.path.relpath(args.review, args.output), quote=True),
    )
    bundle = (ROOT / 'web/viewer/dist/viewer.js').read_text()
    page = template.replace('__RUN_DATA__', json.dumps(payload, separators=(',', ':')).replace('<', '\\u003c'))
    page = page.replace('__VIEWER_BUNDLE__', bundle.replace('</script', '<\\/script'))
    (args.output / 'index.html').write_text(page)
    shutil.copy2(ROOT / 'web/viewer/node_modules/three/LICENSE', args.output / 'THREE-LICENSE.txt')

    ckpt_hashes = {}
    for ckpt in sorted(actors):
        ck_p = Path(ckpt) if Path(ckpt).is_absolute() else (ROOT / ckpt)
        ckpt_hashes[ckpt] = sha256(ck_p)

    manifest = dict(
        created_at=datetime.now(ZONE).isoformat(),
        episodes=len(runs),
        frames=sum(len(r['times']) for r in runs),
        html_bytes=(args.output / 'index.html').stat().st_size,
        elapsed_seconds=round(time.perf_counter() - started, 2),
        body_variant='full',
        tendons_hidden=bool(args.hide_tendons),
        review_page=str(args.review),
        runs=[dict(slug=s['slug'], label=r['label'], frames=len(r['times']), path=r['path']) for s, r in zip(specs, runs)],
        checkpoint_sha256=ckpt_hashes,
    )
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(
        viewer=str(args.output / 'index.html'),
        review=str(args.review),
        episodes=len(runs),
        frames=manifest['frames'],
        html_mb=round(manifest['html_bytes'] / 1e6, 2),
    )), flush=True)


if __name__ == '__main__':
    main()
