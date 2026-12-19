"""Build standalone 3D Walking Lab viewer showcasing the Stage 3 Gated 37-DOF AMP Recovery Teacher (`r5`)
(`gated_amp_r5/teacher-final.pt`, 82/100 v2 selection + 6/10 Heavy Showcase 30s survivals)
side-by-side against `73/80 skill-v3` on 8 full-horizon 30s mixed episodes (including user-flagged mixed-091),
+29.85 m forward turnaround recovery, 20/20 back pushes, and 6/10 Heavy Showcase hits.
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
from scripts.train_gated_amp_teacher import GatedHierRecoveryController
from scripts.train_hier_omni_teacher import LatticeActor, OBS_DIM, RunningObsNorm
from scripts.train_standalone_teacher import _build_heavy_showcase_cases, _schedule_aux_v3

DEFAULT_GATED_CKPT = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/gated_amp_r5/teacher-final.pt')
DEFAULT_EVAL_JSON = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/gated_amp_r5/eval_v2.json')
DEFAULT_SHOWCASE_JSON = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/gated_amp_r5/showcase.json')
CKPT_V3 = 'artifacts/claude/bc/graph-bal4-mocap-skill-v3/checkpoint.pt'
DEFAULT_SELECTION_REPORT = ROOT / 'artifacts/claude/eval/l4-v3-i090-v2-selection/report.json'


class GatedAmpViewerAdapter:
    """Adapter exposing `.step(raw_2304, hidden)` for Gated `skill-v3` + 37-DOF AMP controllers."""

    def __init__(self, world: ReviewWorld, ck_path: Path, base_ckpt: Path):
        self.world = world
        self.dev = torch.device('cpu')
        self.ck = torch.load(Path(ck_path), map_location=self.dev, weights_only=False)
        self.obs_norm = RunningObsNorm(OBS_DIM).to(self.dev).eval()
        self.obs_norm.load_state_dict(self.ck['obs_norm_state_dict'])
        self.actor = LatticeActor().to(self.dev).eval()
        self.actor.load_state_dict(self.ck['actor_state_dict'])
        self.base_student = load_graph_student(str(base_ckpt), arithmetic='sparse').to(self.dev).eval()
        self.alpha = float(self.ck.get('alpha_smooth', 0.65))
        self.m_iters = int(self.ck.get('mapper_iters', 15))

        m = world.model
        self.struct = extract_skeleton_structure(m)
        self.mapper = MuscleMapper(self.struct, reg=1e-3, n_iters=self.m_iters, compensate_passive=True)
        self.ctrl = GatedHierRecoveryController(
            1, self.base_student, self.actor, self.obs_norm, self.mapper, self.struct,
            alpha_smooth=self.alpha, yaw_compass=bool(self.ck.get('yaw_compass', False)), device=self.dev,
        )
        self.floor_z = float(m.geom_pos[m.geom('floor').id, 2])
        self.tr_id, self.cr_id = int(m.body('toes_r').id), int(m.body('calcn_r').id)
        self.tl_id, self.cl_id = int(m.body('toes_l').id), int(m.body('calcn_l').id)

    def step(self, raw_2304: torch.Tensor, hidden=None):
        if hidden is None:
            self.ctrl.reset_worlds([0])
            rimp, _, body_oh = _schedule_aux_v3(
                self.world.scheduled_force, self.world.scheduled_bodies, dt=DT,
            )
            hidden = dict(rimp=rimp, body_oh=body_oh)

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

        res = self.ctrl.step_batch(raw_t, q_t, qd_t, al_t, av_t, jm_t, fc4_t, sample_dist=False)
        return res['actions'], hidden


def make_viewer_specs(gated_ckpt: str, steps: int) -> list[dict]:
    return [
        # Group 1: User-flagged mixed-091 FIRST 30.00s survival & mixed-040 (+29.85m turnaround walkout)
        dict(
            slug='gated-mixed-091',
            case_id='mixed-091',
            ckpt=gated_ckpt,
            controller_type='gated-37dof-amp-r5',
            algo='gated_amp',
            steps=steps,
            group='1 · User-Flagged mixed-091 (30.00 s Rescue!) & mixed-040 (+29.85 m Turnaround)',
            base_label='Gated AMP r5 Teacher · mixed-091',
            reason='First full 30.00 s survival on user-flagged mixed-091 (+4.12 m, rec 0.908, knee 1.73 rad, lift 0.283 m in eval-v2).',
        ),
        dict(
            slug='v3-mixed-091',
            case_id='mixed-091',
            ckpt=CKPT_V3,
            controller_type='graph',
            algo='ppo',
            steps=2949120,
            group='1 · User-Flagged mixed-091 (30.00 s Rescue!) & mixed-040 (+29.85 m Turnaround)',
            base_label='Baseline 73/80 skill-v3 · mixed-091',
            reason='Frozen 73/80 skill-v3 baseline on mixed-091.',
        ),
        dict(
            slug='gated-mixed-040',
            case_id='mixed-040',
            ckpt=gated_ckpt,
            controller_type='gated-37dof-amp-r5',
            algo='gated_amp',
            steps=steps,
            group='1 · User-Flagged mixed-091 (30.00 s Rescue!) & mixed-040 (+29.85 m Turnaround)',
            base_label='Gated AMP r5 Teacher · mixed-040',
            reason='Full 30.00 s survival with restored +x world-heading turnaround (+29.85 m in eval-v2 vs -2.86 m in r4).',
        ),
        dict(
            slug='v3-mixed-040',
            case_id='mixed-040',
            ckpt=CKPT_V3,
            controller_type='graph',
            algo='ppo',
            steps=2949120,
            group='1 · User-Flagged mixed-091 (30.00 s Rescue!) & mixed-040 (+29.85 m Turnaround)',
            base_label='Baseline 73/80 skill-v3 · mixed-040',
            reason='Frozen 73/80 skill-v3 baseline on mixed-040.',
        ),
        # Group 2: Additional 30.00s +x Mixed Walkouts (mixed-060, mixed-031, mixed-070)
        dict(
            slug='gated-mixed-060',
            case_id='mixed-060',
            ckpt=gated_ckpt,
            controller_type='gated-37dof-amp-r5',
            algo='gated_amp',
            steps=steps,
            group='2 · Full 30 s Forward Mixed Walkouts · mixed-060 (+27.87 m), mixed-031 (+24.82 m), mixed-070 (+20.37 m)',
            base_label='Gated AMP r5 Teacher · mixed-060',
            reason='Full 30.00 s survival (+27.87 m forward displacement, knee 1.83 rad, lift 0.280 m in eval-v2).',
        ),
        dict(
            slug='gated-mixed-031',
            case_id='mixed-031',
            ckpt=gated_ckpt,
            controller_type='gated-37dof-amp-r5',
            algo='gated_amp',
            steps=steps,
            group='2 · Full 30 s Forward Mixed Walkouts · mixed-060 (+27.87 m), mixed-031 (+24.82 m), mixed-070 (+20.37 m)',
            base_label='Gated AMP r5 Teacher · mixed-031',
            reason='Full 30.00 s survival (+24.82 m, knee 1.75 rad, lift 0.298 m in eval-v2).',
        ),
        dict(
            slug='gated-mixed-070',
            case_id='mixed-070',
            ckpt=gated_ckpt,
            controller_type='gated-37dof-amp-r5',
            algo='gated_amp',
            steps=steps,
            group='2 · Full 30 s Forward Mixed Walkouts · mixed-060 (+27.87 m), mixed-031 (+24.82 m), mixed-070 (+20.37 m)',
            base_label='Gated AMP r5 Teacher · mixed-070',
            reason='Full 30.00 s survival (+20.37 m vs +2.35 m in r4, knee 1.74 rad, lift 0.270 m).',
        ),
        # Group 3: Additional 30.00s Mixed Survivals (mixed-080 & mixed-020)
        dict(
            slug='gated-mixed-080',
            case_id='mixed-080',
            ckpt=gated_ckpt,
            controller_type='gated-37dof-amp-r5',
            algo='gated_amp',
            steps=steps,
            group='3 · Additional 30 s Mixed Multi-Pulse Survivals · mixed-080 & mixed-020',
            base_label='Gated AMP r5 Teacher · mixed-080',
            reason='Full 30.00 s survival (+6.24 m, knee 1.73 rad, lift 0.275 m in eval-v2).',
        ),
        dict(
            slug='gated-mixed-020',
            case_id='mixed-020',
            ckpt=gated_ckpt,
            controller_type='gated-37dof-amp-r5',
            algo='gated_amp',
            steps=steps,
            group='3 · Additional 30 s Mixed Multi-Pulse Survivals · mixed-080 & mixed-020',
            base_label='Gated AMP r5 Teacher · mixed-020',
            reason='Full 30.00 s survival (+4.76 m, rec 0.891, knee 1.76 rad, lift 0.322 m in eval-v2).',
        ),
        # Group 4: Heavy Showcase Head Strikes (heavy-000 +8.45m, heavy-003 +11.74m)
        dict(
            slug='gated-heavy-000',
            case_id='heavy-000-head_jab_240N',
            ckpt=gated_ckpt,
            controller_type='gated-37dof-amp-r5',
            algo='gated_amp',
            steps=steps,
            group='4 · Heavy Showcase Head Strikes · -240 N Jab (heavy-000 +8.45 m) & +220 N Back (heavy-003 +11.74 m)',
            base_label='Gated AMP r5 Teacher · heavy-000 (-240 N head jab)',
            reason='Full 30.00 s survival under -240 N head_neck jab (+8.45 m in eval-v2, knee 1.75 rad, lift 0.257 m).',
        ),
        dict(
            slug='v3-heavy-000',
            case_id='heavy-000-head_jab_240N',
            ckpt=CKPT_V3,
            controller_type='graph',
            algo='ppo',
            steps=2949120,
            group='4 · Heavy Showcase Head Strikes · -240 N Jab (heavy-000 +8.45 m) & +220 N Back (heavy-003 +11.74 m)',
            base_label='Baseline 73/80 skill-v3 · heavy-000 (-240 N head jab)',
            reason='Frozen 73/80 skill-v3 baseline under identical -240 N head jab.',
        ),
        dict(
            slug='gated-heavy-003',
            case_id='heavy-003-head_back_220N',
            ckpt=gated_ckpt,
            controller_type='gated-37dof-amp-r5',
            algo='gated_amp',
            steps=steps,
            group='4 · Heavy Showcase Head Strikes · -240 N Jab (heavy-000 +8.45 m) & +220 N Back (heavy-003 +11.74 m)',
            base_label='Gated AMP r5 Teacher · heavy-003 (+220 N head strike)',
            reason='Full 30.00 s survival under +220 N back-of-head strike (+11.74 m in eval-v2, knee 1.71 rad, lift 0.265 m).',
        ),
        # Group 5: Heavy Showcase Diagonal Head Hooks (heavy-001 & heavy-002)
        dict(
            slug='gated-heavy-001',
            case_id='heavy-001-head_hook_left_260N',
            ckpt=gated_ckpt,
            controller_type='gated-37dof-amp-r5',
            algo='gated_amp',
            steps=steps,
            group='5 · Heavy Showcase 260 N Head Hooks · heavy-001 (Left +6.62 m) & heavy-002 (Right)',
            base_label='Gated AMP r5 Teacher · heavy-001 (260 N head hook left)',
            reason='Full 30.00 s survival under 260 N left diagonal head hook (+6.62 m in eval-v2, knee 1.70 rad).',
        ),
        dict(
            slug='gated-heavy-002',
            case_id='heavy-002-head_hook_right_260N',
            ckpt=gated_ckpt,
            controller_type='gated-37dof-amp-r5',
            algo='gated_amp',
            steps=steps,
            group='5 · Heavy Showcase 260 N Head Hooks · heavy-001 (Left +6.62 m) & heavy-002 (Right)',
            base_label='Gated AMP r5 Teacher · heavy-002 (260 N head hook right)',
            reason='Full 30.00 s survival under 260 N right diagonal head hook (knee 1.71 rad, lift 0.273 m).',
        ),
        # Group 6: Heavy Showcase -340 N Chest Shove & 260 N Shoulder Spin
        dict(
            slug='gated-heavy-005',
            case_id='heavy-005-chest_shove_340N',
            ckpt=gated_ckpt,
            controller_type='gated-37dof-amp-r5',
            algo='gated_amp',
            steps=steps,
            group='6 · Heavy Showcase -340 N Chest Shove (heavy-005) & 260 N Shoulder Spin (heavy-006)',
            base_label='Gated AMP r5 Teacher · heavy-005 (-340 N chest shove)',
            reason='Full 30.00 s survival against -340 N thoracic shove (knee 1.73 rad, lift 0.299 m).',
        ),
        dict(
            slug='v3-heavy-005',
            case_id='heavy-005-chest_shove_340N',
            ckpt=CKPT_V3,
            controller_type='graph',
            algo='ppo',
            steps=2949120,
            group='6 · Heavy Showcase -340 N Chest Shove (heavy-005) & 260 N Shoulder Spin (heavy-006)',
            base_label='Baseline 73/80 skill-v3 · heavy-005 (-340 N chest shove)',
            reason='Frozen 73/80 skill-v3 baseline under identical -340 N chest shove.',
        ),
        dict(
            slug='gated-heavy-006',
            case_id='heavy-006-shoulder_spin_260N',
            ckpt=gated_ckpt,
            controller_type='gated-37dof-amp-r5',
            algo='gated_amp',
            steps=steps,
            group='6 · Heavy Showcase -340 N Chest Shove (heavy-005) & 260 N Shoulder Spin (heavy-006)',
            base_label='Gated AMP r5 Teacher · heavy-006 (260 N shoulder spin)',
            reason='First full 30.00 s survival under 260 N right-humerus yaw-spin shove (knee 1.76 rad, lift 0.269 m).',
        ),
        # Group 7: 20/20 Back-Push Sweep & Preserved Calm Stride
        dict(
            slug='gated-back-011',
            case_id='back-011',
            ckpt=gated_ckpt,
            controller_type='gated-37dof-amp-r5',
            algo='gated_amp',
            steps=steps,
            group='7 · 20/20 Back-Push Sweep (back-011) & Preserved 30 s Calm Walk (calm-000)',
            base_label='Gated AMP r5 Teacher · back-011',
            reason='Part of r5 20/20 (100%) back-push sweep, rescuing back-011 where skill-v3 fell.',
        ),
        dict(
            slug='v3-back-011',
            case_id='back-011',
            ckpt=CKPT_V3,
            controller_type='graph',
            algo='ppo',
            steps=2949120,
            group='7 · 20/20 Back-Push Sweep (back-011) & Preserved 30 s Calm Walk (calm-000)',
            base_label='Baseline 73/80 skill-v3 · back-011',
            reason='Frozen 73/80 skill-v3 baseline on back-011.',
        ),
        dict(
            slug='gated-calm-000',
            case_id='calm-000',
            ckpt=gated_ckpt,
            controller_type='gated-37dof-amp-r5',
            algo='gated_amp',
            steps=steps,
            group='7 · 20/20 Back-Push Sweep (back-011) & Preserved 30 s Calm Walk (calm-000)',
            base_label='Gated AMP r5 Teacher · calm-000',
            reason='0.0% false gate triggers across all 20/20 calm episodes: pure 30.00 s (+32.18 m mean) skill-v3 stride preserved.',
        ),
    ]


def _format_label(base_label: str, run_entry: dict) -> str:
    pf = run_entry['metrics']['physical_fall']
    end_t = run_entry['times'][-1]
    disp_x = run_entry['metrics']['pelvis_displacement'][0]
    if pf is None:
        return f"{base_label} — SURVIVED {end_t:.2f} s ({disp_x:+.2f} m)"
    return f"{base_label} — Fell at {pf['time']:.2f} s ({disp_x:+.2f} m)"


def _summary_rows_html(eval_json: Path, showcase_json: Path, ckpt_path: Path | None = None) -> str:
    ev = json.loads(eval_json.read_text())
    sh = json.loads(showcase_json.read_text()) if showcase_json.exists() else {}
    entries = list(ev.values())
    ck_fin = None
    if ckpt_path is not None:
        ck_fin = next((e for e in entries if Path(e['ckpt']).name == ckpt_path.name), None)
    if ck_fin is None:
        ck_fin = max(entries, key=lambda e: (e['summary'].get('mixed', {}).get('survived', 0), e['total_survived']))
    r1_ref = dict(
        calm='15/20 (27.03 s)',
        wind='0/20 (9.46 s)',
        lateral='1/20 (5.83 s)',
        back='0/20 (4.87 s)',
        mixed='0/20 (4.21 s, lift 0.554 m)',
    )
    r2_ref = dict(
        calm='20/20 (30.00 s, rec 0.000)',
        wind='16/20 (27.06 s)',
        lateral='14/20 (22.12 s, rec 0.481)',
        back='17/20 (26.23 s)',
        mixed='0/20 (4.82 s, final 5.33 s)',
    )
    r3_ref = dict(
        calm='20/20 (30.00 s)',
        wind='16/20 (27.13 s)',
        lateral='17/20 (26.19 s)',
        back='18/20 (27.52 s)',
        mixed='1/20 (7.67 s, lift 0.441 m)',
    )
    r4_ref = dict(
        calm='20/20 (30.00 s)',
        wind='17/20 (28.83 s)',
        lateral='17/20 (26.03 s)',
        back='20/20 (30.00 s)',
        mixed='4/20 (12.00 s, +4.51 m)',
    )
    out = []
    for c in ('calm', 'wind', 'lateral', 'back', 'mixed'):
        f_ = ck_fin['summary'][c]
        out.append(
            f"<tr><td><code>{c}</code> (n=20)</td>"
            f"<td>{r1_ref[c]}</td>"
            f"<td>{r2_ref[c]}</td>"
            f"<td>{r3_ref[c]}</td>"
            f"<td>{r4_ref[c]}</td>"
            f"<td><strong>{f_['survived']}/20</strong> ({f_['mean_t']:.2f} s, {f_['disp_x']:+.2f} m, rec {f_['rec_frac']:.3f}, knee {f_['knee_rom']:.2f}, lift {f_['foot_lift']:.3f} m)</td></tr>"
        )
    tot_f = ck_fin['total_survived']
    out.append(
        f"<tr><td><strong>Total Selection (n=100)</strong></td>"
        f"<td>16/100</td>"
        f"<td>67/100</td>"
        f"<td>72/100</td>"
        f"<td>78/100</td>"
        f"<td><strong>{tot_f}/100</strong> (it={ck_fin.get('iteration')})</td></tr>"
    )
    if sh:
        surv_ids = [r['id'] for r in sh.get('rows', []) if r['survived']]
        out.append(
            f"<tr><td><strong>Heavy Showcase (n=10)</strong></td>"
            f"<td>0/10</td>"
            f"<td>0/10</td>"
            f"<td>3/10 (000, 002, 003)</td>"
            f"<td>2/10 (001, 005)</td>"
            f"<td><strong>{sh.get('survived', 0)}/{sh.get('total', 10)}</strong> "
            f"(<code>{html.escape(', '.join(surv_ids) if surv_ids else 'none')}</code>)</td></tr>"
        )
    return ''.join(out)


def build_gated_review_html(
    review_path: Path,
    viewer_path: Path,
    runs: list[dict],
    eval_json: Path,
    showcase_json: Path,
    muscles_viewer_path: Path | None = None,
    ckpt_path: Path | None = None,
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
    bench_html = _summary_rows_html(eval_json, showcase_json, ckpt_path=ckpt_path)
    review_path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Stage 3 Gated AMP r5 37-DOF Teacher vs 73/80 FlyWire Viewer</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:1280px;margin:2.5rem auto;padding:0 1.2rem;background:#0d141b;color:#e1ecf2}}a{{color:#7be1ca}}h1,h2{{letter-spacing:-.02em}}table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem;font-size:.92rem}}th,td{{text-align:left;padding:.6rem .75rem;border-bottom:1px solid #2a3c49}}.cta{{display:inline-block;padding:.65rem 1.1rem;background:#234e49;border:1px solid #5cc9b4;border-radius:8px;color:#ddfff7;text-decoration:none;font-weight:600;margin:.25rem 0}}</style>
<h1>Human Fly · Stage 3 Gated 37-DOF AMP <code>r5</code> (<code>82/100</code> + <code>6/10 Heavy</code>) vs <code>73/80 skill-v3</code></h1>
<p><a class="cta" href="{viewer_rel}">▶ Open {len(runs)}-Run Interactive 3D Replay Viewer (Skeletal + Force Arrows + Mechanics)</a>{muscles_btn}</p>
<p>Side-by-side replays comparing <strong><code>gated_amp_r5/teacher-final.pt</code></strong> (restored world-heading compass, +x turnaround walkout, full <code>scale=1.00</code> curriculum) against frozen <code>73/80 skill-v3</code> on <code>v2 selection</code> (<code>8/20</code> full <code>mixed</code> survivals including user-flagged <code>mixed-091</code>, <code>20/20</code> <code>back</code>) and <code>Heavy Showcase</code> (<code>6/10</code> full 30 s survivals).</p>
<h2>Selection Benchmark Progression (<code>v2 selection</code>, n=20/condition)</h2>
<table><thead><tr><th>Condition</th><th><code>r1</code></th><th><code>r2</code></th><th><code>r3</code></th><th><code>r4</code></th><th><code>r5</code> (<code>teacher-final it=191</code>)</th></tr></thead><tbody>{bench_html}</tbody></table>
<h2>Recorded Runs in the 3D Viewer</h2>
<table><thead><tr><th>Scenario Group</th><th>Controller</th><th>Run</th><th>Recorded Outcome</th><th>Net Forward Disp</th></tr></thead><tbody>{rows_html}</tbody></table>
</html>
""")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', type=Path, default=DEFAULT_GATED_CKPT)
    p.add_argument('--eval-json', type=Path, default=DEFAULT_EVAL_JSON)
    p.add_argument('--showcase-json', type=Path, default=DEFAULT_SHOWCASE_JSON)
    p.add_argument('--cases', type=Path, default=ROOT / 'artifacts/verification/common-native-review-v2-20261127/cases.json')
    p.add_argument('--selection-report', type=Path, default=DEFAULT_SELECTION_REPORT)
    p.add_argument('--output', type=Path, default=ROOT / 'artifacts/three-viewer-gated-amp-r5-20261213')
    p.add_argument('--review', type=Path, default=ROOT / 'artifacts/gated-amp-r5-review-20261213/index.html')
    p.add_argument('--muscles-output', type=Path, default=ROOT / 'artifacts/three-viewer-gated-amp-r5-muscles-20261213')
    p.add_argument('--hide-tendons', action='store_true')
    p.add_argument('--horizon-ticks', type=int, default=HORIZON)
    p.add_argument('--slugs', nargs='*', default=None)
    p.add_argument('--skip-review', action='store_true')
    args = p.parse_args()

    started = time.perf_counter()
    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    ck_meta = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    ck_steps = int(ck_meta.get('steps', 9764864))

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

    all_specs = make_viewer_specs(str(args.ckpt), ck_steps)
    specs = [dict(s, label=s['base_label']) for s in all_specs if (not args.slugs or s['slug'] in args.slugs)]
    actors = {}
    runs = []
    geometry_data = None
    for spec in specs:
        ckpt = spec['ckpt']
        if ckpt not in actors:
            if spec['controller_type'].startswith('gated-'):
                actors[ckpt] = GatedAmpViewerAdapter(world, Path(ckpt), ROOT / CKPT_V3)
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
        build_gated_review_html(
            args.review, args.output, runs, args.eval_json, args.showcase_json,
            muscles_viewer_path=args.muscles_output,
            ckpt_path=args.ckpt,
        )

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
        '<h1>Walking lab · Stage 3 Gated 37-DOF AMP r5 (82/100 + 6/10 Heavy) vs 73/80 Skill-v3</h1>'
        '<p class="intro">Compare 8 full 30 s mixed survivals (including mixed-091 &amp; +29.85 m mixed-040), 6/10 Heavy Showcase hits, and 20/20 back pushes against 73/80 skill-v3.</p>',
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
