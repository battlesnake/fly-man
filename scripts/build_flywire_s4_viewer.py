"""Build standalone 3D Walking Lab viewer showcasing Stage 4c Pure Proprioceptive FlyWire Connectome
(`flywire_distill_s4c/student-rl-final.pt`, 75/100 v2 selection + 3/10 Heavy Showcase 30s survivals,
ZERO MuscleMapper and ZERO privileged external force/impulse/body-hit inputs)
side-by-side against `73/80 skill-v3` on `mixed-080` (first pure-proprioceptive 30s mixed survival),
`3/10` Heavy Showcase head strikes (`heavy-000`, `heavy-001`, `heavy-003`), lateral/wind rescues,
and preserved `20/20` calm walking.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import html
import json
import math
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from human_fly.common_evaluation import DT, HORIZON, schedule
from human_fly.disturbances import FallMonitor
from human_fly.free_mocap import BODY
from human_fly.measurements import AlignedBalanceSampler
from human_fly.mocap_learning import rate_command
from human_fly.runtime import ROOT, ZONE
from human_fly.stage0 import sha256


def _sanitize_json(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj
from scripts.build_bal4_viewer import record_viewer_episode
from scripts.gpu_dapg import load_graph_student
from scripts.train_standalone_teacher import _build_heavy_showcase_cases

DEFAULT_INIT_STATES_NPZ = Path('/home/mark/tmp/human-fly/agy/v2_selection_init_states.npz')


class InitStateReviewWorld:
    """Self-contained ReviewWorld backed by pre-transferred MuJoCo integration states."""

    def __init__(self, init_states_npz: Path, model_path: Path = BODY):
        self.model = mujoco.MjModel.from_binary_path(str(model_path))
        self._base_model = None if Path(model_path) == BODY else mujoco.MjModel.from_binary_path(str(BODY))
        self._base_data = None if self._base_model is None else mujoco.MjData(self._base_model)
        self.data = mujoco.MjData(self.model)
        self.view = mujoco.MjData(self.model)
        self.pelvis_id = int(self.model.body('pelvis').id)
        self.thoracic_id = int(self.model.body('thoracic1').id)
        self.body_id = {self.model.body(i).name: i for i in range(self.model.nbody)}
        with np.load(init_states_npz) as z:
            self.key_ids = z['key_body_ids'].tolist()
            self.states = {k: z[k].copy() for k in z.files if k != 'key_body_ids'}
        self.command = rate_command('walk_forward', (1.0, 0.0), 1.0)
        self._buf = np.empty(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_INTEGRATION))
        self.scheduled_force = np.zeros((0, 3), dtype=float)
        self.scheduled_bodies: list[str] = []
        self.rollout_start = 0.0
        self.monitor = None
        self.first_failure = None

    def refresh(self):
        mujoco.mj_getState(self.model, self.data, self._buf, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_setState(self.model, self.view, self._buf, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_fwdPosition(self.model, self.view)
        mujoco.mj_fwdVelocity(self.model, self.view)

    def set_case(self, case: dict):
        self.scheduled_force, self.scheduled_bodies = schedule(case)
        st = self.states[f"{case['source_seed']}_{case['source_index']}"]
        mujoco.mj_resetData(self.model, self.data)
        if self._base_data is not None and len(st) != len(self._buf):
            mujoco.mj_resetData(self._base_model, self._base_data)
            mujoco.mj_setState(self._base_model, self._base_data, st, mujoco.mjtState.mjSTATE_INTEGRATION)
            self.data.time = float(self._base_data.time)
            self.data.qpos[:86] = self._base_data.qpos[:86]
            self.data.qvel[:85] = self._base_data.qvel[:85]
            self.data.act[:700] = self._base_data.act[:700]
        else:
            mujoco.mj_setState(self.model, self.data, st, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.model, self.data)
        self.rollout_start = float(self.data.time)
        self.refresh()
        self.monitor = FallMonitor(SimpleNamespace(model=self.model, data=self.view, pelvis_id=self.pelvis_id))
        self.monitor.sample()
        self.first_failure = None

    def force(self):
        tick = round((self.data.time - self.rollout_start) / DT)
        if self.first_failure is not None or not (0 <= tick < len(self.scheduled_force)):
            return self.thoracic_id, np.zeros(3)
        return self.body_id[self.scheduled_bodies[tick]], self.scheduled_force[tick].copy()

    def step(
        self,
        action,
        extra_pelvis_force: np.ndarray | None = None,
        extra_body_forces: list[tuple[int, np.ndarray]] | None = None,
    ):
        action = np.asarray(action, dtype=np.float32)
        bid, frc = self.force()
        self.data.xfrc_applied[:] = 0.0
        self.data.xfrc_applied[bid, :3] = frc
        if extra_pelvis_force is not None:
            self.data.xfrc_applied[self.pelvis_id, :3] += np.asarray(extra_pelvis_force, dtype=np.float64)
        if extra_body_forces:
            for ebid, efrc in extra_body_forces:
                if 0 <= int(ebid) < self.model.nbody:
                    self.data.xfrc_applied[int(ebid), :3] += np.asarray(efrc, dtype=np.float64)
        self.data.ctrl[:] = 1.0 / (1.0 + np.exp(-5.0 * (np.clip(action, -1.0, 1.0) - 0.5)))
        mujoco.mj_step(self.model, self.data, nstep=10)
        self.refresh()
        self.monitor.sample()
        if self.first_failure is None and (self.monitor.first is not None or self.view.xpos[self.pelvis_id, 2] < 0.4):
            self.first_failure = float(self.data.time - self.rollout_start)

DEFAULT_S4C_CKPT = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4c/student-rl-final.pt')
DEFAULT_S4C_EVAL = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4c/eval_v2.json')
DEFAULT_S4C_SHOWCASE = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4c/showcase.json')
DEFAULT_S4B_EVAL = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4b/eval_v2.json')
DEFAULT_S4B_SHOWCASE = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4b/showcase.json')
DEFAULT_S4_EVAL = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4/eval_v2.json')
DEFAULT_R5_EVAL = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/gated_amp_r5/eval_v2.json')
DEFAULT_R5_SHOWCASE = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/gated_amp_r5/showcase.json')
CKPT_V3 = 'artifacts/claude/bc/graph-bal4-mocap-skill-v3/checkpoint.pt'
DEFAULT_SELECTION_REPORT = ROOT / 'artifacts/claude/eval/l4-v3-i090-v2-selection/report.json'


def make_viewer_specs(s4_ckpt: str, steps: int) -> list[dict]:
    return [
        # Group 1: First Pure-Proprioceptive 30.00s Mixed Survival (mixed-080) & Extended Mixed (mixed-031, mixed-050)
        dict(
            slug='s4c-mixed-080',
            case_id='mixed-080',
            ckpt=s4_ckpt,
            controller_type='flywire-s4c-700m',
            algo='dagger+64d_ppo_amp',
            steps=steps,
            group='1 · First Pure-Proprioceptive 30.00 s Mixed Survival (mixed-080) & Extended Recoveries (mixed-031, mixed-050)',
            base_label='Stage 4c FlyWire · mixed-080',
            reason='GPU-dense eval_v2 & default-thread CPU-sparse: full 30.00 s survival (+24.90 m, rec 0.789, knee 1.86 rad, lift 0.285 m; ZERO privileged inputs). Note: borderline 1e-7 FP reduction boundary under single-thread CPU viewer replay.',
        ),
        dict(
            slug='v3-mixed-080',
            case_id='mixed-080',
            ckpt=CKPT_V3,
            controller_type='graph',
            algo='ppo',
            steps=2949120,
            group='1 · First Pure-Proprioceptive 30.00 s Mixed Survival (mixed-080) & Extended Recoveries (mixed-031, mixed-050)',
            base_label='Baseline 73/80 skill-v3 · mixed-080',
            reason='Frozen 73/80 skill-v3 baseline on mixed-080.',
        ),
        dict(
            slug='s4c-mixed-031',
            case_id='mixed-031',
            ckpt=s4_ckpt,
            controller_type='flywire-s4c-700m',
            algo='dagger+64d_ppo_amp',
            steps=steps,
            group='1 · First Pure-Proprioceptive 30.00 s Mixed Survival (mixed-080) & Extended Recoveries (mixed-031, mixed-050)',
            base_label='Stage 4c FlyWire · mixed-031',
            reason='GPU-dense eval_v2: 17.68 s multi-pulse survival (+14.07 m, rec 0.764); single-thread CPU-sparse replay reaches 11.06 s vs skill-v3 7.54 s.',
        ),
        dict(
            slug='v3-mixed-031',
            case_id='mixed-031',
            ckpt=CKPT_V3,
            controller_type='graph',
            algo='ppo',
            steps=2949120,
            group='1 · First Pure-Proprioceptive 30.00 s Mixed Survival (mixed-080) & Extended Recoveries (mixed-031, mixed-050)',
            base_label='Baseline 73/80 skill-v3 · mixed-031',
            reason='Frozen 73/80 skill-v3 baseline on mixed-031.',
        ),
        dict(
            slug='s4c-mixed-050',
            case_id='mixed-050',
            ckpt=s4_ckpt,
            controller_type='flywire-s4c-700m',
            algo='dagger+64d_ppo_amp',
            steps=steps,
            group='1 · First Pure-Proprioceptive 30.00 s Mixed Survival (mixed-080) & Extended Recoveries (mixed-031, mixed-050)',
            base_label='Stage 4c FlyWire · mixed-050',
            reason='GPU-dense eval_v2: 9.16 s recovery with stepping/turning (+5.45 m, knee 1.71 rad, lift 0.423 m); single-thread CPU-sparse replay reaches ~6.80 s.',
        ),
        dict(
            slug='v3-mixed-050',
            case_id='mixed-050',
            ckpt=CKPT_V3,
            controller_type='graph',
            algo='ppo',
            steps=2949120,
            group='1 · First Pure-Proprioceptive 30.00 s Mixed Survival (mixed-080) & Extended Recoveries (mixed-031, mixed-050)',
            base_label='Baseline 73/80 skill-v3 · mixed-050',
            reason='Frozen 73/80 skill-v3 baseline on mixed-050.',
        ),
        # Group 2: Heavy Showcase 3/10 Full 30.00s Head-Strike Survivals
        dict(
            slug='s4c-heavy-000',
            case_id='heavy-000-head_jab_240N',
            ckpt=s4_ckpt,
            controller_type='flywire-s4c-700m',
            algo='dagger+64d_ppo_amp',
            steps=steps,
            group='2 · Heavy Showcase 3/10 Head Strikes · -240 N Jab (heavy-000), 260 N Hook (heavy-001), +220 N Back (heavy-003)',
            base_label='Stage 4c FlyWire · heavy-000 (-240 N head jab)',
            reason='Full 30.00 s survival under -240 N head_neck jab (+30.93 m, knee 1.81 rad, lift 0.259 m) via pure proprioception.',
        ),
        dict(
            slug='v3-heavy-000',
            case_id='heavy-000-head_jab_240N',
            ckpt=CKPT_V3,
            controller_type='graph',
            algo='ppo',
            steps=2949120,
            group='2 · Heavy Showcase 3/10 Head Strikes · -240 N Jab (heavy-000), 260 N Hook (heavy-001), +220 N Back (heavy-003)',
            base_label='Baseline 73/80 skill-v3 · heavy-000 (-240 N head jab)',
            reason='Frozen 73/80 skill-v3 baseline under identical -240 N head jab.',
        ),
        dict(
            slug='s4c-heavy-001',
            case_id='heavy-001-head_hook_left_260N',
            ckpt=s4_ckpt,
            controller_type='flywire-s4c-700m',
            algo='dagger+64d_ppo_amp',
            steps=steps,
            group='2 · Heavy Showcase 3/10 Head Strikes · -240 N Jab (heavy-000), 260 N Hook (heavy-001), +220 N Back (heavy-003)',
            base_label='Stage 4c FlyWire · heavy-001 (260 N left head hook)',
            reason='GPU-dense showcase & 2-case CPU-sparse batch: 30.00 s survival under 260 N left diagonal head hook (+22.00 m / +20.74 m). Borderline 1e-7 FP reduction boundary in single-thread CPU viewer replay.',
        ),
        dict(
            slug='v3-heavy-001',
            case_id='heavy-001-head_hook_left_260N',
            ckpt=CKPT_V3,
            controller_type='graph',
            algo='ppo',
            steps=2949120,
            group='2 · Heavy Showcase 3/10 Head Strikes · -240 N Jab (heavy-000), 260 N Hook (heavy-001), +220 N Back (heavy-003)',
            base_label='Baseline 73/80 skill-v3 · heavy-001 (260 N left head hook)',
            reason='Frozen 73/80 skill-v3 baseline under identical 260 N left head hook.',
        ),
        dict(
            slug='s4c-heavy-003',
            case_id='heavy-003-head_back_220N',
            ckpt=s4_ckpt,
            controller_type='flywire-s4c-700m',
            algo='dagger+64d_ppo_amp',
            steps=steps,
            group='2 · Heavy Showcase 3/10 Head Strikes · -240 N Jab (heavy-000), 260 N Hook (heavy-001), +220 N Back (heavy-003)',
            base_label='Stage 4c FlyWire · heavy-003 (+220 N back-of-head)',
            reason='Full 30.00 s survival under +220 N back-of-head strike (+32.75 m, knee 1.78 rad, lift 0.266 m).',
        ),
        dict(
            slug='v3-heavy-003',
            case_id='heavy-003-head_back_220N',
            ckpt=CKPT_V3,
            controller_type='graph',
            algo='ppo',
            steps=2949120,
            group='2 · Heavy Showcase 3/10 Head Strikes · -240 N Jab (heavy-000), 260 N Hook (heavy-001), +220 N Back (heavy-003)',
            base_label='Baseline 73/80 skill-v3 · heavy-003 (+220 N back-of-head)',
            reason='Frozen 73/80 skill-v3 baseline under identical +220 N head strike.',
        ),
        # Group 3: Lateral (18/20) & Wind (18/20) Rescues over skill-v3 + Back (18/20) & Preserved Calm (20/20)
        dict(
            slug='s4c-lateral-020',
            case_id='lateral-020',
            ckpt=s4_ckpt,
            controller_type='flywire-s4c-700m',
            algo='dagger+64d_ppo_amp',
            steps=steps,
            group='3 · Lateral (18/20) & Wind (18/20) Rescues Over skill-v3 + Back (18/20) & Calm (20/20)',
            base_label='Stage 4c FlyWire · lateral-020',
            reason='Full 30.00 s survival (+33.01 m, rec 0.922), rescuing lateral-020 where 73/80 skill-v3 fell.',
        ),
        dict(
            slug='v3-lateral-020',
            case_id='lateral-020',
            ckpt=CKPT_V3,
            controller_type='graph',
            algo='ppo',
            steps=2949120,
            group='3 · Lateral (18/20) & Wind (18/20) Rescues Over skill-v3 + Back (18/20) & Calm (20/20)',
            base_label='Baseline 73/80 skill-v3 · lateral-020',
            reason='Frozen 73/80 skill-v3 baseline on lateral-020.',
        ),
        dict(
            slug='s4c-lateral-040',
            case_id='lateral-040',
            ckpt=s4_ckpt,
            controller_type='flywire-s4c-700m',
            algo='dagger+64d_ppo_amp',
            steps=steps,
            group='3 · Lateral (18/20) & Wind (18/20) Rescues Over skill-v3 + Back (18/20) & Calm (20/20)',
            base_label='Stage 4c FlyWire · lateral-040',
            reason='Full 30.00 s survival (+31.77 m, rec 0.899), rescuing lateral-040 where 73/80 skill-v3 fell.',
        ),
        dict(
            slug='v3-lateral-040',
            case_id='lateral-040',
            ckpt=CKPT_V3,
            controller_type='graph',
            algo='ppo',
            steps=2949120,
            group='3 · Lateral (18/20) & Wind (18/20) Rescues Over skill-v3 + Back (18/20) & Calm (20/20)',
            base_label='Baseline 73/80 skill-v3 · lateral-040',
            reason='Frozen 73/80 skill-v3 baseline on lateral-040.',
        ),
        dict(
            slug='s4c-wind-031',
            case_id='wind-031',
            ckpt=s4_ckpt,
            controller_type='flywire-s4c-700m',
            algo='dagger+64d_ppo_amp',
            steps=steps,
            group='3 · Lateral (18/20) & Wind (18/20) Rescues Over skill-v3 + Back (18/20) & Calm (20/20)',
            base_label='Stage 4c FlyWire · wind-031',
            reason='Full 30.00 s survival (+31.06 m, rec 0.540), rescuing wind-031 where 73/80 skill-v3 fell.',
        ),
        dict(
            slug='v3-wind-031',
            case_id='wind-031',
            ckpt=CKPT_V3,
            controller_type='graph',
            algo='ppo',
            steps=2949120,
            group='3 · Lateral (18/20) & Wind (18/20) Rescues Over skill-v3 + Back (18/20) & Calm (20/20)',
            base_label='Baseline 73/80 skill-v3 · wind-031',
            reason='Frozen 73/80 skill-v3 baseline on wind-031.',
        ),
        dict(
            slug='s4c-back-000',
            case_id='back-000',
            ckpt=s4_ckpt,
            controller_type='flywire-s4c-700m',
            algo='dagger+64d_ppo_amp',
            steps=steps,
            group='3 · Lateral (18/20) & Wind (18/20) Rescues Over skill-v3 + Back (18/20) & Calm (20/20)',
            base_label='Stage 4c FlyWire · back-000',
            reason='Part of 18/20 pure-proprioceptive back-push survivals (28.67 s mean).',
        ),
        dict(
            slug='s4c-calm-000',
            case_id='calm-000',
            ckpt=s4_ckpt,
            controller_type='flywire-s4c-700m',
            algo='dagger+64d_ppo_amp',
            steps=steps,
            group='3 · Lateral (18/20) & Wind (18/20) Rescues Over skill-v3 + Back (18/20) & Calm (20/20)',
            base_label='Stage 4c FlyWire · calm-000',
            reason='0.0% false gate triggers across 20/20 calm episodes: exact 30.00 s (+32.23 m mean) skill-v3 identity preserved.',
        ),
    ]


def _format_label(base_label: str, run_entry: dict) -> str:
    pf = run_entry['metrics']['physical_fall']
    end_t = run_entry['times'][-1]
    disp_x = run_entry['metrics']['pelvis_displacement'][0]
    if pf is None:
        end_pz = run_entry['telemetry'][-1].get('height', 1.0) if run_entry.get('telemetry') else 1.0
        if end_pz < 0.80:
            return f"{base_label} — FALLING AT HORIZON {end_t:.2f} s (pz={end_pz:.2f} m, {disp_x:+.2f} m)"
        return f"{base_label} — SURVIVED {end_t:.2f} s ({disp_x:+.2f} m)"
    return f"{base_label} — Fell at {pf['time']:.2f} s ({disp_x:+.2f} m)"


def _pick_entry(eval_json: Path, match_name: str | None = None) -> dict:
    ev = json.loads(eval_json.read_text())
    entries = list(ev.values())
    if match_name is not None:
        found = next((e for e in entries if Path(e['ckpt']).name == match_name), None)
        if found is not None:
            return found
    return max(entries, key=lambda e: (e['total_survived'], e['summary'].get('mixed', {}).get('survived', 0)))


def _summary_rows_html(
    eval_s4c: Path, showcase_s4c: Path,
    eval_s4b: Path, showcase_s4b: Path,
    eval_s4: Path, eval_r5: Path, showcase_r5: Path,
    ckpt_path: Path | None = None,
) -> str:
    v3_ref = dict(
        calm='20/20',
        wind='18/20',
        lateral='16/20',
        back='19/20',
        mixed='0/20',
        total='73/100',
        heavy='1/10 (<code>heavy-003-head_back_220N</code>)',
    )
    e_r5 = _pick_entry(eval_r5, 'teacher-final.pt')
    e_s4 = _pick_entry(eval_s4, 'student-rl-best.pt')
    e_s4b = _pick_entry(eval_s4b, 'student-dagger-best.pt')
    e_s4c = _pick_entry(eval_s4c, ckpt_path.name if ckpt_path is not None else 'student-rl-final.pt')
    sh_r5 = json.loads(showcase_r5.read_text()) if showcase_r5.exists() else {}
    sh_s4b = json.loads(showcase_s4b.read_text()) if showcase_s4b.exists() else {}
    sh_s4c = json.loads(showcase_s4c.read_text()) if showcase_s4c.exists() else {}

    def _cell(e: dict, c: str) -> str:
        s = e['summary'][c]
        return f"{s['survived']}/20 ({s['mean_t']:.2f} s, {s['disp_x']:+.2f} m)"

    out = []
    for c in ('calm', 'wind', 'lateral', 'back', 'mixed'):
        s_c = e_s4c['summary'][c]
        out.append(
            f"<tr><td><code>{c}</code> (n=20)</td>"
            f"<td>{v3_ref[c]}</td>"
            f"<td>{_cell(e_r5, c)}</td>"
            f"<td>{_cell(e_s4, c)}</td>"
            f"<td>{_cell(e_s4b, c)}</td>"
            f"<td><strong>{s_c['survived']}/20</strong> ({s_c['mean_t']:.2f} s, {s_c['disp_x']:+.2f} m, rec {s_c['rec_frac']:.3f}, knee {s_c['knee_rom']:.2f}, lift {s_c['foot_lift']:.3f} m)</td></tr>"
        )
    out.append(
        f"<tr><td><strong>Total Selection (n=100)</strong></td>"
        f"<td><strong>{v3_ref['total']}</strong></td>"
        f"<td>{e_r5['total_survived']}/100</td>"
        f"<td>{e_s4['total_survived']}/100</td>"
        f"<td>{e_s4b['total_survived']}/100</td>"
        f"<td><strong>{e_s4c['total_survived']}/100</strong> (it={e_s4c.get('iteration')})</td></tr>"
    )
    surv_c = [r['id'] for r in sh_s4c.get('rows', []) if r['survived']]
    out.append(
        f"<tr><td><strong>Heavy Showcase (n=10)</strong></td>"
        f"<td>{v3_ref['heavy']}</td>"
        f"<td>{sh_r5.get('survived', 0)}/10</td>"
        f"<td>0/10</td>"
        f"<td>{sh_s4b.get('survived', 0)}/10</td>"
        f"<td><strong>{sh_s4c.get('survived', 0)}/{sh_s4c.get('total', 10)}</strong> "
        f"(<code>{html.escape(', '.join(surv_c) if surv_c else 'none')}</code>)</td></tr>"
    )
    return ''.join(out)


def build_s4_review_html(
    review_path: Path,
    viewer_path: Path,
    runs: list[dict],
    eval_s4c: Path,
    showcase_s4c: Path,
    eval_s4b: Path,
    showcase_s4b: Path,
    eval_s4: Path,
    eval_r5: Path,
    showcase_r5: Path,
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
            f'href="{m_rel}">▶ Open 4-Run 700-Muscle Close-Up Viewer (heavy-000, lateral-020, lateral-040, wind-031)</a>'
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
    bench_html = _summary_rows_html(
        eval_s4c, showcase_s4c, eval_s4b, showcase_s4b, eval_s4, eval_r5, showcase_r5, ckpt_path=ckpt_path,
    )
    review_path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Stage 4c Pure-Proprioceptive FlyWire Connectome (75/100 + 3/10 Heavy)</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:1320px;margin:2.5rem auto;padding:0 1.2rem;background:#0d141b;color:#e1ecf2}}a{{color:#7be1ca}}h1,h2{{letter-spacing:-.02em}}table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem;font-size:.92rem}}th,td{{text-align:left;padding:.6rem .75rem;border-bottom:1px solid #2a3c49}}.cta{{display:inline-block;padding:.65rem 1.1rem;background:#234e49;border:1px solid #5cc9b4;border-radius:8px;color:#ddfff7;text-decoration:none;font-weight:600;margin:.25rem 0}}</style>
<h1>Human Fly · Stage 4c Pure-Proprioceptive FlyWire Connectome (<code>75/100</code> + <code>3/10 Heavy</code>) vs <code>73/80 skill-v3</code></h1>
<p><a class="cta" href="{viewer_rel}">▶ Open {len(runs)}-Run Interactive 3D Replay Viewer (Skeletal + Force Arrows + Mechanics)</a>{muscles_btn}</p>
<p>Side-by-side replays comparing <strong><code>flywire_distill_s4c/student-rl-final.pt</code></strong> (<code>skill_version=11</code>: frozen <code>73/80 skill-v3</code> calm base + pure-proprioceptive hysteresis latch + 64-D FlyWire connectome pathway decoding all <strong>700 individual muscles</strong>, ZERO privileged force/impulse/hit inputs and ZERO <code>MuscleMapper</code>) against frozen <code>73/80 skill-v3</code>.</p>
<p style="background:#15222d;border-left:4px solid #5cc9b4;padding:.65rem .9rem;border-radius:4px"><strong>Repeatability vs Fragility Note:</strong> Wide-basin rescues (<code>heavy-000</code>, <code>heavy-003</code>, <code>lateral-020</code>, <code>lateral-040</code>, <code>wind-031</code>, <code>back-000</code>, and <code>calm-000</code>) survive the full <code>30.00 s</code> on both GPU-dense and single-thread CPU-sparse playback (shown in the 4-run 700-muscle close-up viewer: <code>s4c-heavy-000</code>, <code>s4c-lateral-020</code>, <code>s4c-lateral-040</code>, <code>s4c-wind-031</code>). Borderline high-impulse episodes <code>mixed-080</code> and <code>heavy-001</code> survive <code>30.00 s</code> in GPU-dense <code>eval_v2</code>/<code>showcase</code> and multi-thread CPU-sparse evaluation, yet sit near a <code>1e-7</code> floating-point reduction boundary that alters contact evolution during single-thread CPU viewer recording.</p>
<h2>Selection Benchmark Progression (<code>v2 selection</code>, n=20/condition)</h2>
<table><thead><tr><th>Condition</th><th><code>skill-v3</code> (pure proprio)</th><th>Stage 3 <code>r5</code> Teacher (privileged)</th><th>Stage 4 (138-grp)</th><th>Stage 4b (DAgger 700-m)</th><th>Stage 4c (<code>student-rl-final it=157</code>)</th></tr></thead><tbody>{bench_html}</tbody></table>
<h2>Recorded Runs in the 3D Viewer</h2>
<table><thead><tr><th>Scenario Group</th><th>Controller</th><th>Run</th><th>Recorded Outcome</th><th>Net Forward Disp</th></tr></thead><tbody>{rows_html}</tbody></table>
</html>
""")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', type=Path, default=DEFAULT_S4C_CKPT)
    p.add_argument('--eval-json', type=Path, default=DEFAULT_S4C_EVAL)
    p.add_argument('--showcase-json', type=Path, default=DEFAULT_S4C_SHOWCASE)
    p.add_argument('--s4b-eval-json', type=Path, default=DEFAULT_S4B_EVAL)
    p.add_argument('--s4b-showcase-json', type=Path, default=DEFAULT_S4B_SHOWCASE)
    p.add_argument('--s4-eval-json', type=Path, default=DEFAULT_S4_EVAL)
    p.add_argument('--r5-eval-json', type=Path, default=DEFAULT_R5_EVAL)
    p.add_argument('--r5-showcase-json', type=Path, default=DEFAULT_R5_SHOWCASE)
    p.add_argument('--cases', type=Path, default=ROOT / 'artifacts/verification/common-native-review-v2-20261127/cases.json')
    p.add_argument('--init-states-npz', type=Path, default=DEFAULT_INIT_STATES_NPZ)
    p.add_argument('--selection-report', type=Path, default=DEFAULT_SELECTION_REPORT)
    p.add_argument('--output', type=Path, default=ROOT / 'artifacts/three-viewer-flywire-s4-20261213')
    p.add_argument('--review', type=Path, default=ROOT / 'artifacts/flywire-s4-review-20261213/index.html')
    p.add_argument('--muscles-output', type=Path, default=ROOT / 'artifacts/three-viewer-flywire-s4-muscles-20261213')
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
    ck_steps = int(ck_meta.get('steps', 5144576))

    sel_ids = {r['id'] for r in json.loads(args.selection_report.read_text())['rows']}
    all_cases = json.loads(args.cases.read_text())['cases']
    sel_cases = [c for c in all_cases if c['id'] in sel_ids]
    calm_sel = [c for c in sel_cases if c['condition'] == 'calm']
    cases_by_id = {c['id']: c for c in sel_cases}
    for hc in _build_heavy_showcase_cases(calm_sel):
        cases_by_id[hc['id']] = hc

    world = InitStateReviewWorld(args.init_states_npz)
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
        build_s4_review_html(
            args.review, args.output, runs,
            args.eval_json, args.showcase_json,
            args.s4b_eval_json, args.s4b_showcase_json,
            args.s4_eval_json, args.r5_eval_json, args.r5_showcase_json,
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
        '<h1>Walking lab · Stage 4c Pure-Proprioceptive FlyWire Connectome (75/100 + 3/10 Heavy) vs 73/80 Skill-v3</h1>'
        '<p class="intro">Compare the distilled pure-proprioceptive 700-muscle FlyWire student (mixed-080 30 s rescue, 3/10 Heavy Showcase head strikes, 18/20 lateral/wind/back) against frozen 73/80 skill-v3.</p>',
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
    page = template.replace(
        '__RUN_DATA__',
        json.dumps(_sanitize_json(payload), separators=(',', ':'), allow_nan=False).replace('<', '\\u003c'),
    )
    page = page.replace('__VIEWER_BUNDLE__', bundle.replace('</script', '<\\/script'))
    (args.output / 'index.html').write_text(page)
    shutil.copy2(ROOT / 'web/viewer/node_modules/three/LICENSE', args.output / 'THREE-LICENSE.txt')
    if (ROOT / 'web/viewer/FLYBODY-LICENSE.txt').exists():
        shutil.copy2(ROOT / 'web/viewer/FLYBODY-LICENSE.txt', args.output / 'FLYBODY-LICENSE.txt')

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
