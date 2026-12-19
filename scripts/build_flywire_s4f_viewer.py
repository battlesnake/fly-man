"""Build standalone 3D Walking Lab viewer for Stage 4f Full-Shoulder-Swing FlyWire Connectome
(`flywire_distill_s4f_v1/student-bridge-rl-best.pt`, `skill_version=13`, 74/100 v2 selection + 20/20 calm
+ 3/10 Heavy Showcase + 1/8 Multi-Hit Gauntlet, ZERO MuscleMapper and ZERO external force/impulse/hit inputs)
side-by-side against Stage 4e (`s4e_v2`), plus all 8 Multi-Hit Gauntlet runs with non-clipping fly-swatter visuals.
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
import torch

from human_fly.common_evaluation import HORIZON
from human_fly.measurements import AlignedBalanceSampler
from human_fly.runtime import ROOT, ZONE
from human_fly.stage0 import sha256
from scripts.build_bal4_viewer import record_viewer_episode
from scripts.build_flywire_s4_viewer import (
    DEFAULT_INIT_STATES_NPZ,
    DEFAULT_SELECTION_REPORT,
    InitStateReviewWorld,
    _format_label,
    _pick_entry,
)
from scripts.gpu_dapg import load_graph_student
from scripts.train_standalone_teacher import _build_heavy_showcase_cases, _build_multi_hit_gauntlet_cases

DEFAULT_S4F_CKPT = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4f_v1/student-bridge-rl-best.pt')
DEFAULT_S4F_EVAL = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4f_v1/eval_v2.json')
DEFAULT_S4F_SHOWCASE = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4f_v1/eval_heavy.json')
DEFAULT_S4F_GAUNTLET = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4f_v1/eval_gauntlet.json')
DEFAULT_S4E_CKPT = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4e_v2/student-bridge-dagger-best.pt')
DEFAULT_S4E_EVAL = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4e_v2/eval_v2.json')
DEFAULT_S4E_SHOWCASE = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4e_v2/eval_heavy_dagbest.json')
DEFAULT_S4E_GAUNTLET = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4e_v2/eval_gauntlet_dagbest.json')


def make_viewer_specs(s4f_ckpt: str, s4f_steps: int, s4e_ckpt: str, s4e_steps: int) -> list[dict]:
    """17 runs: 4 Stage 4f vs Stage 4e pairs, all 8 Multi-Hit Gauntlet runs, and calm-000."""
    g1 = '1 · Stage 4f vs Stage 4e Shoulder-Swing Fix (74/100 + 3/10 Heavy)'
    g2 = '2 · Multi-Hit Gauntlet (Varied Intervals & Varied Directions · Stage 4f)'
    g3 = '3 · Multi-Hit Gauntlet (Same Spot & Same Direction Repeats · Stage 4f)'
    g4 = '4 · Preserved Calm Identity (20/20, 0.0 Delta vs skill-v3)'
    return [
        dict(
            slug='s4f-heavy-003',
            case_id='heavy-003-head_back_220N',
            ckpt=s4f_ckpt,
            controller_type='flywire-s4f-700m-3mode',
            algo='3mode_fullswing_dagger+ppo_amp',
            steps=s4f_steps,
            group=g1,
            base_label='Stage 4f FlyWire · heavy-003 (+220 N back-of-head)',
            reason='Full-amplitude shoulder swing + upright return-to-walk (GPU eval: up=0.977, hdf=-0.046, +35.61 m; zero external force inputs).',
        ),
        dict(
            slug='s4e-heavy-003',
            case_id='heavy-003-head_back_220N',
            ckpt=s4e_ckpt,
            controller_type='flywire-s4e-700m-3mode',
            algo='3mode_natgait_dagger',
            steps=s4e_steps,
            group=g1,
            base_label='Stage 4e FlyWire · heavy-003 (+220 N back-of-head)',
            reason='Stage 4e baseline: upright torso and anti-phase arm direction, but small shoulder swing amplitude (hand_diff90=0.287 m) and left arm close to torso.',
        ),
        dict(
            slug='s4f-heavy-002',
            case_id='heavy-002-head_hook_right_260N',
            ckpt=s4f_ckpt,
            controller_type='flywire-s4f-700m-3mode',
            algo='3mode_fullswing_dagger+ppo_amp',
            steps=s4f_steps,
            group=g1,
            base_label='Stage 4f FlyWire · heavy-002 (260 N right hook)',
            reason='Full 30.00 s survival under 260 N right diagonal head hook with full shoulder swing (GPU eval: up=0.972, hdf=-0.023, +29.07 m).',
        ),
        dict(
            slug='s4e-heavy-002',
            case_id='heavy-002-head_hook_right_260N',
            ckpt=s4e_ckpt,
            controller_type='flywire-s4e-700m-3mode',
            algo='3mode_natgait_dagger',
            steps=s4e_steps,
            group=g1,
            base_label='Stage 4e FlyWire · heavy-002 (260 N right hook)',
            reason='Stage 4e baseline under identical 260 N right diagonal head hook.',
        ),
        dict(
            slug='s4f-lateral-040',
            case_id='lateral-040',
            ckpt=s4f_ckpt,
            controller_type='flywire-s4f-700m-3mode',
            algo='3mode_fullswing_dagger+ppo_amp',
            steps=s4f_steps,
            group=g1,
            base_label='Stage 4f FlyWire · lateral-040',
            reason='Unlocked post-recovery shoulder swing & symmetric abduction vs Stage 4e (18/20 lateral survival, up=0.977, hdf=-0.048).',
        ),
        dict(
            slug='s4e-lateral-040',
            case_id='lateral-040',
            ckpt=s4e_ckpt,
            controller_type='flywire-s4e-700m-3mode',
            algo='3mode_natgait_dagger',
            steps=s4e_steps,
            group=g1,
            base_label='Stage 4e FlyWire · lateral-040',
            reason='Stage 4e baseline on lateral-040 (small 0.278 m hand swing, left shoulder pinned at -1.8 deg).',
        ),
        dict(
            slug='s4f-wind-031',
            case_id='wind-031',
            ckpt=s4f_ckpt,
            controller_type='flywire-s4f-700m-3mode',
            algo='3mode_fullswing_dagger+ppo_amp',
            steps=s4f_steps,
            group=g1,
            base_label='Stage 4f FlyWire · wind-031',
            reason='Part of 18/20 wind survivals (up=0.977, hdf=-0.045, pz=0.928) with restored natural shoulder swing.',
        ),
        dict(
            slug='s4e-wind-031',
            case_id='wind-031',
            ckpt=s4e_ckpt,
            controller_type='flywire-s4e-700m-3mode',
            algo='3mode_natgait_dagger',
            steps=s4e_steps,
            group=g1,
            base_label='Stage 4e FlyWire · wind-031',
            reason='Stage 4e baseline on wind-031.',
        ),
        dict(
            slug='s4f-gauntlet-000',
            case_id='gauntlet-000-varied_4hit_head_combo',
            ckpt=s4f_ckpt,
            controller_type='flywire-s4f-700m-3mode',
            algo='3mode_fullswing_dagger+ppo_amp',
            steps=s4f_steps,
            group=g2,
            base_label='Stage 4f · gauntlet-000 (4 varied head hits)',
            reason='4 heavy head_neck strikes across 4 directions at t=2.2 s, 6.0 s, 9.5 s, 15.0 s (-210 / +230 / +200 / -230 N).',
        ),
        dict(
            slug='s4f-gauntlet-001',
            case_id='gauntlet-001-varied_5hit_mixed_body',
            ckpt=s4f_ckpt,
            controller_type='flywire-s4f-700m-3mode',
            algo='3mode_fullswing_dagger+ppo_amp',
            steps=s4f_steps,
            group=g2,
            base_label='Stage 4f · gauntlet-001 (5 mixed-body hits)',
            reason='5 hits across head_neck, humerus_r, thoracic1, head_neck, humerus_l; Stage 4f GPU eval survived 30.00 s (+30.59 m, up=0.973).',
        ),
        dict(
            slug='s4f-gauntlet-002',
            case_id='gauntlet-002-rapid_3hit_flurry',
            ckpt=s4f_ckpt,
            controller_type='flywire-s4f-700m-3mode',
            algo='3mode_fullswing_dagger+ppo_amp',
            steps=s4f_steps,
            group=g2,
            base_label='Stage 4f · gauntlet-002 (rapid 3-hit flurry)',
            reason='Rapid back-to-back 3-hit flurry at t=2.2 s, 4.1 s, 6.4 s (-210 N head_neck, 135 N thoracic1, 206 N head_neck).',
        ),
        dict(
            slug='s4f-gauntlet-003',
            case_id='gauntlet-003-wide_4hit_marathon',
            ckpt=s4f_ckpt,
            controller_type='flywire-s4f-700m-3mode',
            algo='3mode_fullswing_dagger+ppo_amp',
            steps=s4f_steps,
            group=g2,
            base_label='Stage 4f · gauntlet-003 (wide 4-hit marathon)',
            reason='4 heavy strikes spaced 6 s apart across t=2.2 s, 8.0 s, 14.0 s, 20.5 s.',
        ),
        dict(
            slug='s4f-gauntlet-004',
            case_id='gauntlet-004-same_head_jab_4x',
            ckpt=s4f_ckpt,
            controller_type='flywire-s4f-700m-3mode',
            algo='3mode_fullswing_dagger+ppo_amp',
            steps=s4f_steps,
            group=g3,
            base_label='Stage 4f · gauntlet-004 (4x same -220 N head jab)',
            reason='4 repeated -220 N frontal head_neck jabs at t=2.2 s, 6.8 s, 12.0 s, 17.8 s.',
        ),
        dict(
            slug='s4f-gauntlet-005',
            case_id='gauntlet-005-same_head_right_hook_4x',
            ckpt=s4f_ckpt,
            controller_type='flywire-s4f-700m-3mode',
            algo='3mode_fullswing_dagger+ppo_amp',
            steps=s4f_steps,
            group=g3,
            base_label='Stage 4f · gauntlet-005 (4x same +235 N right hook)',
            reason='4 repeated +235 N lateral right-hook head_neck strikes at t=2.2 s, 7.2 s, 12.8 s, 18.5 s.',
        ),
        dict(
            slug='s4f-gauntlet-006',
            case_id='gauntlet-006-same_head_back_4x',
            ckpt=s4f_ckpt,
            controller_type='flywire-s4f-700m-3mode',
            algo='3mode_fullswing_dagger+ppo_amp',
            steps=s4f_steps,
            group=g3,
            base_label='Stage 4f · gauntlet-006 (4x same +210 N back-of-head)',
            reason='4 repeated +210 N back-of-head strikes at t=2.2 s, 6.8 s, 11.8 s, 17.2 s.',
        ),
        dict(
            slug='s4f-gauntlet-007',
            case_id='gauntlet-007-same_lateral_torso_5x',
            ckpt=s4f_ckpt,
            controller_type='flywire-s4f-700m-3mode',
            algo='3mode_fullswing_dagger+ppo_amp',
            steps=s4f_steps,
            group=g3,
            base_label='Stage 4f · gauntlet-007 (5x same +110 N torso hit)',
            reason='5 repeated +110 N lateral thoracic1 strikes at t=2.2 s, 5.2 s, 9.4 s, 14.5 s, 20.5 s.',
        ),
        dict(
            slug='s4f-calm-000',
            case_id='calm-000',
            ckpt=s4f_ckpt,
            controller_type='flywire-s4f-700m-3mode',
            algo='3mode_fullswing_dagger+ppo_amp',
            steps=s4f_steps,
            group=g4,
            base_label='Stage 4f FlyWire · calm-000',
            reason='0.000 false gate triggers across all 20/20 calm episodes: bit-for-bit 0.0 delta skill-v3 calm walking preserved.',
        ),
    ]


def _post_str(s: dict) -> str:
    if s.get('post_up') is None:
        return '-'
    return (
        f"up={s['post_up']:.3f}, hdf={s['post_hdf']:+.3f}, "
        f"ub={s['post_ub']:.1f}, pz={s['post_pz']:.3f}, upr={s['post_upright_frac']:.2f}"
    )


def _summary_rows_html(
    eval_s4f: Path, showcase_s4f: Path, gauntlet_s4f: Path,
    eval_s4e: Path, showcase_s4e: Path, gauntlet_s4e: Path,
    s4f_ckpt: Path, s4e_ckpt: Path,
) -> str:
    v3_ref = dict(
        calm='20/20 (32.2 m)',
        wind='18/20',
        lateral='16/20',
        back='19/20',
        mixed='0/20',
        total='73/100',
        heavy='1/10 (<code>heavy-003</code>)',
        gauntlet='untested',
    )
    e_s4e = _pick_entry(eval_s4e, s4e_ckpt.name)
    e_s4f = _pick_entry(eval_s4f, s4f_ckpt.name)
    sh_s4e = json.loads(showcase_s4e.read_text()) if showcase_s4e.exists() else {}
    sh_s4f = json.loads(showcase_s4f.read_text()) if showcase_s4f.exists() else {}
    gt_s4e = json.loads(gauntlet_s4e.read_text()) if gauntlet_s4e.exists() else {}
    gt_s4f = json.loads(gauntlet_s4f.read_text()) if gauntlet_s4f.exists() else {}

    out = []
    for c in ('calm', 'wind', 'lateral', 'back', 'mixed'):
        s_e = e_s4e['summary'][c]
        s_f = e_s4f['summary'][c]
        out.append(
            f"<tr><td><code>{c}</code> (n=20)</td>"
            f"<td>{v3_ref[c]}</td>"
            f"<td>{s_e['survived']}/20 ({s_e['mean_t']:.2f} s, {s_e['disp_x']:+.2f} m, gate {s_e['rec_frac']:.3f})"
            f"<br><small>{_post_str(s_e)}</small></td>"
            f"<td><strong>{s_f['survived']}/20</strong> ({s_f['mean_t']:.2f} s, {s_f['disp_x']:+.2f} m, gate {s_f['rec_frac']:.3f})"
            f"<br><small>{_post_str(s_f)}</small></td></tr>"
        )
    out.append(
        f"<tr><td><strong>Total Selection (n=100)</strong></td>"
        f"<td><strong>{v3_ref['total']}</strong></td>"
        f"<td><strong>{e_s4e['total_survived']}/100</strong> (it={e_s4e.get('iteration')})</td>"
        f"<td><strong>{e_s4f['total_survived']}/100</strong> (it={e_s4f.get('iteration')})</td></tr>"
    )
    surv_e = [r['id'] for r in sh_s4e.get('rows', []) if r['survived']]
    surv_f = [r['id'] for r in sh_s4f.get('rows', []) if r['survived']]
    out.append(
        f"<tr><td><strong>Heavy Showcase (n=10)</strong></td>"
        f"<td>{v3_ref['heavy']}</td>"
        f"<td><strong>{sh_s4e.get('survived', 0)}/{sh_s4e.get('total', 10)}</strong> "
        f"(<code>{html.escape(', '.join(surv_e) if surv_e else 'none')}</code>)</td>"
        f"<td><strong>{sh_s4f.get('survived', 0)}/{sh_s4f.get('total', 10)}</strong> "
        f"(<code>{html.escape(', '.join(surv_f) if surv_f else 'none')}</code>)</td></tr>"
    )
    gs_e = [r['id'] for r in gt_s4e.get('rows', []) if r['survived']]
    gs_f = [r['id'] for r in gt_s4f.get('rows', []) if r['survived']]
    out.append(
        f"<tr><td><strong>Multi-Hit Gauntlet (n=8)</strong></td>"
        f"<td>{v3_ref['gauntlet']}</td>"
        f"<td><strong>{gt_s4e.get('survived', 0)}/{gt_s4e.get('total', 8)}</strong> "
        f"(<code>{html.escape(', '.join(gs_e) if gs_e else 'none')}</code>)</td>"
        f"<td><strong>{gt_s4f.get('survived', 0)}/{gt_s4f.get('total', 8)}</strong> "
        f"(<code>{html.escape(', '.join(gs_f) if gs_f else 'none')}</code>)</td></tr>"
    )
    return ''.join(out)


def build_s4f_review_html(
    review_path: Path,
    viewer_path: Path,
    runs: list[dict],
    eval_s4f: Path, showcase_s4f: Path, gauntlet_s4f: Path,
    eval_s4e: Path, showcase_s4e: Path, gauntlet_s4e: Path,
    s4f_ckpt: Path, s4e_ckpt: Path,
) -> None:
    review_path.parent.mkdir(parents=True, exist_ok=True)
    viewer_rel = html.escape(os.path.relpath(viewer_path / 'index.html', review_path.parent), quote=True)
    rows_parts = []
    for r in runs:
        pf = r['metrics']['physical_fall']
        out_str = f"<strong>Survived {r['times'][-1]:.2f} s</strong>" if pf is None else f"Fell at {pf['time']:.2f} s"
        ctrl = r['metrics'].get('controller_type', 'graph')
        rows_parts.append(
            f"<tr><td>{html.escape(r['group'])}</td><td><code>{html.escape(ctrl)}</code></td>"
            f"<td>{html.escape(r['label'])}</td><td>{out_str}</td>"
            f"<td>{r['metrics']['pelvis_displacement'][0]:+.2f} m</td></tr>"
        )
    rows_html = ''.join(rows_parts)
    bench_html = _summary_rows_html(
        eval_s4f, showcase_s4f, gauntlet_s4f, eval_s4e, showcase_s4e, gauntlet_s4e, s4f_ckpt, s4e_ckpt,
    )
    review_path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Stage 4f Full-Shoulder-Swing Return-to-Walk (74/100 + 3/10 Heavy)</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:1360px;margin:2.5rem auto;padding:0 1.2rem;background:#0d141b;color:#e1ecf2}}a{{color:#7be1ca}}h1,h2{{letter-spacing:-.02em}}table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem;font-size:.92rem}}th,td{{text-align:left;padding:.6rem .75rem;border-bottom:1px solid #2a3c49;vertical-align:top}}.cta{{display:inline-block;padding:.65rem 1.1rem;background:#234e49;border:1px solid #5cc9b4;border-radius:8px;color:#ddfff7;text-decoration:none;font-weight:600;margin:.25rem 0}}</style>
<h1>Human Fly · Stage 4f Full-Shoulder-Swing FlyWire Connectome (<code>74/100</code> + <code>3/10 Heavy</code>)</h1>
<p><a class="cta" href="{viewer_rel}">▶ Open {len(runs)}-Run Interactive 3D Replay Viewer (Non-Clipping Fly-Swatter + Fruit-Fly Head)</a></p>
<p>Pure-proprioceptive FlyWire Connectome <strong><code>flywire_distill_s4f_v1/student-bridge-rl-best.pt</code></strong> (<code>skill_version=13</code>, ZERO external force/impulse/hit inputs, ZERO <code>MuscleMapper</code> at runtime) distilled from <code>bridge_walk_v7/bridge-final.pt</code>, compared side-by-side against Stage 4e (<code>s4e_v2</code>) plus all 8 <strong>Multi-Hit Gauntlet</strong> scenarios and upgraded non-clipping surface-contact fly-swatter visuals.</p>
<p style="background:#15222d;border-left:4px solid #5cc9b4;padding:.65rem .9rem;border-radius:4px"><strong>What Changed vs Stage 4e:</strong> Unlocked full-amplitude shoulder swing and symmetric abduction (<code>arm_min_span / 0.34</code>, backswing behind pelvis, unsaturated <code>0.15</code> arm-leg cross-term, and <code>r_sh_elv</code> shoulder elevation off the ribcage), bringing <code>v2 selection</code> from <code>72/100</code> to <code>74/100</code> (with <code>1/20 mixed</code>), restoring <code>3/10 Heavy Showcase</code> (<code>heavy-000/002/003</code>), and embedding the non-clipping surface-offset fly-swatter with contact burst glow in <code>web/viewer/viewer.js</code>.</p>
<h2>Selection, Heavy Showcase &amp; Multi-Hit Gauntlet Progression (<code>v2 held-out</code> remains sealed)</h2>
<table><thead><tr><th>Condition</th><th><code>skill-v3</code> (proprio)</th><th>Stage 4e (<code>s4e_v2 dagger-best it=33</code>)</th><th>Stage 4f (<code>s4f_v1 rl-best it=37</code>)</th></tr></thead><tbody>{bench_html}</tbody></table>
<h2>Recorded Runs in the 3D Viewer</h2>
<table><thead><tr><th>Scenario Group</th><th>Controller</th><th>Run</th><th>Recorded Outcome</th><th>Net Forward Disp</th></tr></thead><tbody>{rows_html}</tbody></table>
</html>
""")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', type=Path, default=DEFAULT_S4F_CKPT)
    p.add_argument('--s4e-ckpt', type=Path, default=DEFAULT_S4E_CKPT)
    p.add_argument('--eval-json', type=Path, default=DEFAULT_S4F_EVAL)
    p.add_argument('--showcase-json', type=Path, default=DEFAULT_S4F_SHOWCASE)
    p.add_argument('--gauntlet-json', type=Path, default=DEFAULT_S4F_GAUNTLET)
    p.add_argument('--s4e-eval-json', type=Path, default=DEFAULT_S4E_EVAL)
    p.add_argument('--s4e-showcase-json', type=Path, default=DEFAULT_S4E_SHOWCASE)
    p.add_argument('--s4e-gauntlet-json', type=Path, default=DEFAULT_S4E_GAUNTLET)
    p.add_argument('--cases', type=Path, default=ROOT / 'artifacts/verification/common-native-review-v2-20261127/cases.json')
    p.add_argument('--init-states-npz', type=Path, default=DEFAULT_INIT_STATES_NPZ)
    p.add_argument('--selection-report', type=Path, default=DEFAULT_SELECTION_REPORT)
    p.add_argument('--output', type=Path, default=ROOT / 'artifacts/three-viewer-flywire-s4f-20261216')
    p.add_argument('--review', type=Path, default=ROOT / 'artifacts/flywire-s4f-review-20261216/index.html')
    p.add_argument('--hide-tendons', action='store_true')
    p.add_argument('--horizon-ticks', type=int, default=HORIZON)
    p.add_argument('--slugs', nargs='*', default=None)
    p.add_argument('--skip-review', action='store_true')
    args = p.parse_args()

    started = time.perf_counter()
    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    s4f_meta = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    s4e_meta = torch.load(args.s4e_ckpt, map_location='cpu', weights_only=False)
    s4f_steps = int(s4f_meta.get('steps', 2260992))
    s4e_steps = int(s4e_meta.get('steps', 1081344))

    sel_ids = {r['id'] for r in json.loads(args.selection_report.read_text())['rows']}
    all_cases = json.loads(args.cases.read_text())['cases']
    sel_cases = [c for c in all_cases if c['id'] in sel_ids]
    calm_sel = [c for c in sel_cases if c['condition'] == 'calm']
    cases_by_id = {c['id']: c for c in sel_cases}
    for hc in _build_heavy_showcase_cases(calm_sel) + _build_multi_hit_gauntlet_cases(calm_sel):
        cases_by_id[hc['id']] = hc

    world = InitStateReviewWorld(args.init_states_npz)
    m = world.model
    sampler = AlignedBalanceSampler(SimpleNamespace(model=m, data=world.data, pelvis_id=m.body('pelvis').id))
    scene = mujoco.MjvScene(m, maxgeom=10000)
    option, camera = mujoco.MjvOption(), mujoco.MjvCamera()
    if args.hide_tendons:
        option.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False

    all_specs = make_viewer_specs(str(args.ckpt), s4f_steps, str(args.s4e_ckpt), s4e_steps)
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
        print(f"Rendered {spec['slug']:18s}: {run_entry['label']}", flush=True)

    if not args.skip_review:
        build_s4f_review_html(
            args.review, args.output, runs,
            args.eval_json, args.showcase_json, args.gauntlet_json,
            args.s4e_eval_json, args.s4e_showcase_json, args.s4e_gauntlet_json,
            args.ckpt, args.s4e_ckpt,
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
        '<h1>Walking lab · Stage 4f Full-Shoulder-Swing FlyWire Connectome · Non-Clipping Swatter</h1>'
        '<p class="intro">Stage 4f (74/100, 20/20 calm, 3/10 Heavy, 1/8 Multi-Hit Gauntlet) vs Stage 4e across heavy head strikes, lateral-040, wind-031, plus 8 Multi-Hit Gauntlet combos.</p>',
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
    if (ROOT / 'web/viewer/FLYBODY-LICENSE.txt').exists():
        shutil.copy2(ROOT / 'web/viewer/FLYBODY-LICENSE.txt', args.output / 'FLYBODY-LICENSE.txt')

    ckpt_hashes = {ckpt: sha256(Path(ckpt) if Path(ckpt).is_absolute() else (ROOT / ckpt)) for ckpt in sorted(actors)}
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
