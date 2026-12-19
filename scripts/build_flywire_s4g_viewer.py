"""Build standalone 3D Walking Lab viewer for Stage 4g Symmetric-Cadence FlyWire Connectome
(`out_s4g_v4/student-bridge-dagger-best.pt`, `skill_version=13`, 74/100 v2 selection + 20/20 calm
+ 3/10 Heavy Showcase + 1/8 Multi-Hit Gauntlet, ZERO MuscleMapper and ZERO external force/impulse/hit inputs)
side-by-side against Stage 4f (`s4f_v1`), plus all 8 Multi-Hit Gauntlet runs with non-clipping fly-swatter visuals.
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

DEFAULT_S4G_CKPT = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/out_s4g_v4/student-bridge-dagger-best.pt')
DEFAULT_S4G_EVAL = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/out_s4g_v4/eval_v2.json')
DEFAULT_S4G_SHOWCASE = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/out_s4g_v4/eval_heavy.json')
DEFAULT_S4G_GAUNTLET = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/out_s4g_v4/eval_gauntlet.json')
DEFAULT_S4F_CKPT = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4f_v1/student-bridge-rl-best.pt')
DEFAULT_S4F_EVAL = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4f_v1/eval_v2.json')
DEFAULT_S4F_SHOWCASE = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4f_v1/eval_heavy.json')
DEFAULT_S4F_GAUNTLET = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4f_v1/eval_gauntlet.json')


def make_viewer_specs(s4g_ckpt: str, s4g_steps: int, s4f_ckpt: str, s4f_steps: int) -> list[dict]:
    """19 runs: 5 Stage 4g vs Stage 4f pairs, all 8 Multi-Hit Gauntlet runs, and calm-000."""
    g1 = '1 · Stage 4g vs Stage 4f Gait Symmetry & Cadence Fix (74/100 + 3/10 Heavy)'
    g2 = '2 · Multi-Hit Gauntlet (Varied Intervals & Varied Directions · Stage 4g)'
    g3 = '3 · Multi-Hit Gauntlet (Same Spot & Same Direction Repeats · Stage 4g)'
    g4 = '4 · Preserved Calm Identity (20/20, 0.0 Delta vs skill-v3)'
    return [
        dict(
            slug='s4g-heavy-003',
            case_id='heavy-003-head_back_220N',
            ckpt=s4g_ckpt,
            controller_type='flywire-s4g-700m-3mode',
            algo='3mode_symcadence_dagger',
            steps=s4g_steps,
            group=g1,
            base_label='Stage 4g FlyWire · heavy-003 (+220 N back-of-head)',
            reason='Symmetric post-hit gait (stance_asym 0.143 -> 0.006, cadence 1.56 -> 1.22 Hz) + full shoulder swing under +220 N back-of-head strike (up=0.986, hdf=-0.055, +25.99 m).',
        ),
        dict(
            slug='s4f-heavy-003',
            case_id='heavy-003-head_back_220N',
            ckpt=s4f_ckpt,
            controller_type='flywire-s4f-700m-3mode',
            algo='3mode_fullswing_dagger+ppo_amp',
            steps=s4f_steps,
            group=g1,
            base_label='Stage 4f FlyWire · heavy-003 (+220 N back-of-head)',
            reason='Stage 4f baseline: upright torso and full shoulder swing, but fast 1.52–1.56 Hz limping cadence (stance R: 0.72–0.75 vs L: 0.60–0.61).',
        ),
        dict(
            slug='s4g-heavy-000',
            case_id='heavy-000-head_jab_240N',
            ckpt=s4g_ckpt,
            controller_type='flywire-s4g-700m-3mode',
            algo='3mode_symcadence_dagger',
            steps=s4g_steps,
            group=g1,
            base_label='Stage 4g FlyWire · heavy-000 (-240 N frontal jab)',
            reason='Full 30.00 s survival under -240 N frontal head_neck jab returning to balanced symmetric walking (up=0.986, hdf=-0.051, +25.02 m).',
        ),
        dict(
            slug='s4f-heavy-000',
            case_id='heavy-000-head_jab_240N',
            ckpt=s4f_ckpt,
            controller_type='flywire-s4f-700m-3mode',
            algo='3mode_fullswing_dagger+ppo_amp',
            steps=s4f_steps,
            group=g1,
            base_label='Stage 4f FlyWire · heavy-000 (-240 N frontal jab)',
            reason='Stage 4f baseline under identical -240 N frontal head_neck jab.',
        ),
        dict(
            slug='s4g-heavy-002',
            case_id='heavy-002-head_hook_right_260N',
            ckpt=s4g_ckpt,
            controller_type='flywire-s4g-700m-3mode',
            algo='3mode_symcadence_dagger',
            steps=s4g_steps,
            group=g1,
            base_label='Stage 4g FlyWire · heavy-002 (260 N right hook)',
            reason='Full 30.00 s survival under 260 N right diagonal head hook with zero external hit inputs (GPU eval: up=0.967, pz=0.897, +17.19 m).',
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
            reason='Stage 4f baseline under identical 260 N right diagonal head hook.',
        ),
        dict(
            slug='s4g-lateral-040',
            case_id='lateral-040',
            ckpt=s4g_ckpt,
            controller_type='flywire-s4g-700m-3mode',
            algo='3mode_symcadence_dagger',
            steps=s4g_steps,
            group=g1,
            base_label='Stage 4g FlyWire · lateral-040',
            reason='Eliminated post-recovery limp and unlocked balanced left/right shoulder abduction (0.564 / 0.422) vs Stage 4f (0.388 / 0.176).',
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
            reason='Stage 4f baseline on lateral-040.',
        ),
        dict(
            slug='s4g-wind-031',
            case_id='wind-031',
            ckpt=s4g_ckpt,
            controller_type='flywire-s4g-700m-3mode',
            algo='3mode_symcadence_dagger',
            steps=s4g_steps,
            group=g1,
            base_label='Stage 4g FlyWire · wind-031',
            reason='Part of 19/20 wind survivals (up=0.978, hdf=-0.022, pz=0.922, +29.49 m) with slower symmetric post-recovery cadence.',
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
            reason='Stage 4f baseline on wind-031 (18/20 wind).',
        ),
        dict(
            slug='s4g-gauntlet-000',
            case_id='gauntlet-000-varied_4hit_head_combo',
            ckpt=s4g_ckpt,
            controller_type='flywire-s4g-700m-3mode',
            algo='3mode_symcadence_dagger',
            steps=s4g_steps,
            group=g2,
            base_label='Stage 4g · gauntlet-000 (4 varied head hits)',
            reason='4 heavy head_neck strikes across 4 directions at t=2.2 s, 6.0 s, 9.5 s, 15.0 s (-210 / +230 / +200 / -230 N).',
        ),
        dict(
            slug='s4g-gauntlet-001',
            case_id='gauntlet-001-varied_5hit_mixed_body',
            ckpt=s4g_ckpt,
            controller_type='flywire-s4g-700m-3mode',
            algo='3mode_symcadence_dagger',
            steps=s4g_steps,
            group=g2,
            base_label='Stage 4g · gauntlet-001 (5 mixed-body hits)',
            reason='5 hits across head_neck, humerus_r, thoracic1, head_neck, humerus_l at varied intervals.',
        ),
        dict(
            slug='s4g-gauntlet-002',
            case_id='gauntlet-002-rapid_3hit_flurry',
            ckpt=s4g_ckpt,
            controller_type='flywire-s4g-700m-3mode',
            algo='3mode_symcadence_dagger',
            steps=s4g_steps,
            group=g2,
            base_label='Stage 4g · gauntlet-002 (rapid 3-hit flurry)',
            reason='Rapid back-to-back 3-hit flurry at t=2.2 s, 4.1 s, 6.4 s (-210 N head_neck, 135 N thoracic1, 206 N head_neck).',
        ),
        dict(
            slug='s4g-gauntlet-003',
            case_id='gauntlet-003-wide_4hit_marathon',
            ckpt=s4g_ckpt,
            controller_type='flywire-s4g-700m-3mode',
            algo='3mode_symcadence_dagger',
            steps=s4g_steps,
            group=g2,
            base_label='Stage 4g · gauntlet-003 (wide 4-hit marathon)',
            reason='4 heavy strikes spaced 6 s apart across t=2.2 s, 8.0 s, 14.0 s, 20.5 s.',
        ),
        dict(
            slug='s4g-gauntlet-004',
            case_id='gauntlet-004-same_head_jab_4x',
            ckpt=s4g_ckpt,
            controller_type='flywire-s4g-700m-3mode',
            algo='3mode_symcadence_dagger',
            steps=s4g_steps,
            group=g3,
            base_label='Stage 4g · gauntlet-004 (4x same -220 N head jab)',
            reason='4 repeated -220 N frontal head_neck jabs at t=2.2 s, 6.8 s, 12.0 s, 17.8 s.',
        ),
        dict(
            slug='s4g-gauntlet-005',
            case_id='gauntlet-005-same_head_right_hook_4x',
            ckpt=s4g_ckpt,
            controller_type='flywire-s4g-700m-3mode',
            algo='3mode_symcadence_dagger',
            steps=s4g_steps,
            group=g3,
            base_label='Stage 4g · gauntlet-005 (4x same +235 N right hook)',
            reason='4 repeated +235 N lateral right-hook head_neck strikes at t=2.2 s, 7.2 s, 12.8 s, 18.5 s.',
        ),
        dict(
            slug='s4g-gauntlet-006',
            case_id='gauntlet-006-same_head_back_4x',
            ckpt=s4g_ckpt,
            controller_type='flywire-s4g-700m-3mode',
            algo='3mode_symcadence_dagger',
            steps=s4g_steps,
            group=g3,
            base_label='Stage 4g · gauntlet-006 (4x same +210 N back-of-head)',
            reason='4 repeated +210 N back-of-head strikes at t=2.2 s, 6.8 s, 11.8 s, 17.2 s.',
        ),
        dict(
            slug='s4g-gauntlet-007',
            case_id='gauntlet-007-same_lateral_torso_5x',
            ckpt=s4g_ckpt,
            controller_type='flywire-s4g-700m-3mode',
            algo='3mode_symcadence_dagger',
            steps=s4g_steps,
            group=g3,
            base_label='Stage 4g · gauntlet-007 (5x same +110 N torso hit)',
            reason='5 repeated +110 N lateral thoracic1 strikes at t=2.2 s, 5.2 s, 9.4 s, 14.5 s, 20.5 s; survived 30.00 s in Stage 4g GPU eval.',
        ),
        dict(
            slug='s4g-calm-000',
            case_id='calm-000',
            ckpt=s4g_ckpt,
            controller_type='flywire-s4g-700m-3mode',
            algo='3mode_symcadence_dagger',
            steps=s4g_steps,
            group=g4,
            base_label='Stage 4g FlyWire · calm-000',
            reason='0.000 false gate triggers across all 20/20 calm episodes: bit-for-bit 0.0 delta skill-v3 calm walking (0.86 Hz) preserved.',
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
    eval_s4g: Path, showcase_s4g: Path, gauntlet_s4g: Path,
    eval_s4f: Path, showcase_s4f: Path, gauntlet_s4f: Path,
    s4g_ckpt: Path, s4f_ckpt: Path,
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
    e_s4f = _pick_entry(eval_s4f, s4f_ckpt.name)
    e_s4g = _pick_entry(eval_s4g, s4g_ckpt.name)
    sh_s4f = json.loads(showcase_s4f.read_text()) if showcase_s4f.exists() else {}
    sh_s4g = json.loads(showcase_s4g.read_text()) if showcase_s4g.exists() else {}
    gt_s4f = json.loads(gauntlet_s4f.read_text()) if gauntlet_s4f.exists() else {}
    gt_s4g = json.loads(gauntlet_s4g.read_text()) if gauntlet_s4g.exists() else {}

    out = []
    for c in ('calm', 'wind', 'lateral', 'back', 'mixed'):
        s_f = e_s4f['summary'][c]
        s_g = e_s4g['summary'][c]
        out.append(
            f"<tr><td><code>{c}</code> (n=20)</td>"
            f"<td>{v3_ref[c]}</td>"
            f"<td>{s_f['survived']}/20 ({s_f['mean_t']:.2f} s, {s_f['disp_x']:+.2f} m, gate {s_f['rec_frac']:.3f})"
            f"<br><small>{_post_str(s_f)}</small></td>"
            f"<td><strong>{s_g['survived']}/20</strong> ({s_g['mean_t']:.2f} s, {s_g['disp_x']:+.2f} m, gate {s_g['rec_frac']:.3f})"
            f"<br><small>{_post_str(s_g)}</small></td></tr>"
        )
    out.append(
        f"<tr><td><strong>Total Selection (n=100)</strong></td>"
        f"<td><strong>{v3_ref['total']}</strong></td>"
        f"<td><strong>{e_s4f['total_survived']}/100</strong> (it={e_s4f.get('iteration')})</td>"
        f"<td><strong>{e_s4g['total_survived']}/100</strong> (it={e_s4g.get('iteration')})</td></tr>"
    )
    surv_f = [r['id'] for r in sh_s4f.get('rows', []) if r['survived']]
    surv_g = [r['id'] for r in sh_s4g.get('rows', []) if r['survived']]
    out.append(
        f"<tr><td><strong>Heavy Showcase (n=10)</strong></td>"
        f"<td>{v3_ref['heavy']}</td>"
        f"<td><strong>{sh_s4f.get('survived', 0)}/{sh_s4f.get('total', 10)}</strong> "
        f"(<code>{html.escape(', '.join(surv_f) if surv_f else 'none')}</code>)</td>"
        f"<td><strong>{sh_s4g.get('survived', 0)}/{sh_s4g.get('total', 10)}</strong> "
        f"(<code>{html.escape(', '.join(surv_g) if surv_g else 'none')}</code>)</td></tr>"
    )
    gs_f = [r['id'] for r in gt_s4f.get('rows', []) if r['survived']]
    gs_g = [r['id'] for r in gt_s4g.get('rows', []) if r['survived']]
    out.append(
        f"<tr><td><strong>Multi-Hit Gauntlet (n=8)</strong></td>"
        f"<td>{v3_ref['gauntlet']}</td>"
        f"<td><strong>{gt_s4f.get('survived', 0)}/{gt_s4f.get('total', 8)}</strong> "
        f"(<code>{html.escape(', '.join(gs_f) if gs_f else 'none')}</code>)</td>"
        f"<td><strong>{gt_s4g.get('survived', 0)}/{gt_s4g.get('total', 8)}</strong> "
        f"(<code>{html.escape(', '.join(gs_g) if gs_g else 'none')}</code>)</td></tr>"
    )
    return ''.join(out)


def build_s4g_review_html(
    review_path: Path,
    viewer_path: Path,
    runs: list[dict],
    eval_s4g: Path, showcase_s4g: Path, gauntlet_s4g: Path,
    eval_s4f: Path, showcase_s4f: Path, gauntlet_s4f: Path,
    s4g_ckpt: Path, s4f_ckpt: Path,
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
        eval_s4g, showcase_s4g, gauntlet_s4g, eval_s4f, showcase_s4f, gauntlet_s4f, s4g_ckpt, s4f_ckpt,
    )
    review_path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Stage 4g Symmetric-Cadence Return-to-Walk (74/100 + 3/10 Heavy)</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:1360px;margin:2.5rem auto;padding:0 1.2rem;background:#0d141b;color:#e1ecf2}}a{{color:#7be1ca}}h1,h2{{letter-spacing:-.02em}}table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem;font-size:.92rem}}th,td{{text-align:left;padding:.6rem .75rem;border-bottom:1px solid #2a3c49;vertical-align:top}}.cta{{display:inline-block;padding:.65rem 1.1rem;background:#234e49;border:1px solid #5cc9b4;border-radius:8px;color:#ddfff7;text-decoration:none;font-weight:600;margin:.25rem 0}}</style>
<h1>Human Fly · Stage 4g Symmetric-Cadence FlyWire Connectome (<code>74/100</code> + <code>3/10 Heavy</code>)</h1>
<p><a class="cta" href="{viewer_rel}">▶ Open {len(runs)}-Run Interactive 3D Replay Viewer (Non-Clipping Fly-Swatter + Fruit-Fly Head)</a></p>
<p>Pure-proprioceptive FlyWire Connectome <strong><code>out_s4g_v4/student-bridge-dagger-best.pt</code></strong> (<code>skill_version=13</code>, ZERO external force/impulse/hit inputs, ZERO <code>MuscleMapper</code> at runtime) distilled from <code>out_bridge_v9b/bridge-final.pt</code>, compared side-by-side against Stage 4f (<code>s4f_v1</code>) plus all 8 <strong>Multi-Hit Gauntlet</strong> scenarios and non-clipping fly-swatter visuals.</p>
<p style="background:#15222d;border-left:4px solid #5cc9b4;padding:.65rem .9rem;border-radius:4px"><strong>What Changed vs Stage 4f:</strong> Eliminated Stage 4f's post-hit limp via rolling stance-duty symmetry (<code>r_stance_sym</code>: <code>0.143 -> 0.006</code> on det RSI, <code>r_st=0.607 / l_st=0.601</code>), slowed cadence toward natural walking (<code>r_cadence</code>: <code>stride_T 0.64 s -> 0.82 s</code> / <code>1.56 Hz -> 1.22 Hz</code>), raised wind survival to <code>19/20</code> (up from <code>18/20</code>), and balanced left/right shoulder abduction (<code>det_sh_l 0.178 -> 0.422</code>, <code>det_hand_diff_amp 0.633 m</code>) while keeping <code>20/20</code> calm identity (<code>gate=0.000</code>, <code>+32.21 m</code>).</p>
<h2>Selection, Heavy Showcase &amp; Multi-Hit Gauntlet Progression (<code>v2 held-out</code> remains sealed)</h2>
<table><thead><tr><th>Condition</th><th><code>skill-v3</code> (proprio)</th><th>Stage 4f (<code>s4f_v1 rl-best it=37</code>)</th><th>Stage 4g (<code>s4g_v4 dagger-best it=30</code>)</th></tr></thead><tbody>{bench_html}</tbody></table>
<h2>Recorded Runs in the 3D Viewer</h2>
<table><thead><tr><th>Scenario Group</th><th>Controller</th><th>Run</th><th>Recorded Outcome</th><th>Net Forward Disp</th></tr></thead><tbody>{rows_html}</tbody></table>
</html>
""")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', type=Path, default=DEFAULT_S4G_CKPT)
    p.add_argument('--s4f-ckpt', type=Path, default=DEFAULT_S4F_CKPT)
    p.add_argument('--eval-json', type=Path, default=DEFAULT_S4G_EVAL)
    p.add_argument('--showcase-json', type=Path, default=DEFAULT_S4G_SHOWCASE)
    p.add_argument('--gauntlet-json', type=Path, default=DEFAULT_S4G_GAUNTLET)
    p.add_argument('--s4f-eval-json', type=Path, default=DEFAULT_S4F_EVAL)
    p.add_argument('--s4f-showcase-json', type=Path, default=DEFAULT_S4F_SHOWCASE)
    p.add_argument('--s4f-gauntlet-json', type=Path, default=DEFAULT_S4F_GAUNTLET)
    p.add_argument('--cases', type=Path, default=ROOT / 'artifacts/verification/common-native-review-v2-20261127/cases.json')
    p.add_argument('--init-states-npz', type=Path, default=DEFAULT_INIT_STATES_NPZ)
    p.add_argument('--selection-report', type=Path, default=DEFAULT_SELECTION_REPORT)
    p.add_argument('--output', type=Path, default=ROOT / 'artifacts/three-viewer-flywire-s4g-20261217')
    p.add_argument('--review', type=Path, default=ROOT / 'artifacts/flywire-s4g-review-20261217/index.html')
    p.add_argument('--hide-tendons', action='store_true')
    p.add_argument('--horizon-ticks', type=int, default=HORIZON)
    p.add_argument('--slugs', nargs='*', default=None)
    p.add_argument('--skip-review', action='store_true')
    args = p.parse_args()

    started = time.perf_counter()
    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    s4g_meta = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    s4f_meta = torch.load(args.s4f_ckpt, map_location='cpu', weights_only=False)
    s4g_steps = int(s4g_meta.get('steps', 983040))
    s4f_steps = int(s4f_meta.get('steps', 2260992))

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

    all_specs = make_viewer_specs(str(args.ckpt), s4g_steps, str(args.s4f_ckpt), s4f_steps)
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
        build_s4g_review_html(
            args.review, args.output, runs,
            args.eval_json, args.showcase_json, args.gauntlet_json,
            args.s4f_eval_json, args.s4f_showcase_json, args.s4f_gauntlet_json,
            args.ckpt, args.s4f_ckpt,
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
        '<h1>Walking lab · Stage 4g Symmetric-Cadence FlyWire Connectome · Non-Clipping Swatter</h1>'
        '<p class="intro">Stage 4g (74/100, 20/20 calm, 19/20 wind, 3/10 Heavy, 1/8 Gauntlet; post-hit stance_asym 0.143 -> 0.006, cadence 1.56 -> 1.22 Hz) vs Stage 4f.</p>',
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
