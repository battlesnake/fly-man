"""Build standalone 3D Walking Lab viewer for Stage 4i Anti-Drag & Cruising-Speed FlyWire Connectome
(`out_s4i_v1/student-bridge-dagger-best.pt`, `skill_version=13`, 75/100 v2 selection + 20/20 calm
+ 2/10 Heavy Showcase + 2/8 Multi-Hit Gauntlet, ZERO MuscleMapper and ZERO external force/impulse/hit inputs)
side-by-side against Stage 4h (`out_s4h_v2`), plus all 8 Multi-Hit Gauntlet runs with non-clipping fly-swatter visuals.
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

DEFAULT_S4I_CKPT = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/out_s4i_v1/student-bridge-dagger-best.pt')
DEFAULT_S4I_EVAL = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/out_s4i_v1/eval_v2.json')
DEFAULT_S4I_SHOWCASE = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/out_s4i_v1/eval_heavy.json')
DEFAULT_S4I_GAUNTLET = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/out_s4i_v1/eval_gauntlet.json')
DEFAULT_S4H_CKPT = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/out_s4h_v2/student-bridge-dagger-best.pt')
DEFAULT_S4H_EVAL = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/out_s4h_v2/eval_v2.json')
DEFAULT_S4H_SHOWCASE = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/out_s4h_v2/eval_heavy.json')
DEFAULT_S4H_GAUNTLET = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/out_s4h_v2/eval_gauntlet.json')


def make_viewer_specs(s4i_ckpt: str, s4i_steps: int, s4h_ckpt: str, s4h_steps: int) -> list[dict]:
    """19 runs: 5 Stage 4i vs Stage 4h pairs, all 8 Multi-Hit Gauntlet runs, and calm-000."""
    g1 = '1 · Stage 4i vs Stage 4h Anti-Drag & Cruising-Speed Fix (75/100 + 2/10 Heavy)'
    g2 = '2 · Multi-Hit Gauntlet (Varied Intervals & Varied Directions · Stage 4i)'
    g3 = '3 · Multi-Hit Gauntlet (Same Spot & Same Direction Repeats · Stage 4i)'
    g4 = '4 · Preserved Calm Identity (20/20, 0.0 Delta vs skill-v3)'
    return [
        dict(
            slug='s4i-heavy-003',
            case_id='heavy-003-head_back_220N',
            ckpt=s4i_ckpt,
            controller_type='flywire-s4i-700m-3mode',
            algo='3mode_antidrag_cruising_dagger',
            steps=s4i_steps,
            group=g1,
            base_label='Stage 4i FlyWire · heavy-003 (+220 N back-of-head)',
            reason='Eliminated Stage 4h slow-speed stall by restoring 0.99 m/s cruising walk + anti-drag swing clearance (30.00 s GPU eval +29.22 m, up=0.983, hdf=-0.044, pz=0.921).',
        ),
        dict(
            slug='s4h-heavy-003',
            case_id='heavy-003-head_back_220N',
            ckpt=s4h_ckpt,
            controller_type='flywire-s4h-700m-3mode',
            algo='3mode_flatfoot_dagger',
            steps=s4h_steps,
            group=g1,
            base_label='Stage 4h FlyWire · heavy-003 (+220 N back-of-head)',
            reason='Stage 4h baseline on heavy-003: stalled to 0 m/s at t=7.8 s and fell at 10.00 s in CPU playback (survived 30.00 s at +18.09 m on GPU).',
        ),
        dict(
            slug='s4i-heavy-000',
            case_id='heavy-000-head_jab_240N',
            ckpt=s4i_ckpt,
            controller_type='flywire-s4i-700m-3mode',
            algo='3mode_antidrag_cruising_dagger',
            steps=s4i_steps,
            group=g1,
            base_label='Stage 4i FlyWire · heavy-000 (-240 N frontal jab)',
            reason='Stage 4i response under -240 N frontal head_neck jab vs Stage 4h.',
        ),
        dict(
            slug='s4h-heavy-000',
            case_id='heavy-000-head_jab_240N',
            ckpt=s4h_ckpt,
            controller_type='flywire-s4h-700m-3mode',
            algo='3mode_flatfoot_dagger',
            steps=s4h_steps,
            group=g1,
            base_label='Stage 4h FlyWire · heavy-000 (-240 N frontal jab)',
            reason='Stage 4h baseline under -240 N frontal head_neck jab (30.00 s).',
        ),
        dict(
            slug='s4i-heavy-002',
            case_id='heavy-002-head_hook_right_260N',
            ckpt=s4i_ckpt,
            controller_type='flywire-s4i-700m-3mode',
            algo='3mode_antidrag_cruising_dagger',
            steps=s4i_steps,
            group=g1,
            base_label='Stage 4i FlyWire · heavy-002 (260 N right hook)',
            reason='Full 30.00 s survival under 260 N right diagonal head hook at 0.9+ m/s walk (+23.77 m in GPU eval, up=0.978, hdf=-0.016, pz=0.916).',
        ),
        dict(
            slug='s4h-heavy-002',
            case_id='heavy-002-head_hook_right_260N',
            ckpt=s4h_ckpt,
            controller_type='flywire-s4h-700m-3mode',
            algo='3mode_flatfoot_dagger',
            steps=s4h_steps,
            group=g1,
            base_label='Stage 4h FlyWire · heavy-002 (260 N right hook)',
            reason='Stage 4h baseline under identical 260 N right diagonal head hook.',
        ),
        dict(
            slug='s4i-lateral-040',
            case_id='lateral-040',
            ckpt=s4i_ckpt,
            controller_type='flywire-s4i-700m-3mode',
            algo='3mode_antidrag_cruising_dagger',
            steps=s4i_steps,
            group=g1,
            base_label='Stage 4i FlyWire · lateral-040',
            reason='Part of 18/20 lateral survival (+28.47 m mean, up=0.984, hdf=-0.046, pz=0.921).',
        ),
        dict(
            slug='s4h-lateral-040',
            case_id='lateral-040',
            ckpt=s4h_ckpt,
            controller_type='flywire-s4h-700m-3mode',
            algo='3mode_flatfoot_dagger',
            steps=s4h_steps,
            group=g1,
            base_label='Stage 4h FlyWire · lateral-040',
            reason='Stage 4h baseline on lateral-040 (17/20 lateral).',
        ),
        dict(
            slug='s4i-wind-031',
            case_id='wind-031',
            ckpt=s4i_ckpt,
            controller_type='flywire-s4i-700m-3mode',
            algo='3mode_antidrag_cruising_dagger',
            steps=s4i_steps,
            group=g1,
            base_label='Stage 4i FlyWire · wind-031',
            reason='Part of 19/20 wind survival (+30.41 m mean, up=0.984, hdf=-0.043, pz=0.923).',
        ),
        dict(
            slug='s4h-wind-031',
            case_id='wind-031',
            ckpt=s4h_ckpt,
            controller_type='flywire-s4h-700m-3mode',
            algo='3mode_flatfoot_dagger',
            steps=s4h_steps,
            group=g1,
            base_label='Stage 4h FlyWire · wind-031',
            reason='Stage 4h baseline on wind-031 (17/20 wind).',
        ),
        dict(
            slug='s4i-gauntlet-000',
            case_id='gauntlet-000-varied_4hit_head_combo',
            ckpt=s4i_ckpt,
            controller_type='flywire-s4i-700m-3mode',
            algo='3mode_antidrag_cruising_dagger',
            steps=s4i_steps,
            group=g2,
            base_label='Stage 4i · gauntlet-000 (4 varied head hits)',
            reason='4 heavy head_neck strikes across 4 directions at t=2.2 s, 6.0 s, 9.5 s, 15.0 s.',
        ),
        dict(
            slug='s4i-gauntlet-001',
            case_id='gauntlet-001-varied_5hit_mixed_body',
            ckpt=s4i_ckpt,
            controller_type='flywire-s4i-700m-3mode',
            algo='3mode_antidrag_cruising_dagger',
            steps=s4i_steps,
            group=g2,
            base_label='Stage 4i · gauntlet-001 (5 mixed-body hits)',
            reason='5 hits across head_neck, humerus_r, thoracic1, head_neck, humerus_l at varied intervals.',
        ),
        dict(
            slug='s4i-gauntlet-002',
            case_id='gauntlet-002-rapid_3hit_flurry',
            ckpt=s4i_ckpt,
            controller_type='flywire-s4i-700m-3mode',
            algo='3mode_antidrag_cruising_dagger',
            steps=s4i_steps,
            group=g2,
            base_label='Stage 4i · gauntlet-002 (rapid 3-hit flurry)',
            reason='Rapid back-to-back 3-hit flurry at t=2.2 s, 4.1 s, 6.4 s (-210 N head_neck, 135 N thoracic1, 206 N head_neck).',
        ),
        dict(
            slug='s4i-gauntlet-003',
            case_id='gauntlet-003-wide_4hit_marathon',
            ckpt=s4i_ckpt,
            controller_type='flywire-s4i-700m-3mode',
            algo='3mode_antidrag_cruising_dagger',
            steps=s4i_steps,
            group=g2,
            base_label='Stage 4i · gauntlet-003 (wide 4-hit marathon)',
            reason='4 heavy strikes spaced 6 s apart across t=2.2 s, 8.0 s, 14.0 s, 20.5 s.',
        ),
        dict(
            slug='s4i-gauntlet-004',
            case_id='gauntlet-004-same_head_jab_4x',
            ckpt=s4i_ckpt,
            controller_type='flywire-s4i-700m-3mode',
            algo='3mode_antidrag_cruising_dagger',
            steps=s4i_steps,
            group=g3,
            base_label='Stage 4i · gauntlet-004 (4x same -220 N head jab)',
            reason='4 repeated -220 N frontal head_neck jabs at t=2.2 s, 6.8 s, 12.0 s, 17.8 s.',
        ),
        dict(
            slug='s4i-gauntlet-005',
            case_id='gauntlet-005-same_head_right_hook_4x',
            ckpt=s4i_ckpt,
            controller_type='flywire-s4i-700m-3mode',
            algo='3mode_antidrag_cruising_dagger',
            steps=s4i_steps,
            group=g3,
            base_label='Stage 4i · gauntlet-005 (4x same +235 N right hook)',
            reason='4 repeated +235 N lateral right-hook head_neck strikes at t=2.2 s, 7.2 s, 12.8 s, 18.5 s.',
        ),
        dict(
            slug='s4i-gauntlet-006',
            case_id='gauntlet-006-same_head_back_4x',
            ckpt=s4i_ckpt,
            controller_type='flywire-s4i-700m-3mode',
            algo='3mode_antidrag_cruising_dagger',
            steps=s4i_steps,
            group=g3,
            base_label='Stage 4i · gauntlet-006 (4x same +210 N back-of-head)',
            reason='4 repeated +210 N back-of-head strikes; survived 30.00 s cleanly upright (GPU eval +32.89 m, up=0.982, pz=0.923) with zero falling-at-horizon.',
        ),
        dict(
            slug='s4i-gauntlet-007',
            case_id='gauntlet-007-same_lateral_torso_5x',
            ckpt=s4i_ckpt,
            controller_type='flywire-s4i-700m-3mode',
            algo='3mode_antidrag_cruising_dagger',
            steps=s4i_steps,
            group=g3,
            base_label='Stage 4i · gauntlet-007 (5x same +110 N torso hit)',
            reason='5 repeated +110 N lateral thoracic1 strikes; survived 30.00 s cleanly upright (GPU eval +29.95 m, up=0.984, pz=0.920).',
        ),
        dict(
            slug='s4i-calm-000',
            case_id='calm-000',
            ckpt=s4i_ckpt,
            controller_type='flywire-s4i-700m-3mode',
            algo='3mode_antidrag_cruising_dagger',
            steps=s4i_steps,
            group=g4,
            base_label='Stage 4i FlyWire · calm-000',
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
    eval_s4i: Path, showcase_s4i: Path, gauntlet_s4i: Path,
    eval_s4h: Path, showcase_s4h: Path, gauntlet_s4h: Path,
    s4i_ckpt: Path, s4h_ckpt: Path,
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
    e_s4h = _pick_entry(eval_s4h, s4h_ckpt.name)
    e_s4i = _pick_entry(eval_s4i, s4i_ckpt.name)
    sh_s4h = json.loads(showcase_s4h.read_text()) if showcase_s4h.exists() else {}
    sh_s4i = json.loads(showcase_s4i.read_text()) if showcase_s4i.exists() else {}
    gt_s4h = json.loads(gauntlet_s4h.read_text()) if gauntlet_s4h.exists() else {}
    gt_s4i = json.loads(gauntlet_s4i.read_text()) if gauntlet_s4i.exists() else {}

    out = []
    for c in ('calm', 'wind', 'lateral', 'back', 'mixed'):
        s_h = e_s4h['summary'][c]
        s_i = e_s4i['summary'][c]
        out.append(
            f"<tr><td><code>{c}</code> (n=20)</td>"
            f"<td>{v3_ref[c]}</td>"
            f"<td>{s_h['survived']}/20 ({s_h['mean_t']:.2f} s, {s_h['disp_x']:+.2f} m, gate {s_h['rec_frac']:.3f})"
            f"<br><small>{_post_str(s_h)}</small></td>"
            f"<td><strong>{s_i['survived']}/20</strong> ({s_i['mean_t']:.2f} s, {s_i['disp_x']:+.2f} m, gate {s_i['rec_frac']:.3f})"
            f"<br><small>{_post_str(s_i)}</small></td></tr>"
        )
    out.append(
        f"<tr><td><strong>Total Selection (n=100)</strong></td>"
        f"<td><strong>{v3_ref['total']}</strong></td>"
        f"<td><strong>{e_s4h['total_survived']}/100</strong> (it={e_s4h.get('iteration')})</td>"
        f"<td><strong>{e_s4i['total_survived']}/100</strong> (it={e_s4i.get('iteration')})</td></tr>"
    )
    surv_h = [r['id'] for r in sh_s4h.get('rows', []) if r['survived']]
    surv_i = [r['id'] for r in sh_s4i.get('rows', []) if r['survived']]
    out.append(
        f"<tr><td><strong>Heavy Showcase (n=10)</strong></td>"
        f"<td>{v3_ref['heavy']}</td>"
        f"<td><strong>{sh_s4h.get('survived', 0)}/{sh_s4h.get('total', 10)}</strong> "
        f"(<code>{html.escape(', '.join(surv_h) if surv_h else 'none')}</code>)</td>"
        f"<td><strong>{sh_s4i.get('survived', 0)}/{sh_s4i.get('total', 10)}</strong> "
        f"(<code>{html.escape(', '.join(surv_i) if surv_i else 'none')}</code>)</td></tr>"
    )
    gs_h = [r['id'] for r in gt_s4h.get('rows', []) if r['survived']]
    gs_i = [r['id'] for r in gt_s4i.get('rows', []) if r['survived']]
    out.append(
        f"<tr><td><strong>Multi-Hit Gauntlet (n=8)</strong></td>"
        f"<td>{v3_ref['gauntlet']}</td>"
        f"<td><strong>{gt_s4h.get('survived', 0)}/{gt_s4h.get('total', 8)}</strong> "
        f"(<code>{html.escape(', '.join(gs_h) if gs_h else 'none')}</code>)</td>"
        f"<td><strong>{gt_s4i.get('survived', 0)}/{gt_s4i.get('total', 8)}</strong> "
        f"(<code>{html.escape(', '.join(gs_i) if gs_i else 'none')}</code>)</td></tr>"
    )
    return ''.join(out)


def build_s4i_review_html(
    review_path: Path,
    viewer_path: Path,
    runs: list[dict],
    eval_s4i: Path, showcase_s4i: Path, gauntlet_s4i: Path,
    eval_s4h: Path, showcase_s4h: Path, gauntlet_s4h: Path,
    s4i_ckpt: Path, s4h_ckpt: Path,
) -> None:
    review_path.parent.mkdir(parents=True, exist_ok=True)
    viewer_rel = html.escape(os.path.relpath(viewer_path / 'index.html', review_path.parent), quote=True)
    rows_parts = []
    for r in runs:
        pf = r['metrics']['physical_fall']
        if pf is None:
            end_pz = r['telemetry'][-1].get('height', 1.0) if r.get('telemetry') else 1.0
            out_str = (
                f"<strong>FALLING AT HORIZON {r['times'][-1]:.2f} s</strong> (pz={end_pz:.2f} m)"
                if end_pz < 0.80 else f"<strong>Survived {r['times'][-1]:.2f} s</strong>"
            )
        else:
            out_str = f"Fell at {pf['time']:.2f} s"
        ctrl = r['metrics'].get('controller_type', 'graph')
        rows_parts.append(
            f"<tr><td>{html.escape(r['group'])}</td><td><code>{html.escape(ctrl)}</code></td>"
            f"<td>{html.escape(r['label'])}</td><td>{out_str}</td>"
            f"<td>{r['metrics']['pelvis_displacement'][0]:+.2f} m</td></tr>"
        )
    rows_html = ''.join(rows_parts)
    bench_html = _summary_rows_html(
        eval_s4i, showcase_s4i, gauntlet_s4i, eval_s4h, showcase_s4h, gauntlet_s4h, s4i_ckpt, s4h_ckpt,
    )
    review_path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Stage 4i Anti-Drag &amp; Cruising-Speed Return-to-Walk (75/100 + 2/8 Gauntlet)</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:1360px;margin:2.5rem auto;padding:0 1.2rem;background:#0d141b;color:#e1ecf2}}a{{color:#7be1ca}}h1,h2{{letter-spacing:-.02em}}table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem;font-size:.92rem}}th,td{{text-align:left;padding:.6rem .75rem;border-bottom:1px solid #2a3c49;vertical-align:top}}.cta{{display:inline-block;padding:.65rem 1.1rem;background:#234e49;border:1px solid #5cc9b4;border-radius:8px;color:#ddfff7;text-decoration:none;font-weight:600;margin:.25rem 0}}</style>
<h1>Human Fly · Stage 4i Anti-Drag &amp; Cruising-Speed FlyWire Connectome (<code>75/100</code> + <code>2/10 Heavy</code> + <code>2/8 Gauntlet</code>)</h1>
<p><a class="cta" href="{viewer_rel}">▶ Open {len(runs)}-Run Interactive 3D Replay Viewer (Non-Clipping Fly-Swatter + Fruit-Fly Head)</a></p>
<p>Pure-proprioceptive FlyWire Connectome <strong><code>out_s4i_v1/student-bridge-dagger-best.pt</code></strong> (<code>skill_version=13</code>, ZERO external force/impulse/hit inputs, ZERO <code>MuscleMapper</code> at runtime) distilled cleanly from <code>out_bridge_v11b/bridge-best.pt</code> with forward-swing anti-drag shaping, swing foot clearance (<code>r_swing_clear</code>), <code>1.02 m/s</code> cruising-speed recovery (anti-stall), and strict <code>falling_at_horizon</code> checking, compared side-by-side against Stage 4h (<code>out_s4h_v2</code>).</p>
<p style="background:#15222d;border-left:4px solid #5cc9b4;padding:.65rem .9rem;border-radius:4px"><strong>What Changed vs Stage 4h:</strong> Hit all-time best <code>75/100 v2 selection</code> (including <code>1/20 mixed</code>, <code>18/20 lateral</code>, <code>19/20 wind</code>, <code>17/20 back</code>, <code>20/20 calm gate=0.000</code>), eliminated Stage 4h's slow-speed stall by restoring <code>0.99 m/s</code> cruising velocity (<code>heavy-003</code> walked <code>+29.22 m</code> upright to <code>30.00 s</code> in GPU eval vs <code>+18.09 m</code>), doubled Multi-Hit Gauntlet survival to <code>2/8</code> (<code>gauntlet-006 +32.89 m pz=0.923</code>, <code>gauntlet-007 +29.95 m pz=0.920</code>), and raised DAgger arm-leg correlation to <code>0.918</code> (<code>hand_diff_amp 0.737 m</code>).</p>
<h2>Selection, Heavy Showcase &amp; Multi-Hit Gauntlet Progression (<code>v2 held-out</code> remains sealed)</h2>
<table><thead><tr><th>Condition</th><th><code>skill-v3</code> (proprio)</th><th>Stage 4h (<code>s4h_v2 dagger-best it=37</code>)</th><th>Stage 4i (<code>s4i_v1 dagger-best it=30</code>)</th></tr></thead><tbody>{bench_html}</tbody></table>
<h2>Recorded Runs in the 3D Viewer</h2>
<table><thead><tr><th>Scenario Group</th><th>Controller</th><th>Run</th><th>Recorded Outcome</th><th>Net Forward Disp</th></tr></thead><tbody>{rows_html}</tbody></table>
</html>
""")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', type=Path, default=DEFAULT_S4I_CKPT)
    p.add_argument('--s4h-ckpt', type=Path, default=DEFAULT_S4H_CKPT)
    p.add_argument('--eval-json', type=Path, default=DEFAULT_S4I_EVAL)
    p.add_argument('--showcase-json', type=Path, default=DEFAULT_S4I_SHOWCASE)
    p.add_argument('--gauntlet-json', type=Path, default=DEFAULT_S4I_GAUNTLET)
    p.add_argument('--s4h-eval-json', type=Path, default=DEFAULT_S4H_EVAL)
    p.add_argument('--s4h-showcase-json', type=Path, default=DEFAULT_S4H_SHOWCASE)
    p.add_argument('--s4h-gauntlet-json', type=Path, default=DEFAULT_S4H_GAUNTLET)
    p.add_argument('--cases', type=Path, default=ROOT / 'artifacts/verification/common-native-review-v2-20261127/cases.json')
    p.add_argument('--init-states-npz', type=Path, default=DEFAULT_INIT_STATES_NPZ)
    p.add_argument('--selection-report', type=Path, default=DEFAULT_SELECTION_REPORT)
    p.add_argument('--output', type=Path, default=ROOT / 'artifacts/three-viewer-flywire-s4i-20261217')
    p.add_argument('--review', type=Path, default=ROOT / 'artifacts/flywire-s4i-review-20261217/index.html')
    p.add_argument('--hide-tendons', action='store_true')
    p.add_argument('--horizon-ticks', type=int, default=HORIZON)
    p.add_argument('--slugs', nargs='*', default=None)
    p.add_argument('--skip-review', action='store_true')
    args = p.parse_args()

    started = time.perf_counter()
    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    s4i_meta = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    s4h_meta = torch.load(args.s4h_ckpt, map_location='cpu', weights_only=False)
    s4i_steps = int(s4i_meta.get('steps', 983040))
    s4h_steps = int(s4h_meta.get('steps', 1212416))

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

    all_specs = make_viewer_specs(str(args.ckpt), s4i_steps, str(args.s4h_ckpt), s4h_steps)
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
        build_s4i_review_html(
            args.review, args.output, runs,
            args.eval_json, args.showcase_json, args.gauntlet_json,
            args.s4h_eval_json, args.s4h_showcase_json, args.s4h_gauntlet_json,
            args.ckpt, args.s4h_ckpt,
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
        '<h1>Walking lab · Stage 4i Anti-Drag &amp; Cruising-Speed FlyWire Connectome · Non-Clipping Swatter</h1>'
        '<p class="intro">Stage 4i (75/100, 20/20 calm, 19/20 wind, 18/20 lateral, 17/20 back, 1/20 mixed; 2/10 Heavy, 2/8 Gauntlet) vs Stage 4h.</p>',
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
