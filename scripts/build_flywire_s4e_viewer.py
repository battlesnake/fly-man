"""Build standalone 3D Walking Lab viewer for Stage 4e Natural-Gait Return-to-Walk FlyWire Connectome
(`flywire_distill_s4e_v2/student-bridge-dagger-best.pt`, `skill_version=13`, 72/100 v2 selection + 20/20 calm
+ 2/10 Heavy Showcase + 4/8 Multi-Hit Gauntlet, ZERO MuscleMapper and ZERO external force/impulse/hit inputs)
side-by-side against Stage 4d (`s4d_v2c`) plus full 8-case Multi-Hit Gauntlet replays.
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

DEFAULT_S4E_CKPT = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4e_v2/student-bridge-dagger-best.pt')
DEFAULT_S4E_EVAL = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4e_v2/eval_v2.json')
DEFAULT_S4E_SHOWCASE = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4e_v2/eval_heavy_dagbest.json')
DEFAULT_S4E_GAUNTLET = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4e_v2/eval_gauntlet_dagbest.json')
DEFAULT_S4D_CKPT = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4d_v2c/student-bridge-rl-final.pt')
DEFAULT_S4D_EVAL = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4d_v2c/eval_v2_gatefix.json')
DEFAULT_S4D_SHOWCASE = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4d_v2c/eval_heavy_gatefix_alt.json')
DEFAULT_S4D_GAUNTLET = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4e_v2/eval_gauntlet_s4d.json')


def make_viewer_specs(s4e_ckpt: str, s4e_steps: int, s4d_ckpt: str, s4d_steps: int) -> list[dict]:
    """17 runs: 4 Stage 4e vs Stage 4d pairs, all 8 Multi-Hit Gauntlet runs (varied & same-spot), and calm-000."""
    g1 = '1 · Stage 4e vs Stage 4d Gait Fix (Upright Posture, Symmetric Stride, Arm Swing)'
    g2 = '2 · Multi-Hit Gauntlet (Varied Intervals & Varied Directions · Stage 4e)'
    g3 = '3 · Multi-Hit Gauntlet (Same Spot & Same Direction Repeats · Stage 4e)'
    g4 = '4 · Preserved Calm Identity (20/20, 0.0 Delta vs skill-v3)'
    return [
        dict(
            slug='s4e-heavy-003',
            case_id='heavy-003-head_back_220N',
            ckpt=s4e_ckpt,
            controller_type='flywire-s4e-700m-3mode',
            algo='3mode_natgait_dagger',
            steps=s4e_steps,
            group=g1,
            base_label='Stage 4e FlyWire · heavy-003 (+220 N back-of-head)',
            reason='Natural-gait return-to-walk: upright torso (head_x=-0.057 vs s4d -0.006), lower upper-body churn (ub=10.5), nearly 2x elbow bend and strong anti-phase arm swing (arm_corr=+0.856 vs s4d +0.354).',
        ),
        dict(
            slug='s4d-heavy-003',
            case_id='heavy-003-head_back_220N',
            ckpt=s4d_ckpt,
            controller_type='flywire-s4d-700m-3mode',
            algo='3mode_bridge_dagger+ppo_amp',
            steps=s4d_steps,
            group=g1,
            base_label='Stage 4d FlyWire · heavy-003 (+220 N back-of-head)',
            reason='Stage 4d baseline showing post-recovery forward lean, right-leg shuffle limp, and straight rigid lowered arms.',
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
            reason='Full 30.00 s survival under 260 N diagonal head hook returning to natural upright gait (GPU eval: up=0.967, hdf=+0.004, +23.33 m).',
        ),
        dict(
            slug='s4d-heavy-002',
            case_id='heavy-002-head_hook_right_260N',
            ckpt=s4d_ckpt,
            controller_type='flywire-s4d-700m-3mode',
            algo='3mode_bridge_dagger+ppo_amp',
            steps=s4d_steps,
            group=g1,
            base_label='Stage 4d FlyWire · heavy-002 (260 N right hook)',
            reason='Stage 4d baseline under identical 260 N right diagonal head hook.',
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
            reason='Upright head posture (head_x=-0.057 vs -0.013), stronger elbow flexion, and anti-phase arm-leg swing (+0.796 vs +0.437) across 30.00 s CPU-sparse replay.',
        ),
        dict(
            slug='s4d-lateral-040',
            case_id='lateral-040',
            ckpt=s4d_ckpt,
            controller_type='flywire-s4d-700m-3mode',
            algo='3mode_bridge_dagger+ppo_amp',
            steps=s4d_steps,
            group=g1,
            base_label='Stage 4d FlyWire · lateral-040',
            reason='Stage 4d baseline on lateral-040 (held rigid lowered arms and forward lean after impact).',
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
            reason='Part of 19/20 wind survivals (+2/20 over Stage 4d) with upright head posture (head_x=-0.040 vs -0.012) and arm-leg anti-phase swing (+0.663).',
        ),
        dict(
            slug='s4d-wind-031',
            case_id='wind-031',
            ckpt=s4d_ckpt,
            controller_type='flywire-s4d-700m-3mode',
            algo='3mode_bridge_dagger+ppo_amp',
            steps=s4d_steps,
            group=g1,
            base_label='Stage 4d FlyWire · wind-031',
            reason='Stage 4d baseline on wind-031.',
        ),
        dict(
            slug='s4e-gauntlet-000',
            case_id='gauntlet-000-varied_4hit_head_combo',
            ckpt=s4e_ckpt,
            controller_type='flywire-s4e-700m-3mode',
            algo='3mode_natgait_dagger',
            steps=s4e_steps,
            group=g2,
            base_label='Stage 4e · gauntlet-000 (4 varied head hits)',
            reason='4 heavy head_neck strikes across 4 directions at t=2.2 s, 6.0 s, 9.5 s, 15.0 s (-210 / +230 / +200 / -230 N); 30.00 s survival (+31.12 m GPU eval).',
        ),
        dict(
            slug='s4e-gauntlet-001',
            case_id='gauntlet-001-varied_5hit_mixed_body',
            ckpt=s4e_ckpt,
            controller_type='flywire-s4e-700m-3mode',
            algo='3mode_natgait_dagger',
            steps=s4e_steps,
            group=g2,
            base_label='Stage 4e · gauntlet-001 (5 mixed-body hits)',
            reason='5 hits across head_neck, humerus_r, thoracic1, head_neck, humerus_l at varied intervals (2.2 s–19.5 s).',
        ),
        dict(
            slug='s4e-gauntlet-002',
            case_id='gauntlet-002-rapid_3hit_flurry',
            ckpt=s4e_ckpt,
            controller_type='flywire-s4e-700m-3mode',
            algo='3mode_natgait_dagger',
            steps=s4e_steps,
            group=g2,
            base_label='Stage 4e · gauntlet-002 (rapid 3-hit flurry)',
            reason='Rapid back-to-back 3-hit flurry at t=2.2 s, 4.1 s, 6.4 s (-210 N head_neck, 135 N thoracic1, 206 N head_neck).',
        ),
        dict(
            slug='s4e-gauntlet-003',
            case_id='gauntlet-003-wide_4hit_marathon',
            ckpt=s4e_ckpt,
            controller_type='flywire-s4e-700m-3mode',
            algo='3mode_natgait_dagger',
            steps=s4e_steps,
            group=g2,
            base_label='Stage 4e · gauntlet-003 (wide 4-hit marathon)',
            reason='4 heavy strikes spaced 6 s apart across t=2.2 s, 8.0 s, 14.0 s, 20.5 s.',
        ),
        dict(
            slug='s4e-gauntlet-004',
            case_id='gauntlet-004-same_head_jab_4x',
            ckpt=s4e_ckpt,
            controller_type='flywire-s4e-700m-3mode',
            algo='3mode_natgait_dagger',
            steps=s4e_steps,
            group=g3,
            base_label='Stage 4e · gauntlet-004 (4x same -220 N head jab)',
            reason='4 repeated -220 N frontal head_neck jabs at t=2.2 s, 6.8 s, 12.0 s, 17.8 s; 30.00 s survival (+26.07 m GPU eval).',
        ),
        dict(
            slug='s4e-gauntlet-005',
            case_id='gauntlet-005-same_head_right_hook_4x',
            ckpt=s4e_ckpt,
            controller_type='flywire-s4e-700m-3mode',
            algo='3mode_natgait_dagger',
            steps=s4e_steps,
            group=g3,
            base_label='Stage 4e · gauntlet-005 (4x same +235 N right hook)',
            reason='4 repeated +235 N lateral right-hook head_neck strikes at t=2.2 s, 7.2 s, 12.8 s, 18.5 s.',
        ),
        dict(
            slug='s4e-gauntlet-006',
            case_id='gauntlet-006-same_head_back_4x',
            ckpt=s4e_ckpt,
            controller_type='flywire-s4e-700m-3mode',
            algo='3mode_natgait_dagger',
            steps=s4e_steps,
            group=g3,
            base_label='Stage 4e · gauntlet-006 (4x same +210 N back-of-head)',
            reason='4 repeated +210 N back-of-head strikes at t=2.2 s, 6.8 s, 11.8 s, 17.2 s; 30.00 s survival (+33.85 m GPU eval).',
        ),
        dict(
            slug='s4e-gauntlet-007',
            case_id='gauntlet-007-same_lateral_torso_5x',
            ckpt=s4e_ckpt,
            controller_type='flywire-s4e-700m-3mode',
            algo='3mode_natgait_dagger',
            steps=s4e_steps,
            group=g3,
            base_label='Stage 4e · gauntlet-007 (5x same +110 N torso hit)',
            reason='5 repeated +110 N lateral thoracic1 strikes at t=2.2 s, 5.2 s, 9.4 s, 14.5 s, 20.5 s; 30.00 s survival (+25.48 m GPU eval).',
        ),
        dict(
            slug='s4e-calm-000',
            case_id='calm-000',
            ckpt=s4e_ckpt,
            controller_type='flywire-s4e-700m-3mode',
            algo='3mode_natgait_dagger',
            steps=s4e_steps,
            group=g4,
            base_label='Stage 4e FlyWire · calm-000',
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
    eval_s4e: Path, showcase_s4e: Path, gauntlet_s4e: Path,
    eval_s4d: Path, showcase_s4d: Path, gauntlet_s4d: Path,
    s4e_ckpt: Path, s4d_ckpt: Path,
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
    e_s4d = _pick_entry(eval_s4d, s4d_ckpt.name)
    e_s4e = _pick_entry(eval_s4e, s4e_ckpt.name)
    sh_s4d = json.loads(showcase_s4d.read_text()) if showcase_s4d.exists() else {}
    sh_s4e = json.loads(showcase_s4e.read_text()) if showcase_s4e.exists() else {}
    gt_s4d = json.loads(gauntlet_s4d.read_text()) if gauntlet_s4d.exists() else {}
    gt_s4e = json.loads(gauntlet_s4e.read_text()) if gauntlet_s4e.exists() else {}

    out = []
    for c in ('calm', 'wind', 'lateral', 'back', 'mixed'):
        s_d = e_s4d['summary'][c]
        s_e = e_s4e['summary'][c]
        out.append(
            f"<tr><td><code>{c}</code> (n=20)</td>"
            f"<td>{v3_ref[c]}</td>"
            f"<td>{s_d['survived']}/20 ({s_d['mean_t']:.2f} s, {s_d['disp_x']:+.2f} m, gate {s_d['rec_frac']:.3f})"
            f"<br><small>{_post_str(s_d)}</small></td>"
            f"<td><strong>{s_e['survived']}/20</strong> ({s_e['mean_t']:.2f} s, {s_e['disp_x']:+.2f} m, gate {s_e['rec_frac']:.3f})"
            f"<br><small>{_post_str(s_e)}</small></td></tr>"
        )
    out.append(
        f"<tr><td><strong>Total Selection (n=100)</strong></td>"
        f"<td><strong>{v3_ref['total']}</strong></td>"
        f"<td><strong>{e_s4d['total_survived']}/100</strong> (it={e_s4d.get('iteration')})</td>"
        f"<td><strong>{e_s4e['total_survived']}/100</strong> (it={e_s4e.get('iteration')})</td></tr>"
    )
    surv_d = [r['id'] for r in sh_s4d.get('rows', []) if r['survived']]
    surv_e = [r['id'] for r in sh_s4e.get('rows', []) if r['survived']]
    out.append(
        f"<tr><td><strong>Heavy Showcase (n=10)</strong></td>"
        f"<td>{v3_ref['heavy']}</td>"
        f"<td><strong>{sh_s4d.get('survived', 0)}/{sh_s4d.get('total', 10)}</strong> "
        f"(<code>{html.escape(', '.join(surv_d) if surv_d else 'none')}</code>)</td>"
        f"<td><strong>{sh_s4e.get('survived', 0)}/{sh_s4e.get('total', 10)}</strong> "
        f"(<code>{html.escape(', '.join(surv_e) if surv_e else 'none')}</code>)</td></tr>"
    )
    gs_d = [r['id'] for r in gt_s4d.get('rows', []) if r['survived']]
    gs_e = [r['id'] for r in gt_s4e.get('rows', []) if r['survived']]
    out.append(
        f"<tr><td><strong>Multi-Hit Gauntlet (n=8)</strong></td>"
        f"<td>{v3_ref['gauntlet']}</td>"
        f"<td><strong>{gt_s4d.get('survived', 0)}/{gt_s4d.get('total', 8)}</strong> "
        f"(<code>{html.escape(', '.join(gs_d) if gs_d else 'none')}</code>)</td>"
        f"<td><strong>{gt_s4e.get('survived', 0)}/{gt_s4e.get('total', 8)}</strong> "
        f"(<code>{html.escape(', '.join(gs_e) if gs_e else 'none')}</code>)</td></tr>"
    )
    return ''.join(out)


def build_s4e_review_html(
    review_path: Path,
    viewer_path: Path,
    runs: list[dict],
    eval_s4e: Path, showcase_s4e: Path, gauntlet_s4e: Path,
    eval_s4d: Path, showcase_s4d: Path, gauntlet_s4d: Path,
    s4e_ckpt: Path, s4d_ckpt: Path,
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
        eval_s4e, showcase_s4e, gauntlet_s4e, eval_s4d, showcase_s4d, gauntlet_s4d, s4e_ckpt, s4d_ckpt,
    )
    review_path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Stage 4e Natural-Gait Return-to-Walk + Multi-Hit Gauntlet (72/100 + 4/8 Gauntlet)</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:1360px;margin:2.5rem auto;padding:0 1.2rem;background:#0d141b;color:#e1ecf2}}a{{color:#7be1ca}}h1,h2{{letter-spacing:-.02em}}table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem;font-size:.92rem}}th,td{{text-align:left;padding:.6rem .75rem;border-bottom:1px solid #2a3c49;vertical-align:top}}.cta{{display:inline-block;padding:.65rem 1.1rem;background:#234e49;border:1px solid #5cc9b4;border-radius:8px;color:#ddfff7;text-decoration:none;font-weight:600;margin:.25rem 0}}</style>
<h1>Human Fly · Stage 4e Natural-Gait Return-to-Walk + Multi-Hit Gauntlet (<code>72/100</code> + <code>4/8 Gauntlet</code>)</h1>
<p><a class="cta" href="{viewer_rel}">▶ Open {len(runs)}-Run Interactive 3D Replay Viewer (Fruit-Fly Head + Fly-Swatter Toggles Included)</a></p>
<p>Pure-proprioceptive FlyWire Connectome <strong><code>flywire_distill_s4e_v2/student-bridge-dagger-best.pt</code></strong> (<code>skill_version=13</code>, ZERO external force/impulse/hit inputs, ZERO <code>MuscleMapper</code> at runtime) distilled from <code>bridge_walk_v6b</code>, compared side-by-side against Stage 4d (<code>s4d_v2c</code>) plus all 8 <strong>Multi-Hit Gauntlet</strong> scenarios (4 varied-interval/direction combos + 4 repeated same-spot/same-direction strikes).</p>
<p style="background:#15222d;border-left:4px solid #5cc9b4;padding:.65rem .9rem;border-radius:4px"><strong>What Changed vs Stage 4d:</strong> Removed the <code>+3.60 r_ub_s</code> arm-freeze penalty in <code>bridge_walk_v6b</code> / <code>s4e_v2</code> and added elbow-flexion, hand-height, anti-phase arm-leg swing, and rolling left/right stride-symmetry shaping. Post-recovery torso lean improved from <code>hdf=-0.013</code> (<code>s4d</code>) to <code>hdf=-0.057</code> on <code>lateral-040</code> (matching <code>calm-000</code>), <code>arm_corr</code> rose from <code>+0.437</code> to <code>+0.796</code>, and Multi-Hit Gauntlet survival rose from <code>1/8</code> (<code>s4d</code>) to <code>4/8</code> (<code>s4e</code>). Trade-off: Heavy Showcase moved from <code>3/10</code> (<code>s4d</code>) to <code>2/10</code> (<code>heavy-000</code> fell in Stage 4e).</p>
<h2>Selection, Heavy Showcase &amp; Multi-Hit Gauntlet Progression (<code>v2 held-out</code> remains sealed)</h2>
<table><thead><tr><th>Condition</th><th><code>skill-v3</code> (proprio)</th><th>Stage 4d (<code>s4d_v2c</code>)</th><th>Stage 4e (<code>s4e_v2 dagger-best it=33</code>)</th></tr></thead><tbody>{bench_html}</tbody></table>
<h2>Recorded Runs in the 3D Viewer</h2>
<table><thead><tr><th>Scenario Group</th><th>Controller</th><th>Run</th><th>Recorded Outcome</th><th>Net Forward Disp</th></tr></thead><tbody>{rows_html}</tbody></table>
</html>
""")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', type=Path, default=DEFAULT_S4E_CKPT)
    p.add_argument('--s4d-ckpt', type=Path, default=DEFAULT_S4D_CKPT)
    p.add_argument('--eval-json', type=Path, default=DEFAULT_S4E_EVAL)
    p.add_argument('--showcase-json', type=Path, default=DEFAULT_S4E_SHOWCASE)
    p.add_argument('--gauntlet-json', type=Path, default=DEFAULT_S4E_GAUNTLET)
    p.add_argument('--s4d-eval-json', type=Path, default=DEFAULT_S4D_EVAL)
    p.add_argument('--s4d-showcase-json', type=Path, default=DEFAULT_S4D_SHOWCASE)
    p.add_argument('--s4d-gauntlet-json', type=Path, default=DEFAULT_S4D_GAUNTLET)
    p.add_argument('--cases', type=Path, default=ROOT / 'artifacts/verification/common-native-review-v2-20261127/cases.json')
    p.add_argument('--init-states-npz', type=Path, default=DEFAULT_INIT_STATES_NPZ)
    p.add_argument('--selection-report', type=Path, default=DEFAULT_SELECTION_REPORT)
    p.add_argument('--output', type=Path, default=ROOT / 'artifacts/three-viewer-flywire-s4e-20261216')
    p.add_argument('--review', type=Path, default=ROOT / 'artifacts/flywire-s4e-review-20261216/index.html')
    p.add_argument('--hide-tendons', action='store_true')
    p.add_argument('--horizon-ticks', type=int, default=HORIZON)
    p.add_argument('--slugs', nargs='*', default=None)
    p.add_argument('--skip-review', action='store_true')
    args = p.parse_args()

    started = time.perf_counter()
    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    s4e_meta = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    s4d_meta = torch.load(args.s4d_ckpt, map_location='cpu', weights_only=False)
    s4e_steps = int(s4e_meta.get('steps', 1081344))
    s4d_steps = int(s4d_meta.get('steps', 4030464))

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

    all_specs = make_viewer_specs(str(args.ckpt), s4e_steps, str(args.s4d_ckpt), s4d_steps)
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
        build_s4e_review_html(
            args.review, args.output, runs,
            args.eval_json, args.showcase_json, args.gauntlet_json,
            args.s4d_eval_json, args.s4d_showcase_json, args.s4d_gauntlet_json,
            args.ckpt, args.s4d_ckpt,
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
        '<h1>Walking lab · Stage 4e Natural-Gait Return-to-Walk + Multi-Hit Gauntlet (FlyWire Connectome)</h1>'
        '<p class="intro">Stage 4e (72/100, 20/20 calm, 2/10 Heavy, 4/8 Multi-Hit Gauntlet) vs Stage 4d across heavy head strikes, lateral-040, wind-031, plus 8 Multi-Hit Gauntlet combos.</p>',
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
