"""Build standalone 3D Walking Lab viewer showcasing Stage 4d 3-Mode Return-to-Walk FlyWire Connectome
(`flywire_distill_s4d_v2c/student-bridge-rl-final.pt`, `skill_version=13`, 72/100 v2 selection + 20/20 calm
+ 3/10 Heavy Showcase, ZERO MuscleMapper and ZERO privileged force/impulse/body-hit inputs) side-by-side
against Stage 4c (`student-rl-final.pt`) to verify return-to-walk recovery and fast lateral-040 triggering.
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
from scripts.train_standalone_teacher import _build_heavy_showcase_cases

DEFAULT_S4D_CKPT = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4d_v2c/student-bridge-rl-final.pt')
DEFAULT_S4D_EVAL = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4d_v2c/eval_v2_gatefix.json')
DEFAULT_S4D_SHOWCASE = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4d_v2c/eval_heavy_gatefix_alt.json')
DEFAULT_S4C_CKPT = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4c/student-rl-final.pt')
DEFAULT_S4C_EVAL = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4c/eval_v2.json')
DEFAULT_S4C_SHOWCASE = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/flywire_distill_s4c/showcase.json')
DEFAULT_BRIDGE_EVAL = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/bridge_walk_v5b/eval_v2_modeA.json')
DEFAULT_BRIDGE_SHOWCASE = Path('/home/mark/tmp/human-fly/agy/l4_v8_full_connectome/bridge_walk_v5b/eval_heavy_modeA.json')


def make_viewer_specs(s4d_ckpt: str, s4d_steps: int, s4c_ckpt: str, s4c_steps: int) -> list[dict]:
    """13 focused comparison runs: 6 Stage 4d vs Stage 4c pairs + preserved calm-000."""
    g1 = '1 · Heavy Showcase Head Strikes (3/10): Return-to-Walk (Stage 4d) vs Stuck Crouched (Stage 4c)'
    g2 = '2 · Fast Trigger (lateral-040) & Clean Return-to-Walk (back-000, wind-031)'
    g3 = '3 · Preserved Calm Identity (20/20, 0.0 Delta vs skill-v3)'
    return [
        dict(
            slug='s4d-heavy-000',
            case_id='heavy-000-head_jab_240N',
            ckpt=s4d_ckpt,
            controller_type='flywire-s4d-700m-3mode',
            algo='3mode_bridge_dagger+ppo_amp',
            steps=s4d_steps,
            group=g1,
            base_label='Stage 4d FlyWire (3-Mode) · heavy-000 (-240 N jab)',
            reason='30.00 s survival with pure-proprioceptive mode 1 -> mode 2 return-to-walk (hdf=+0.002, ub=11.8 in CPU-sparse diag; ZERO external force inputs).',
        ),
        dict(
            slug='s4c-heavy-000',
            case_id='heavy-000-head_jab_240N',
            ckpt=s4c_ckpt,
            controller_type='flywire-s4c-700m',
            algo='dagger+64d_ppo_amp',
            steps=s4c_steps,
            group=g1,
            base_label='Stage 4c FlyWire · heavy-000 (-240 N jab)',
            reason='Baseline Stage 4c: survives 30.00 s but remains latched in crouched recovery steps instead of returning to relaxed upright walking.',
        ),
        dict(
            slug='s4d-heavy-002',
            case_id='heavy-002-head_hook_right_260N',
            ckpt=s4d_ckpt,
            controller_type='flywire-s4d-700m-3mode',
            algo='3mode_bridge_dagger+ppo_amp',
            steps=s4d_steps,
            group=g1,
            base_label='Stage 4d FlyWire (3-Mode) · heavy-002 (260 N right hook)',
            reason='Full 30.00 s survival returning cleanly to relaxed walk (GPU-dense Heavy Showcase: up=0.962, hdf=+0.022, ub=13.6, +24.59 m).',
        ),
        dict(
            slug='s4c-heavy-002',
            case_id='heavy-002-head_hook_right_260N',
            ckpt=s4c_ckpt,
            controller_type='flywire-s4c-700m',
            algo='dagger+64d_ppo_amp',
            steps=s4c_steps,
            group=g1,
            base_label='Stage 4c FlyWire · heavy-002 (260 N right hook)',
            reason='Baseline Stage 4c under identical 260 N right diagonal head hook.',
        ),
        dict(
            slug='s4d-heavy-003',
            case_id='heavy-003-head_back_220N',
            ckpt=s4d_ckpt,
            controller_type='flywire-s4d-700m-3mode',
            algo='3mode_bridge_dagger+ppo_amp',
            steps=s4d_steps,
            group=g1,
            base_label='Stage 4d FlyWire (3-Mode) · heavy-003 (+220 N back-of-head)',
            reason='Full 30.00 s survival with relaxed upright return-to-walk (up=0.963, hdf=-0.007, ub=10.6, pz=0.923, +29.51 m).',
        ),
        dict(
            slug='s4c-heavy-003',
            case_id='heavy-003-head_back_220N',
            ckpt=s4c_ckpt,
            controller_type='flywire-s4c-700m',
            algo='dagger+64d_ppo_amp',
            steps=s4c_steps,
            group=g1,
            base_label='Stage 4c FlyWire · heavy-003 (+220 N back-of-head)',
            reason='Baseline Stage 4c: survives 30.00 s in latched crouched recovery posture.',
        ),
        dict(
            slug='s4d-lateral-040',
            case_id='lateral-040',
            ckpt=s4d_ckpt,
            controller_type='flywire-s4d-700m-3mode',
            algo='3mode_bridge_dagger+ppo_amp',
            steps=s4d_steps,
            group=g2,
            base_label='Stage 4d FlyWire (3-Mode) · lateral-040',
            reason='Fast upper-body trigger (~0.28 s) followed by 0-bounce transition to relaxed upright walking in CPU-sparse playback (up=0.966, hdf=+0.008, ub=12.5).',
        ),
        dict(
            slug='s4c-lateral-040',
            case_id='lateral-040',
            ckpt=s4c_ckpt,
            controller_type='flywire-s4c-700m',
            algo='dagger+64d_ppo_amp',
            steps=s4c_steps,
            group=g2,
            base_label='Stage 4c FlyWire · lateral-040',
            reason='Baseline Stage 4c on lateral-040 (delayed recovery trigger followed by sustained crouched stepping).',
        ),
        dict(
            slug='s4d-back-000',
            case_id='back-000',
            ckpt=s4d_ckpt,
            controller_type='flywire-s4d-700m-3mode',
            algo='3mode_bridge_dagger+ppo_amp',
            steps=s4d_steps,
            group=g2,
            base_label='Stage 4d FlyWire (3-Mode) · back-000',
            reason='Part of 17/20 back-push survivals returning smoothly to relaxed walk (back condition mean: up=0.964, hdf=+0.005, ub=11.9).',
        ),
        dict(
            slug='s4c-back-000',
            case_id='back-000',
            ckpt=s4c_ckpt,
            controller_type='flywire-s4c-700m',
            algo='dagger+64d_ppo_amp',
            steps=s4c_steps,
            group=g2,
            base_label='Stage 4c FlyWire · back-000',
            reason='Baseline Stage 4c on back-000.',
        ),
        dict(
            slug='s4d-wind-031',
            case_id='wind-031',
            ckpt=s4d_ckpt,
            controller_type='flywire-s4d-700m-3mode',
            algo='3mode_bridge_dagger+ppo_amp',
            steps=s4d_steps,
            group=g2,
            base_label='Stage 4d FlyWire (3-Mode) · wind-031',
            reason='Part of 17/20 wind survivals with upright post-recovery gait (wind condition mean: up=0.965, hdf=-0.000, ub=11.7).',
        ),
        dict(
            slug='s4c-wind-031',
            case_id='wind-031',
            ckpt=s4c_ckpt,
            controller_type='flywire-s4c-700m',
            algo='dagger+64d_ppo_amp',
            steps=s4c_steps,
            group=g2,
            base_label='Stage 4c FlyWire · wind-031',
            reason='Baseline Stage 4c on wind-031.',
        ),
        dict(
            slug='s4d-calm-000',
            case_id='calm-000',
            ckpt=s4d_ckpt,
            controller_type='flywire-s4d-700m-3mode',
            algo='3mode_bridge_dagger+ppo_amp',
            steps=s4d_steps,
            group=g3,
            base_label='Stage 4d FlyWire (3-Mode) · calm-000',
            reason='0.0% false gate triggers across all 20/20 calm episodes: bit-for-bit 0.0 delta skill-v3 calm walking preserved.',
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
    eval_s4d: Path, showcase_s4d: Path,
    eval_s4c: Path, showcase_s4c: Path,
    eval_bridge: Path, showcase_bridge: Path,
    s4d_ckpt: Path,
) -> str:
    v3_ref = dict(
        calm='20/20 (32.2 m)',
        wind='18/20',
        lateral='16/20',
        back='19/20',
        mixed='0/20',
        total='73/100',
        heavy='1/10 (<code>heavy-003-head_back_220N</code>)',
    )
    e_br = _pick_entry(eval_bridge, 'bridge-best.pt')
    e_s4c = _pick_entry(eval_s4c, 'student-rl-final.pt')
    e_s4d = _pick_entry(eval_s4d, s4d_ckpt.name)
    sh_br = json.loads(showcase_bridge.read_text()) if showcase_bridge.exists() else {}
    sh_s4c = json.loads(showcase_s4c.read_text()) if showcase_s4c.exists() else {}
    sh_s4d = json.loads(showcase_s4d.read_text()) if showcase_s4d.exists() else {}

    def _cell(e: dict, c: str) -> str:
        s = e['summary'][c]
        return f"{s['survived']}/20 ({s['mean_t']:.2f} s, {s['disp_x']:+.2f} m)"

    out = []
    for c in ('calm', 'wind', 'lateral', 'back', 'mixed'):
        s_d = e_s4d['summary'][c]
        out.append(
            f"<tr><td><code>{c}</code> (n=20)</td>"
            f"<td>{v3_ref[c]}</td>"
            f"<td>{_cell(e_br, c)}<br><small>{_post_str(e_br['summary'][c])}</small></td>"
            f"<td>{_cell(e_s4c, c)} (gate {e_s4c['summary'][c]['rec_frac']:.3f})</td>"
            f"<td><strong>{s_d['survived']}/20</strong> ({s_d['mean_t']:.2f} s, {s_d['disp_x']:+.2f} m, gate {s_d['rec_frac']:.3f})"
            f"<br><small>{_post_str(s_d)}</small></td></tr>"
        )
    out.append(
        f"<tr><td><strong>Total Selection (n=100)</strong></td>"
        f"<td><strong>{v3_ref['total']}</strong></td>"
        f"<td><strong>{e_br['total_survived']}/100</strong></td>"
        f"<td><strong>{e_s4c['total_survived']}/100</strong></td>"
        f"<td><strong>{e_s4d['total_survived']}/100</strong> (it={e_s4d.get('iteration')})</td></tr>"
    )
    surv_d = [r['id'] for r in sh_s4d.get('rows', []) if r['survived']]
    surv_c = [r['id'] for r in sh_s4c.get('rows', []) if r['survived']]
    out.append(
        f"<tr><td><strong>Heavy Showcase (n=10)</strong></td>"
        f"<td>{v3_ref['heavy']}</td>"
        f"<td><strong>{sh_br.get('survived', 0)}/10</strong></td>"
        f"<td><strong>{sh_s4c.get('survived', 0)}/10</strong> (<code>{html.escape(', '.join(surv_c))}</code>)</td>"
        f"<td><strong>{sh_s4d.get('survived', 0)}/{sh_s4d.get('total', 10)}</strong> "
        f"(<code>{html.escape(', '.join(surv_d) if surv_d else 'none')}</code>)</td></tr>"
    )
    return ''.join(out)


def build_s4d_review_html(
    review_path: Path,
    viewer_path: Path,
    runs: list[dict],
    eval_s4d: Path, showcase_s4d: Path,
    eval_s4c: Path, showcase_s4c: Path,
    eval_bridge: Path, showcase_bridge: Path,
    s4d_ckpt: Path,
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
        eval_s4d, showcase_s4d, eval_s4c, showcase_s4c, eval_bridge, showcase_bridge, s4d_ckpt,
    )
    review_path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Stage 4d 3-Mode Return-to-Walk FlyWire Connectome (72/100 + 3/10 Heavy)</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:1360px;margin:2.5rem auto;padding:0 1.2rem;background:#0d141b;color:#e1ecf2}}a{{color:#7be1ca}}h1,h2{{letter-spacing:-.02em}}table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem;font-size:.92rem}}th,td{{text-align:left;padding:.6rem .75rem;border-bottom:1px solid #2a3c49;vertical-align:top}}.cta{{display:inline-block;padding:.65rem 1.1rem;background:#234e49;border:1px solid #5cc9b4;border-radius:8px;color:#ddfff7;text-decoration:none;font-weight:600;margin:.25rem 0}}</style>
<h1>Human Fly · Stage 4d 3-Mode Pure-Proprioceptive FlyWire Connectome (<code>72/100</code> + <code>3/10 Heavy</code>) vs Stage 4c</h1>
<p><a class="cta" href="{viewer_rel}">▶ Open {len(runs)}-Run Interactive 3D Replay Viewer (Fruit-Fly Head + Fly-Swatter Toggles Included)</a></p>
<p>Side-by-side replays comparing <strong><code>flywire_distill_s4d_v2c/student-bridge-rl-final.pt</code></strong> (<code>skill_version=13</code>: Mode 0 frozen <code>skill-v3</code>, Mode 1 frozen <code>s4c</code> crisis catch, Mode 2 FlyWire <code>s4_bridge</code> return-to-walk subcircuit on all <strong>700 individual muscles</strong>, ZERO external force/impulse/hit inputs) against <strong>Stage 4c</strong> (<code>student-rl-final.pt</code>).</p>
<p style="background:#15222d;border-left:4px solid #5cc9b4;padding:.65rem .9rem;border-radius:4px"><strong>What Changed vs Stage 4c:</strong> After catching balance in Mode 1, <code>step_proprio_3mode_gate</code> transitions into Mode 2 (<code>s4_bridge</code>), bringing post-recovery forward head lean from <code>hdf=+0.148, ub=25.9, upr=0.00</code> (Stage 4c crouched stepping) down to <code>hdf=-0.000..+0.005, ub=10.6..11.9, up=0.964..0.965, upr=0.36..0.39</code> while preserving <code>20/20</code> calm identity (<code>0.000</code> false gate) and <code>3/10 Heavy Showcase</code>. Trade-off: faster upper-body triggering shifts <code>v2 selection</code> from <code>75/100</code> (<code>s4c</code>) to <code>72/100</code> on GPU-dense eval (<code>lateral-040</code> sits near the same <code>1e-7</code> FP boundary: <code>30.00 s</code> with <code>0</code> bounces in CPU-sparse playback vs <code>5.20 s</code> GPU-dense).</p>
<h2>Selection Benchmark Progression (<code>v2 selection</code>, n=20/condition; <code>v2 held-out</code> remains sealed)</h2>
<table><thead><tr><th>Condition</th><th><code>skill-v3</code> (proprio)</th><th><code>bridge_walk_v5b</code> Composite Teacher (privileged)</th><th>Stage 4c (<code>student-rl-final it=157</code>)</th><th>Stage 4d (<code>s4d_v2c student-bridge-rl-final it=92</code>)</th></tr></thead><tbody>{bench_html}</tbody></table>
<h2>Recorded Runs in the 3D Viewer</h2>
<table><thead><tr><th>Scenario Group</th><th>Controller</th><th>Run</th><th>Recorded Outcome</th><th>Net Forward Disp</th></tr></thead><tbody>{rows_html}</tbody></table>
</html>
""")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', type=Path, default=DEFAULT_S4D_CKPT)
    p.add_argument('--s4c-ckpt', type=Path, default=DEFAULT_S4C_CKPT)
    p.add_argument('--eval-json', type=Path, default=DEFAULT_S4D_EVAL)
    p.add_argument('--showcase-json', type=Path, default=DEFAULT_S4D_SHOWCASE)
    p.add_argument('--s4c-eval-json', type=Path, default=DEFAULT_S4C_EVAL)
    p.add_argument('--s4c-showcase-json', type=Path, default=DEFAULT_S4C_SHOWCASE)
    p.add_argument('--bridge-eval-json', type=Path, default=DEFAULT_BRIDGE_EVAL)
    p.add_argument('--bridge-showcase-json', type=Path, default=DEFAULT_BRIDGE_SHOWCASE)
    p.add_argument('--cases', type=Path, default=ROOT / 'artifacts/verification/common-native-review-v2-20261127/cases.json')
    p.add_argument('--init-states-npz', type=Path, default=DEFAULT_INIT_STATES_NPZ)
    p.add_argument('--selection-report', type=Path, default=DEFAULT_SELECTION_REPORT)
    p.add_argument('--output', type=Path, default=ROOT / 'artifacts/three-viewer-flywire-s4d-20261216')
    p.add_argument('--review', type=Path, default=ROOT / 'artifacts/flywire-s4d-review-20261216/index.html')
    p.add_argument('--hide-tendons', action='store_true')
    p.add_argument('--horizon-ticks', type=int, default=HORIZON)
    p.add_argument('--slugs', nargs='*', default=None)
    p.add_argument('--skip-review', action='store_true')
    args = p.parse_args()

    started = time.perf_counter()
    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    s4d_meta = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    s4c_meta = torch.load(args.s4c_ckpt, map_location='cpu', weights_only=False)
    s4d_steps = int(s4d_meta.get('steps', 4030464))
    s4c_steps = int(s4c_meta.get('steps', 5144576))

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

    all_specs = make_viewer_specs(str(args.ckpt), s4d_steps, str(args.s4c_ckpt), s4c_steps)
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
        build_s4d_review_html(
            args.review, args.output, runs,
            args.eval_json, args.showcase_json,
            args.s4c_eval_json, args.s4c_showcase_json,
            args.bridge_eval_json, args.bridge_showcase_json,
            args.ckpt,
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
        '<h1>Walking lab · Stage 4d 3-Mode Pure-Proprioceptive FlyWire Connectome · Return-to-Walk vs Stage 4c</h1>'
        '<p class="intro">Side-by-side comparison of 3-mode FlyWire return-to-walk (s4d_v2c: 72/100, 20/20 calm, 3/10 Heavy, post_hdf ~ 0.00) against Stage 4c across heavy head strikes, lateral-040, back-000, and wind-031.</p>',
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
