"""Build standalone 3D Walking Lab viewer focused on diagnosing `mixed` omnidirectional
multi-pulse disturbances (plus showcasing our new 73/80 `skill_version=3` rescues)."""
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
from human_fly.common_native_review import ReviewWorld
from human_fly.measurements import AlignedBalanceSampler
from human_fly.runtime import ROOT, ZONE
from human_fly.stage0 import sha256
from scripts.build_bal4_viewer import record_viewer_episode
from scripts.gpu_dapg import load_graph_student

CKPT_V3 = 'artifacts/claude/bc/graph-bal4-mocap-skill-v3/checkpoint.pt'
CKPT_L4A = 'artifacts/claude/bc/graph-bal4-mocap-skill-l4a/checkpoint.pt'
CKPT_BAL4 = 'artifacts/claude/bc/graph-bal4/checkpoint.pt'

MIXED_SPECS = [
    # 1. Moderate forward-diagonal arm shove (ONLY 33 N*s, yet causes fall -> high-yield target!)
    dict(
        slug='v3-mixed-091',
        case_id='mixed-091',
        ckpt=CKPT_V3,
        algo='ppo',
        steps=2949120,
        group='1 · Forward-Diagonal Arm Yaw Shove · 33.2 N·s humerus_r (mixed-091)',
        label='73/80 skill-v3 · mixed-091 (fx=+69 N, fy=-38 N on right arm, 0.42 s) — Falls at 3.60 s',
        reason='Moderate 33.2 N·s forward-right shove on right humerus at 2.48 s (smaller impulse than 73.7 N·s back shoves we survive!), inducing yaw torque + diagonal drift.',
    ),
    # 2. Pure frontal/chest backward shove (fx = -125 N)
    dict(
        slug='v3-mixed-051',
        case_id='mixed-051',
        ckpt=CKPT_V3,
        algo='ppo',
        steps=2949120,
        group='2 · Frontal Chest Backward Shove · 55.6 N·s thoracic1 (mixed-051)',
        label='73/80 skill-v3 · mixed-051 (fx=-125 N, fy=+16 N on thorax, 0.44 s) — Falls at 3.58 s',
        reason='Frontal chest push (-125 N backward for 0.44 s at 2.54 s) reverses forward CoM velocity while the policy lacks a backward-retreat step primitive.',
    ),
    # 3. Survives Pulse 1, knocked backward by chest shove Pulse 2
    dict(
        slug='v3-mixed-050',
        case_id='mixed-050',
        ckpt=CKPT_V3,
        algo='ppo',
        steps=2949120,
        group='3 · Survives Pulse 1 -> Knocked Back by Chest Pulse 2 (mixed-050)',
        label='73/80 skill-v3 · mixed-050 (Pulse 1 @ 2.34 s OK -> fx=-141 N Pulse 2 @ 5.54 s) — Falls at 6.92 s',
        reason='Absorbs Pulse 1 (-60 N, +50 N at 2.34 s) and walks cleanly for 3.2 s, then gets hit backward by a -141 N chest shove at 5.54 s.',
    ),
    # 4. Survives Pulse 1, sustained 0.80s backward shove Pulse 2
    dict(
        slug='v3-mixed-041',
        case_id='mixed-041',
        ckpt=CKPT_V3,
        algo='ppo',
        steps=2949120,
        group='4 · Survives Pulse 1 -> 0.80 s Sustained Backward Pulse 2 (mixed-041)',
        label='73/80 skill-v3 · mixed-041 (Pulse 1 @ 2.24 s OK -> 73.7 N·s backward @ 5.82 s) — Falls at 7.18 s',
        reason='Recovers cleanly from Pulse 1 at 2.24 s, then faces a sustained 0.80 s backward push (fx=-90 N, fy=-18 N) starting at 5.82 s.',
    ),
    # 5. Backward-left diagonal arm blast (fx = -68 N, fy = +89 N on humerus_l)
    dict(
        slug='v3-mixed-000',
        case_id='mixed-000',
        ckpt=CKPT_V3,
        algo='ppo',
        steps=2949120,
        group='5 · Backward-Left Arm Shove · 40.4 N·s humerus_l (mixed-000)',
        label='73/80 skill-v3 · mixed-000 (fx=-68 N, fy=+89 N on left arm, 0.36 s) — Falls at 4.06 s',
        reason='40.4 N·s backward-left shove on left humerus at 2.76 s, combining backward deceleration, leftward CoM shift, and trunk yaw.',
    ),
    # 6. Sharp backward-right arm jab (31.5 N*s on humerus_r)
    dict(
        slug='v3-mixed-070',
        case_id='mixed-070',
        ckpt=CKPT_V3,
        algo='ppo',
        steps=2949120,
        group='6 · Sharp Backward-Right Arm Jab · 31.5 N·s humerus_r (mixed-070)',
        label='73/80 skill-v3 · mixed-070 (fx=-53 N, fy=-133 N on right arm, 0.22 s) — Falls at 4.18 s',
        reason='0.22 s sharp backward-right jab (31.5 N·s) to right humerus at 2.82 s.',
    ),
    # 7. Post-shove recovery transition stumble after +136 N forward shove
    dict(
        slug='v3-mixed-001',
        case_id='mixed-001',
        ckpt=CKPT_V3,
        algo='ppo',
        steps=2949120,
        group='7 · Post-Recovery Transition After +136 N Thorax Shove (mixed-001)',
        label='73/80 skill-v3 · mixed-001 (+136 N @ 2.08 s arrested -> stumbles @ 5.52 s)',
        reason='Arrests the +136 N forward shove at 2.08 s (+1.22 s longer than graph-bal4!), but loses gait rhythm at 5.52 s before Pulse 2 (6.30 s).',
    ),
    # 8. Survives Pulse 1, +153 N lateral arm blast at Pulse 2
    dict(
        slug='v3-mixed-021',
        case_id='mixed-021',
        ckpt=CKPT_V3,
        algo='ppo',
        steps=2949120,
        group='8 · Survives Pulse 1 -> +153 N Lateral Arm Blast @ 5.54 s (mixed-021)',
        label='73/80 skill-v3 · mixed-021 (Pulse 1 @ 2.82 s OK -> fy=+153 N @ 5.54 s) — Falls at 6.68 s',
        reason='Survives diagonal Pulse 1 (fx=+77 N, fy=-42 N at 2.82 s) and resumes walking, then receives a 153 N leftward arm blast at 5.54 s.',
    ),
    # 9. Extreme 121 N*s sustained diagonal arm blast
    dict(
        slug='v3-mixed-010',
        case_id='mixed-010',
        ckpt=CKPT_V3,
        algo='ppo',
        steps=2949120,
        group='9 · Extreme 121 N·s Sustained Diagonal Arm Blast (mixed-010)',
        label='73/80 skill-v3 · mixed-010 (fx=+82 N, fy=-131 N for 0.78 s on left arm) — Falls at 3.14 s',
        reason='Extreme 155 N diagonal force applied to left humerus for 0.78 s (121 N·s impulse) starting at 2.26 s.',
    ),
    # 10. Showcase rescue: back-060 (73.7 N*s sustained 1.18 s shove)
    dict(
        slug='v3-back-060',
        case_id='back-060',
        ckpt=CKPT_V3,
        algo='ppo',
        steps=2949120,
        group='10 · NEW RESCUE · 73.7 N·s Sustained 1.18 s Back Shove (back-060, 19/20 back!)',
        label='73/80 skill-v3 · back-060 (62.5 N × 1.18 s) — SURVIVED 30.0 s (bal4 fell @ 4.66 s)',
        reason='1.18 s sustained 62.5 N forward shove (73.7 N·s): skill-v3 unsaturates the walk encoder and sprints cleanly back into steady gait for all 30.0 s.',
    ),
    dict(
        slug='bal4-back-060',
        case_id='back-060',
        ckpt=CKPT_BAL4,
        algo='imitation',
        steps=10000,
        group='10 · NEW RESCUE · 73.7 N·s Sustained 1.18 s Back Shove (back-060, 19/20 back!)',
        label='Previous graph-bal4 · back-060 (62.5 N × 1.18 s) — Fell at 4.66 s',
        reason='Identical 73.7 N·s sustained shove on previous 71/80 graph-bal4: pitches forward and falls at 4.66 s.',
    ),
    # 11. Showcase rescue: lateral-040 (86.4 N lateral shove)
    dict(
        slug='l4a-lateral-040',
        case_id='lateral-040',
        ckpt=CKPT_L4A,
        algo='ppo',
        steps=2621440,
        group='11 · NEW RESCUE · 86.4 N Lateral Thorax Shove (lateral-040, 17/20 lateral!)',
        label='72/80 L4-A mocap-skill · lateral-040 (fy=+86.4 N) — SURVIVED 30.0 s (bal4 fell @ 4.38 s)',
        reason='86.4 N leftward thorax shove at 2.22 s: pre-trained mocap lateral/crossover skill basis arrests sideways momentum and walks 30.0 s.',
    ),
]


def build_mixed_review_html(review_path: Path, viewer_path: Path, runs: list[dict], muscles_viewer_path: Path | None = None):
    review_path.parent.mkdir(parents=True, exist_ok=True)
    viewer_rel = html.escape(os.path.relpath(viewer_path / 'index.html', review_path.parent), quote=True)
    muscles_btn = ''
    if muscles_viewer_path is not None:
        m_rel = html.escape(os.path.relpath(muscles_viewer_path / 'index.html', review_path.parent), quote=True)
        muscles_btn = f' &nbsp; <a class="cta" style="background:#3b2328;border-color:#d96b70" href="{m_rel}">▶ Open 700-Muscle Close-Up Mixed Viewer (4 Archetypes · Dynamic Tendons)</a>'
    rows_parts = []
    for r in runs:
        scen = r['group']
        pf = r['metrics']['physical_fall']
        out_str = f"Survived {r['times'][-1]:.1f} s" if pf is None else f"Fell at {pf['time']:.2f} s"
        rows_parts.append(
            f"<tr><td>{html.escape(scen)}</td><td>{html.escape(r['label'])}</td>"
            f"<td>{out_str}</td><td>{r['metrics']['pelvis_displacement'][0]:.2f} m</td></tr>"
        )
    rows_html = ''.join(rows_parts)
    review_path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Mixed Shove Diagnostic &amp; 73/80 Mocap-Skill Viewer</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:1160px;margin:2.5rem auto;padding:0 1.2rem;background:#0d141b;color:#e1ecf2}}a{{color:#7be1ca}}h1,h2{{letter-spacing:-.02em}}table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem;font-size:.92rem}}th,td{{text-align:left;padding:.6rem .75rem;border-bottom:1px solid #2a3c49}}.cta{{display:inline-block;padding:.65rem 1.1rem;background:#234e49;border:1px solid #5cc9b4;border-radius:8px;color:#ddfff7;text-decoration:none;font-weight:600;margin:.25rem 0}}</style>
<h1>Human Fly · <code>mixed</code> Diagnostic Lab &amp; <code>73/80</code> Mocap-Skill Showcase</h1>
<p><a class="cta" href="{viewer_rel}">▶ Open 12-Run Interactive Mixed Diagnostic 3D Viewer (Skeletal + Force Vectors + Mechanics)</a>{muscles_btn}</p>
<p>Inspecting all 4 physical failure archetypes in <code>mixed</code> (frontal/chest backward shoves <code>fx &lt; 0</code>, off-center <code>humerus</code> yaw-inducing diagonal shoves, post-shove gait transition, and multi-pulse second-hit knockouts) on our new <strong>73/80 (91.25% non-mixed)</strong> <code>skill_version=3</code> FlyWire student.</p>
<h2>100-Case Review Matrix v2 Selection Progression</h2>
<table><thead><tr><th>Condition (n=20 each)</th><th><code>graph-bal2x</code></th><th><code>graph-bal4</code></th><th><code>mocap-skill L4-A</code> (i80)</th><th><code>mocap-skill v3</code> (L4-C i90)</th></tr></thead><tbody>
<tr><td><code>calm</code></td><td>20/20</td><td>20/20</td><td><strong>20/20</strong></td><td><strong>20/20</strong></td></tr>
<tr><td><code>wind</code></td><td>13/20</td><td>18/20</td><td>18/20 (i120: <strong>19/20</strong>)</td><td>18/20</td></tr>
<tr><td><code>lateral</code></td><td>11/20</td><td>16/20</td><td><strong>17/20 (85%)</strong></td><td>16/20</td></tr>
<tr><td><code>back</code></td><td>9/20</td><td>17/20</td><td>17/20</td><td><strong>19/20 (95%!)</strong></td></tr>
<tr><td><strong>Total Non-Mixed (80)</strong></td><td>53/80 (66.3%)</td><td>71/80 (88.8%)</td><td><strong>72/80 (+1/-0)</strong></td><td><strong>73/80 (91.3%, +2/-0)</strong></td></tr>
<tr><td><code>mixed</code></td><td>0/20 (4.35 s)</td><td>0/20 (4.53 s)</td><td>0/20 (4.53 s)</td><td>0/20 (<strong>4.60 s</strong>; 2 × 30s in train)</td></tr>
</tbody></table>
<h2>12 Recorded Runs in the 3D Viewer</h2>
<table><thead><tr><th>Archetype / Scenario</th><th>Run</th><th>Outcome</th><th>Forward Distance</th></tr></thead><tbody>{rows_html}</tbody></table>
</html>
""")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', type=Path, default=ROOT / 'artifacts/verification/common-native-review-v2-20261127/cases.json')
    p.add_argument('--output', type=Path, default=ROOT / 'artifacts/three-viewer-mixed-20261130')
    p.add_argument('--review', type=Path, default=ROOT / 'artifacts/mixed-review-20261130/index.html')
    p.add_argument('--muscles-output', type=Path, default=ROOT / 'artifacts/three-viewer-mixed-muscles-20261130')
    p.add_argument('--hide-tendons', action='store_true')
    p.add_argument('--horizon-ticks', type=int, default=HORIZON)
    p.add_argument('--slugs', nargs='*', default=None)
    p.add_argument('--skip-review', action='store_true')
    args = p.parse_args()

    started = time.perf_counter()
    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    cases_by_id = {c['id']: c for c in json.loads(args.cases.read_text())['cases']}
    world = ReviewWorld()
    m = world.model
    sampler = AlignedBalanceSampler(SimpleNamespace(model=m, data=world.data, pelvis_id=m.body('pelvis').id))
    scene = mujoco.MjvScene(m, maxgeom=10000)
    option, camera = mujoco.MjvOption(), mujoco.MjvCamera()
    if args.hide_tendons:
        option.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False

    specs = [s for s in MIXED_SPECS if (not args.slugs or s['slug'] in args.slugs)]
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
        runs.append(run_entry)

    if not args.skip_review:
        build_mixed_review_html(args.review, args.output, runs, muscles_viewer_path=args.muscles_output)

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
        '<h1>Walking lab · Mixed Diagnostic &amp; 73/80 Skill-v3</h1><p class="intro">Inspect omnidirectional mixed shoves (force arrows + foot loads + CoM velocity) &amp; new 73/80 rescues.</p>',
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
        checkpoint_sha256={ckpt: sha256(ROOT / ckpt) for ckpt in sorted(actors)},
    )
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(viewer=str(args.output / 'index.html'), review=str(args.review),
                          episodes=len(runs), frames=manifest['frames'],
                          html_mb=round(manifest['html_bytes'] / 1e6, 2))), flush=True)


if __name__ == '__main__':
    main()
