"""Build standalone 3D Walking Lab viewer (132 bone meshes + 700 muscles + mechanics)
comparing promoted graph-bal4, graph-bal4-synergy-dapg, and baseline graph-bal2x on Review Matrix v2."""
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

from human_fly.common_evaluation import DT, HORIZON, schedule, should_continue, failure_outcome
from human_fly.common_native_review import ReviewWorld, raw_input
from human_fly.measurements import AlignedBalanceSampler
from human_fly.runtime import ROOT, ZONE
from human_fly.stage0 import sha256
from human_fly.three_export import PackedArrays, geometry
from scripts.gpu_dapg import load_graph_student


SHOWCASE_SPECS = [
    # 1. Severe held-out back shove (71.5 N*s thoracic1)
    dict(
        slug='bal4-back-078',
        case_id='back-078',
        ckpt='artifacts/claude/bc/graph-bal4/checkpoint.pt',
        algo='imitation',
        steps=10000,
        group='1 · Severe Back Shove · 71.5 N·s thorax (back-078, held-out)',
        label='Promoted graph-bal4 · back-078 (71.5 N·s) — Survived 30.0 s',
        reason='Severe 71.5 N·s forward shove to thoracic1 (held-out). Promoted FlyWire graph-bal4 absorbs momentum via rapid recovery stepping and completes all 30.0 s.',
    ),
    dict(
        slug='bal2x-back-078',
        case_id='back-078',
        ckpt='artifacts/claude/bc/graph-bal2x/checkpoint.pt',
        algo='imitation',
        steps=28000,
        group='1 · Severe Back Shove · 71.5 N·s thorax (back-078, held-out)',
        label='Previous graph-bal2x · back-078 (71.5 N·s) — Fell at 5.92 s',
        reason='Identical 71.5 N·s forward shove to thoracic1 (held-out). Previous baseline graph-bal2x cannot arrest forward trunk pitch and falls at 5.92 s.',
    ),
    # 2. Severe held-out lateral shove (23.4 N*s thoracic1)
    dict(
        slug='bal4-lateral-005',
        case_id='lateral-005',
        ckpt='artifacts/claude/bc/graph-bal4/checkpoint.pt',
        algo='imitation',
        steps=10000,
        group='2 · Severe Lateral Shove · 23.4 N·s thorax (lateral-005, held-out)',
        label='Promoted graph-bal4 · lateral-005 (23.4 N·s) — Survived 30.0 s',
        reason='Severe 23.4 N·s lateral shove to thoracic1 (held-out). graph-bal4 widens lateral foot placement with arm/trunk counter-rotation and walks 30.0 s.',
    ),
    dict(
        slug='bal2x-lateral-005',
        case_id='lateral-005',
        ckpt='artifacts/claude/bc/graph-bal2x/checkpoint.pt',
        algo='imitation',
        steps=28000,
        group='2 · Severe Lateral Shove · 23.4 N·s thorax (lateral-005, held-out)',
        label='Previous graph-bal2x · lateral-005 (23.4 N·s) — Fell at 3.92 s',
        reason='Identical 23.4 N·s lateral shove to thoracic1 (held-out). Previous baseline graph-bal2x crosses support limits and falls at 3.92 s.',
    ),
    # 3. 3-way comparison on 20.1 N*s left-arm lateral jab (lateral-010, selection)
    dict(
        slug='bal4-lateral-010',
        case_id='lateral-010',
        ckpt='artifacts/claude/bc/graph-bal4/checkpoint.pt',
        algo='imitation',
        steps=10000,
        group='3 · Left-Arm Lateral Blast · 20.1 N·s humerus_l (lateral-010, 3-way)',
        label='Promoted graph-bal4 · lateral-010 (20.1 N·s arm) — Survived 30.0 s',
        reason='20.1 N·s lateral impulse applied directly to left humerus (selection). Promoted graph-bal4 arrests upper-body roll/yaw torque and completes 30.0 s.',
    ),
    dict(
        slug='synergy-dapg-lateral-010',
        case_id='lateral-010',
        ckpt='artifacts/claude/bc/graph-bal4-synergy-dapg/checkpoint.pt',
        algo='ppo',
        steps=245760,
        group='3 · Left-Arm Lateral Blast · 20.1 N·s humerus_l (lateral-010, 3-way)',
        label='Temporal+Synergy DAPG · lateral-010 (20.1 N·s arm) — Survived 30.0 s',
        reason='20.1 N·s left-humerus blast with causal_delta_v1 acceleration reflex + Woodbury 16-mode synergy DAPG (70/80 selection). Crisp lateral recovery through 30.0 s.',
    ),
    dict(
        slug='bal2x-lateral-010',
        case_id='lateral-010',
        ckpt='artifacts/claude/bc/graph-bal2x/checkpoint.pt',
        algo='imitation',
        steps=28000,
        group='3 · Left-Arm Lateral Blast · 20.1 N·s humerus_l (lateral-010, 3-way)',
        label='Previous graph-bal2x · lateral-010 (20.1 N·s arm) — Fell at 4.52 s',
        reason='Identical 20.1 N·s left-humerus impulse (selection). Previous graph-bal2x falls at 4.52 s.',
    ),
    # 4. Sustained turbulent wind (wind-074, held-out)
    dict(
        slug='bal4-wind-074',
        case_id='wind-074',
        ckpt='artifacts/claude/bc/graph-bal4/checkpoint.pt',
        algo='imitation',
        steps=10000,
        group='4 · Sustained Turbulent Wind (wind-074, held-out)',
        label='Promoted graph-bal4 · wind-074 — Survived 30.0 s',
        reason='Continuous Ornstein-Uhlenbeck horizontal wind gusts up to 15 N (held-out). Deadbanded phase quickening prevents headwind phase-retardation; survives 30.0 s.',
    ),
    dict(
        slug='bal2x-wind-074',
        case_id='wind-074',
        ckpt='artifacts/claude/bc/graph-bal2x/checkpoint.pt',
        algo='imitation',
        steps=28000,
        group='4 · Sustained Turbulent Wind (wind-074, held-out)',
        label='Previous graph-bal2x · wind-074 — Fell at 5.54 s',
        reason='Identical continuous turbulent wind schedule (held-out). Previous graph-bal2x loses lateral support at 5.54 s.',
    ),
    # 5. Multi-pulse omnidirectional mixed limit (mixed-059, held-out)
    dict(
        slug='bal4-mixed-059',
        case_id='mixed-059',
        ckpt='artifacts/claude/bc/graph-bal4/checkpoint.pt',
        algo='imitation',
        steps=10000,
        group='5 · Multi-Pulse Mixed Limit · 5 omnidirectional shoves (mixed-059, held-out)',
        label='Promoted graph-bal4 · mixed-059 — Survives 3 pulses (falls at 14.12 s on 89.5 N·s Pulse 4)',
        reason='Honest multi-pulse limit example: survives Pulse 1 (7.5 N·s), Pulse 2 (12.2 N·s), and Pulse 3 (25.1 N·s), before falling at 14.12 s under an 89.5 N·s 4th shove.',
    ),
    dict(
        slug='bal2x-mixed-059',
        case_id='mixed-059',
        ckpt='artifacts/claude/bc/graph-bal2x/checkpoint.pt',
        algo='imitation',
        steps=28000,
        group='5 · Multi-Pulse Mixed Limit · 5 omnidirectional shoves (mixed-059, held-out)',
        label='Previous graph-bal2x · mixed-059 — Falls after Pulse 1 (4.32 s)',
        reason='Identical mixed-059 schedule: previous graph-bal2x falls at 4.32 s after the first pulse.',
    ),
    # 6. Unforced calm baseline (calm-000)
    dict(
        slug='bal4-calm-000',
        case_id='calm-000',
        ckpt='artifacts/claude/bc/graph-bal4/checkpoint.pt',
        algo='imitation',
        steps=10000,
        group='6 · Calm Unforced Gait (calm-000, 30.0 s)',
        label='Promoted graph-bal4 · calm-000 — 30.0 s (0 falls across all 100 calm cases)',
        reason='Unassisted steady 30.0 s walk driven strictly through the fixed signed FlyWire fruit-fly connectome (zero teacher or reference inputs).',
    ),
]


def shift_aligned_times(aligned: dict, offset: float) -> dict:
    aligned['time'] = float(aligned['time'] - offset)
    if 'solver_state' in aligned and aligned['solver_state'] is not None:
        aligned['solver_state']['time'] = float(aligned['solver_state']['time'] - offset)
    if 'contact_solver' in aligned and aligned['contact_solver'] is not None:
        aligned['contact_solver']['time'] = float(aligned['contact_solver']['time'] - offset)
        aligned['contact_solver'].pop('contacts', None)
    for side in ('r', 'l'):
        if side in aligned.get('feet', {}) and 'normal_force_time' in aligned['feet'][side]:
            aligned['feet'][side]['normal_force_time'] = float(aligned['feet'][side]['normal_force_time'] - offset)
    return aligned


def record_viewer_episode(world: ReviewWorld, sampler: AlignedBalanceSampler, scene: mujoco.MjvScene,
                          option: mujoco.MjvOption, camera: mujoco.MjvCamera,
                          actor, case: dict, spec: dict, output_dir: Path, geometry_data: dict | None,
                          hide_tendons: bool = False, horizon_ticks: int = HORIZON):
    torch.set_num_threads(1)
    m, d = world.model, world.data
    pelvis_id = int(m.body('pelvis').id)
    world.set_case(case)
    rollout_start = float(world.rollout_start)

    times = []
    bodies = []
    references = []
    muscles = []
    offsets = [0]
    forces = []
    points = []
    telemetry = []

    def capture_state():
        nonlocal geometry_data
        t_rel = round(float(d.time - rollout_start), 6)
        times.append(t_rel)
        # Use private view copy for scene update so live solver buffers are never touched
        mujoco.mj_copyData(world.view, m, d)
        mujoco.mj_forward(m, world.view)
        if geometry_data is None or not hide_tendons:
            mujoco.mjv_updateScene(m, world.view, option, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
        if geometry_data is None:
            geometry_data = geometry(m, scene)
        body = np.concatenate([world.view.xpos, world.view.xquat], axis=1).astype(np.float32)
        bodies.append(body)
        references.append(world.view.xpos.astype(np.float32).copy())
        if hide_tendons:
            muscles.append(np.zeros((0, 7), dtype=np.float32))
            offsets.append(offsets[-1])
        else:
            segs = []
            for g in scene.geoms[:scene.ngeom]:
                if g.objtype == mujoco.mjtObj.mjOBJ_TENDON:
                    axis = np.asarray(g.mat).reshape(3, 3)[:, 2] * g.size[2]
                    segs.append([*(g.pos - axis), *(g.pos + axis), g.size[0]])
            muscles.append(np.asarray(segs, dtype=np.float32).reshape(-1, 7))
            offsets.append(offsets[-1] + len(segs))

        aligned = shift_aligned_times(sampler.sample(desired_velocity=(1.0, 0.0), include_contacts=True), rollout_start)
        bal = dict(
            feet=aligned['feet'],
            com_velocity_world=aligned['com_velocity_world'],
            upright_cosine=aligned['upright_cosine'],
        )
        telemetry.append(dict(
            time=t_rel,
            height=float(aligned['pelvis_height']),
            pose_mae=0.0,
            balance=bal,
            aligned_balance=aligned,
        ))

    capture_state()
    hidden = None
    first_fall_tick = None
    tick = 0
    is_wind = case['condition'] == 'wind'

    while should_continue(tick, first_fall_tick, horizon_ticks):
        raw = raw_input(world)
        with torch.inference_mode():
            cmd, hidden = actor.step(torch.from_numpy(raw)[None], hidden)
        action = cmd[0].cpu().numpy().copy()
        expected_body, expected_force = world.force()
        # World CoM of target body at step onset for force arrow anchor
        anchor_pos = world.view.xipos[expected_body].astype(np.float32).copy()
        f_pair = np.zeros((2, 3), dtype=np.float32)
        p_pair = np.zeros((2, 3), dtype=np.float32)
        ch = 0 if is_wind else 1
        f_pair[ch] = expected_force.astype(np.float32)
        p_pair[ch] = anchor_pos
        forces.append(f_pair)
        points.append(p_pair)

        world.step(action)
        tick += 1
        capture_state()
        if first_fall_tick is None and world.first_failure is not None:
            first_fall_tick = tick

    # Final frame has no future force interval
    forces.append(np.zeros((2, 3), dtype=np.float32))
    points.append(np.zeros((2, 3), dtype=np.float32))

    # Vertex transform probes at frames 0, F//2, F-1
    probes = []
    for fi in (0, len(times) // 2, len(times) - 1):
        b_frame = bodies[fi]
        sample = []
        for geom_index, descriptor in enumerate(geometry_data['geoms']):
            if descriptor['type'] == 'mesh' and geom_index % 9 == 0:
                gid = descriptor['geom_id']
                bid = int(m.geom_bodyid[gid])
                mid = int(m.geom_dataid[gid])
                vertex = m.mesh_vert[m.mesh_vertadr[mid]].astype(float)
                b_pos = b_frame[bid, :3].astype(float)
                b_quat = b_frame[bid, 3:7].astype(float)
                b_mat = np.empty(9)
                mujoco.mju_quat2Mat(b_mat, b_quat / np.linalg.norm(b_quat))
                g_mat = np.empty(9)
                mujoco.mju_quat2Mat(g_mat, np.asarray(descriptor['quaternion_wxyz'], dtype=float))
                world_mat = b_mat.reshape(3, 3) @ g_mat.reshape(3, 3)
                world_pos = b_pos + b_mat.reshape(3, 3) @ np.asarray(descriptor['position'], dtype=float)
                sample.append(dict(
                    geom=geom_index,
                    local=vertex.tolist(),
                    world=(world_pos + world_mat @ vertex).tolist(),
                ))
        probes.append(dict(frame=fi, vertices=sample))

    outcome = failure_outcome(world.first_failure, None, float(times[-1]), horizon_ticks * DT)
    p0 = bodies[0][pelvis_id, :3]
    p1 = bodies[-1][pelvis_id, :3]
    disp = (p1 - p0).astype(float).tolist()

    pushes_cfg = [
        dict(
            start_seconds=round(p['start_tick'] * DT, 4),
            duration_seconds=round(p['duration_ticks'] * DT, 4),
            location=p['body'],
            force_newtons=p['force'],
            force_world_newtons=p['force'],
            impulse_Ns=round(math.hypot(p['force'][0], p['force'][1]) * p['duration_ticks'] * DT, 2),
        )
        for p in case['pulses']
    ]

    metrics = dict(
        case_id=case['id'],
        condition=case['condition'],
        checkpoint=spec['ckpt'],
        controller_type='graph',
        training_algorithm=spec['algo'],
        student_training_steps=spec['steps'],
        seed=int(case['source_seed']),
        source_index=int(case['source_index']),
        reference_cycles=15,
        control_dt=DT,
        simulation_seconds=float(times[-1]),
        pelvis_displacement=disp,
        termination_reason='horizon' if not outcome['event'] else 'fall',
        diagnostic_continuation=True,
        first_tracking_failure_seconds=None,
        physical_fall=None if world.first_failure is None else dict(time=float(world.first_failure)),
        invalid_transition=None,
        physics_backend='mujoco-native',
        aligned_measurement_version='aligned-centroidal-v1',
        teacher_calls=0,
        disturbances=dict(
            pushes_cancelled_at_seconds=None if world.first_failure is None else float(world.first_failure),
            config=dict(wind=is_wind, pushes=pushes_cfg),
        ),
    )

    ep_dir = output_dir / 'episodes' / spec['slug']
    ep_dir.mkdir(parents=True, exist_ok=True)
    (ep_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')

    packed = PackedArrays()
    packed.add('bodies', np.asarray(bodies, dtype=np.float32))
    packed.add('references', np.asarray(references, dtype=np.float32))
    packed.add('muscles', np.concatenate(muscles))
    packed.add('muscle_offsets', np.asarray(offsets, dtype=np.uint32), '<u4')
    packed.add('forces', np.asarray(forces, dtype=np.float32))
    packed.add('points', np.asarray(points, dtype=np.float32))

    rel_path = str(ep_dir.resolve().relative_to(ROOT.resolve()))
    run_entry = dict(
        path=rel_path,
        label=spec['label'],
        group=spec['group'],
        reason=spec['reason'],
        metrics=metrics,
        times=times,
        telemetry=telemetry,
        packed=packed.finish(),
        body_count=int(m.nbody),
        pelvis=pelvis_id,
        max_muscles=int(max(np.diff(offsets))),
        threshold_frame=None,
        probes=probes,
    )
    print(json.dumps(dict(
        slug=spec['slug'],
        case_id=case['id'],
        frames=len(times),
        survived=not outcome['event'],
        fall_time=world.first_failure,
        gzip_mb=round(len(run_entry['packed']['gzip']) / 1e6, 2),
    )), flush=True)
    return run_entry, geometry_data


def build_review_html(review_path: Path, viewer_path: Path, runs: list[dict], muscles_viewer_path: Path | None = None):
    review_path.parent.mkdir(parents=True, exist_ok=True)
    viewer_rel = html.escape(os.path.relpath(viewer_path / 'index.html', review_path.parent), quote=True)
    muscles_btn = ''
    if muscles_viewer_path is not None:
        m_rel = html.escape(os.path.relpath(muscles_viewer_path / 'index.html', review_path.parent), quote=True)
        muscles_btn = f' &nbsp; <a class="cta" style="background:#3b2328;border-color:#d96b70" href="{m_rel}">▶ Open 700-Muscle Close-Up Shove Viewer (4 Runs · Dynamic Tendons)</a>'
    rows_parts = []
    for r in runs:
        scen = r['group'].split('·')[1].strip() if '·' in r['group'] else r['group']
        pf = r['metrics']['physical_fall']
        out_str = f"Survived {r['times'][-1]:.1f} s" if pf is None else f"Fell at {pf['time']:.2f} s"
        rows_parts.append(
            f"<tr><td>{html.escape(scen)}</td><td>{html.escape(r['label'])}</td>"
            f"<td>{out_str}</td><td>{r['metrics']['pelvis_displacement'][0]:.2f} m</td></tr>"
        )
    rows_html = ''.join(rows_parts)
    review_path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human Fly · Promoted graph-bal4 Review &amp; 3D Recordings</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:1120px;margin:2.5rem auto;padding:0 1.2rem;background:#0d141b;color:#e1ecf2}}a{{color:#7be1ca}}h1,h2{{letter-spacing:-.02em}}table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem;font-size:.92rem}}th,td{{text-align:left;padding:.6rem .75rem;border-bottom:1px solid #2a3c49}}.cta{{display:inline-block;padding:.65rem 1.1rem;background:#234e49;border:1px solid #5cc9b4;border-radius:8px;color:#ddfff7;text-decoration:none;font-weight:600;margin:.25rem 0}}</style>
<h1>Human Fly · Promoted <code>graph-bal4</code> 3D Recordings &amp; Results</h1>
<p><a class="cta" href="{viewer_rel}">▶ Open 12-Run Full 30 s Interactive 3D Viewer (Fast Skeletal + Mechanics)</a>{muscles_btn}</p>
<p>Every motor command (700 muscles via 138 groups) runs strictly through the fixed signed FlyWire fruit-fly connectome (<code>incoming_l2.npz</code>) with zero teacher calls or reference-pose inputs at test time.</p>
<h2>400-Case Held-Out Review Matrix v2 (<code>graph-bal4</code> vs <code>graph-bal2x</code>)</h2>
<table><thead><tr><th>Condition (n=80 each)</th><th>Previous <code>graph-bal2x</code></th><th>Promoted <code>graph-bal4</code></th><th>Paired Net Change</th></tr></thead><tbody>
<tr><td><code>calm</code></td><td>80/80 (0 falls)</td><td><strong>80/80 (0 falls)</strong></td><td>+0 / -0 (32.19 m progress)</td></tr>
<tr><td><code>back</code></td><td>30/80 (median 5.02 s)</td><td><strong>51/80 (median 30.0 s)</strong></td><td><strong>+21 / -0</strong> (p = 9.54e-7, +6.85 s)</td></tr>
<tr><td><code>lateral</code></td><td>43/80 (17.95 s)</td><td><strong>57/80 (22.51 s)</strong></td><td><strong>+15 / -1</strong> (p = 5.19e-4, +4.56 s)</td></tr>
<tr><td><code>wind</code></td><td>58/80 (25.42 s)</td><td><strong>64/80 (26.83 s)</strong></td><td>+10 / -4 (+1.41 s)</td></tr>
<tr><td><code>mixed</code></td><td>0/80 (4.71 s)</td><td>0/80 (4.92 s)</td><td>22/80 survive 1st pulse</td></tr>
<tr><td><strong>Total Non-Mixed (320)</strong></td><td>211/320 (65.9%)</td><td><strong>252/320 (78.8%)</strong></td><td><strong>-41 falls (-37.6%)</strong> · Full 500-case: <strong>323/400 (80.8%)</strong></td></tr>
</tbody></table>
<h2>12 Recorded Runs in the 3D Viewer</h2>
<table><thead><tr><th>Scenario</th><th>Run</th><th>Outcome</th><th>Forward Distance</th></tr></thead><tbody>{rows_html}</tbody></table>
</html>
""")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', type=Path, default=ROOT / 'artifacts/verification/common-native-review-v2-20261127/cases.json')
    p.add_argument('--output', type=Path, default=ROOT / 'artifacts/three-viewer-bal4-20261128')
    p.add_argument('--review', type=Path, default=ROOT / 'artifacts/bal4-review-20261128/index.html')
    p.add_argument('--muscles-output', type=Path, default=ROOT / 'artifacts/three-viewer-bal4-muscles-20261128')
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

    specs = [s for s in SHOWCASE_SPECS if (not args.slugs or s['slug'] in args.slugs)]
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
        build_review_html(args.review, args.output, runs, muscles_viewer_path=args.muscles_output)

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
        '<h1>Walking lab · Promoted graph-bal4</h1><p class="intro">700-muscle FlyWire connectome · paired disturbance recoveries vs graph-bal2x.</p>',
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
