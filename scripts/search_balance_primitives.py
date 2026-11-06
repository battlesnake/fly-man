"""Bounded fitting-only native acquisition screen; no automatic resume or fit."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback

import mujoco
import numpy as np
import torch

from human_fly.balance_primitives import (DT, HORIZON, JOINTS, SHAPE, PrimitiveCEM,
                                         offset, apply_offset, metrics, evaluate)
from human_fly.common_native_review import Mechanics
from human_fly.free_mocap import BODY
from human_fly.free_teacher import ScalarChartError
from human_fly.mocap_learning import InvalidPhysics
from human_fly.retarget import LANDMARKS
from human_fly.sequence_bank import digest, write_json, group_mapping, foot_loads
from human_fly.teacher_distillation import TeacherWorld, state

ROOT = Path('artifacts/teaching/balance-primitives-20261106/screen-1')
PAUSE_SHA = '19069f4efa4b58da85d696c3fdb3223ee6189177ab4ca613faa7d607f1884850'
PINS = {
    'artifacts/imitation/fullbody-qualified-recovery-300k/checkpoint-300000.pt':
        '2e3f9dc68d23872a007b1f1be45061e4e64423119ae47c887bbb4712e11b07d0',
    'artifacts/recovery/impact-readout-supervised-20261102/training/checkpoint-004096.pt':
        '80bfffd9b69023f1169a429ea2a0fc16479a027704fd51be7cc359a5fa675b18'}
SOURCES = ['human_fly/balance_primitives.py', 'scripts/search_balance_primitives.py',
           'tests/test_balance_primitives.py', 'ops/balance-primitives-20261106.md',
           'human_fly/teacher_distillation.py', 'human_fly/free_teacher.py',
           'human_fly/common_native_review.py', 'human_fly/free_balance_features.py',
           'human_fly/foot_feedback.py', 'human_fly/sequence_bank.py',
           'configs/fullbody-muscle-groups.json']


def basis_for(world, groups):
    """Fixed geometric directions only; no solver call or inverse torque claim."""
    m, d = world.model, world.data
    moments = np.zeros((m.nu, m.nv))
    for i in range(m.nu):
        start, n = int(d.moment_rowadr[i]), int(d.moment_rownnz[i])
        moments[i, d.moment_colind[start:start+n]] = d.actuator_moment[start:start+n]
    cols = [int(m.jnt_dofadr[m.joint(name).id]) for name in JOINTS]
    grouped = np.asarray([moments[members][:, cols].mean(0) for members in groups])
    scale = np.abs(grouped).max(0)
    if not np.isfinite(grouped).all() or np.min(scale) <= 1e-8:
        raise ValueError('Missing finite geometric muscle direction')
    return grouped/scale


class Screen:
    def __init__(self, world, deadline):
        self.world, self.deadline = world, deadline
        self.attempts = 0
        self.mechanics = Mechanics(world)
        self.groups = json.loads(Path('configs/fullbody-muscle-groups.json').read_text())['groups']
        _, self.mapping = group_mapping(self.groups)

    def guard(self):
        if self.attempts >= 20000 or time.monotonic() >= self.deadline:
            raise RuntimeError('Screen budget exhausted; preserve partial output, no automatic resume')
        if digest('ops/work-paused.md') != PAUSE_SHA:
            raise RuntimeError('Pause marker changed')

    def step(self, action):
        self.guard()
        self.attempts += 1
        return self.world.step(action)

    def record(self, packet, plan, basis, folder, horizon=HORIZON):
        self.guard()
        folder.mkdir(parents=True, exist_ok=False)
        write_json(folder/'started.json', dict(seed=packet['seed'], index=packet['source_index'],
                                             plan=plan.tolist(), horizon=horizon))
        w = self.world
        w.restore(packet)
        initial = state(w.model, w.data)
        values = {k: [] for k in ('time', 'qpos', 'model_markers', 'com', 'com_velocity',
            'linear_momentum', 'angular_momentum', 'foot_positions', 'toe_heel_clearance',
            'toe_velocity_xz', 'upright', 'pelvis_height', 'action', 'teacher_action',
            'group_offset', 'controls', 'foot_load', 'foot_load_time', 'force')}
        calls, decisions, attempted = w.teacher_calls, w.decisions, self.attempts
        invalid, chart, last, held = None, None, None, 0
        def frame():
            values['time'].append(float(w.data.time-w.rollout_start))
            values['qpos'].append(w.data.qpos.copy())
            values['model_markers'].append(w.view.xpos[w.marker_ids].copy())
            for key, value in self.mechanics.sample(w).items():
                values[key].append(value)
        frame()
        try:
            while True:
                elapsed = float(w.data.time-w.rollout_start)
                end = horizon if w.first_failure is None else w.first_failure+1.5
                if elapsed >= end-1e-8:
                    break
                self.guard()
                delta = offset(plan, basis, elapsed)
                try:
                    target = w.teacher_action()
                    action = apply_offset(target, delta, self.mapping)
                except ScalarChartError as exc:
                    if chart is None:
                        chart = dict(time=elapsed, error=str(exc), after_fall=w.first_failure is not None)
                    if w.first_failure is None or last is None:
                        break
                    action, target = last.copy(), np.full(700, np.nan)
                    held += 1
                try:
                    _, applied = self.step(action)
                except InvalidPhysics as exc:
                    invalid = dict(time=elapsed, error='native_numerical_guard', warnings=exc.warnings.tolist())
                    np.savez_compressed(folder/'invalid.npz', before=exc.before, after=exc.after, warnings=exc.warnings)
                    break
                if np.any(applied['force']) or np.any(w.data.qfrc_applied):
                    raise AssertionError('Unexpected external/root force')
                values['action'].append(action.copy())
                values['teacher_action'].append(target.copy())
                values['group_offset'].append(delta)
                values['controls'].append(applied['control'])
                values['force'].append(applied['force'])
                values['foot_load'].append(foot_loads(w))
                values['foot_load_time'].append(float(w.data.time-w.rollout_start-.002))
                last = action.copy()
                frame()
        finally:
            arrays = {k: np.asarray(v) for k, v in values.items()}
            np.savez_compressed(folder/'traces.npz', **arrays, initial_integration_state=initial,
                final_integration_state=state(w.model, w.data), marker_names=LANDMARKS)
        result = dict(completed=True, seed=w.seed, source_index=w.source_index,
            first_failure_time=w.first_failure, invalid=invalid, teacher_chart_error=chart,
            decisions=w.decisions-decisions, attempted_decisions=self.attempts-attempted,
            teacher_calls=w.teacher_calls-calls, held_tail_ticks=held, recorded_seconds=float(arrays['time'][-1]),
            step_pose_writes=0, root_assistance=0, optimizer_updates=0, fitting_rows=0,
            privileged_teacher=True, foot_load_lag_seconds=.002, traces_sha256=digest(folder/'traces.npz'))
        write_json(folder/'metrics.json', result)
        return result, arrays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    world = screen = None
    report = dict(completed=False, optimizer_updates=0, fitting_rows=0,
                  scope='Fitting-only offline primitive acquisition, not graph skill or recovery')
    def interrupted(signum, _frame):
        raise InterruptedError(f'Signal {signum}; no automatic resume')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        torch.set_num_threads(1)
        assert digest('ops/work-paused.md') == PAUSE_SHA
        for path, expected in PINS.items():
            assert digest(path) == expected, path
        old = Path('artifacts/verification/common-teacher-review-20261106/report.json')
        qualification = json.loads(old.read_text())
        assert qualification['passed']
        for path, expected in qualification['source_sha256'].items():
            assert digest(path) == expected, path
        seal = dict(sources={p: digest(p) for p in SOURCES}, body_sha256=digest(BODY),
            pins=PINS, prior_qualification_sha256=digest(old), pid=os.getpid(),
            start_ticks=Path('/proc/self/stat').read_text().split()[21],
            pause_sha256={p:digest(p) for p in ('ops/work-paused.md', 'ops/gpu-hold.md')},
            declared_searches=2, candidates_per_generation=12, generations=3, max_decisions=20000)
        write_json(root/'seal.json', seal)
        with (root/'unit-tests.log').open('w') as stream:
            subprocess.run(['.venv/bin/python', '-m', 'unittest', 'tests.test_balance_primitives', '-v'],
                           stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=30)
        world = TeacherWorld()
        screen = Screen(world, started+570.)
        world.reset(18, index=177, disturbance=None)
        packet = world.packet()
        before = state(world.model, world.data)
        basis = basis_for(world, screen.groups)
        screen.mechanics.sample(world)
        np.testing.assert_array_equal(before, state(world.model, world.data))
        actions, poses = [], []
        for _ in range(12):
            action = world.teacher_action()
            actions.append(action.copy())
            screen.step(action)
            poses.append(world.data.qpos.copy())
        final = state(world.model, world.data)
        np.savez_compressed(root/'direct-engineering.npz', actions=actions, qpos=poses, final=final)
        outcome, values = screen.record(packet, np.zeros(SHAPE), basis, root/'zero-engineering', horizon=.24)
        np.testing.assert_array_equal(values['action'], actions)
        np.testing.assert_array_equal(values['qpos'][1:], poses)
        np.testing.assert_array_equal(state(world.model, world.data), final)
        np.testing.assert_allclose(values['foot_load_time'], values['time'][1:]-.002, rtol=0, atol=1e-12)
        assert outcome['invalid'] is None and outcome['teacher_chart_error'] is None and outcome['decisions'] == 12
        write_json(root/'qualification.json', dict(passed=True, physical_decisions=screen.attempts,
            exact_restore_zero_plan_actions_qpos_final=True, diagnostics_noninterfering=True,
            solver_load_lag_seconds=.002, original_qualification_repeated=False))
        world.reset(19, index=191, disturbance=None)
        packet = world.packet()
        before = state(world.model, world.data)
        basis = basis_for(world, screen.groups)
        np.testing.assert_array_equal(before, state(world.model, world.data))
        np.savez_compressed(root/'basis.npz', basis=basis, joints=JOINTS, mapping=screen.mapping)
        base_result, base_values = screen.record(packet, np.zeros(SHAPE), basis, root/'baseline')
        baseline = metrics(base_values, base_result)
        events = [event for side in baseline['landings'] for event in side]
        write_json(root/'baseline-metrics.json', baseline)
        if not baseline['stable_tail'] or not events:
            report.update(completed=True, search_launched=False, reason='Baseline lacks stable tail or qualified step', baseline=baseline)
        else:
            side = min(events, key=lambda event: event['time'])['side']
            tasks = {}
            for index, task in enumerate(('lateral', 'brake')):
                cem = PrimitiveCEM(61106190+index)
                rows = []
                for generation in range(3):
                    plans = cem.propose()
                    directory = root/task/f'generation-{generation}'
                    directory.mkdir(parents=True)
                    np.save(directory/'plans.npy', plans)
                    scores = []
                    for candidate, plan in enumerate(plans):
                        folder = directory/f'candidate-{candidate:02d}'
                        outcome, values = screen.record(packet, plan, basis, folder)
                        measured = metrics(values, outcome)
                        verdict = evaluate(task, measured, baseline, side)
                        row = dict(path=str(folder), generation=generation, candidate=candidate,
                                   measured=measured, outcome=outcome, **verdict)
                        write_json(folder/'task.json', row)
                        rows.append(row)
                        scores.append(verdict['score'])
                        write_json(root/'progress.json', dict(task=task, generation=generation, candidate=candidate,
                            attempted_decisions=screen.attempts, passing_candidates=sum(r['passed'] for r in rows),
                            elapsed_seconds=time.monotonic()-started))
                        if outcome['invalid'] is not None:
                            raise RuntimeError('Numerical invalid preserved; search stops for audit')
                    cem.update(plans, scores)
                tasks[task] = dict(candidates=len(rows), passed=sum(r['passed'] for r in rows),
                    stable=sum(r['measured']['stable_tail'] for r in rows),
                    best=max(rows, key=lambda r:(r['passed'], r['score'])),
                    candidates_with_falls=sum(r['outcome']['first_failure_time'] is not None for r in rows),
                    candidates_with_chart_error=sum(r['outcome']['teacher_chart_error'] is not None for r in rows))
                write_json(root/task/'report.json', tasks[task])
            report.update(completed=True, search_launched=True, baseline=baseline, target_side=side, tasks=tasks)
        for path, expected in seal['sources'].items():
            assert digest(path) == expected, path
        for path, expected in PINS.items():
            assert digest(path) == expected, path
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
        write_json(root/'failure.json', report)
        raise
    finally:
        if world is not None:
            report.update(physical_decisions=world.decisions, teacher_calls=world.teacher_calls)
            world.close()
        report.update(attempted_decisions=screen.attempts if screen else 0,
                      elapsed_seconds=time.monotonic()-started)
        write_json(root/'report.json', report)
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
