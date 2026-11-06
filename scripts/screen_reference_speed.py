"""Fixed native teacher speed-response screen; no learner or automatic resume."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch

from human_fly.balance_primitives import metrics, evaluate
from human_fly.common_native_review import Mechanics
from human_fly.free_teacher import ScalarChartError
from human_fly.mocap_learning import InvalidPhysics
from human_fly.retarget import LANDMARKS
from human_fly.sequence_bank import digest, write_json
from human_fly.teacher_distillation import TeacherWorld, state
from human_fly.teacher_reference_edits import SpeedTransition, edited_teacher_action
from scripts.search_balance_primitives import PINS, PAUSE_SHA
from human_fly.sequence_bank import foot_loads

ROOT = Path('artifacts/teaching/reference-speed-20261106/screen-1')
STARTS = ((20, 183), (21, 209), (22, 233), (23, 257))
RATES = (1., .8, .6)
MAX_DECISIONS = 2836
SOURCES = ['scripts/screen_reference_speed.py', 'ops/reference-speed-screen-20261106.md',
           'human_fly/balance_primitives.py', 'human_fly/common_native_review.py',
           'human_fly/sequence_bank.py', 'human_fly/free_balance_features.py',
           'human_fly/foot_feedback.py', 'human_fly/retarget.py',
           'scripts/search_balance_primitives.py']


class Recorder:
    def __init__(self, world, deadline):
        self.world, self.deadline = world, deadline
        self.mechanics = Mechanics(world)
        self.attempts = 0

    def guard(self):
        if self.attempts >= MAX_DECISIONS or time.monotonic() >= self.deadline:
            raise RuntimeError('Declared screen budget exhausted; preserve, no automatic resume')
        if digest('ops/work-paused.md') != PAUSE_SHA:
            raise RuntimeError('Pause marker changed')

    def step(self, action):
        self.guard()
        self.attempts += 1
        return self.world.step(action)

    def record(self, packet, transition, folder, horizon=3.2):
        self.guard()
        folder.mkdir(parents=True, exist_ok=False)
        write_json(folder/'started.json', dict(seed=packet['seed'], index=packet['source_index'],
            transition=asdict(transition), horizon=horizon))
        w = self.world
        w.restore(packet)
        decisions, calls, attempted = w.decisions, w.teacher_calls, self.attempts
        values = {key: [] for key in ('time', 'qpos', 'integration_state', 'model_markers',
            'com', 'com_velocity', 'linear_momentum', 'angular_momentum', 'foot_positions',
            'toe_heel_clearance', 'toe_velocity_xz', 'upright', 'pelvis_height',
            'action', 'control', 'force', 'foot_load', 'foot_load_time', 'held')}
        chart = invalid = last = None

        def frame():
            values['time'].append(float(w.data.time-w.rollout_start))
            values['qpos'].append(w.data.qpos.copy())
            values['integration_state'].append(state(w.model, w.data))
            values['model_markers'].append(w.view.xpos[w.marker_ids].copy())
            for key, value in self.mechanics.sample(w).items():
                values[key].append(value)

        frame()
        try:
            while True:
                end = horizon if w.first_failure is None else w.first_failure+1.5
                if w.data.time-w.rollout_start >= end-1e-8:
                    break
                self.guard()
                held = False
                try:
                    action = edited_teacher_action(w, transition)
                except ScalarChartError as exc:
                    if chart is None:
                        chart = dict(time=float(w.data.time-w.rollout_start), error=str(exc),
                                     after_fall=w.first_failure is not None)
                    if w.first_failure is None or last is None:
                        break
                    action, held = last.copy(), True
                try:
                    _, applied = self.step(action)
                except InvalidPhysics as exc:
                    invalid = dict(error='native_numerical_guard', warnings=exc.warnings.tolist())
                    np.savez_compressed(folder/'invalid.npz', before=exc.before,
                                        after=exc.after, warnings=exc.warnings)
                    break
                if np.any(applied['force']) or np.any(w.data.qfrc_applied):
                    raise AssertionError('Unexpected external/root force')
                values['action'].append(action.copy())
                values['control'].append(applied['control'].copy())
                values['force'].append(applied['force'].copy())
                values['foot_load'].append(foot_loads(w))
                values['foot_load_time'].append(float(w.data.time-w.rollout_start-.002))
                values['held'].append(held)
                last = action.copy()
                frame()
        finally:
            arrays = {key: np.asarray(value) for key, value in values.items()}
            np.savez_compressed(folder/'traces.npz', **arrays,
                marker_names=np.asarray(list(LANDMARKS), dtype=str))
        result = dict(completed=True, seed=w.seed, source_index=w.source_index,
            transition=asdict(transition), horizon=horizon, first_failure_time=w.first_failure,
            teacher_chart_error=chart, invalid=invalid, decisions=w.decisions-decisions,
            attempted_decisions=self.attempts-attempted, teacher_calls=w.teacher_calls-calls,
            recorded_seconds=float(arrays['time'][-1]), held_tail_ticks=int(arrays['held'].sum()),
            foot_load_lag_seconds=.002, root_assistance=0, step_pose_writes=0,
            optimizer_updates=0, fitting_rows=0, privileged_teacher=True,
            traces_sha256=digest(folder/'traces.npz'))
        write_json(folder/'metrics.json', result)
        return result, arrays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT)
    root = parser.parse_args().output
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    world = recorder = None
    report = dict(completed=False, trials=[], optimizer_updates=0, fitting_rows=0,
                  scope='Privileged teacher movement acquisition, not graph recovery')
    def interrupted(signum, _frame):
        raise InterruptedError(f'Signal {signum}; no automatic resume')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        torch.set_num_threads(1)
        assert digest('ops/work-paused.md') == PAUSE_SHA
        qual_path = Path('artifacts/verification/reference-speed-interface-20261106/report.json')
        qualification = json.loads(qual_path.read_text())
        verified = json.loads((qual_path.parent/'verified.json').read_text())
        assert qualification['passed'] and verified['passed']
        assert digest(qual_path) == verified['report_sha256']
        native_path = Path('artifacts/verification/common-teacher-review-20261106/report.json')
        native = json.loads(native_path.read_text())
        assert native['passed']
        for path, expected in native['source_sha256'].items():
            assert digest(path) == expected, path
        sources = {**qualification['source_sha256'], **{p: digest(p) for p in SOURCES}}
        for path, expected in sources.items():
            assert digest(path) == expected, path
        for path, expected in PINS.items():
            assert digest(path) == expected, path
        write_json(root/'seal.json', dict(sources=sources, pins=PINS,
            prior_qualification_sha256=digest(qual_path), native_qualification_sha256=digest(native_path),
            starts=STARTS, rates=RATES,
            max_decisions=MAX_DECISIONS, pause_sha256=PAUSE_SHA,
            pid=os.getpid(), start_ticks=Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]))
        world = TeacherWorld()
        recorder = Recorder(world, started+150.)
        world.reset(24, index=221)
        packet = world.packet()
        actions, poses = [], []
        for _ in range(8):
            action = world.teacher_action()
            actions.append(action.copy())
            recorder.step(action)
            poses.append(world.data.qpos.copy())
        final = state(world.model, world.data)
        np.savez_compressed(root/'direct-engineering.npz', actions=actions, qpos=poses, final=final)
        outcome, trace = recorder.record(packet, SpeedTransition(), root/'zero-engineering', horizon=.16)
        np.testing.assert_array_equal(trace['action'], actions)
        np.testing.assert_array_equal(trace['qpos'][1:], poses)
        np.testing.assert_array_equal(state(world.model, world.data), final)
        np.testing.assert_allclose(trace['foot_load_time'], trace['time'][1:]-.002, atol=1e-12, rtol=0)
        with np.load(root/'zero-engineering/traces.npz', allow_pickle=False) as archive:
            assert archive['marker_names'].tolist() == list(LANDMARKS)
        assert outcome['decisions'] == 8 and outcome['invalid'] is None and outcome['teacher_chart_error'] is None
        write_json(root/'qualification.json', dict(passed=True, physical_decisions=16,
            exact_zero_edit_actions_qpos_final=True, solver_load_lag_seconds=.002,
            nonobject_marker_names=True, prior_checks_repeated=False))
        for seed, index in STARTS:
            world.reset(seed, index=index)
            packet = world.packet()
            baseline = None
            for rate in RATES:
                folder = root/f'seed-{seed}'/f'rate-{rate:.1f}'
                outcome, trace = recorder.record(packet, SpeedTransition(rate=rate), folder)
                measured = metrics(trace, outcome)
                if rate == 1.:
                    baseline = measured
                events = [event for side in baseline['landings'] for event in side]
                valid_baseline = bool(baseline['stable_tail'] and events)
                verdict = dict(passed=False, active_speed_reduction_m_s=None)
                if events:
                    side = min(events, key=lambda event: event['time'])['side']
                    verdict = evaluate('brake', measured, baseline, side)
                    verdict['passed'] = bool(verdict['passed'] and valid_baseline and rate != 1.)
                row = dict(path=str(folder), rate=rate, measured=measured, outcome=outcome,
                           baseline_admissible=valid_baseline, **verdict)
                write_json(folder/'task.json', row)
                report['trials'].append(row)
                write_json(root/'progress.json', dict(trials=len(report['trials']),
                    attempted_decisions=recorder.attempts, elapsed_seconds=time.monotonic()-started))
                if outcome['invalid'] is not None:
                    raise RuntimeError('Numerical invalid preserved; screen stops for audit')
        for path, expected in {**sources, **PINS}.items():
            assert digest(path) == expected, path
        assert len(report['trials']) == 12 and recorder.attempts <= MAX_DECISIONS
        report.update(completed=True, acquisition_passes=sum(r['passed'] for r in report['trials']),
            stable_trials=sum(r['measured']['stable_tail'] for r in report['trials']),
            falls=sum(r['outcome']['first_failure_time'] is not None for r in report['trials']),
            chart_errors=sum(r['outcome']['teacher_chart_error'] is not None for r in report['trials']))
    except BaseException as exc:
        report['error'] = repr(exc)
        write_json(root/'failure.json', dict(error=repr(exc)))
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic()-started
        report['attempted_decisions'] = recorder.attempts if recorder else 0
        if world is not None:
            report.update(physical_decisions=world.decisions, teacher_calls=world.teacher_calls)
            world.close()
        write_json(root/'report.json', report)
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
