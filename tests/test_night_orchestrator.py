"""night_orchestrator without GPU or subprocesses: stage command lines, rollback choice, T2 native check."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts import night_orchestrator as orch

STUDENT = orch.STUDENT


def night(case, argv):
    """A Night in a temporary folder removed after the test (TMPDIR decides where: not /tmp, AGENTS.md)."""
    tmp = tempfile.TemporaryDirectory()
    case.addCleanup(tmp.cleanup)
    n = orch.Night(orch.parse(['--out', tmp.name]+argv))
    case.addCleanup(n.log.close)
    return n, tmp.name


def run_stages(n, out, rcs=()):
    calls, seq = [], iter(rcs)

    def gpu(self, name, args, seconds, reserve='7G', deadline=None):
        args = [x.replace(out, 'OUT') for x in args]
        if '--seconds' in args:
            args[args.index('--seconds')+1] = 'S'
        calls.append((name, args))
        (Path(out)/f'{name}.log').write_text('')
        return next(seq, 0), 1.
    with mock.patch.object(orch.Night, 'gpu', gpu), mock.patch.object(orch.Night, 'evaluator', lambda self, f, s: None), \
            mock.patch.object(orch, 'now', lambda: orch.datetime(2026, 11, 28, 1, 30, tzinfo=orch.ZONE)):
        n.smoke_actor(512)
        n.main_run(512)
    return calls


class Commands(unittest.TestCase):
    def test_t1_commands_unchanged(self):
        n, out = night(self, ['--tier', 'T1', '--skip-gates', '512', '--ref-mode', 'error', '--tracker-extra=--full-batch-update'])
        calls = run_stages(n, out)
        self.assertEqual(calls[0], ('smoke-actor-mb1024', [
            'scripts.gpu_tracker', '--init', STUDENT, '--bank', '/home/mark/tmp/human-fly/claude/clip-bank/bank.npz',
            '--templates', '64', '--out', 'OUT/smoke-actor-mb1024', '--device', 'cuda:0', '--worlds', '512', '--steps', '32',
            '--critic-warmup', '1', '--iterations', '3', '--seconds', 'S', '--minibatch', '1024', '--lr', '1e-06',
            '--ref-lr-scale', '30.0', '--exclude-clips', 'dance_steps', '--ref-mode', 'error', '--full-batch-update']))
        self.assertEqual(calls[1], ('main-t1-0', [
            'scripts.gpu_tracker', '--init', STUDENT, '--bank', '/home/mark/tmp/human-fly/claude/clip-bank/bank.npz',
            '--templates', '384', '--ref-lr-scale', '30.0', '--exclude-clips', 'dance_steps', '--guard-rate', '0.15',
            '--guard-episodes', '100', '--guard-clip', 'teacher_walk', '--guard-warmup', '50', '--ref-mode', 'error',
            '--full-batch-update', '--out', 'OUT/main-t1', '--device', 'cuda:0', '--worlds', '512', '--steps', '32',
            '--seconds', 'S', '--save-minutes', '15.0', '--lr', '1e-06', '--minibatch', '1024']))
        self.assertFalse(n.too_slow)

    def test_t2_commands(self):
        n, out = night(self, ['--tier', 'T2', '--skip-gates', '512', '--ppo-extra=--gamma 0.995 --iterations 9'])
        Path(out, 'smoke-actor-mb512').mkdir()
        rows = [dict(decisions_per_s=r, wall_decisions_per_s=r/2) for r in (50., 700., 800.)]
        Path(out, 'smoke-actor-mb512', 'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        calls = run_stages(n, out)
        self.assertEqual(calls[0], ('smoke-actor-mb512', [
            'scripts.gpu_ppo', '--init', STUDENT, '--templates', '64', '--gamma', '0.995', '--iterations', '9',
            '--out', 'OUT/smoke-actor-mb512', '--device', 'cuda:0', '--worlds', '512', '--steps', '32', '--critic-warmup', '1',
            '--iterations', '3', '--seconds', 'S', '--minibatch', '512', '--lr', '1e-06']))
        self.assertEqual(calls[1], ('main-t2-0', [
            'scripts.gpu_ppo', '--init', STUDENT, '--templates', '64', '--gamma', '0.995', '--iterations', '9',
            '--out', 'OUT/main-t2', '--device', 'cuda:0', '--worlds', '512', '--steps', '32', '--seconds', 'S',
            '--save-minutes', '15.0', '--lr', '1e-06', '--minibatch', '512', '--restart', '0']))
        self.assertEqual(n.report['t2_throughput']['decisions_per_s'], 750.)
        self.assertFalse(n.too_slow)

    def test_t2_unmeasured_smoke_blocks_the_main_run(self):
        for log in ('', 'torch.OutOfMemoryError: CUDA out of memory'):  # died before an iteration; OOM twice
            n, out = night(self, ['--tier', 'T2', '--skip-gates', '512'])
            calls = []

            def gpu(self, name, args, seconds, reserve='7G', deadline=None):
                calls.append(name)
                (Path(out)/f'{name}.log').write_text(log)
                return 1, 1.
            with mock.patch.object(orch.Night, 'main_run') as main_run, mock.patch.object(orch.Night, 'gpu', gpu), \
                    mock.patch.object(orch, 'now', lambda: orch.datetime(2026, 11, 28, 1, 30, tzinfo=orch.ZONE)), \
                    mock.patch.object(orch.time, 'sleep', lambda s: None):
                n.run()
            self.assertTrue(n.too_slow, log)
            self.assertEqual(n.report['t2_throughput']['decisions_per_s'], 0.)
            self.assertEqual(calls, ['smoke-actor-mb512'] if not log else ['smoke-actor-mb512', 'smoke-actor-mb256'])
            main_run.assert_not_called()

    def test_t2_slow_smoke_stops_the_main_run(self):
        n, out = night(self, ['--tier', 'T2', '--skip-gates', '512'])
        Path(out, 'smoke-actor-mb512').mkdir()
        Path(out, 'smoke-actor-mb512', 'metrics.jsonl').write_text(
            ''.join(json.dumps(dict(decisions_per_s=r, wall_decisions_per_s=r))+'\n' for r in (50., 400., 500.)))
        with mock.patch.object(orch.Night, 'main_run') as main_run, \
                mock.patch.object(orch.Night, 'gpu', lambda self, *a, **k: (0, 1.)), \
                mock.patch.object(orch, 'now', lambda: orch.datetime(2026, 11, 28, 1, 30, tzinfo=orch.ZONE)), \
                mock.patch.object(orch.time, 'sleep', lambda s: None):
            n.run()
        self.assertTrue(n.too_slow)
        main_run.assert_not_called()


class Rollback(unittest.TestCase):
    def ledger(self, folder, rows, kind):
        folder.mkdir(parents=True)
        (folder/'saves.jsonl').write_text(''.join(json.dumps(dict(iteration=i, guard_rate=g))+'\n' for i, g in rows))
        for i, _ in rows:
            (folder/f'ppo-{i:05d}.pt').write_bytes(b'x'); (folder/f'{kind}-{i:05d}.pt').write_bytes(b'x')
        (folder/'REGRESSED').write_text('guard:40:1.200')

    def test_t1_limit_is_half_the_guard_rate(self):
        n, out = night(self, ['--tier', 'T1'])
        folder = Path(out)/'main-t1'
        self.ledger(folder, [(10, .05), (20, .07), (30, .1)], 'tracker')
        self.assertEqual(n.rollback_target(folder), 20)

    def test_t2_limit_is_the_ratio_and_students_move(self):
        n, out = night(self, ['--tier', 'T2'])
        folder = Path(out)/'main-t2'
        self.ledger(folder, [(10, .5), (20, .79), (30, .81), (38, .2)], 'student')
        self.assertEqual(n.rollback(folder), 20)  # 38 is within 5 iterations of the trip, 30 above 0.8
        self.assertEqual(sorted(p.name for p in folder.glob('student-*.pt')), ['student-00010.pt', 'student-00020.pt'])
        self.assertEqual(sorted(p.name for p in (folder/'rolled-back-1').glob('*.pt')),
                         ['ppo-00030.pt', 'ppo-00038.pt', 'student-00030.pt', 'student-00038.pt'])
        self.assertFalse((folder/'REGRESSED').exists())


class T2MainRollback(unittest.TestCase):
    def test_trip_rolls_back_and_resumes(self):
        n, out = night(self, ['--tier', 'T2', '--skip-gates', '512'])
        folder = Path(out)/'main-t2'
        seen = []

        def gpu(self, name, args, seconds, reserve='7G', deadline=None):
            seen.append((name, (folder/'ppo.pt').read_bytes() if (folder/'ppo.pt').exists() else None))
            (Path(out)/f'{name}.log').write_text('')
            if name == 'main-t2-0':
                Rollback.ledger(None, folder, [(10, .5), (20, .9), (38, .1)], 'student')
                (folder/'ppo-00010.pt').write_bytes(b'ten')
                (folder/'REGRESSED').write_text('guard:40:1.300'); (folder/'STOP').touch()
            return 0, 1.
        with mock.patch.object(orch.Night, 'gpu', gpu), mock.patch.object(orch.Night, 'evaluator', lambda self, f, s: None), \
                mock.patch.object(orch, 'now', lambda: orch.datetime(2026, 11, 28, 1, 30, tzinfo=orch.ZONE)):
            n.main_run(512)
        self.assertEqual(seen, [('main-t2-0', None), ('main-t2-1', b'ten')])
        self.assertEqual(sorted(p.name for p in folder.glob('*.pt')), ['ppo-00010.pt', 'ppo.pt', 'student-00010.pt'])
        self.assertEqual([json.loads(x)['iteration'] for x in (folder/'saves.jsonl').read_text().splitlines()], [10])


class T2NativeCheck(unittest.TestCase):
    def report(self, folder, events):
        folder.mkdir(parents=True, exist_ok=True)
        rows = [dict(id=f'{c}-{k:03d}', condition=c, outcome=dict(event=k < e)) for c, (n, e) in events.items() for k in range(n)]
        (folder/'report.json').write_text(json.dumps(dict(rows=rows)))

    def check(self, mine, base, extra=(), during=None, base_rc=0):
        n, out = night(self, ['--tier', 'T2', *extra])
        folder = Path(out)/'main-t2'; folder.mkdir()
        ck = folder/'student-00040.pt'; ck.write_bytes(b'x')
        self.evals = []

        def review_eval(night_, init, target, name):
            self.evals.append((str(init), Path(target).relative_to(out).as_posix() if str(target).startswith(out) else str(target)))
            if init == STUDENT and base_rc:
                return base_rc
            self.report(Path(target), base if init == STUDENT else mine)
            if init != STUDENT and during:
                during(night_)
            return 0
        with mock.patch.object(orch.Night, 'review_eval', review_eval):
            n.t2_evaluate(folder, ck)
        return n, folder

    def test_holds_within_the_wind_allowance(self):
        n, folder = self.check(dict(calm=(20, 0), wind=(20, 8)), dict(calm=(20, 0), wind=(20, 6)))
        self.assertEqual(n.last_good, 40)
        self.assertFalse((folder/'STOP').exists())

    def test_wind_beyond_the_allowance_regresses(self):
        n, folder = self.check(dict(calm=(20, 0), wind=(20, 9)), dict(calm=(20, 0), wind=(20, 6)))
        self.assertIsNone(n.last_good)
        self.assertEqual((folder/'REGRESSED').read_text(), 'student-00040.pt')
        self.assertTrue((folder/'STOP').exists())

    def test_any_calm_event_regresses(self):
        n, folder = self.check(dict(calm=(20, 1), wind=(20, 0)), dict(calm=(20, 0), wind=(20, 6)))
        self.assertTrue((folder/'STOP').exists())

    def test_mismatched_case_sets_decide_nothing(self):
        n, folder = self.check(dict(calm=(20, 0), wind=(20, 0)), dict(calm=(10, 0), wind=(20, 6)))
        self.assertIsNone(n.last_good)
        self.assertFalse((folder/'STOP').exists())

    def test_defaults_are_the_v1_guard_set(self):
        a = orch.parse(['--out', 'x', '--tier', 'T2'])
        self.assertEqual((a.t2_cases, a.t2_split, a.t2_conditions), (orch.REVIEW_V1, 'all', 'calm,wind'))
        self.assertTrue((orch.REPO/orch.REVIEW_V1).exists())

    def test_generation_folder_and_stale_result(self):
        def roll(night_):
            night_.generation += 1  # main thread rolled back while the save was being evaluated
        n, folder = self.check(dict(calm=(20, 1), wind=(20, 0)), dict(calm=(20, 0), wind=(20, 6)), during=roll)
        self.assertEqual(self.evals[-1], (str(folder/'student-00040.pt'), 'native-eval/student-00040-g0'))
        self.assertFalse((folder/'STOP').exists())  # the failing verdict belonged to a rolled-back checkpoint
        self.assertNotIn('native_eval', n.report)

    def test_failed_supplied_baseline_falls_back_then_turns_the_check_off(self):
        n, folder = self.check(dict(calm=(20, 0), wind=(20, 0)), dict(calm=(20, 0), wind=(20, 6)),
                               extra=['--t2-baseline', '/nonexistent/base'], base_rc=1)
        own = 'native-eval/baseline-graph-bal2x'
        self.assertEqual([t for _, t in self.evals], ['/nonexistent/base', own])
        self.assertNotIn('t2_native_check', n.report)  # one failed attempt: retried at the next save
        failing = mock.Mock(return_value=1)
        with mock.patch.object(orch.Night, 'review_eval', failing):
            self.assertIsNone(n.t2_baseline())  # second attempt (the first save): both folders again
            self.assertEqual(failing.call_count, 2)
            self.assertIsNone(n.t2_baseline())  # off: no third attempt
            self.assertEqual(failing.call_count, 2)
        self.assertEqual(n.t2_base_failures, 2)
        self.assertIn('failed', n.report['t2_native_check']['disabled'])
        self.assertIsNone(n.last_good)


if __name__ == '__main__':
    unittest.main()
