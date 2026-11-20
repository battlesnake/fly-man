"""GPU night orchestrator (docs/gpu-night-plan-20261112.md, P8).

Stages: Gate A (throughput and VRAM telemetry with graph-bal2x PPO at several
world counts), Gate B (graph-bal2x on 40 training-mirror cases in Warp, compared
with native), main run (T2: GPU PPO of graph-bal2x until --main-end), with a
CPU native evaluator of each new checkpoint in parallel; fallback T3 (GPU
behaviour cloning) when no Warp world count passes Gate A.

Safety: every GPU stage checks local Europe/Tallinn time first and refuses to
start outside 01:00-07:45 (unless --dry-run); each GPU stage runs under
`human_fly.runtime --gpu --gpu-telemetry inproc` (night window, device-wide
cudaMemGetInfo heartbeat, fail-closed) inside `aira confine --timeout`, with
its own --seconds budget computed from the actual launch time.

--dry-run: CPU Warp device, tiny sizes, no clock waits or window checks, so
the whole sequence can be exercised in the daytime.
"""
import argparse
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import threading
import time
from zoneinfo import ZoneInfo

ZONE = ZoneInfo('Europe/Tallinn')
REPO = Path('/home/mark/claude/human-fly')
CUDA_PY = '/home/mark/tmp/human-fly/venv-cuda/bin/python'
CPU_PY = str(REPO/'.venv/bin/python')
STUDENT = 'artifacts/claude/bc/graph-bal2x/checkpoint.pt'
NATIVE_MIRRORS = 'artifacts/claude/eval/graph-bal2x-mirrors/report.json'


def now():
    return datetime.now(ZONE)


def at(hhmm, after=None):
    """Next occurrence of local hh:mm (today, or tomorrow if already past)."""
    base = after or now()
    h, m = (int(x) for x in hhmm.split(':'))
    t = base.replace(hour=h, minute=m, second=0, microsecond=0)
    return t if t > base-timedelta(minutes=1) else t+timedelta(days=1)


def front_queued(proc, log, name, say):
    """The GPU window is fixed and short, so a GPU stage queued for aira memory admission is
    moved to the front of the queue (aira's own hint; 13 Nov: 10 + 6 min of the window
    lost queued behind daytime-able CPU jobs). Checks for 3 minutes after launch."""
    for _ in range(18):
        time.sleep(10)
        if proc.poll() is not None:
            return
        text = log.read_text(errors='replace') if log.exists() else ''
        if 'waiting for memory admission' in text:
            r = subprocess.run(['aira', 'confine', '--front', name], capture_output=True, text=True)
            if r.returncode:  # --steal: take the head of the queue even when another job holds it
                r = subprocess.run(['aira', 'confine', '--front', name, '--steal'], capture_output=True, text=True)
            say(stage=name, front=r.returncode, detail=(r.stdout+r.stderr).strip()[-300:])
            return
        if 'admission=' in text or 'confine: slice=' in text or len(text) > 20000:
            return


class Night:
    def __init__(self, a):
        self.a, self.out = a, Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.report = dict(started=now().isoformat(), dry_run=a.dry_run, stages=[])
        self.log = (self.out/'orchestrator.log').open('a')
        self.eval_done, self.last_good, self.generation, self.faked = set(), None, 0, False

    def say(self, **kw):
        row = dict(time=now().isoformat(timespec='seconds'), **kw)
        self.log.write(json.dumps(row)+'\n'); self.log.flush()
        print(json.dumps(row), flush=True)

    def save(self):
        (self.out/'report.json').write_text(json.dumps(self.report, indent=1))

    def window_ok(self, minutes):
        if self.a.dry_run:
            return True
        t = now()
        start, stop = t.replace(hour=1, minute=0, second=0), t.replace(hour=7, minute=45, second=0)
        return start <= t and t+timedelta(minutes=minutes) <= stop+timedelta(minutes=1)

    def gpu(self, name, args, seconds, reserve='7G', deadline=None):
        """Run one GPU (or, dry run, CPU) stage; returns (returncode, wall seconds).
        deadline: absolute stop time for trainers, fixed before aira admission; default the
        window end (07:40), so a queued gate keeps its full --seconds but never overruns."""
        if (self.out/'HOLD').exists():
            self.say(stage=name, refused=f'hold file {self.out/"HOLD"} present')
            return None, 0
        if not self.window_ok(seconds/60):
            self.say(stage=name, refused='outside 01:00-07:45 or would overrun 07:45')
            return None, 0
        if self.a.dry_run:
            cmd = ['aira', 'confine', '--memory-reserve', '2560M' if reserve != '20G' else reserve, '--name', f'hf-dry-{name}',
                   '--timeout', f'{int(seconds)+600}s', '--', CPU_PY, '-m', *args]
        else:
            cmd = ['aira', 'confine', '--memory-reserve', reserve, '--name', f'hf-night-{name}',
                   '--timeout', f'{int(seconds)+600}s', '--', CPU_PY, '-m', 'human_fly.runtime', '--gpu',
                   '--gpu-telemetry', 'inproc', '--seconds', str(int(seconds)+240), '--', CUDA_PY, '-m', *args]
        if args[0] in ('scripts.gpu_ppo', 'scripts.gpu_tracker', 'scripts.train_bc') and not self.a.dry_run:
            if deadline is None:
                deadline = now().replace(hour=7, minute=40, second=0, microsecond=0).timestamp()
            cmd += ['--deadline', str(round(deadline))]
        started = time.monotonic()
        self.say(stage=name, start=' '.join(cmd))
        with (self.out/f'{name}.log').open('w') as f:
            proc = subprocess.Popen(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
            front_queued(proc, self.out/f'{name}.log', cmd[cmd.index('--name')+1], self.say)
            rc = proc.wait()
        wall = time.monotonic()-started
        self.say(stage=name, returncode=rc, wall=round(wall))
        return rc, wall

    def device(self):
        return 'cpu' if self.a.dry_run else 'cuda:0'

    def gate_a(self):
        # Uncounted warm-up: first CUDA compile of the Warp kernels and template upload happen here,
        # not inside the first gate's --seconds.
        w0 = min(self.a.gate_worlds)
        rc, _ = self.gpu('gate-a-warmup', ['scripts.gpu_ppo', '--init', STUDENT, '--out', str(self.out/'gate-a-warmup'),
                         '--device', self.device(), '--worlds', str(w0), '--steps', str(self.a.steps),
                         '--templates', str(self.a.templates), '--iterations', '2', '--seconds', '900'], 1020)
        self.say(stage='gate-a-warmup', returncode=rc)
        results = {}
        for worlds in self.a.gate_worlds:
            folder = self.out/f'gate-a-{worlds}'
            rc, wall = self.gpu(f'gate-a-{worlds}', ['scripts.gpu_ppo', '--init', STUDENT, '--out', str(folder),
                                '--device', self.device(), '--worlds', str(worlds), '--steps', str(self.a.steps),
                                '--templates', str(self.a.templates), '--seconds', str(self.a.gate_seconds),
                                '--critic-warmup', '1000000'], self.a.gate_seconds+120)
            rows = [json.loads(x) for x in (folder/'metrics.jsonl').open()] if (folder/'metrics.jsonl').exists() else []
            steady = rows[1:] or rows
            rate = sum(r['decisions_per_s'] for r in steady)/len(steady) if steady else 0.
            vram = max((r.get('device_used_gb', 0.) for r in rows), default=0.)
            # A device-wide cudaMemGetInfo reading is never 0: missing telemetry fails the gate (not in dry runs).
            ok = rc == 0 and len(rows) >= 2 and vram < 7. and (vram > 0. or self.a.dry_run)
            results[worlds] = dict(returncode=rc, iterations=len(rows), decisions_per_s=round(rate, 1),
                                   device_used_gb=vram, passed=ok)
            self.say(stage=f'gate-a-{worlds}', **results[worlds])
            if not ok:
                break
        self.report['gate_a'] = results; self.save()
        # T1 carries ~0.3-0.5 GB more than the Gate A probe (RSI templates, clip bank): keep 0.7 GB headroom.
        limit = 6.3 if self.a.tier == 'T1' else 7.
        self.passing = sorted(w for w, r in results.items() if r['passed'] and r['device_used_gb'] < limit)
        return max(self.passing, key=lambda w: results[w]['decisions_per_s']) if self.passing else None

    def gate_b(self):
        folder = self.out/'gate-b'
        rc, _ = self.gpu('gate-b', ['scripts.warp_eval', '--student', STUDENT, '--out', str(folder),
                         '--device', self.device(), '--pairs', str(self.a.gate_b_pairs)], 1500)
        result = dict(returncode=rc)
        native = REPO/NATIVE_MIRRORS
        if rc == 0 and (folder/'summary.json').exists() and native.exists():
            warp = json.loads((folder/'summary.json').read_text())
            nat = json.loads(native.read_text())['summary']
            diff = {c: (warp[c]['survivors'], nat[c]['survivors']) for c in nat if c in warp}
            result.update(warp_vs_native=diff, passed=all(abs(x-y) <= 3 for x, y in diff.values()))
        self.report['gate_b'] = result; self.save()
        self.say(stage='gate-b', **result)

    def evaluator(self, folder, stop):
        """Native CPU evaluation of each new checkpoint: T2 students on the 40 training
        mirrors; T1 trackers on the training and development clip banks."""
        done = self.eval_done
        pattern = 'tracker-*.pt' if self.a.tier == 'T1' else 'student-*.pt'
        while not stop.is_set() or any(p.name not in done for p in folder.glob(pattern)):
            pending = sorted(p for p in folder.glob(pattern) if p.name not in done)
            if self.a.tier == 'T1' and len(pending) > 1:
                # Newest save only: saves come every few minutes, a native T1 evaluation takes ~30 min;
                # the trainer's tripwire is the fast regression guard (13 Nov).
                done.update(p.name for p in pending[:-1])
                self.say(stage='native-eval', skipped=[p.name for p in pending[:-1]])
                pending = pending[-1:]
            for ck in pending:
                if ck.name in done:
                    continue
                if (self.out/'native-eval'/ck.stem/'dev'/'report.json').exists():  # evaluated before a relaunch
                    done.add(ck.name); continue
                done.add(ck.name)
                target = self.out/'native-eval'/ck.stem
                if self.a.tier == 'T1' and os.environ.get('HF_FAKE_TEACHER_LOSS_FROM'):
                    # Dry-run hook: no evaluation; the first save at or past the given iteration "loses"
                    # the teacher walk once, to exercise the rollback path.
                    lost = (not self.faked and int(ck.stem.split('-')[1]) >= int(os.environ['HF_FAKE_TEACHER_LOSS_FROM']))
                    self.faked |= lost
                    self.teacher_walk_check(folder, ck, held=not lost)
                    continue
                if self.a.tier == 'T1':
                    rc = 0
                    for bank, tag in ((self.a.bank, 'train'), (self.a.dev_bank, 'dev')):
                        cmd = ['aira', 'confine', '--memory-reserve', '2560M', '--name', f'hf-night-eval-{ck.stem}-{tag}',
                               '--timeout', '2h', '--', CPU_PY, '-m', 'scripts.eval_tracker', '--tracker', str(ck),
                               '--bank', bank, '--out', str(target/tag), '--starts', str(self.a.eval_starts)]
                        with (self.out/'native-eval.log').open('a') as f:
                            rc |= subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode
                        if tag == 'train' and (target/tag/'report.json').exists():
                            rows = json.loads((target/tag/'report.json').read_text())['rows']
                            walk = [r for r in rows if r['clip'] == 'teacher_walk']
                            self.teacher_walk_check(folder, ck, held=all(r['completed'] >= .999 and not r['fell'] for r in walk))
                    summary = {tag: json.loads((target/tag/'report.json').read_text())['summary']
                               for tag in ('train', 'dev') if (target/tag/'report.json').exists()}
                    self.say(stage='native-eval', checkpoint=ck.name, returncode=rc, summary=summary)
                    self.report.setdefault('native_eval', {})[ck.name] = summary; self.save()
                    continue
                cmd = ['aira', 'confine', '--memory-reserve', '7G', '--name', f'hf-night-eval-{ck.stem}',
                       '--timeout', '2h', '--', CPU_PY, '-m', 'scripts.eval_student', '--checkpoint', str(ck),
                       '--out', str(target), '--conditions', 'calm,wind,lateral,back',
                       '--train-mirrors', str(self.a.gate_b_pairs), '--workers', str(self.a.eval_workers)]
                with (self.out/'native-eval.log').open('a') as f:
                    rc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode
                summary = json.loads((target/'report.json').read_text())['summary'] if rc == 0 else None
                self.say(stage='native-eval', checkpoint=ck.name, returncode=rc,
                         survivors={c: s['survivors'] for c, s in (summary or {}).items()})
                self.report.setdefault('native_eval', {})[ck.name] = summary; self.save()
            if stop.wait(60):
                pass

    def smoke_actor(self, worlds):
        """Three tracker iterations with the actor updating from iteration 1, at the main world
        count: the first real-device test of the policy update (12 Nov: minibatch 4096 OOMed there,
        unseen by critic-only gates and the uncapped CPU dry run). An OOM halves the minibatch."""
        for _ in range(2):
            name = f'smoke-actor-mb{self.a.minibatch}'
            rc, _ = self.gpu(name, ['scripts.gpu_tracker', '--init', STUDENT, '--bank', self.a.bank, '--templates', '64',
                                    '--out', str(self.out/name), '--device', self.device(), '--worlds', str(worlds),
                                    '--steps', str(self.a.steps), '--critic-warmup', '1', '--iterations', '3',
                                    '--seconds', '600', '--minibatch', str(self.a.minibatch), '--lr', str(self.a.lr),
                                    '--ref-lr-scale', str(self.a.ref_lr_scale), '--exclude-clips', self.a.exclude_clips,
                                    '--ref-mode', self.a.ref_mode, *shlex.split(self.a.tracker_extra)], 900)
            self.report.setdefault('smoke_actor', []).append(dict(minibatch=self.a.minibatch, returncode=rc)); self.save()
            log = (self.out/f'{name}.log').read_text(errors='replace') if (self.out/f'{name}.log').exists() else ''
            if rc == 0 or not ('OutOfMemoryError' in log or 'out of memory' in log):
                return
            self.a.minibatch //= 2
            self.say(stage='smoke-actor', decision=f'CUDA out of memory: minibatch {self.a.minibatch}')

    def teacher_walk_check(self, folder, ck, held):
        """T1 regression guard: the native teacher walk must stay complete. A save that loses it
        stops the main run (STOP file); main_run then rolls back to the last save that held."""
        if not ck.exists():  # rolled back while being evaluated: stale result
            return
        iteration = int(ck.stem.split('-')[1])
        self.say(stage='teacher-walk', checkpoint=ck.name, held=held)
        if (folder/'REGRESSED').exists():
            return
        if held:
            self.last_good = max(self.last_good or 0, iteration)
        else:
            try:  # exclusive: the trainer's tripwire may report at the same moment; the first report stands
                fd = os.open(folder/'REGRESSED', os.O_WRONLY | os.O_CREAT | os.O_EXCL)
                os.write(fd, ck.name.encode()); os.close(fd)
            except FileExistsError:
                pass
            (folder/'STOP').touch()

    def rollback_target(self, folder):
        """Native loss: the last save whose native teacher walk held. Training tripwire
        ("guard:<iteration>:<rate>"): the latest save at least 5 iterations before the trip whose
        rolling guard rate was at most --rollback-rate (default: half the trip threshold), or the last native-good save
        (the seed included) if later."""
        why = (folder/'REGRESSED').read_text() if (folder/'REGRESSED').exists() else ''
        if not why.startswith('guard:'):
            return self.last_good
        trip = int(why.split(':')[1])
        ok = []
        if (folder/'saves.jsonl').exists():
            for line in (folder/'saves.jsonl').read_text().splitlines():
                r = json.loads(line)
                if (r['guard_rate'] is not None and r['guard_rate'] <= (self.a.rollback_rate if self.a.rollback_rate is not None else self.a.guard_rate/2) and r['iteration'] <= trip-5
                        and (folder/f'ppo-{r["iteration"]:05d}.pt').exists()):
                    ok.append(r['iteration'])
        native = [] if self.last_good is None else [self.last_good]  # natively confirmed: no margin needed
        return max(ok+native) if ok+native else None

    def rollback(self, folder):
        """Move saves after the rollback target aside and resume from its ppo snapshot
        (no good save yet: restart from the initial student)."""
        good = self.rollback_target(folder)
        self.generation += 1
        aside = folder/f'rolled-back-{self.generation}'
        aside.mkdir(exist_ok=True)
        for ck in list(folder.glob('tracker-*.pt'))+list(folder.glob('ppo-*.pt')):
            if good is None or int(ck.stem.split('-')[1]) > good:
                ck.rename(aside/ck.name)
                self.eval_done.discard(ck.name)
                old = self.out/'native-eval'/ck.stem
                if old.exists():
                    old.rename(aside/f'native-eval-{ck.stem}')
        ledger = folder/'saves.jsonl'
        if ledger.exists():
            # Iteration numbers are reused after a rollback: keep only the entries of saves that remain.
            rows = ledger.read_text().splitlines()
            ledger.rename(aside/'saves.jsonl')
            ledger.write_text(''.join(r+'\n' for r in rows if good is not None and json.loads(r)['iteration'] <= good))
        if good is None:
            (folder/'ppo.pt').unlink(missing_ok=True)
        else:
            shutil.copyfile(folder/f'ppo-{good:05d}.pt', folder/'ppo.pt')
        for name in ('STOP', 'REGRESSED'):
            (folder/name).unlink(missing_ok=True)
        return good

    def main_run(self, worlds):
        tier = self.a.tier
        folder = self.out/f'main-{tier.lower()}'
        end = now()+timedelta(seconds=self.a.dry_main_seconds) if self.a.dry_run else at(self.a.main_end)
        if self.a.seed_ppo and not (folder/'ppo.pt').exists():
            # Resume a known-good state (its save kept the native teacher walk): first rollback point.
            import torch
            iteration = int(torch.load(self.a.seed_ppo, map_location='cpu', weights_only=False)['iteration'])
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.a.seed_ppo, folder/'ppo.pt'); shutil.copyfile(self.a.seed_ppo, folder/f'ppo-{iteration:05d}.pt')
            self.last_good = iteration
            self.say(stage='main', seeded=f'{self.a.seed_ppo} (iteration {iteration}, teacher walk held)')
        stop = threading.Event()
        evaluator = threading.Thread(target=self.evaluator, args=(folder, stop), daemon=True)
        evaluator.start()
        attempts = []
        lr = self.a.lr  # default 1e-6: 1e-5 overshot KL 10-30x per Adam step (sigma 0.05 pre-tanh, 138 dims); CPU check 11 Nov
        ref_scale, minibatch = self.a.ref_lr_scale, self.a.minibatch
        failures = rollbacks = attempt = 0
        while True:
            seconds = (end-now()).total_seconds()-(20 if self.a.dry_run else 120)
            if seconds < (60 if self.a.dry_run else 600) and attempt:
                break
            seconds = max(60, seconds)
            common = ['--out', str(folder), '--device', self.device(), '--worlds', str(worlds), '--steps', str(self.a.steps),
                      '--seconds', str(int(seconds)), '--save-minutes', str(self.a.save_minutes), '--lr', str(lr),
                      '--minibatch', str(minibatch)]
            if tier == 'T1':
                args = ['scripts.gpu_tracker', '--init', STUDENT, '--bank', self.a.bank,
                        '--templates', str(self.a.tracker_templates), '--ref-lr-scale', str(ref_scale),
                        '--exclude-clips', self.a.exclude_clips, '--guard-rate', str(self.a.guard_rate),
                        '--guard-episodes', str(self.a.guard_episodes),
                        '--guard-clip', self.a.guard_clip, '--guard-warmup', str(self.a.guard_warmup),
                        '--ref-mode', self.a.ref_mode, *shlex.split(self.a.tracker_extra), *common]
            else:
                args = ['scripts.gpu_ppo', '--init', STUDENT, '--templates', str(self.a.templates), *common]
            name = f'main-{tier.lower()}-{attempt}'
            rc, wall = self.gpu(name, args, seconds+60, reserve='7G', deadline=time.time()+seconds+60)
            attempts.append(dict(lr=lr, ref_lr_scale=ref_scale, minibatch=minibatch, worlds=worlds, returncode=rc, wall=round(wall)))
            attempt += 1
            if (folder/'REGRESSED').exists():
                bad = (folder/'REGRESSED').read_text()
                if rollbacks == self.a.max_rollbacks:
                    self.say(stage='main', stopped=f'teacher walk lost at {bad} after {rollbacks} rollbacks'); break
                rollbacks += 1
                good = self.rollback(folder)
                ref_scale = max(ref_scale/self.a.rollback_ref_divisor, self.a.ref_lr_floor)
                self.say(stage='main', rollback=f'teacher walk lost at {bad}: resuming from save {good}, ref-lr-scale {ref_scale:g}')
                continue
            if rc in (0, None) or failures == 2:
                break
            failures += 1
            log = (self.out/f'{name}.log').read_text(errors='replace')
            if 'OutOfMemoryError' in log or 'out of memory' in log:
                minibatch //= 2  # a CUDA OOM is a memory problem, not a learning-rate one
                why = f'CUDA out of memory: minibatch {minibatch}'
            elif rc == 124:  # the runtime's supervision error (20 Nov: an nvidia-smi query timed out), not a learning failure: keep the settings
                why = 'runtime supervision error: same settings'
            else:
                lr /= 2
                smaller = [w for w in getattr(self, 'passing', []) if w < worlds]
                worlds = max(smaller) if smaller else worlds
                why = f'lr {lr:g}, {worlds} worlds'
            self.say(stage='main', restart=f'returncode {rc}: resuming from ppo.pt, {why}')
        stop.set()
        evaluator.join(timeout=self.a.eval_join_seconds)
        self.report['main'] = dict(tier=tier, worlds=worlds, attempts=attempts); self.save()

    def fallback_t3(self):
        seconds = (at(self.a.main_end)-now()).total_seconds()-300 if not self.a.dry_run else 120
        rc, wall = self.gpu('fallback-t3', ['scripts.train_bc', '--kind', 'graph', '--out', str(self.out/'t3-bc'),
                            '--init', STUDENT, '--updates', '20000',  # device from HUMAN_FLY_DEVICE (runtime)
                            '--extra', *[f'/home/mark/tmp/human-fly/claude/dagger/bal-r{i}' for i in (1, 2, 3, 4)],
                            '--extra-fraction', '0.8', '--seconds', str(int(seconds))], seconds,
                            reserve='20G', deadline=time.time()+seconds)  # BC on four DAgger sets peaked 16-19 GB host memory
        self.report['main'] = dict(tier='T3', returncode=rc, wall=round(wall)); self.save()

    def run(self):
        a = self.a
        if not a.dry_run:
            start = at('01:00')
            if self.window_ok(30):  # relaunched inside the window: start now, not tomorrow
                start = now()
            self.say(waiting_until=start.isoformat())
            time.sleep(max(0., (start-now()).total_seconds()))
        if a.skip_gates:  # gates already passed earlier (report in a previous folder)
            self.passing = sorted(a.skip_gates)
            self.say(decision=f'gates skipped (passed earlier): main at {self.passing[-1]} worlds')
            if a.tier == 'T1':
                self.smoke_actor(self.passing[-1])
            self.main_run(self.passing[-1])
            self.report['finished'] = now().isoformat(); self.save()
            self.say(finished=True)
            return
        worlds = None if a.force_t3 else self.gate_a()
        gate = self.report.get('gate_a', {})
        if worlds is None and a.tier == 'T1' and any(r['passed'] for r in gate.values()):
            self.passing = sorted(w for w, r in gate.items() if r['passed'])
            worlds = max(self.passing, key=lambda w: gate[w]['decisions_per_s'])
            a.tier = 'T2'
            self.say(decision=f'no world count leaves T1 VRAM headroom: T2 at {worlds} worlds')
        if worlds is None:
            self.say(decision='no world count passed Gate A: fallback T3')
            self.fallback_t3()
        else:
            self.gate_b()
            self.main_run(worlds)
        self.report['finished'] = now().isoformat(); self.save()
        self.say(finished=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--gate-worlds', type=lambda s: [int(x) for x in s.split(',')], default=[256, 512, 1024])
    p.add_argument('--gate-seconds', type=int, default=300)
    p.add_argument('--gate-b-pairs', type=int, default=10)
    p.add_argument('--steps', type=int, default=32)
    p.add_argument('--templates', type=int, default=64)
    p.add_argument('--tracker-templates', type=int, default=384, help='T1 reference-state starts (~0.75 MB each on the device)')
    p.add_argument('--main-end', default='07:30')
    p.add_argument('--save-minutes', type=float, default=15.)
    p.add_argument('--eval-workers', type=int, default=4)
    p.add_argument('--dry-main-seconds', type=int, default=300)
    p.add_argument('--lr', type=float, default=1e-6, help='main-run base learning rate (halved on restart)')
    p.add_argument('--ref-lr-scale', type=float, default=30., help='T1 reference-layer learning-rate multiplier')
    p.add_argument('--minibatch', type=int, default=1024)
    p.add_argument('--guard-rate', type=float, default=.15, help='T1 tripwire: teacher-walk episodes lost in training')
    p.add_argument('--guard-episodes', type=int, default=100, help='T1 tripwire: rolling window in teacher-walk episodes')
    p.add_argument('--guard-clip', default='teacher_walk', help='T1 tripwire clip (dry runs: any clip that ends episodes quickly)')
    p.add_argument('--max-rollbacks', type=int, default=8)
    p.add_argument('--guard-warmup', type=int, default=50, help='T1 tripwire: iterations after each (re)start before it may fire')
    p.add_argument('--ref-mode', choices=('absolute', 'error'), default='absolute', help='T1 reference input (gpu_tracker)')
    p.add_argument('--rollback-rate', type=float, default=None,
                   help='T1: a save is a rollback target if its tripwire rate was at most this (default: half of --guard-rate; '
                        '14 Nov: the 7-9 %% baseline sat above 0.075, which left only the seed)')
    p.add_argument('--rollback-ref-divisor', type=float, default=3., help='T1: a rollback divides the reference rate by this (1: no cut)')
    p.add_argument('--eval-starts', type=int, default=3, help='T1 native evaluation: start fractions per clip (eval_tracker --starts)')
    p.add_argument('--eval-join-seconds', type=int, default=3*3600,
                   help='how long to wait for the evaluator after the main run (0: do not delay the next arm of a night)')
    p.add_argument('--tracker-extra', default='', help='T1: extra gpu_tracker flags, e.g. "--obs-clamp 3 --full-batch-update --iterations 450" (write --tracker-extra="...": argparse refuses a value that starts with --)')
    p.add_argument('--ref-lr-floor', type=float, default=30., help='T1: rollbacks divide the reference rate by 3 down to this')
    p.add_argument('--exclude-clips', default='dance_steps', help='T1: bank clips not used as training starts')
    p.add_argument('--seed-ppo', default=None, help='T1: ppo.pt state to resume from, taken as the first known-good save')
    p.add_argument('--skip-gates', type=lambda s: [int(x) for x in s.split(',')], default=None,
                   help='world counts that passed Gate A/B earlier tonight; run main at the largest')
    p.add_argument('--force-t3', action='store_true', help='skip the gates and run the T3 fallback (testing)')
    p.add_argument('--tier', choices=('T1', 'T2'), default='T2', help='main run when Gate A passes')
    p.add_argument('--bank', default='/home/mark/tmp/human-fly/claude/clip-bank/bank.npz')
    p.add_argument('--dev-bank', default='/home/mark/tmp/human-fly/claude/clip-bank/dev-bank.npz')
    a = p.parse_args()
    Night(a).run()


if __name__ == '__main__':
    main()
