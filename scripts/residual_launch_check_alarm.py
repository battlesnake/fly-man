"""Bounded same-thread review of the existing zero-update launch check."""
import json
from scripts import coverage_qualification_alarm as alarm


def outcome(args, deadline):
    if alarm.digest(alarm.PAUSE) != args.pause_sha256:
        return 'pause-marker-changed'
    if (alarm.PILOT/'pipeline-complete.json').exists():
        return 'review-already-completed'
    path = alarm.PILOT/'training-watch-check-launch.json'
    if path.exists():
        try:
            report = json.loads(path.read_text())
        except json.JSONDecodeError:
            report = None
        if report is not None:
            if report.get('error'):
                return 'watcher-check-failed'
            if report.get('watcher_verified'):
                runtime = alarm.ROOT/report['runtime_record']
                try:
                    last = json.loads(runtime.read_text().splitlines()[-1])
                except (IndexError, json.JSONDecodeError):
                    last = {}
                if last.get('event') == 'finish':
                    return 'watcher-check-finished'
    if not alarm.process_matches(args.supervisor_pid, args.start_ticks, args.scope):
        return 'owned-check-supervisor-exited'
    if alarm.datetime.now(alarm.ZONE) >= deadline:
        return 'watcher-check-review-deadline'
    return None


def message(args, reason):
    return f'''Scheduled velocity-residual launch-check review ({alarm.datetime.now(alarm.ZONE).isoformat()}; {reason}).

Continue authorized Human Fly work in /home/mark/claude/human-fly. Check actual
Tallinn time, later messages, pause/hold markers, progress and next-review.
Inspect BOTH owned AIRA scopes and queued requests. No duplicates or sub-agents.
This alarm adds no permission. Respect any later pause.

This monitors ONLY {args.scope}, AIRA supervisor {args.supervisor_pid},
start ticks {args.start_ticks}. Read ops/residual-sequence-predictor-20261106.md.
Root artifacts/dynamics/residual-sequence-predictor-20261106; launcher console
artifacts/runtime/residual-sequence-watch-check-launcher-20261106-console.log;
worker residual-sequence-predictor-watch-check-20261106-console.log.
Check training-watch-check-launch.json, actual watcher service success, zero-update
worker result and normal runtime exit. Queued/admitted is not complete. Do not
repeat passed checks or launch production before this final check succeeds.

Actual qualification and CLI checks are COMPLETE/PASSED:48 engineering iterations,
exact16-to32 optimizer/RNG,32 fitting reconstruction/causality cases, fixed-buffer
refusal and real zero-update CLI/resume/incomplete-review refusal. All75 sealed
source hashes and retained pins verify. Qualification SHA
9eb182e7a980429eb3e3240558352130e6c499eb4ca94affb9b2756094b04489;
CLI SHAace4995932f2c5b4a44ccb366a0dd5aff83189d681b250687c62bc34ec549d24.
Scope34.138s,peak1684772KiB. All engineering weights excluded; no repeats.

After successful actual launch check, verify sealed hashes/pins and its launcher
receipt, then launch FRESH scripts.start_residual_sequence_predictor with outer
timeout1920s (no --engineering-check). Its helper has1800s admission bound,
launches its own AIRA child and attaches the exact-runtime watcher. Verify real
admission, PID/startticks, memory cap and active service. No production was started
when this alarm was armed; inspect latest progress first. Never duplicate or
steal queue priority. A normal deadline may continue only the SAME fixed endpoint
via --segment training-resume-N --resume <verified checkpoint>, exact optimizer/RNG.
Failed/signalled/rejected/engineering models cannot initialize production.

Fixed fresh20000 ensemble/60000 member updates, same7269 original/4584 intervention
rows and three causal GRUs. New heel output is h*current WORLD velocity plus
learned residual with ORIGINAL loss scales/target arrays/norms. Root outputs/load
logits unchanged initially. Same transition-weighted load BCE, Adam and seeds.
No new physics, actor/teacher update, future-information shortcut or model control.
The fitting audit is complete: pooled variance ratio .5255,200ms .8711; some
components worsen. This is not learned accuracy or recovery. No audit repeats.

At COMPLETE endpoint run scripts.review_residual_sequence_predictor --training
<completed>, CPU2GiB/runtime240/outer270/AIRA300, then
scripts.plot_residual_sequence_predictor_review and inspect all six plots.
Re-predict saved1791 offline/128 native outcomes, no repeated physics. All old
200ms accuracy/effect/ranking/70% confirmation and load-state/onset F1 .9 gates
remain required,40ms matching/censoring and threshold.5 unchanged. Even a pass
requires separate unseen action/contact confirmation before planning. Preserve
motor pins and unopened final tests. All later learned motor commands use graph.

Transition-weighted a07392ec COMPLETE/REJECTED; all review/six plots complete:
post-pulse heel3.26cm median/7.89cm p90,onset F1 .717. No failed-model reuse,
intermediate selection or repeated preparation. Latest motor fit6/8calm,3/8mild
remains rejected. No new motor improvement is claimed.

CPU one thread,2GiB,noCUDA. Zero-check90/120/150s runtime/outer/AIRA; production
900/960/990/1020s learner/runtime/outer/AIRA, queue1800s/launcher1920s. Use AIRA
and task scratch under/home/mark/tmp. Night08:15 stop launches,08:25 jobs,08:30
report. Separate GPU night cap8GB; daytime verified5/10ms pacing,<10GB. Save
actual outcomes,costs,artifacts,ownership and continue measured iteration.
'''


if __name__ == '__main__':
    alarm.PILOT = alarm.ROOT/'artifacts/dynamics/residual-sequence-predictor-20261106'
    alarm.SCOPES = ('human-fly-residual-sequence-predictor-watch-check-20261106',)
    alarm.outcome = outcome
    alarm.message = message
    alarm.main()
