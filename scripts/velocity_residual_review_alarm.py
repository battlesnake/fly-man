"""Bounded same-thread review of the fitting-only velocity-residual audit."""
from scripts import coverage_qualification_alarm as alarm


def message(args, reason):
    return f'''Scheduled velocity-residual target review ({alarm.datetime.now(alarm.ZONE).isoformat()}; {reason}).

Continue authorized Human Fly work in /home/mark/claude/human-fly. This adds no
permission. Check actual Tallinn time, later messages, pause/hold markers, latest
progress and next-review. Inspect BOTH owned AIRA scopes and queued requests.
No duplicates or sub-agents. This watches ONLY {args.scope}, supervisor
{args.supervisor_pid}, start ticks {args.start_ticks}. A queued job is not complete.

Read ops/velocity-residual-audit-20261106.md. Output is
artifacts/verification/velocity-residual-20261106; console is
artifacts/runtime/velocity-residual-audit-20261106-console.log. Check actual
report/failure/runtime, source hashes and owned process exit. Do not repeat a
completed audit. It uses only11853 existing FITTING rows, no validation arrays,
model inference, optimizer, forward solves or integration. Existing WORLD-frame
heel-velocity qualification is reused, not repeated. Inspect residual-targets.png.

The proposed parameterization subtracts horizon*current heel velocity from
cumulative heel displacement; root-velocity-change targets stay unchanged.
The predeclared support criterion requires >=20% lower equal-mixture centered
variance, neither family worse, reconstruction <=1e-7m and exact root targets.
If it fails, do NOT launch the proposed residual-target fit. Passing only supports
a separately declared, qualified fresh experiment; all original200ms physical,
action-effect and load-event gates remain mandatory. No residual learner is
currently declared. Lower target variance is not forecast accuracy or recovery.

Transition-weighted a07392ec is COMPLETE/REJECTED; its review and six-plot
inspection are complete. Heel medians1.776/1.714/3.258cm, post-pulse p90 7.893cm;
onset F1 .717 improves from .645 but fails .9, with99 matches/52 misses/26 spurious.
Ranking .748 and28/34 confirmed pass, unloaded-state scores fail. Never resume
it, select intermediates or repeat review/qualification/plots. All previous
collections and initial-support/transition audits are complete. Retained motor
pins and unopened final tests remain unchanged. No new motor improvement or
planning admission. All later learned deployed muscle commands pass through graph.

Current audit CPU512MiB, one BLAS thread, runtime120/outer150/AIRA180 seconds
after admission. No CUDA. If still queued at the deadline, inspect exact
ownership and arrange bounded continuation/cancellation without touching other
users' jobs. Use AIRA and task scratch under/home/mark/tmp. Night00:30–08:30
GPU cap8GB,08:15 stop launches,08:25 jobs,08:30 report. Separate daytime GPU
requires verified synchronized5ms work/10ms pauses and<10GB aggregate. Respect
later pauses. Continue measured research/iteration; record outcomes,costs,
artifacts,ownership and next steps in progress.md and report honestly.
'''


if __name__ == '__main__':
    alarm.QUAL = alarm.ROOT / 'artifacts/verification/velocity-residual-20261106'
    alarm.PILOT = alarm.ROOT / 'artifacts/runtime/velocity-residual-review-20261106'
    alarm.SCOPES = ('human-fly-velocity-residual-audit-20261106',)
    alarm.message = message
    alarm.main()
