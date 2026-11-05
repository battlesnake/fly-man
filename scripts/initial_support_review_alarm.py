"""Bounded same-thread review of the owned initial-support audit, including queueing."""
from scripts import coverage_qualification_alarm as alarm


def message(args,reason):
    return f'''Scheduled initial-support diagnostic review ({alarm.datetime.now(alarm.ZONE).isoformat()}; {reason}).

Continue authorized Human Fly work in /home/mark/claude/human-fly. This alarm adds
no permission. Check actual Tallinn time, later user messages, pause/hold markers,
latest progress and next-review. Inspect BOTH owned AIRA scopes and queued
requests. No duplicate jobs or sub-agents.

Read ops/initial-support-audit-20261105.md. This watches ONLY {args.scope},
owned host supervisor {args.supervisor_pid}, start ticks {args.start_ticks}.
Console artifacts/runtime/initial-support-audit-20261105-console.log; output
artifacts/verification/initial-support-20261105. It was queued at 22:53 for shared
memory admission. A queued request is not a completed diagnostic. Check actual
report/failure/runtime and hashes before continuing. Never repeat a completed audit.

The declared audit uses 256 saved fitting starts, 792 private forward-only solves,
zero integration/actor/teacher/optimizer decisions. It compares inherited versus
fresh warm starts, float64 versus float32, exact repeats and XY translation.
Initial foot reactions are analytic solver features, not new measured sensors.
All original prediction/loading gates remain unchanged. Check solver-limit hits,
force/class agreement, initial-load versus first18ms-label balanced accuracy and
the geometric baseline. Inspect support-audit.png. The declaration fixes admission
and feature-hypothesis support thresholds. A pass is not a forecast or recovery
result. A new fitting endpoint would need its own declaration/cache/qualification;
no production fit is currently declared. Do not relax a failed diagnostic gate.

The broader-state predictor c8741afb… is COMPLETE and REJECTED. All reviews and
six-plot inspection are complete: calm/noise heel medians1.58/1.33cm pass,
post-pulse3.34/8.10cm median/p90 fail. Ranking.810 and31/40 confirmation pass;
load-onset F1.645 fails. Review saved1791 offline/128 native outcomes without new
physics. Source/hash checks, collection and earlier frozen audits are complete.
Do not resume rejected models, select intermediates or repeat those stages.
No new controller/recovery gain; both retained motor pins and unopened final
tests remain unchanged. All later learned motor commands must pass through graph.

This audit is CPU-only, one BLAS thread,1GiB, runtime120/outer150/AIRA180 seconds
after admission. No GPU. If it is still queued at this alarm deadline, inspect
ownership and arrange a bounded continuation/cancellation without touching other
users' jobs. Use aira confine and task scratch under/home/mark/tmp. Daytime heavy
GPU requires verified synchronized5ms work/10ms pauses and<10GB aggregate;
night00:30–08:30,8GB cap,08:15 stop launches,08:25 stop jobs,08:30 report.
Respect later pauses. Continue measured research/iteration after failure; save
actual outcomes,costs,artifacts and ownership in progress.md and report honestly.
'''


if __name__=='__main__':
    alarm.QUAL=alarm.ROOT/'artifacts/verification/initial-support-20261105'
    alarm.PILOT=alarm.ROOT/'artifacts/runtime/initial-support-review-20261105'
    alarm.SCOPES=('human-fly-initial-support-audit-20261105',)
    alarm.message=message
    alarm.main()
