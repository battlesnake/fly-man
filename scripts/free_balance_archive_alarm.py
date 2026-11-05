"""Bounded same-thread review of the new physical-feature archive only."""
from scripts import coverage_qualification_alarm as alarm


def message(args,reason):
    return f'''Scheduled physical-balance archive review ({alarm.datetime.now(alarm.ZONE).isoformat()}; {reason}).

Continue authorized Human Fly work in /home/mark/claude/human-fly. This alarm adds
no permission. Check actual Tallinn time,later user messages,ops/work-paused.md,
ops/gpu-hold.md,latest progress and next-review. Inspect BOTH AIRA scopes/queued
and active continuations; no duplicates or sub-agents.

Read ops/free-balance-archive-20261105.md. This monitors ONLY
{args.scope},owned host supervisor{args.supervisor_pid}/startticks{args.start_ticks}.
Console artifacts/runtime/free-balance-archive-20261105-console.log; report
artifacts/verification/free-balance-archive-20261105/report.json. Check actual
report/failure/runtime and source hashes. A queued job is not complete. No actor,
optimizer,teacher or new physics is involved in this archive. Preserve failures.

The completed16384 student-state fit is REJECTED:6/8 calm6s,3/8 mild6s;30s gate
closed. Its60-run main viewer and saved16-run COM/arm/clearance audit are complete.
Optional fresh-browser final-frame checks failed at startup; preserve that limit.
The post-pulse teacher diagnostic is COMPLETE and its data admission FAILED:
8265 finite decisions,16/31 available branches out of32 potential,one missing,
3200 individually passing rows NOT admitted to training. Early teacher takeover
works7/8 at+.02s,versus1/7 at+1.2s; different branch horizons require caution.
Its provenance audit/16-run browser gallery are complete. Matched calm TRAINING
controls completed6/8 versus1/8 pushed,five calm completers fall when pushed;
do not rerun those controls,teacher branches or opened development physics.

New hypothesis: explicit COM velocity,angular momentum,heel-relative positions,
foot capsule clearance,upright cosine and pelvis height for the phase-free
controller. These16 features are deterministic functions of existing physical
state,not extra privileged information. Archive uses ONLY16000 already qualified
rows:4800 original+4800 noisy+6400 calm-student continuations. Rejected pushed rows
and all development/final states are excluded. Source state must be untouched;
check twelve translation/time/load invariance examples and exact row provenance.

If archive passes,implement/qualify a fresh7d09-derived2320-input actor with zero
new encoder columns,matching online/archive observations,native parity and exact
optimizer/RNG continuation before declaring/launching any fixed learning endpoint.
No learning endpoint is declared yet. Do not resume failed actors or accidentally
use the old fixed-clock mechanical branch. All muscles must continue through the
fly graph; actor has no teacher reference/clock/phase. Later task-only learning
ends teacher losses. Keep calm/mild/endurance gates and retained pins/final tests.

CPU daytime work remains authorized with AIRA and bounded jobs. Current archive
is1GiB,one BLAS thread,240/270/300s runtime/outer/AIRA,noCUDA. Any separate daytime
heavyGPU needs verified synchronized5ms work/10ms pauses and<10GB aggregate;
night limits remain in AGENTS.md. Keep researching/iterating on failures. Record
actual costs,artifacts,active ownership and next steps honestly in progress.md.
'''


if __name__=='__main__':
    alarm.QUAL=alarm.ROOT/'artifacts/verification/free-balance-archive-20261105'
    alarm.PILOT=alarm.ROOT/'artifacts/runtime/free-balance-archive-review-20261105'
    alarm.SCOPES=('human-fly-free-balance-archive-20261105',)
    alarm.message=message
    alarm.main()
