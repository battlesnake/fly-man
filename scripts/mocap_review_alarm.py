"""Reuse the bounded same-thread completion watcher for the mocap pilot only."""
import json

import scripts.prefix_review_alarm as alarm

RUN = alarm.ROOT/'artifacts/repertoire/public-mocap-v1-20261104'


def message(reason, now, training=RUN/'training'):
    return f"""Scheduled mocap completion review ({now.isoformat()}; {reason}).

Continue the already authorized Human Fly mocap/repertoire work in
/home/mark/claude/human-fly. This alarm adds no permissions. Check actual Tallinn
time, latest user messages, ops/work-paused.md, docs/progress.md and
ops/next-review-request.md. Respect any later pause. Check owned scopes and
active continuations; do not duplicate training. No sub-agents.

The active fixed endpoint is4,096 supervised warmup updates plus65,536 optimized
native PPO decisions, under artifacts/repertoire/public-mocap-v1-20261104.
This watcher monitors ONLY {training.relative_to(alarm.ROOT)}.
Read ops/mocap-physical-pretraining-20261104.md. Actual engineering qualification
passed at artifacts/verification/mocap-learning-20261104; do not repeat it.
Check result.json/failure.json and artifacts/runtime/mocap-training-20261104-console.log.
An ordinary deadline may continue ONLY this same declared endpoint with saved
optimizer/RNG and fresh episodes. A failed actor cannot resume. Do not select
intermediates or mistake a segment result for the complete endpoint.

At the complete endpoint run scripts.review_mocap_repertoire --training
{training.relative_to(alarm.ROOT)} under a bounded CPU supervisor and AIRA.
Inspect all actual completion/marker/fall results. Then build its physical viewer
with scripts.build_mocap_preview --root <pilot>/development --motion-review and
run scripts/check_mocap_preview.mjs <viewer> 32 physical using software rendering.
Inspect selected screenshots, including falls. Motion completion is not robust
walking/recovery. Preserve both retained pins and unopened final tests.

303 BVHs,14 oriented retargets (11 kinematic passes), rate/input audits and
two failed clock-free walking fits are completed. Do not repeat or resume them.
Seven training references cover normal/sport/dance/martial movement, sampled at
0.9–1.1x. Actor inputs contain physical state, skill, velocity and desired rate;
no online reference/phase/clock. Targets enter pretraining reward/critic only.
Later task-only continuation must end teacher/reference losses. All muscles
remain controlled through the fly graph; no pose writes/root assistance in steps.

The v1 optimizer logged excessively large sampled KL after its first update;
its fixed method was not changed mid-run. Read ops/mocap-optimizer-audit-20261104.md.
A separate rollback/analytic-KL bound passed three unit tests. Method-specific
native/optimizer qualification is queued/running/completed under
artifacts/verification/mocap-bounded-learning-20261104; check latest progress.
It is not a production endpoint. Do not launch it without a fresh declaration
and qualified launcher/evaluation source handling. Never seed it from rejected v1.
The completed geometry-only gap audit flags dance clearance; it does not prove
flight is wrong or justify changing active references. Preserve evidence.

CPU and light work remain authorized; heavy daytime GPU requires5ms work/10ms
synchronized pauses and aggregate project VRAM below10GB. Night00:30–08:30
permits unpaced GPU with8GB overnight cap and08:15/08:25 wind-down deadlines.
Use aira confine, task scratch under/home/mark/tmp, bounded jobs and actual
GPU watchdogs before CUDA work. Continue research/iteration on failures, save
measured outcomes and next steps in docs/progress.md, and report honestly here.
"""


def main():
    original_outcome = alarm.outcome
    def outcome(now, deadline, run=RUN, training=None, runtime_record=None):
        report=run/'development/report.json'
        if report.exists():
            try:
                if json.loads(report.read_text()).get('completed'): return 'review-already-completed'
            except json.JSONDecodeError: pass
        return original_outcome(now,deadline,run,training,runtime_record)
    alarm.RUN=RUN; alarm.ALLOWED_RUNS=(RUN,); alarm.message=message; alarm.outcome=outcome
    alarm.main()


if __name__=='__main__':main()
