"""Bounded same-thread review watcher for the fresh quaternion-root pilot."""
import json

import scripts.prefix_review_alarm as alarm

RUN = alarm.ROOT/'artifacts/repertoire/free-mocap-20261104'


def message(reason, now, training=RUN/'training'):
    return f"""Scheduled quaternion mocap completion review ({now.isoformat()}; {reason}).

Continue the already authorized Human Fly mocap work in /home/mark/claude/human-fly.
This alarm adds no permission. Check actual Tallinn time, latest user messages,
ops/work-paused.md, docs/progress.md and ops/next-review-request.md. Respect any
later pause, check owned scopes/active continuations and never duplicate training.
No sub-agents.

Read ops/free-mocap-learning-20261104.md. This watcher monitors ONLY
{training.relative_to(alarm.ROOT)}, targeting one fixed4,096 warmup+65,536 optimized
native PPO endpoint. Check result/failure and the actual runtime console. A normal
deadline may continue only this endpoint with optimizer/RNG restoration and fresh
episodes. A failed actor cannot resume or be evaluated; no intermediate selection.

The older scalar-root seven-motion run ABORTED48,128 optimized/48,281 returned
decisions. It is excluded. Root failure/substep replay,21-state quaternion-body
mechanics,11 converted references/33 rate checks and method-specific native
128→256 optimizer qualification are COMPLETE. The actual launch/deadline-resume
wiring and review API were checked. Do not repeat them. Verify report hashes;
use the fresh quaternion initializer7d09e39d…, not any failed/engineering actor.
Read latest progress for the matched zero-warmstart control outcome.

At the COMPLETE endpoint run scripts.review_free_mocap --training
{training.relative_to(alarm.ROOT)} under bounded CPU runtime and AIRA. This routes
the quaternion-root body/observation and qualification; the old scalar reviewer
entrypoint is wrong for this run. Save all32 physical trials, including full falls.
Then scripts.build_mocap_preview --root {RUN.relative_to(alarm.ROOT)}/development
--motion-review, and scripts/check_mocap_preview.mjs <viewer> 32 physical under
software rendering. Inspect screenshots and actual completion/marker/invalid
results. Short-motion admission is not robust walking, recovery or transitions.
Both retained pins and unopened final tests must remain intact.

Actor2304 inputs contain physical state, skill, velocity and rate, no online
teacher reference/phase/clock. Targets enter pretraining reward/critic only;
later task-only continuation ends all teacher/reference losses. Seven motions
cover normal/sport/dance/martial movement with.9–1.1x rates. All700 muscles remain
controlled through the fly graph; no step pose writes or root assistance.
The optimizer bounds analytic batch KL at.02 with rollback. Preserve failure
episode metadata and64-command prefixes. No weakened numerical guards.

CPU/light work remains authorized. Daytime heavy GPU needs verified5ms work/10ms
synchronized pauses and<10GB aggregate projectVRAM. Night00:30–08:30 permits
unpaced GPU with8GB cap and08:15/08:25 wind-down. Use aira confine, task scratch
under/home/mark/tmp, bounded jobs and actual monitoring before CUDA. Continue
measured research/iteration on failures; record evidence and report honestly.
"""


def main():
    original_outcome = alarm.outcome
    def outcome(now, deadline, run=RUN, training=None, runtime_record=None):
        report = run/'development/report.json'
        if report.exists():
            try:
                if json.loads(report.read_text()).get('completed'):
                    return 'review-already-completed'
            except json.JSONDecodeError:
                pass
        return original_outcome(now, deadline, run, training, runtime_record)
    alarm.RUN = RUN
    alarm.ALLOWED_RUNS = (RUN,)
    alarm.message = message
    alarm.outcome = outcome
    alarm.main()


if __name__ == '__main__':
    main()
