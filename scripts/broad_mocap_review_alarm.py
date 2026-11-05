"""Same-thread bounded watcher for the declared broad-exploration pilot only."""
import scripts.prefix_review_alarm as alarm

RUN = alarm.ROOT/'artifacts/repertoire/broad-mocap-20261104'


def message(reason, now, training=RUN/'training'):
    return f"""Scheduled broad-exploration mocap review ({now.isoformat()}; {reason}).

Continue authorized Human Fly work in /home/mark/claude/human-fly. This alarm adds
no permissions. Check actual Tallinn time, latest user messages, ops/work-paused.md,
docs/progress.md and ops/next-review-request.md. Respect later pauses. Inspect BOTH
data.scopes and data.queued from AIRA, and active continuations; never duplicate
training. No sub-agents.

Read ops/broad-mocap-learning-20261104.md. This watcher monitors ONLY
{training.relative_to(alarm.ROOT)}. Fixed endpoint:4,096 warmup updates plus262,144
optimized native decisions, std.20, graph-only motor path and no actor teacher
clock/phase/reference. Check actual result/failure and console, never assume
completion. An ordinary deadline may continue ONLY this endpoint with saved
optimizer/RNG and fresh physical episodes. Failed actors cannot resume or be
evaluated; no intermediate selection. Use scripts.train_broad_mocap --output
<new segment> --resume <verified prior normal-deadline checkpoint> --seconds 1620
inside bounded CPU runtime/AIRA; check source and qualification hashes first.
Bind a fresh bounded same-thread watcher to each new segment's actual runtime.

Current-body/data/graph/reset checks and the new std-aware native128→256 optimizer
and full512-batch checks are complete. Actual zero-update launch/resume and review
routing are complete. Do not repeat engineering qualification or seed production
from engineering weights. Read the sealed prerequisite/qualification reports.

The scalar-root65k pilot ABORTED and the completed quaternion65k pilot is REJECTED:
0/14 trained motions, marker RMS29.70→32.81cm, all32 trials numerically finite.
Its32-run gallery/browser/fall inspection is COMPLETE. Do not resume or rerun it.
The21-state current-reference force audit and630-decision activation-reset probes
are complete:20/21 fitted resets worsen.30s tracking, most static solvers hit their
iteration limit; no action labels admitted. Root-force diagnostics passed native
forward/inverse calibration; small height offsets do not solve the mismatch.
This pilot tests broader exploration plus a larger dose, not repaired references
or guaranteed motion learning. Preserve all findings and failed actors.

At the COMPLETE262,144 endpoint use scripts.review_broad_mocap --training
<actual completed segment> under bounded CPU runtime/AIRA. It routes the correct
body, version and fixed endpoint; older scalar/free entrypoints are wrong.
Then build the32-run viewer with scripts.build_mocap_preview --root
artifacts/repertoire/broad-mocap-20261104/development --motion-review and check
scripts/check_mocap_preview.mjs <viewer> 32 physical with software rendering.
Inspect actual completion/marker/fall results and selected screenshots. Short
motion admission is not robust walking, transitions or push recovery. Retained
pins and unopened final tests stay unchanged. End teacher/reference losses in
any later task-only stage, as requested by the user.

Use task scratch under/home/mark/tmp and bounded aira confine jobs. This pilot is
CPU-only2GiB. Daytime GPU, if separately used, requires verified5ms work/10ms
synchronized pauses and<10GB aggregate projectVRAM; night00:30–08:30 permits
unpaced GPU with8GB cap and08:15/08:25 wind-down. Continue measured research and
iteration on failure, record evidence and report honestly in this conversation.
"""


def main():
    alarm.RUN = RUN
    alarm.ALLOWED_RUNS = (RUN,)
    alarm.message = message
    alarm.main()


if __name__ == '__main__':
    main()
