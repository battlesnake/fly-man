"""One bounded same-conversation review of the authorized student-coverage fit."""
from scripts import prefix_review_alarm as alarm

RUN=alarm.ROOT/'artifacts/repertoire/student-coverage-fit-20261105'


def message(reason,now,training=RUN/'training'):
    return f'''Scheduled student-state fit review ({now.isoformat()}; {reason}).

Continue Human Fly under the user's explicit reboot/resume and continuing-work
request. This alarm grants no permission. Check actual Tallinn time, latest user
messages, ops/work-paused.md, ops/gpu-hold.md, latest progress and next-review.
Inspect BOTH AIRA scopes and queued requests; no duplicates or sub-agents.

Read ops/student-coverage-fit-20261105.md. This watcher monitors ONLY
{training.relative_to(alarm.ROOT)}. Fixed endpoint16384 supervised updates from
fresh7d09, never rejected d21f or engineering weights. First2048 original rows;
then64original/32noisy-teacher/32current-student teacher rows. Intrinsic neuron
responses and encoder/decoder learn, wiring fixed, all muscles through graph;
physical-state actor has no teacher phase/clock/reference. The32 four-second
teacher continuations,6400 labels, saved-data audit and12-run viewer are COMPLETE.
Reuse completed26-update changed-sampler/optimizer qualification and zero-update
CLI launch/resume/refusal checks; do not repeat them.

Check actual result/failure/runtime and verified source/data/qualification hashes.
A normal deadline may continue ONLY the same endpoint with scripts.train_student_coverage
--output <new training-resume-N> --resume <verified checkpoint> --seconds1500.
Restore exact optimizer/RNG. Failed or signalled actors cannot resume through
normal-deadline handling; no intermediate selection. Engineering weights excluded.
Bind a fresh bounded watcher to each actual owned runtime PID/start ticks.

At COMPLETE endpoint run scripts.review_student_coverage --training <completed>
under bounded3GiB CPU runtime/AIRA. Unchanged gates:8 calm6s>=6/8 and zero invalids;
only then8 mild6s>=6/8,only then8 calm30s>=6/8,zero invalids throughout. All required.
Compare with saved intrinsic baseline, without rerunning it. Save full falls,
build scripts.build_feedback_distillation_preview --student-coverage --output
artifacts/repertoire/student-coverage-fit-20261105/viewer,check its actual clip
count with scripts/check_mocap_preview.mjs in software mode,and inspect success/failure screenshots.
No robust recovery/repertoire claim from short screens. Preserve retained pins
and unopened final tests. Later task-only learning ends teacher/reference losses.

CPU daytime work is authorized: one Torch/BLAS thread,2GiB,1500/1560/1590/1620s
learner/runtime/outer/AIRA, omit --overnight. No CUDA in this method. Separate
GPU daytime work needs verified synchronized5/10ms pacing,<10GB aggregate;
night limits remain in AGENTS.md. Use AIRA and task scratch under/home/mark/tmp.
Record results,costs,artifacts and ownership in progress.md. Continue measured
iteration if the fixed hypothesis fails, respecting later pauses.
'''


if __name__=='__main__':
    alarm.RUN=RUN;alarm.ALLOWED_RUNS=(RUN,);alarm.message=message;alarm.main()
