"""Bounded existing-conversation review for the declared coverage fit."""
from scripts import prefix_review_alarm as alarm

RUN=alarm.ROOT/'artifacts/repertoire/noise-coverage-fit-20261105'


def message(reason,now,training=RUN/'training'):
    return f'''Scheduled physical-coverage fit review ({now.isoformat()}; {reason}).

Continue authorized Human Fly work in /home/mark/claude/human-fly. This alarm adds
no permission. Check actual Tallinn time, latest user messages, ops/work-paused.md,
ops/gpu-hold.md, docs/progress.md and ops/next-review-request.md. Inspect BOTH AIRA
scopes and queued requests; do not duplicate active continuations. No sub-agents.

Read ops/noise-coverage-fit-20261105.md. This watcher monitors ONLY
{training.relative_to(alarm.ROOT)}. Fixed endpoint:16384 supervised updates from
fresh7d09 initialization, first2048 original teacher rows, then64 original/64
qualified noisy-state continuation rows. All commands go through the fixed graph;
actor has physical state/commands and no teacher clock/phase/reference. Both
previous4096 endpoints are rejected and cannot initialize it. Engineering actors
are excluded. No intermediate selection or resume of failed actors.

Check actual result/failure and runtime record. An ordinary deadline may continue
ONLY the same16384 endpoint with exact optimizer/RNG restoration and verified
checkpoint/source/qualification hashes. Use scripts.train_coverage_fit with
--output <new training segment> --resume <verified normal-deadline checkpoint>
--seconds1200. Night-only CUDA, runtime --gpu,3GiB host/VRAM reservation,
use /home/mark/tmp/human-fly/venv-cuda/bin/python for the learner child (repository
.venv is CPU-only and is used for native reviews),
1200/1260/1290/1320s learner/runtime/outer/AIRA bounds. Bind any next watcher to
the actual runtime. Never infer success from label error or a segment result.

At complete16384 use scripts.review_coverage_fit --training <completed segment>
under bounded3GiB CPU AIRA/runtime. Fixed gates:8 six-second calm,>=6/8 and zero
invalid; conditional8 mild pulses,>=6/8 and zero invalid; only then8 thirty-second
calm,>=6/8 and zero invalid. All must pass for this method's admission. Preserve
full falls and retained pins/unopened final tests. No strong-recovery/repertoire
claim from these walking screens. Build scripts.build_feedback_distillation_preview
--coverage --output artifacts/repertoire/noise-coverage-fit-20261105/viewer and
check scripts/check_mocap_preview.mjs <viewer> <actual clip count> physical with
software rendering. Inspect selected screenshots, including falls.

The noisy teacher data control is COMPLETE:8/8 sources,64/64 pure continuations,
6400 finite decisions,4800 admitted rows. Its ten-run software viewer and saved
state-deviation audit are complete. Teacher robustness is not a learned graph
skill. The weighted0/8 review, frozen fitting audit and28-run gallery are also
complete; do not repeat those jobs. Both original pins stay unchanged.

GPU hold expired01:00 unless superseded. Overnight aggregate project cap8GB,
stop threshold7GB and verified allocator/runtime watchdog required. Stop new
experiments08:15,jobs08:25,report08:30. This new entrypoint is night-only; do not
run unpaced during daytime. Daytime permission otherwise requires verified5ms
work/10ms synchronized pauses and<10GB. Heavy commands need AIRA and bounded
timeouts; scratch under/home/mark/tmp. Continue measured iteration if this fails;
record outcomes,costs,artifacts,ownership and next steps honestly in progress.md.
'''


if __name__=='__main__':
    alarm.RUN=RUN
    alarm.ALLOWED_RUNS=(RUN,)
    alarm.message=message
    alarm.main()
