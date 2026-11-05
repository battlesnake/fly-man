"""One bounded same-thread review of the explicit physical-balance fit."""
from scripts import prefix_review_alarm as alarm

RUN = alarm.ROOT/'artifacts/repertoire/free-balance-fit-20261105'


def message(reason, now, training=RUN/'training'):
    return f'''Scheduled explicit-balance fit review ({now.isoformat()}; {reason}).

Continue Human Fly under the user's continuing-work/reboot-resume authorization.
This alarm grants no permission. Check actual Tallinn time, latest user messages,
ops/work-paused.md, ops/gpu-hold.md, latest progress and next-review. Inspect BOTH
owned AIRA scopes and queued requests; no duplicates or sub-agents.

Read ops/free-balance-fit-20261105.md. This monitors ONLY
{training.relative_to(alarm.ROOT)}. Fixed endpoint 16384 supervised updates from
fresh7d09-derived initialization, never rejected or engineering weights. First
2048 original128, then original64/noisy32/qualified calm-student32. Data, optimizer
and dose match the rejected student-state fit. New2320-input actor adds16 current
balance features, with zero initial columns and split sensory matrix products.
All muscles through signed fixed graph; encoder/decoder/neuron gains/biases learn.
No actor teacher clock, phase, reference or applied-load signal. These features
are derived from existing physical state, not new privileged information.

The16000-row archive and actual80-decision/48-update interface qualification
passed: exact initial/native parity,12 online/archive checks, exact original and
mixed optimizer/RNG continuation, graph-only transmission and reload/refusals.
Actual zero-update launch/resume/incomplete-review refusal must have passed;
check reports/source hashes. Do not repeat completed checks. Engineering weights
excluded. The previous student-state endpoint remains rejected6/8 calm,3/8 mild.
Its60-run review,16-run mechanics, failed post-pulse data audit/gallery and8
matched calm controls are complete. Failed post-pulse data is NOT admitted.

Check actual result/failure/runtime. Normal deadlines may continue ONLY this
endpoint with scripts.train_free_balance_fit --output <new training-resume-N>
--resume <verified checkpoint> --seconds1500, exact optimizer/RNG restoration.
Failed/signalled actors cannot use normal-deadline handling. No intermediate
selection. Bind any new watcher to its actual owned host PID/startticks.

At COMPLETE endpoint run scripts.review_free_balance_fit --training <completed>
under bounded3GiB CPU runtime/AIRA. This routes the new observation/split encoder;
the old reviewer is wrong for this actor. Gates remain calm6s>=6/8, conditional
mild6s>=6/8, conditional calm30s>=6/8, zero invalids throughout. All required.
Compare saved student-state results without rerunning baseline physics. Save
full falls, build scripts.build_free_balance_preview --output
artifacts/repertoire/free-balance-fit-20261105/viewer and check its actual clip
count with scripts/check_mocap_preview.mjs using software rendering and loopback
HTTP. Inspect success/failure images; retain browser-startup failures if any.
Short admission is not robust recovery or a learned repertoire. Preserve both
retained pins and unopened final tests. Later task-only learning ends teacher losses.

CPU daytime work is authorized: one Torch/BLAS thread,2GiB,1500/1560/1590/1620s
learner/runtime/outer/AIRA, omit --overnight. NoCUDA in this method. Separate
daytime heavyGPU needs verified synchronized5/10ms pauses and<10GB aggregate;
night limits remain in AGENTS.md. Use AIRA and task scratch under/home/mark/tmp.
Record measured results,costs,artifacts and ownership. Continue research and
iteration on measured failures, respecting any later pause.
'''


if __name__ == '__main__':
    alarm.RUN = RUN
    alarm.ALLOWED_RUNS = (RUN,)
    alarm.message = message
    alarm.main()
