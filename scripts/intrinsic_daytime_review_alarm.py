"""Completion review for the user-authorized daytime CPU continuation."""
from scripts import prefix_review_alarm as alarm

RUN=alarm.ROOT/'artifacts/repertoire/intrinsic-graph-fit-20261105'


def message(reason,now,training=RUN/'training-recovered-1'):
    return f'''Scheduled intrinsic-fit daytime review ({now.isoformat()}; {reason}).

Continue Human Fly work in /home/mark/claude/human-fly under the user's explicit
5November reboot/resume request. Check actual Tallinn time, latest messages,
ops/work-paused.md, ops/gpu-hold.md, latest progress and ops/next-review-request.md.
Inspect BOTH AIRA scopes and queued requests; no duplicates or sub-agents.

Read ops/intrinsic-interruption-recovery-20261105.md and the original method
ops/intrinsic-graph-fit-20261105.md. This watcher monitors ONLY
{training.relative_to(alarm.ROOT)}. The overnight scope ended by supervisor SIGTERM
at7168 logged updates, not a normal deadline, hours before the reboot. Original
bytes remain intact. The latest atomic7168 checkpoint was explicitly audited
for finite state, provenance, optimizer counts and exact restore. Six discarded
engineering updates and actual zero-update CLI resume/refusal must have passed;
check latest progress and reports, do not repeat completed qualification.

The SAME fixed16384 supervised endpoint continues on CPU: encoder/decoder plus
neuron gains/biases, signed wiring fixed; first2048 original rows then64original/
64noisy-state rows. All muscles through graph; actor has no teacher phase/clock.
No new method, data, endpoint, failed actor or intermediate selection. Check
actual result/failure/runtime. A normal deadline may continue only this endpoint
with scripts.continue_intrinsic_fit --output <new training-recovered-N> --resume
<verified normal-deadline checkpoint> --seconds1500, exact optimizer/RNG. Failed
actors cannot resume. No artificial deadline result may be created for the old
interrupted segment. Recovery receipt and original hashes must remain intact.

At COMPLETE endpoint use scripts.review_intrinsic_continuation --training
<actual completed segment> under bounded3GiB CPU runtime/AIRA. The old reviewer
entrypoint has the wrong runtime validator for this continuation. Physical gates
remain8 calm6s>=6/8 and zero invalids, conditional8 mild6s>=6/8, conditional8
calm30s>=6/8, zero invalids throughout. All required. Preserve full falls, pins
and unopened final tests. Build --intrinsic with scripts.build_feedback_distillation_preview;
check actual clip count using scripts/check_mocap_preview.mjs in software mode
and inspect successful walks/falls. No robust recovery/repertoire claim from
short admission. Previous4/8 coverage review and36-run viewer are COMPLETE.

This is separately authorized DAYTIME CPU work, not extension of the overnight
batch. One Torch/BLAS thread,2GiB,1500/1560/1590/1620s learner/runtime/outer/AIRA;
omit --overnight. No CUDA for this learner. Any separate heavy daytime GPU needs
verified synchronized5ms work/10ms pauses,<10GB aggregate and monitoring; the
failed CUDA fitting path remains excluded. Use task scratch under/home/mark/tmp,
bound all work, respect later pauses. Bind any next watcher to actual host PID/
start ticks. Save measured results,costs,artifacts and next steps in progress.md.
'''


if __name__=='__main__':
    alarm.RUN=RUN
    alarm.ALLOWED_RUNS=(RUN,)
    alarm.message=message
    alarm.main()
