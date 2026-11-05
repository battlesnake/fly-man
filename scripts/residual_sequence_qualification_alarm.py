"""Bounded same-thread qualification review, including AIRA admission."""
from scripts import coverage_qualification_alarm as alarm
from scripts.transition_sequence_qualification_alarm import outcome


def message(args, reason):
    return f'''Scheduled velocity-residual predictor qualification review ({alarm.datetime.now(alarm.ZONE).isoformat()}; {reason}).

Continue authorized Human Fly work in /home/mark/claude/human-fly. This alarm adds
no permission. Check actual Tallinn time, later messages, pause/hold markers,
latest progress and next-review. Inspect BOTH owned AIRA scopes and queued
requests. No duplicate continuations or sub-agents.

This watches ONLY {args.scope}, supervisor {args.supervisor_pid},
start ticks {args.start_ticks}. Console artifacts/runtime/residual-sequence-qualification-20261106-console.log.
Read ops/residual-sequence-predictor-20261106.md. Qualification root is
artifacts/verification/residual-sequence-predictor-20261106. Check BOTH report.json
and launcher-report.json, console and actual owned process exit. A queued job or
only the first report is not completion. Preserve any engineering failures;
no engineering weights may initialize production. Do not repeat passed stages.

The fitting-only velocity audit is COMPLETE/SUPPORTED and its plot inspected:
pooled target variance ratio .5255, original/intervention .4684/.5956; at200ms
the ratio is .8711. It used11853 fitting rows, zero validation/inference/physics.
Do not repeat the audit. Some lateral/vertical components worsen; this is a
target hypothesis, not proof of learned forecasting or improved recovery.

The new fresh method adds h*current WORLD heel velocity to learned residual
outputs. Physical target arrays, input/output scales and MSE weights are exactly
the prior method. Reconstruction at the API returns the original normalized
physical prediction. Root outputs and load logits stay unchanged initially;
heel predictions deliberately change. All fresh trainable draws match prior
initialization. Fixed buffers must refuse changed reconstruction on restore.
Same7269 original/4584 intervention rows, three causal GRUs,32/32 sampler,
transition-weighted load BCE, Adam, seeds and20000 ensemble/60000 member updates.
No new physics, actor update, future-information shortcut or model control.

The qualification runs raw-unit/zero-head reconstruction, original loss/gradient,
causal-prefix and data/norm parity,48 actual engineering iterations with exact
16-to32 optimizer/RNG continuation, and actual zero-update CLI/resume/refusal.
Once BOTH reports pass and sealed hashes/pins verify, run
scripts.start_residual_sequence_predictor --engineering-check outside any parent
runtime lock. It launches its own bounded AIRA/runtime and watcher verification.
Require actual watcher service success AND normal zero-update worker exit.
Then launch fresh scripts.start_residual_sequence_predictor with outer1920s;
1800s admission bound, automatic exact-runtime watcher. Verify actual admission,
PID/startticks, memory cap and service. No production was launched when armed;
check latest progress before acting. No rejected/intermediate/engineering model.

Normal deadlines may continue only the SAME fixed endpoint via the same launcher
--segment training-resume-N --resume <verified checkpoint>, exact optimizer/RNG.
Failed/signalled models cannot resume. At COMPLETE endpoint use
scripts.review_residual_sequence_predictor --training <completed>, CPU2GiB,
runtime240/outer270/AIRA300, then scripts.plot_residual_sequence_predictor_review.
Re-predict saved1791 offline/128 native outcomes without repeating physics;
inspect all six plots. All old200ms accuracy, effect, ranking,70% confirmation,
load-state F1 .9 and load-onset F1 .9/40ms/censoring gates remain mandatory.
Shorter horizons do not replace them. Even a pass requires separate unseen
action/contact confirmation before planning. Preserve motor pins and finals.

Transition-weighted a07392ec is COMPLETE/REJECTED; all reviews/six plots done:
post-pulse heel3.26cm median/7.89cm p90, onset F1 .717. All earlier collection,
support/transition audits and qualifications are complete. Never resume rejected
models or repeat completed stages. Latest graph motor fit remains rejected
6/8calm,3/8mild. All later deployed learned muscle commands pass through graph.

Current qualification CPU2GiB/330s outer/360s AIRA after admission, one thread,
noCUDA. Production900/960/990/1020s learner/runtime/outer/AIRA. Use AIRA and
task scratch under/home/mark/tmp. Night08:15 stop launches,08:25 jobs,08:30 report;
GPU cap8GB overnight, separate daytime verified5/10ms pacing and<10GB. Respect
later pauses, save actual outcomes/costs/artifacts/ownership and continue measured
research/iteration. No unrelated jobs or queue priority changes.
'''


if __name__ == '__main__':
    alarm.QUAL = alarm.ROOT / 'artifacts/verification/residual-sequence-predictor-20261106'
    alarm.PILOT = alarm.ROOT / 'artifacts/dynamics/residual-sequence-predictor-20261106'
    alarm.SCOPES = ('human-fly-residual-sequence-qualification-20261106',)
    alarm.outcome = outcome
    alarm.message = message
    alarm.main()
