"""One bounded same-thread completion review for the analysis-only predictor."""
from scripts import prefix_review_alarm as alarm

RUN=alarm.ROOT/'artifacts/dynamics/short-predictor-20261105'


def message(reason,now,training=RUN/'training'):
    return f'''Scheduled short-dynamics predictor review ({now.isoformat()}; {reason}).

Continue Human Fly under the user's continuing-work/reboot-resume authorization.
This alarm grants no permission. Check actual Tallinn time, later user messages,
ops/work-paused.md, ops/gpu-hold.md, latest progress and next-review. Inspect BOTH
owned AIRA scopes and queued requests. No duplicates or sub-agents.

Read ops/short-dynamics-predictor-20261105.md. This monitors ONLY
{training.relative_to(alarm.ROOT)}. Fixed endpoint20,000 ensemble iterations,
60,000 member updates, three fresh MLPs. This is an analysis-only dynamics model,
NOT a motor actor. Forty training episodes/9952 transitions, with seeds24/25/32
held out across all sources. Actor development/final starts stay excluded.
Actual48-iteration optimizer/RNG continuation qualification and zero-update
launch/resume/incomplete-review refusal must have passed. Reuse completed checks;
do not repeat the transition audit, graph fits, native reviews or galleries.

Check actual result/failure/runtime and sealed source/data hashes. Normal deadlines
may continue ONLY this endpoint using scripts.train_short_predictor --output
<new training-resume-N> --resume <verified checkpoint> --seconds900 with exact
optimizer/RNG. Failed/signalled models cannot use deadline handling; no intermediate
selection or engineering weights. Bind any watcher to actual host PID/startticks.

At COMPLETE endpoint run scripts.review_short_predictor --training <completed>
under bounded CPU runtime/AIRA,2GiB/180 runtime/210 outer/240 AIRA. Report all
declared held-out200ms median/p90 heel/velocity and baseline-improvement gates,
per-seed results, tails, ensemble spread and artificial zero-command sensitivity.
Archive label post-pulse means at/after pulse onset, including active force.
Future commands were recorded from feedback controllers; offline accuracy can
benefit from their correlations. No native candidate-action/contact validation
exists yet: a pass permits only a separately declared native proposal test, not
planning, policy gradients, full world-model admission or recovery claims.
All learned deployed motor commands must still pass through the fly graph.

The explicit-balance16,384-update controller is COMPLETE/REJECTED6/8 calm and
3/8 mild. Its32-run gallery and full-fall inspection are complete; two software
browser startup failures remain preserved. Earlier student fit/takeover audits
are complete; failed teacher labels remain excluded from imitation. Both retained
checkpoint pins and unopened final tests stay unchanged.

Daytime CPU authorization: one Torch/BLAS thread,2GiB,noCUDA; learner/runtime/
outer/AIRA900/960/990/1020s, omit --overnight. Separate daytime GPU needs verified
synchronized5/10ms pacing and<10GB aggregate; night limits remain in AGENTS.md.
Use bounded AIRA jobs and scratch under/home/mark/tmp. Record actual outcomes,
costs, artifacts, ownership and next steps. Continue measured iteration on failure.
'''


if __name__=='__main__':
    alarm.RUN=RUN
    alarm.ALLOWED_RUNS=(RUN,)
    alarm.message=message
    alarm.main()
