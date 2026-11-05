"""Bounded same-thread completion review for the fresh intervention-data predictor."""
from scripts import prefix_review_alarm as alarm

RUN=alarm.ROOT/'artifacts/dynamics/intervention-predictor-20261105'


def message(reason,now,training=RUN/'training'):
    return f'''Scheduled intervention predictor review ({now.isoformat()}; {reason}).

Continue authorized Human Fly work in /home/mark/claude/human-fly. This alarm adds
no permission. Check actual Tallinn time, later user messages, pauses/holds,
latest progress and next-review. Inspect BOTH owned AIRA scopes and queued
requests. No duplicates or sub-agents.

Read ops/intervention-predictor-20261105.md. This monitors ONLY
{training.relative_to(alarm.ROOT)}. Fixed20,000 ensemble iterations/60,000 member
updates, three fresh analysis MLPs. This is NOT a motor actor. Every batch has
32 original recorded-motion and32 qualified native-intervention examples, with
equal-mixture fitting-only normalization. Never resume the rejected old predictor
or engineering weights. The762 examples/127 starts/7660 finite-decision collection
is COMPLETE; no falls or invalids, no teacher/actor/optimizer. All validation
seeds24/25/32 excluded from fitting. Do not repeat native collection.

Actual48 engineering iterations must have passed exact16→32 optimizer/RNG,
mixture/normalization,12 trace provenance checks and unchanged native-metric
reproduction. Actual zero-update launch/resume/incomplete-review refusal must
have passed too. Verify reports/source/data hashes, do not repeat completed checks.
Check actual result/failure/runtime. A normal deadline may continue ONLY this
endpoint with scripts.train_intervention_predictor --output <new training-resume-N>
--resume <verified checkpoint> --seconds900 and exact optimizer/RNG restoration.
Failed/signalled models cannot use normal-deadline handling; no intermediates.
Bind any continuation watcher to actual host runtime PID/startticks.

At COMPLETE endpoint run scripts.review_intervention_predictor --training <completed>
under bounded CPU2GiB/runtime180/outer210/AIRA240. Re-predict1791 saved offline
validation windows and128 saved native proposals; do NOT repeat their physics.
All old offline/native accuracy, paired-effect and ranking gates stay unchanged.
Existing validation is opened development evidence, not a new final test. Inspect
both reports and build plots from saved predictions/native records. A pass still
needs a separately declared unseen intervention confirmation/contact predictions;
no policy gradients, full world-model admission or recovery claim here.

The first predictor passed offline6–9mm heel accuracy but FAILED actual command
interventions (~17cm, paired-effect ratio2.29, improvement correlation.063).
All1320 native decisions/replays, plots and visual inspection are COMPLETE.
Preserve this failure; no more training of that endpoint. All earlier controller
fits/native reviews/full-fall galleries are complete; latest balance fit remains
rejected6/8 calm and3/8 mild. Retained pins/unopened final tests stay intact.
Later learned motor commands must still pass through the fly graph.

Daytime CPU work: one Torch/BLAS thread,2GiB,noCUDA,900/960/990/1020s learner/runtime/
outer/AIRA,omit --overnight. Separate daytime GPU needs verified synchronized5/10ms
pauses and<10GB aggregate; night limits remain in AGENTS.md. Use AIRA and task
scratch under/home/mark/tmp. Save actual results/costs/artifacts/ownership and
continue measured research/iteration after failures, respecting later pauses.
'''


if __name__=='__main__':
    alarm.RUN=RUN
    alarm.ALLOWED_RUNS=(RUN,)
    alarm.message=message
    alarm.main()
