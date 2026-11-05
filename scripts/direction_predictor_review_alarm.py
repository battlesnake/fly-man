"""Existing same-thread watcher, restricted to the declared foot predictor."""
import contextlib
import io
import json
import sys

from scripts import prefix_review_alarm as alarm

RUN=alarm.ROOT/'artifacts/dynamics/direction-predictor-20261105'


def message(reason,now,training=RUN/'training'):
    return f'''Scheduled direction-predictor review ({now.isoformat()}; {reason}).

Continue authorized Human Fly work in /home/mark/claude/human-fly. Check actual
Tallinn time, later messages, pause/hold markers, latest progress and next-review.
Inspect BOTH owned AIRA scopes and queued requests. No duplicates or sub-agents.
This alarm adds no permission. Read ops/direction-predictor-20261105.md.

This watches ONLY {training.relative_to(alarm.ROOT)}. Fixed 20,000 ensemble
iterations/60,000 member updates, fresh three-model analysis ensemble with 28
current foot position/velocity/clearance fields. This is NOT a motor actor. The additional 2286 examples/22860 native decisions
must have completed with zero invalids; all are fitting-only new directions,
not repeated old proposals. No collection repeats or failed weights.
Same 7269 original/3048 intervention fitting rows,32/32 sampler,all prior gates.
Preparation,48 engineering iterations,exact16-to-32 optimizer/RNG,initial parity
and actual CLI/resume/refusal checks must already have passed. Check reports
and hashes; do not repeat them or any native collection/review physics.

Check actual result/failure/runtime. Never resume rejected/failed models or choose
intermediates. Only verified ordinary deadlines may continue this same endpoint
with exact optimizer/RNG using scripts.train_direction_predictor. At COMPLETE endpoint
run scripts.review_direction_predictor --training <completed segment>, CPU2GiB,
runtime180/outer210/AIRA240. It re-predicts1791 offline and128 saved native outcomes.
Build scripts.plot_direction_predictor_review and inspect saved plots. All accuracy,
paired-effect/ranking and70% confirmation gates remain required. This is opened
development evidence; even a pass needs separately declared unseen action/contact
validation before planning. Preserve both retained motor pins and final tests.

Prior intervention and explicit-foot models are fully reviewed/rejected. The
foot model has40/60 confirmed and2.03mm fitting versus42.99mm held-out heel error.
Its frozen fitting audit and all plots are COMPLETE. Original intervention model: ranking.638,41/60 confirmed,
heel medians3.15–6.68cm. Its plots/contact audit are complete. Latest graph motor
fit remains rejected6/8 calm and3/8 mild. No learned recovery improvement from
these analysis predictors. All later deployed motor commands go through graph.

CPU-only one-thread work is authorized; no CUDA in this method. Heavy daytime GPU
separately needs verified5/10ms synchronized pacing,<10GB aggregate; night limits
remain in AGENTS.md. Use AIRA,bounded jobs and task scratch under/home/mark/tmp.
Record actual outcomes,costs,artifacts and ownership. Continue measured iteration
after failures, respecting later pauses. Automatic launcher now attaches watcher.
'''


if __name__=='__main__':
    alarm.RUN=RUN;alarm.ALLOWED_RUNS=(RUN,);alarm.message=message
    if '--verify-service' in sys.argv:
        sys.argv.remove('--verify-service');sys.argv.append('--dry-run')
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream):alarm.main()
        result=json.loads(stream.getvalue())
        name=sys.argv[sys.argv.index('--alarm-name')+1]
        (RUN/(name+'-service-check.json')).write_text(json.dumps(result,indent=2)+'\n')
    else:alarm.main()
