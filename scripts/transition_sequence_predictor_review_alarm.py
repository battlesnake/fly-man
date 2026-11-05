"""Existing same-thread watcher, restricted to the declared foot predictor."""
import contextlib
import io
import json
import sys

from scripts import prefix_review_alarm as alarm

RUN=alarm.ROOT/'artifacts/dynamics/transition-sequence-predictor-20261105'


def message(reason,now,training=RUN/'training'):
    return f'''Scheduled transition-weighted sequence review ({now.isoformat()}; {reason}).

Continue authorized Human Fly work in /home/mark/claude/human-fly. This adds no
permission. Check actual Tallinn time, later messages, pause/hold markers, latest
progress and next-review. Inspect BOTH owned AIRA scopes and queued requests.
No duplicates or sub-agents. Read ops/transition-sequence-predictor-20261105.md.

This watches ONLY {training.relative_to(alarm.ROOT)}. Fixed20000 ensemble/60000
member updates, fresh three-model causal GRU predictor. Current899 physical/foot
fields initialize128 latent units; each20ms consumes147 command/force fields and
predicts cumulative heel/root-velocity change. All10 saved horizons supervise it.
Same zero-initialized2-output load head uses .1 transition-weighted BCE on4584
intervention traces: weight4 on valid loading/unloading changes, otherwise1,
normalized by valid weight sum; first frame censored. Original7269 missing-load rows stay masked,never unloaded
labels. Predicts threshold load at18..198ms versus physical states20..200ms.
No graph actor update, model control, teacher phase or future-action leakage.
Same7269 original plus4584 intervention windows. New256-start/1536-window collection
and all15360 finite native decisions are COMPLETE; no repeated collection.
All old200ms acceptance gates remain mandatory. Short-horizon metrics do not
replace them. This tests load-bearing classification,not geometric touchdown
or full-state forecasts. No planning admission is claimed.

Target preparation and actual48-iteration causal/data/optimizer qualification,
exact16→32 restore, CLI/resume/refusal and watcher routing must have passed.
Check sealed reports/source/data hashes, do not repeat completed stages. Check
actual result/failure/runtime; never assume a segment reaches the full endpoint.
Only a verified normal deadline may continue this SAME endpoint with exact
optimizer/RNG. Use scripts.start_transition_sequence_predictor --segment training-resume-N
--resume <verified ordinary-deadline checkpoint> to attach its actual watcher.
Failed/signalled/rejected models or engineering weights cannot initialize it.
No intermediate selection. Check scopes first; no duplicate continuation.

At COMPLETE endpoint run scripts.review_transition_sequence_predictor --training <completed>
under CPU2GiB/runtime240/outer270/AIRA300. It reads1791 offline and128 saved native
outcomes; do not repeat physics. Then scripts.plot_transition_sequence_predictor_review and
inspect all endpoint/horizon/load plots. Also require loaded/unloaded F1>=.9
in every stratum and pooled onset F1>=.9 with>=10 observed events,40ms matching,
explicit censoring. These are load-bearing onsets,not touchdown.
Gates include2cm median/6cm p90 heel error,
velocity/effect/ranking and70% confirmed improvements. Opened development only;
a pass still needs separate unseen action/contact validation before planning.
Preserve retained motor pins and unopened controller final tests. All later
learned deployed commands must pass through the fly graph.

Previous broader-state fit is COMPLETE/REJECTED: heel medians1.58/1.33/3.34cm,
ranking.810,31/40 confirmed77.5%,onset F1.645. All review/plots complete.
Initial-support audit passed numerics but failed its feature hypothesis; do not
add those features or repeat it. The transition-error audit motivated this one
loss change; reuse completed findings. No new collection, model-control or motor
update. Latest graph motor fit remains rejected6/8calm,3/8mild. All original
acceptance gates remain mandatory. No failed/rejected weights may seed this fit.

CPU-only,one thread,2GiB,900/960/990/1020s learner/runtime/outer/AIRA per segment.
No CUDA. Separate daytime heavyGPU needs verified synchronized5/10ms pauses and
<10GB aggregate; night limits remain in AGENTS.md. Use bounded AIRA and task
scratch under/home/mark/tmp. Respect later pauses, save measured outcomes/costs/
artifacts/ownership and continue measured research/iteration after failures.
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
