"""Bounded same-thread review of the scheduling-only zero-update retry."""
import json
from pathlib import Path
from scripts import coverage_qualification_alarm as alarm


def outcome(args,deadline):
    if alarm.digest(alarm.PAUSE)!=args.pause_sha256:return 'pause-marker-changed'
    if (alarm.PILOT/'pipeline-complete.json').exists():return 'review-already-completed'
    path=alarm.PILOT/'training-watch-check-admission-launch.json'
    if path.exists():
        try:r=json.loads(path.read_text())
        except json.JSONDecodeError:r=None
        if r is not None:
            if r.get('error'):return 'watcher-check-failed'
            if r.get('watcher_verified'):
                runtime=alarm.ROOT/r['runtime_record']
                try:last=json.loads(runtime.read_text().splitlines()[-1])
                except (IndexError,json.JSONDecodeError):last={}
                if last.get('event')=='finish':return 'watcher-check-finished'
    if not alarm.process_matches(args.supervisor_pid,args.start_ticks,args.scope):return 'owned-check-supervisor-exited'
    if alarm.datetime.now(alarm.ZONE)>=deadline:return 'watcher-check-review-deadline'
    return None


def message(args,reason):
    return f'''Scheduled transition predictor launch-check review ({alarm.datetime.now(alarm.ZONE).isoformat()}; {reason}).

Continue authorized Human Fly work in /home/mark/claude/human-fly. This alarm adds
no permission. Check actual Tallinn time, latest messages, pause/hold markers,
latest progress and next-review. Inspect BOTH owned AIRA scopes and queued
requests. No duplicate continuation or sub-agents. Respect later pauses.

This watches ONLY the scheduling retry {args.scope}, AIRA supervisor
{args.supervisor_pid}/startticks{args.start_ticks}. CPU2GiB, noCUDA, zero learning.
Read ops/transition-admission-20261105.md and ops/transition-sequence-predictor-20261105.md.
Console artifacts/runtime/transition-sequence-admission-check-launcher-20261105-console.log;
worker transition-sequence-predictor-watch-check-admission-20261105-console.log.
Root artifacts/dynamics/transition-sequence-predictor-20261105. Inspect actual
training-watch-check-admission-launch.json, watcher service success, worker
result.json and normal runtime exit. Queued/admitted is not completed. Do not
repeat completed tests or launch production before this real check succeeds.

The previous600s admission expired BEFORE any runtime, segment or learner. It is
preserved in training-watch-check-launch.json and watch-check-admission-failure.json.
It is NOT a failed actor. The new launcher differs only in queue bound1800s and
engineering segment/scope names; execution limits are unchanged. Exact source
transform, old/new hashes,67 unchanged qualified sources and pins are verified in
admission-launcher-verification.json. No failed/engineering weights are reused.
Actual48-iteration qualification and zero-update CLI resume/refusal are COMPLETE,
passed, and must NOT repeat. Qualification SHA0c3b67f8a43c5538af19bab2cdc5bb8cec9d80dae0f52411fea7138f6144f789.
Combined check40.746s,peak1342452KiB. Old qualification watcher already delivered.

After successful new watcher check and normal worker exit, verify all sealed
hashes/pins and operational source receipt, then launch FRESH using
scripts.start_transition_sequence_predictor_admission (no --engineering-check).
Use outer timeout1920s; the helper launches its own AIRA job and automatically
binds the production watcher to the actual runtime PID/startticks. Verify actual
admission, memory cap and service. No production was launched when armed; read
latest status before action. Do not accidentally call the original600s launcher:
its old watcher-check receipt records failure. For any future ordinary-deadline
continuation use the SAME new launcher with --segment training-resume-N --resume
<verified checkpoint>. All learning-source and endpoint rules are unchanged.
If still queued/failed, inspect actual ownership; never duplicate or steal memory.

Fixed fresh fit20000 ensemble/60000 member updates; same7269 original/4584
intervention windows, three causal GRUs,899 physical/foot inputs,147 commands/
forces per20ms,128 latent units and10 horizons. Only auxiliary BCE weighting
changes: valid loading/unloading transitions4, other labels1, normalized by valid
weight sum; global auxiliary weight.1. Missing labels stay masked, first-frame
event censored. No actor, data collection, teacher clock, model control or new
recovery claim. Failed/rejected/engineering weights cannot initialize production.
No intermediate selection; normal deadlines only with exact optimizer/RNG.

At COMPLETE endpoint run scripts.review_transition_sequence_predictor --training
<completed>, CPU2GiB/runtime240/outer270/AIRA300. Re-predict saved1791 offline/128
native outcomes; no new physics. Build scripts.plot_transition_sequence_predictor_review,
inspect all six plots. All old200ms accuracy/effect/ranking/70% confirmation and
load-state/onset gates remain required. Threshold.5 unchanged. A pass still needs
separate unseen action/contact validation before planning. Preserve motor pins
and unopened final tests. All later deployed learned commands go through graph.

Broader-state predictor c8741afb COMPLETE/REJECTED, six plots inspected: heel
medians1.58/1.33/3.34cm, onset F1.645. Initial-support audit COMPLETE, feature
hypothesis failed. Transition-error audit COMPLETE, supports this loss trial:
7.68% fitting pairs transition,35.77% native transition error vs4.60% otherwise.
All old collections/reviews/frozen audits complete; do not repeat or resume them.
Latest motor fit remains rejected6/8calm,3/8mild. No motor promotion.

CPU one thread,2GiB; zero check90/120/150s runtime/outer/AIRA; production900/960/
990/1020s learner/runtime/outer/AIRA; queue admission1800s/launcher1920s. This is
scheduling only, not increased GPU or model budget. Use AIRA, task scratch under
/home/mark/tmp. Separate daytime GPU requires verified5/10ms pacing,<10GB;
night00:30–08:30 cap8GB,08:15 stop launches,08:25 stop jobs,08:30 report. Save
actual results,costs,artifacts and ownership; continue measured iteration.
'''


if __name__=='__main__':
    alarm.PILOT=alarm.ROOT/'artifacts/dynamics/transition-sequence-predictor-20261105'
    alarm.SCOPES=('human-fly-transition-sequence-predictor-watch-check-admission-20261105',)
    alarm.outcome=outcome;alarm.message=message
    alarm.main()
