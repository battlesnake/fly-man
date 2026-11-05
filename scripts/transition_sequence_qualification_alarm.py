"""Bounded same-thread qualification review, including AIRA queue admission."""
import json
from scripts import coverage_qualification_alarm as alarm


def outcome(args,deadline):
    if alarm.digest(alarm.PAUSE)!=args.pause_sha256:return 'pause-marker-changed'
    if (alarm.PILOT/'pipeline-complete.json').exists():return 'review-already-completed'
    if (alarm.QUAL/'failure.json').exists():return 'qualification-failed'
    for name in ('report.json','launcher-report.json'):
        path=alarm.QUAL/name
        if not path.exists():break
        try:report=json.loads(path.read_text())
        except json.JSONDecodeError:break
        if not report.get('passed'):return 'qualification-failed'
    else:return 'qualification-and-cli-finished'
    if not alarm.process_matches(args.supervisor_pid,args.start_ticks,args.scope):return 'qualification-supervisor-exited'
    if alarm.datetime.now(alarm.ZONE)>=deadline:return 'qualification-review-deadline'
    return None


def message(args,reason):
    return f'''Scheduled transition-weighted predictor qualification review ({alarm.datetime.now(alarm.ZONE).isoformat()}; {reason}).

Continue authorized Human Fly work in /home/mark/claude/human-fly. This alarm adds
no permission. Check actual Tallinn time, latest user messages, pause/hold markers,
latest progress and next-review. Inspect BOTH owned AIRA scopes and queued
requests; no duplicates or sub-agents. Respect any later pause.

This watches ONLY {args.scope}, supervisor {args.supervisor_pid},
start ticks {args.start_ticks}. Console artifacts/runtime/transition-sequence-qualification-20261105-console.log.
Qualification root artifacts/verification/transition-sequence-predictor-20261105.
It runs actual48 engineering iterations then real zero-update CLI/resume/refusal.
Read ops/transition-sequence-predictor-20261105.md. Inspect BOTH report.json and
launcher-report.json, actual console and owned process exit. A queued job or
only the first report is not completion. Preserve any engineering failure;
no engineering weights may initialize production. Do not repeat passed checks.

The broader-state predictor c8741afb is COMPLETE/REJECTED; all1791 offline/128
native predictions and six inspected plots are complete. Heel medians1.58/1.33/
3.34cm; post-pulse p90 8.10cm fails. Ranking.810 and31/40 confirmed pass, but
onset F1.645 fails. Initial-support audit completed792 forward solves with no
integration: numerical checks pass, feature hypothesis fails (.9116 vs overlap
.9237 balanced accuracy). Original and polished plots inspected/preserved.
Do not add support features or repeat those audits, physics, reviews or plots.

The transition-error audit is COMPLETE and supports this single loss trial:
6338/82512 fitting pairs transition (7.68%); native transition-frame state error
35.77% vs4.60% otherwise. Both plots inspected, no new inference/physics.
New fresh method: same expanded7269 original/4584 intervention data, three causal
GRUs, physical MSE,32/32 sampler, seeds, optimizer and fixed20000 ensemble/60000
member updates. Only auxiliary BCE weighting changes: valid loading/unloading
frames4, others1, normalize by valid weight sum; global auxiliary weight.1.
Both adjacent labels required; first-frame event censored, weight1. Missing
labels never become unloaded or transitions. Same thresholds and all old gates.
No new actor update, features, collection, model control or recovery claim.

After BOTH qualification reports pass and source/data/audit/pin hashes verify,
run scripts.start_transition_sequence_predictor --engineering-check outside a
parent runtime lock. It launches its own bounded AIRA job and actual-runtime
watcher check. Inspect real service success and zero-update runtime completion.
Then launch fresh scripts.start_transition_sequence_predictor (no rejected or
engineering checkpoint) and verify its actual runtime PID/startticks and watcher.
No production was launched when this alarm was armed; inspect latest status.
The automatic launcher refuses duplicate scopes, has600s admission bound and
attaches the actual-runtime watcher. Failed/signalled models cannot resume.
Only a verified normal deadline may continue the SAME fixed endpoint with exact
optimizer/RNG and --segment training-resume-N --resume <verified checkpoint>.

At COMPLETE endpoint use scripts.review_transition_sequence_predictor --training
<completed>, CPU2GiB/runtime240/outer270/AIRA300. Re-predict the saved1791 offline/
128 native outcomes; do not repeat physics. Build scripts.plot_transition_sequence_predictor_review
and inspect all six plots. All200ms heel/velocity/baseline/effect/ranking/70%
confirmation gates plus loaded/unloaded F1>=.9 in every stratum and onset F1>=.9,
>=10 observed events,40ms matching/censoring remain mandatory. Threshold.5 stays.
A pass still requires separate unseen action/contact validation before planning.
Keep both retained motor pins and unopened final tests unchanged. All later
learned deployed muscle commands pass through the fly graph.

Current qualification CPU2GiB/330s outer/360s AIRA after admission; no CUDA.
Production one Torch/BLAS thread,900/960/990/1020s learner/runtime/outer/AIRA.
Use AIRA and task scratch under/home/mark/tmp. No unrelated job stopping, GPU
or sub-agent is needed. Separate daytime heavyGPU requires verified synchronized
5/10ms pauses and<10GB aggregate; night00:30–08:30 cap8GB,08:15 stop launches,
08:25 stop jobs,08:30 report. Record measured results,costs,artifacts and ownership.
Continue measured research/iteration on failure, respecting later pauses.
'''


if __name__=='__main__':
    alarm.QUAL=alarm.ROOT/'artifacts/verification/transition-sequence-predictor-20261105'
    alarm.PILOT=alarm.ROOT/'artifacts/dynamics/transition-sequence-predictor-20261105'
    alarm.SCOPES=('human-fly-transition-sequence-qualification-20261105',)
    alarm.outcome=outcome;alarm.message=message
    alarm.main()
