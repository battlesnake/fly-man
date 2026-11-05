"""Runtime-bound completion review of the declared intrinsic-graph fit."""
from scripts import prefix_review_alarm as alarm

RUN=alarm.ROOT/'artifacts/repertoire/intrinsic-graph-fit-20261105'


def message(reason,now,training=RUN/'training'):
    return f'''Scheduled intrinsic-graph fit review ({now.isoformat()}; {reason}).

Continue authorized Human Fly work in /home/mark/claude/human-fly. This alarm
adds no permission. Check actual Tallinn time, latest messages, ops/work-paused.md,
ops/gpu-hold.md, latest progress and ops/next-review-request.md. Inspect BOTH
AIRA scopes and queued requests. Do not duplicate an active continuation. No agents.

Read ops/intrinsic-graph-fit-20261105.md. This watcher monitors ONLY
{training.relative_to(alarm.ROOT)}. Fixed endpoint16384 supervised updates from
fresh7d09; first2048 original teacher rows, then64 original/64 noisy-state rows.
It trains encoder/decoder plus existing neuron raw_gain/bias. Signed wiring stays
fixed, all muscle commands pass through the graph, no actor teacher clock/phase.
Data, optimizer, dose and physical gates match the completed frozen-graph fit.
No failed actor or engineering checkpoint may initialize/resume production.

Check actual result/failure/runtime before assuming completion. Normal deadlines
may continue ONLY this endpoint with exact optimizer/RNG and verified source/data/
checkpoint hashes, using scripts.train_intrinsic_graph_fit --output <new segment>
--resume <verified checkpoint> --seconds1500. CPU .venv/bin/python, one thread,
2GiB, --overnight, learner/runtime/outer/AIRA1500/1560/1590/1620s. No CUDA.
Qualification48 engineering updates and zero-update CLI checks must already pass;
do not repeat completed tests. Bind any next watcher to the actual host runtime.

At complete16384 run scripts.review_intrinsic_graph_fit --training <segment>
under bounded3GiB CPU AIRA/runtime. Same8 calm6s >=6/8 and zero invalids; only
then8 mild pulses6s >=6/8; only then8 calm30s >=6/8; zero invalids throughout.
All required. Compare cases with saved frozen-graph review; no baseline rerun.
Build scripts.build_feedback_distillation_preview --intrinsic --output <root>/viewer,
check actual count in scripts/check_mocap_preview.mjs using software rendering,
and inspect successful walks/full falls. No promotion/robust recovery claim from
the short screen. Preserve retained pins and unopened final tests.

The prior CPU coverage endpoint is fully reviewed/rejected4/8 calm; its36-run
gallery, frozen error audit and visual end-frame checks are COMPLETE. Both old
4096 fits rejected0/8. Noisy teacher data and CUDA failures are preserved; do
not repeat them or resume failed weights. Continue measured iteration if needed,
not another undeclared dose/noise sweep. Stop experiments08:15,jobs08:25,
report08:30 Tallinn. Record measured results, costs, ownership and next steps.
'''


if __name__=='__main__':
    alarm.RUN=RUN
    alarm.ALLOWED_RUNS=(RUN,)
    alarm.message=message
    alarm.main()
