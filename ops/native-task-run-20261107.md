# First fresh native task-learning endpoint — CPU

Declare one task-learning baseline after completed recorder, distribution, SAC,
bounded replay and integrated CPU checks. This is a new online task learner, not
another teacher fit or predictor. No old, failed or engineering actor/replay can
initialize it. Main muscle commands, including stochastic warmup, pass through
the fly graph. Teacher-derived fitting reset states are disclosed; no teacher
action/reference/pose/style targets are queried after reset.

Fixed endpoint:100,000 newly executed learning transitions; first512 are graph
stochastic warmup, then one SAC update per transition (99,488 total updates),
batch16. No intermediate selection or extension of a rejected endpoint. Absolute
physical cost limit500,000 decisions including every full-fall tail. Exhausting
this physical limit is failure, not an ordinary deadline. Capacity50,000 replay
rows, 950,700,000 array bytes plus process/checkpoint overhead. Never seed from
the128-row engineering probe or the closed demonstration bank.

Reuse qualified dense compiled graph math on CPU, original physical normalization,
138 groups/700 muscles and2304 current physical/command inputs. Actor71107101,
critics71107102, independent behavior71107103/replay71107104/reset71107105 RNGs.
Conventional twin256/256 critics and targets, Adam3e-4, gamma.999, target tau.005,
initial alpha.001, target entropy-138. Physical reward unchanged from task_objective:
COM commanded velocity, upright/height, fall penalty, small effort/net-angular-
momentum-envelope cost; no individual limb-motion penalty or teacher resemblance.
This is an initial hypothesis, not a proven exploration or reward recipe.

Deterministic episode schedule: each six-episode block crosses desired forward
speeds0/.5/1m/s with calm/mild pulse. Fitting sources10..39 only, source indices
50..300. Mild20N pulse has a randomized horizontal direction, thorax/upper-arm
body, onset .20 through .60 seconds, duration .10s.
Actor receives current command, never phase or future pulse. Episode recording
limit30s is external truncation and bootstraps from actual next input. Physical
falls terminate and remove bootstrap. Preserve75 held-last-graph-action tail
decisions per fall, excluded from replay; invalid physics ends the run with all
partial evidence. Command balance over episodes is not balance over time/rows.

CPU is deliberate: measured batch16 updates averaged183.54ms in the small
integrated probe. At UDR1,100k transitions suggest several hours, with shared-host
variation and tails/checkpoint overhead explicitly unmeasured at scale. Do not
increase the endpoint to consume spare time. GPU production pacing remains open;
this CPU baseline neither reinterprets the failed cold wall-time check nor
qualifies a GPU path. Use one Torch/BLAS thread,6GiB host, CUDA hidden, no GPU lock.

Each segment has <=900learner/960worker/990AIRA seconds,30min total service bound
including queue, clamped to08:25 with45s admission margin. Stop launches08:15.
Checkpoint at each ordinary segment deadline (<=15min), recording exact native
state/measurement/monitor/force/command, learner/optimizers, behavior/replay RNGs,
episode identity and all cumulative costs. Publish result only after checkpoint
hashes exist. Only a verified normal exit and ordinary-deadline status may resume
the SAME endpoint; failed/signalled/missing-result/engineering states are refused.
No automatic fresh retries. Both AIRA sections and a per-run lock prevent duplicate
work. Use the existing generic watcher bound to actual supervisor PID/start ticks.

Before production, three new admission/schedule/time tests and two real zero-work
CLI invocations (fresh/save then disk restore/save) must pass. They initialize
discarded fresh modules but execute ZERO native decisions and ZERO optimizer
updates. Their replay cap128 is for routing; full-capacity memory is bounded and
observed in production, not claimed qualified by the small ring. Do not repeat
completed arithmetic/native tests. Verify qualification scope and sealed hashes;
only then create production spec and launch. Root artifacts/task-learning/
native-sac-20261107; qualification artifacts/verification/native-task-runner-20261107.
Qualification is CPU6GiB, one thread, CUDA hidden,300worker/330AIRA/900total
seconds including admission, task scratch under /home/mark/tmp/human-fly.

At the fixed complete endpoint, physical evaluation remains mandatory: same500
opened30s cases (100 per calm/wind/lateral/back/mixed, ten sources40..49), graph
mean commands with task command rate field0 rather than the old privileged-rate
field1. Declare/verify that endpoint adapter before evaluation; never reopen finals.
Also assess commanded stop/slow/forward outcomes separately. Report full falls,
numerical invalids, survival/RMST, task progress/COM/momentum/load timing and source-
cluster uncertainty. No reward or subsecond training episode is admission. No
claim that movement diversity improves recovery without a matched later study.
Preserve both retained motor pins and all historical artifacts.
