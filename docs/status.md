# Current status — 8 November 2026, 20:12

**No robust controller is established. The full recurrent CPU endpoint is stopped
by decision.** The user's 8 November review supersedes its continuation alarms.
Queued segment 11 was cancelled before work; verified segment 10's checkpoint and
evidence remain intact. No 600-case evaluation will run on this truncated actor.
The overnight batch is closed. At 08:15:44 Tallinn time, both owned AIRA sections
were empty, no worker service was running and GPU telemetry listed no processes.
[Closeout receipt](../artifacts/runtime/overnight-closeout-20261108.json).

## Daytime continuation

**Segment1 ended normally at its seven-hour deadline:188,574updates and
22,643,366targetframes. Segment2 is running at219,648updates/26,376,355targetframes
as of20:11 (83.8% of the fixed endpoint).** It restored the same optimizer/RNG; no fresh initialization or repeated
full evaluation. Full passes through 131,072 are complete:

| Updates | Full train loss | Full validation loss |
| ---: | ---: | ---: |
| 0 | 0.7352632 | 0.7357793 |
| 16,384 | 0.0120645 | 0.0119014 |
| 65,536 | 0.0067760 | 0.0068801 |
| 131,072 | 0.0056394 | 0.0058417 |

From65,536 to131,072, train loss fell16.8% and held-out loss15.1%. Every held-out
source improved (six trajectories,14.2–16.2%) and every collection condition
improved (13.7–15.8%). Wind remains hardest: validation0.0091334 versus calm0.0038283.
These are full1,279,500/320,500-row passes. The earlier16,384 budget was insufficient
to establish convergence in this fresh fit; fixed262,144endpoint remains unchanged.
No physical stability, data-size benefit, independent movement-style generalization
or checkpoint-selection claim follows from these losses.
[Inspected analysis/plot](../artifacts/analysis/imitation-losses-20261108/through-131072/report.json).

One CPU thread,2GiB, same fixed262,144updates. Full passes remain at
0/16,384/65,536/131,072/262,144; completed passes are preserved in segment1 and will
not be repeated. Segment2 service`human-fly-imitation-optimization-segment2-20261108`,
supervisor3949868/start28899623, is the sole owned running job; owned queue empty
at20:11. New7hworker/8hqueue-plus-execution bound ends2026-11-09T03:13:23Tallinn.
Generic watcher2 reviews by21:06:52 or exit. No duplicate continuation or freshfit.
[Launch receipt](../artifacts/runtime/imitation-optimization-segment2-20261108/launch.json).
Live review found no result/failure yet; active systemd status is not a completed
exit. Sources, pause markers, parent checkpoint, all eight saved full passes and
pin manifests match. Live checkpoint hash is observational, not resume approval.
Segment2 cumulative CPU1,714.148s, supervisor age3,509s, cgroup peak2.14749GB;
GPU reservation0. Final262,144 train/validation passes remain pending.
[20:11 review](../artifacts/runtime/imitation-optimization-segment2-20261108/review-hour1.json).

Original service inactive/success and AIRAexit0/normal. Finalcheckpoint hash,
optimizer counters, RNG presence, finite tensors, completeddiagnostics, source/
pause/split identities and both retainedpins verified. Finalcheckpoint SHA
`6ba39e4f5d7af2ca3d6877174d7a3da57b72ddaa015e1122fd0cc657cc226daa`.
The continuation keeps the same endpoint; no model selection or physical promotion.
[Exit verification](../artifacts/runtime/imitation-optimization-20261108/exit-verified.json).
Parent cost:25,194.844s admittedwall,11,928.215CPU seconds,2.14749GB cgrouppeak.
Checkpoint audit:2.444s CPU-only execution,406MBpeak,zero inference/optimizer/physics.

Saved-loss reporting now supports disjoint continuation output directories via
repeated `--input` arguments. Three synthetic CPU tests passed: exact provenance
without copying, missing/duplicate refusal, and changed-identity/count refusal.
No continuation, loss evaluation, plotting or GPU work was launched by these tests.
The existing fit remains bounded; only an actual verified ordinary deadline can
permit restoration into a new output directory.
[Reporting checks](../artifacts/verification/imitation-summary-segments-20261108/report.json).

The original job's ordinary deadline is now verified and segment2 has been
admitted and has advanced beyond the saved checkpoint. Old segment1 alarms are satisfied; consult the new
segment2 runtime/owner before any action. No more continuation from segment1 while
segment2 is queued or active.

Five new CPU synthetic collector-boundary checks passed: capture actual next-state
values before reset, preserve timeout bootstrap, zero true-terminal bootstrap,
clear only reset worlds' memory, and propagate invalid/partial reset failures.
The GPU reset backend and recurrent critic adapter remain unqualified; no new
physics, model inference or optimizer work occurred in these checks.
[Evidence](../artifacts/verification/batched-transition-20261108/report.json).

The rollout collector now composes those boundaries with policy-time snapshots,
per-world episode/memory state, GAE and an explicit retained-buffer memory budget.
Five synthetic CPU checks passed (2.924s,305MB peak): alias safety, chunk continuity,
terminal/timeout returns, pre-step memory refusal and failure propagation. No new
physics, learned inference, optimizer or GPU work. GPU backend, recurrent critic,
sequence optimizer and full simulator/RNG disk restore remain pending.
[Collector evidence](../artifacts/verification/batched-collector-20261108/report.json).
The collector remains CPU-component qualified only; no GPU launch from these checks.

Resident selective-reset bookkeeping now has four passing synthetic CPU checks:
selected template snapshots, shared contact count/owner preservation (including
world-zero resets), invalid-input refusal, and partial failure without retry.
Execution2.719s,406MB peak, normal AIRA/outer exit0. The installed Warp reset source
was inspected; real Warp calls/contact payload isolation/stream ordering/GPU pacing
remain unqualified. No new physics, inference or optimizer work.
[Reset evidence](../artifacts/verification/batched-reset-20261108/report.json).
Fit cgroup at15:58:0OOM events,0.301GB anonymous/1.781GB file cache; recent60s
CPU/memory/I/O pressure14.1%/6.4%/5.4%. Declared resources remain unchanged.



The CPU integration probe passed exact disk restoration:32 timed updates took
2.450s, approximately5.6h extrapolated for262k before evaluation/I/O/contention.
Small-subset loss fell0.739→0.535 train and0.733→0.527 validation; these are only
2,000 rows per partition, not full validation or physical outcomes. All36 actual
probe updates are discarded. Two diagnostic-cursor tests and a real driver test
passed, including partial evaluation plus optimizer continuation. Original test
failures (float summation expectation and a doubled shutdown margin) are preserved.

The separate paced CUDA probe **failed after one discarded update**: cold
synchronized host-wall block1.208s, setup1.007s. It paused after synchronization,
then stopped; no unchanged retry or daytime production admission. These wall
times are not measured device occupancy. The CLI monitor remained responsive,
observed0.910GB peak and returned to0.359GB before normal cleanup. This does not
resolve the separate Warp monitoring failure.
[Probe review](../artifacts/verification/imitation-baseline-cuda-20261108/review.json).

Two saved-state CPU checks now verify batched COM/linear/angular momentum and
upright/height measurements, without integration. The experimental Warp refresh
adapter remains unqualified on GPU. New code/tests do not establish recovery.

The fresh imitation baseline now has an audited source-family split: 1,279,500
training rows from 24 archived trajectories and 320,500 validation rows from six.
All four collection conditions occur in both partitions. Full packed-array and
archived-source hashes matched. The new normalizer uses training rows only;
14 episodes in the historical normalizer belong to this validation partition.
Three split/leakage tests passed. This is prospective validation for a fresh fit,
not a held-out score for historical models or evidence of improved balance.
[Data and audit](../artifacts/analysis/imitation-split-20261108/verified.json).
That split audit used no optimizer or GPU and ended with empty ownership. Subsequent
preparation and the running diagnostic are described above. The split-aware
sampler and full-pass source/condition loss reporting are implemented.

Following the user's WSL guidance, verified that the earlier CLI and library were
Linux ELF programs, not Windows executable launches. The WSL driver/interface
remains a possible cause; no new GPU work or relaxed monitoring was attempted.
New timeout diagnostics read Linux proc/cgroup files and permanently refuse reuse
after a failed reply. Four CPU tests passed.

Batched native task terms, per-world episode boundaries and PPO GAE now pass four
CPU tests against saved rows and analytical cases. This advances the collector's
math without selecting a new learning objective or claiming GPU parity.
[Eight-test evidence](../artifacts/verification/daytime-components-20261108/report.json).

The browser diagnostic located its stall inside WebGL2 context creation, after
successful navigation and JavaScript. The targeted CPU/software launch-setting check
passed all six checks with actual SwiftShader. Wide, glass and full-fall screenshots
were inspected and accepted. This single pass does not establish the causal fix.
That renderer job is complete. [Visual receipt](../artifacts/verification/room-renderer-settings-20261108/pipeline-complete.json).

## Active direction

Follow [GPU baseline before architecture claims](gpu-baseline-plan-20261108.md).
Behavior-cloning initialization from the existing bank is allowed for separately
declared, matched controls. Establish a learnable MLP/GRU baseline before drawing
conclusions about graph wiring, then compare the recurrent graph and shuffled
controls. Main learned motor output remains through the fly graph. No large PPO
fit, teacher retraining, failed-actor restoration or intermediate selection has begun.

The recurrent pilot stopped at 14,592 learning transitions, 901 optimizer windows
and 34,167 physical decisions, including 19,575 excluded fall-tail decisions. All
261 completed episodes fell: mean 1.1157 s, median 1.08 s, range 0.68–2.74 s. There
was no observed survival improvement. This does not prove absent gradients or
disprove recurrence. The movement-transition curriculum was not reached.

## Current-body GPU measurements

The extended benchmark preserves its historical entry point. New measurements use
the current quaternion-root, 700-muscle body; older GPU numbers used a different
root representation. Fixed saved excitations, cloned fitting states, short windows
and a discarded random timing MLP measure a compute ceiling. No teacher queries,
optimizer updates or native integration occur.

| Worlds | CPU physical observations, decisions/s | Resident dummy inputs, decisions/s |
| --- | ---: | ---: |
| 16 | 458 | 684 |
| 64 | 1,132 | 2,054 |
| 256 | 1,452* | 3,801 |
| 1,024 | 1,809* | 9,092* |
| 4,096 | Not attempted | Not attempted |

*Partial failed-job evidence: the 256-world host measurement has all 32 interval
sums but no final point receipt; the 1,024-world host and resident measurements
have 12 and 30 of 32 intervals respectively. All four jobs ended with telemetry
supervision failure. Completed points remain useful measurements, but there is
no complete scaling pass or production throughput claim. Resident inputs omit
real observations, reward, termination and PPO updates. At 1,024 worlds, CPU
observation building consumed 5.47 of 6.79 seconds, identifying a practical bottleneck.
[Consolidated evidence and costs](../artifacts/verification/mjwarp-scaling-summary-20261108.json).

Observed device peak across attempts was 2.53 GB; host peak was 3.27 GB under a
4 GiB reservation. There are 648,016 recorded GPU physical substeps, plus up to
184,320 unflushed or incomplete substeps whose exact count is unknown. Do not
fabricate a precise total or rerun completed points. No limits were relaxed.

## Monitoring blocker

Three CLI-monitor attempts timed out on the three-second memory query. Removing
duplicate polling was insufficient. An idle NVML diagnostic matched CLI counters.
A new opt-in persistent reader passed four fault/cleanup tests, 20 runtime
regressions and a 45-second dense-MLP/256 MB load check: 169 samples, maximum gap
2.307 s, normal exit and 0.997 GB observed device peak.

**That dense-load result did not generalize to Warp.** The next 1,024-world Warp
attempt also exceeded the three-second response deadline and stopped safely.
Its 22.083-second admitted job used 1.73 GB host and at most 2.33 GB observed device
memory. [Preserved failure](../artifacts/verification/mjwarp-scaling-nvml-20261108/failure-audit.json).
The driver or scheduling cause remains unestablished. Both monitors fail closed.
The default CLI and daytime behavior remain unchanged; opt-in NVML is experimental
and is not admitted for long Warp training. No further unchanged retry is queued.

Next: diagnose monitoring under the actual workload while preserving memory caps
and freshness requirements. Then validate GPU observations, rewards, termination
and selective resets, and measure a complete PPO collector/update loop before
choosing training budgets. A smaller or PD body remains a labeled fallback.

## Other concrete progress

Batched physical tensor features in `human_fly/warp_observations.py` passed three
CPU checks against saved native states: parity within 2e-5, unchanged inputs and
exact commands, no world mixing, and refusal of the old body. Cost: 5.404 seconds,
778 MB peak; zero new physics, inference or GPU use. GPU cache refresh and the
collector remain unqualified. [Verification](../artifacts/verification/batched-observation-20261108/verified.json).

The [manual kinematic room prototype](../web/game/index.html) now has keyboard
movement, solid glass, an open exit, RGB64 sensor, swatter, placeholder full fall
and deterministic replay/export. Four tests and six initial software-browser checks
passed. Initial screenshots failed visual inspection because walls obscured the
actor and fall. Cutaway rendering is implemented; the corrected checks were first
interrupted by a queue deadline, then timed out during browser startup. Corrected
visual acceptance completed at 10:50 after the instrumented launch-setting change;
the 10 Hz perception/controller interface and render-latency measurement remain unfinished. No learned motor or navigation claim.
[Build and use](../web/game/README.md).

The saved-log audit confirms that none of the 27 fits logged held-out imitation
loss. Their fixed-update data comparison does not establish convergence. Released
teacher JSON records 45M timesteps with 50M planned, not a universal minimum.
The new plan declares source-family splits before fitting and reports both training
and held-out curves. Both retained pins and unopened final tests remain unchanged.

## Closed work and history

The 27 matched fits and 13,500 native cases are complete, with zero 30-second
survivors. Privileged teacher survivors: calm 82/100, wind 0, lateral 17, back 11,
mixed 0. The shallow campaign stopped after segment 14; the older 100k baseline
is unfinished and preserved. Collection and predictors stay closed. No agents,
paid compute, priority changes or unrelated-job actions. Night cutoffs remain
08:15 for launches, 08:25 for jobs and 08:30 for the report.

The former 1 MB progress log and detailed status remain byte-identical in
[the archive](archive/progress-through-20261108-0122.md), with
[hash receipts](archive/20261108-archive-receipt.json). Historical ops paths remain
intact for provenance; see [the index](../ops/archive-index-20261108.md).
This file is the single current view; [progress.md](progress.md) records changes.
