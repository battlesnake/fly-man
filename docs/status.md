# Current status — 8 November 2026, 10:58

**No robust controller is established. The full recurrent CPU endpoint is stopped
by decision.** The user's 8 November review supersedes its continuation alarms.
Queued segment 11 was cancelled before work; verified segment 10's checkpoint and
evidence remain intact. No 600-case evaluation will run on this truncated actor.
The overnight batch is closed. At 08:15:44 Tallinn time, both owned AIRA sections
were empty, no worker service was running and GPU telemetry listed no processes.
[Closeout receipt](../artifacts/runtime/overnight-closeout-20261108.json).

## Daytime continuation

The fresh imitation baseline now has an audited source-family split: 1,279,500
training rows from 24 archived trajectories and 320,500 validation rows from six.
All four collection conditions occur in both partitions. Full packed-array and
archived-source hashes matched. The new normalizer uses training rows only;
14 episodes in the historical normalizer belong to this validation partition.
Three split/leakage tests passed. This is prospective validation for a fresh fit,
not a held-out score for historical models or evidence of improved balance.
[Data and audit](../artifacts/analysis/imitation-split-20261108/verified.json).
No optimizer or GPU work ran; both owned AIRA sections were empty at completion.
Next on this branch: split-aware sampling and deterministic train/validation loss
reporting, then a bounded cost screen before declaring the longer MLP fit.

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
No owned job or learner is running. [Visual receipt](../artifacts/verification/room-renderer-settings-20261108/pipeline-complete.json).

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
