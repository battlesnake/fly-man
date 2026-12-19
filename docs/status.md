# Current status — 28 November 2026 (Antigravity)

**Fly-graph student, BiomechTeacher-v2 trained (`artifacts/claude/bc/graph-bal4/checkpoint.pt`, retained champion via Gate S + Gate A):**
- **Review Matrix v2 held-out 400** (finalist look #1, paired against `graph-bal2x` via `--tracker zero`, `artifacts/claude/eval/graph-bal4-v2-heldout/report.json`; look #2 kept sealed):
  - `calm`: **80/80** vs 80/80 (`0` falls)
  - `wind`: **64/80** vs 58/80 (`16` vs `22` falls, `+10/-4`, `+1.41 s`)
  - `lateral`: **57/80** vs 43/80 (`23` vs `37` falls, **`+15/-1`**, $p = 5.2 \times 10^{-4}$, `+4.56 s`)
  - `back`: **51/80** vs 30/80 (`29` vs `50` falls, **`+21/-0`**, $p = 9.5 \times 10^{-7}$, median `5.02 s → 30.0 s`)
  - `mixed`: 0/80 vs 0/80 (`4.92 s` vs `4.71 s`; first-pulse survival `22/80` vs `20/80`)
  - Non-mixed held-out survivors: **252/320 (`78.8%`, 68 falls)** vs **211/320 (`65.9%`, 109 falls)**. Full 500-case v2 non-mixed: **323/400 (`80.8%`)** vs **270/400 (`67.5%`)**.
- **Daytime Phase-2 architecture & RL/ES campaign (`v2 selection`, `n=20`/condition; `graph-bal2x` `59/80`, `graph-bal4` `71/80`):**
  - *BiomechTeacher v3 ceiling audit* (`244` cases): `msgym`'s single-clip `1.04 m/s` forward-walk tracker degrades when fed altered swing-hip poses (`10/10/7/0`), reversed phase (`18/10/3`), or loose omni-yaw (`13/20` wind), confirming that `>60 N·s` back and `mixed` require direct student-space physics learning or multi-clip mocap skills rather than further `msgym` reference warping.
  - *Causal proprioceptive-delta FlyWire connectome* (`temporal_mode='causal_delta_v1'`, 20 ms + 100 ms kinematic/velocity deltas into the `1,024` FlyWire input neurons): `graph-bal4-temporal` scored **`69/80`** (`20/17/17/15/0`, `artifacts/claude/eval/graph-bal4-temporal-v2-selection/report.json`), edging `graph-bal4` on `lateral` (`17/20` vs `16/20`, surviving `20–30 N·s`).
  - *Woodbury 16-mode biomechanical synergy DAPG + focused pre-shove curriculum* (`scripts/gpu_synergy_dapg.py`): `synergy-dapg-1` (`69/80`: `20/17/16/16/0`) lifted `back` `+1` over its `graph-bal4-temporal` seed by unlocking `2/5` survivors in `60–75 N·s`; `synergy-dapg-bal4` (`artifacts/claude/bc/graph-bal4-synergy-dapg/checkpoint.pt`, initialized at exact `0.0` diff from `graph-bal4` with zero-init `causal_delta_v1`, `55` actor updates) reached **`70/80`** (`20/17/16/17/0`, `+11` net over `graph-bal2x`, `artifacts/claude/eval/synergy-dapg-bal4-i20-v2-selection/report.json`).
  - *Batched antithetic Warp evolution* (`scripts/gpu_warp_cem.py`, `256` lockstep worlds): 7-pair zero-order perturbations across `2.9M` parameters showed higher gradient variance than exact FlyWire backprop (`val64` held `best.pt` at generation `0`). Since no Phase-2 candidate strictly beat `71/80` on `v2 selection`, `graph-bal4` remains promoted and `v2 held-out` look #2 stays sealed.
- **GPU & desktop safety:** CUDA graph capture is permanently disabled (`use_cuda_graph=False`); all daytime GPU runs (`train_bc`, `gpu_synergy_dapg`, `gpu_warp_cem`) ran under `GentleGpuPacer` (`11.2–25.8%` `/dev/dxg` sync duty, `0.95–3.74 GB` VRAM, `0` stall strikes).
- **Next:** multi-clip omnidirectional/backward-step mocap reference library (replacing single-clip `msgym` for `mixed` / `>60 N·s` shoves) + longer multi-hour Gentle-GPU `gpu_synergy_dapg` curriculum; adapt T1 reference layer (`L 1774`) onto `graph-bal4`. Details in [progress.md](progress.md).

# Current status — 10 November 2026 (Claude)

**Fly-graph student, balance-trained (`artifacts/claude/bc/graph-bal2x/checkpoint.pt`):**
all 500 development cases: calm 100/100, wind 69/100, lateral 61/100, back 42/100,
mixed 0/100 (`artifacts/claude/eval/graph-bal2x-full/report.json`). Held-out 400
(not used for selection), paired against graph 28k: calm 70→80, wind 0→54,
lateral 23→47, back 1→32 of 80; one case lost overall. Method and negative
results in [Claude results](claude-results-20261109.md). Next: a better labeller
for strong shoves and mixed pushes (multi-step/crossover recovery); the student
has caught up with the current balance teacher. GPU hold resumes 08:00 on 10
November (see AGENTS.md). Earlier text below predates these results.

# Current status — 9 November 2026, Claude handoff

**Ownership transferred to Claude at the user's request on9November. Codex
scheduled/autonomous continuations are on hold until explicit user resumption.**
No owned AIRA running or queued jobs at14:01. See the
[consolidated handoff](handoff-to-claude-20261109.md),
[local evidence index](handoff-evidence-20261109.json), and
[ownership marker](../ops/agent-handoff.md). Existing Claude work authorization
and resource limits remain; stale alarms do not return ownership to Codex.

**No robust controller is established. The full recurrent CPU endpoint is stopped
by decision.** The user's 8 November review supersedes its continuation alarms.
Queued segment 11 was cancelled before work; verified segment 10's checkpoint and
evidence remain intact. No 600-case evaluation will run on this truncated actor.
The 9 November overnight batch is **closed at08:16 Tallinn time**. Both owned AIRA
sections are empty, no Human Fly worker service is running, and the GPU compute
process list is empty. Nothing needed stopping or a new checkpoint. No new
experiment launched; existing daytime permissions remain unchanged.
[Closeout receipt](../artifacts/runtime/overnight-closeout-20261109.json).

## Current GPU backend work

The original strict normalized feature check remains **failed**. A new diagnostic
localized much of its actuator-length discrepancy to GPU geometry coordinates:
native tendon arithmetic using those coordinates reduces RMS error from 0.171 to
0.051 micrometres. Residual wrapping/arithmetic differences remain. No simulator
source or solver option was changed to hide the discrepancy.

A **separate prospective precision contract passed** on 28 archived fitting poses
from all seven training clips. Maximum raw length error was 0.785 micrometres,
within the predeclared 10-micrometre absolute budget and 0.0005 normalized budget.
All other observations and mechanics retained the original 2e-5 absolute/relative
tolerance; commands and integration state were exact. The length budget is an
explicit engineering approximation, not proof that controllers are insensitive to
it. These reference poses are not physically qualified movement skills.
[Attribution](../artifacts/verification/warp-tendon-attribution-20261109/review.json),
[new precision contract](../ops/warp-feature-precision-20261109.md),
[verified result](../artifacts/verification/warp-feature-precision-20261109/verified.json).

The **resident task backend is implemented and CPU tested**. It composes current
observations/mechanics, the existing task reward, physical-fall sampling, explicit
per-world episode boundaries and the qualified resident reset adapter. Seven new
CPU tests passed; three affected fall regressions were rerun after adding invalid
contact-owner refusal. Tests cover final-state bootstrap before reset, native fall
dwell timing, independent resets, and latched partial failures with physical-work
counters. No physical simulation or learned inference occurred in these tests.
[CPU receipt](../artifacts/verification/warp-task-backend-20261109/verified.json).

**Actual four-world collector integration passed.** It completed exactly120 GPU
substeps with constant muscle controls. Independent horizons produced the expected
resets; actual-next bootstrap values, untouched-world integration fields, restored
fields and final episode identities all passed. No unexpected fall or numerical
fault. The three-decision collector portion took1.660s; total admitted job12.059s,
host peak2.175GB and device peak0.785GB. This tiny setup is not a sustained
throughput estimate. No teacher, learned inference or optimizer ran.
[Verified result](../artifacts/verification/warp-task-backend-20261109/gpu/verified.json).
Both owned AIRA running/queued sections and the GPU compute-process query are empty
at closeout. Actual retained checkpoint and manifest hashes match.

Earlier milestones remain valid: actual resident resets passed across 150 world
fields and preserved untouched contact payloads; the 1,024-world cache-only NVML
trace passed. Neither establishes sustained full-physics telemetry reliability.
The earlier large-Warp telemetry failures remain unresolved. The new backend is
calm engineering only: randomized disturbances, imitation/reference reward,
complete simulator/RNG disk resume and PPO are still pending. No production
learner or new daytime GPU path is admitted. Night cap/watchdog and 08:15/08:25
cutoffs remain unchanged; closed campaigns, pins and finals remain preserved.

## Imitation optimization diagnostic

**The fixed 262,144-update fit completed at 21:46, with 31,478,817 target
frames.** Segment 2 and its watcher exited normally; both owned AIRA sections
were empty immediately after training. The final checkpoint audit and saved-loss plot inspection are complete.
Both owned AIRA running and queued sections are empty at closeout. No further training or evaluation replay is launched.

| Updates | Full train loss | Full validation loss |
| ---: | ---: | ---: |
| 0 | 0.7352632 | 0.7357793 |
| 16,384 | 0.0120645 | 0.0119014 |
| 65,536 | 0.0067760 | 0.0068801 |
| 131,072 | 0.0056394 | 0.0058417 |
| 262,144 | 0.0046021 | 0.0048881 |

Final full passes cover 1,279,500 training and 320,500 held-out rows. Validation
loss is 58.9% below 16,384 updates and 16.3% below 131,072. Train loss fell 61.9%
and 18.4%, respectively. All six held-out sources and all four conditions improved
since halfway; wind remains hardest. These descriptive results support the concern
that the earlier optimization budget did not establish convergence. They do not
establish a data-size benefit, independent movement-style generalization or physical
stability. This diagnostic endpoint is complete; no automatic extension or promotion.

Final checkpoint SHA:
`5d58c0fe3df89d2327d8975319bfe16f5fed8e35c40fcd93b2bf5512f3fe84aa`.
AIRA exit 0/normal and systemd inactive/success are confirmed. Checkpoint counters,
optimizer/RNG, all ten full reports, sources and retained pins passed the final
audit. The final plot was generated once from disjoint saved reports and visually
inspected: all five full-pass points, six sources and four conditions are present.
[Final analysis and plot](../artifacts/analysis/imitation-losses-20261108/through-262144/report.json).
[Final verification](../artifacts/runtime/imitation-optimization-segment2-20261108/exit-verified.json). No GPU, teacher queries or native decisions.
Segment 2 cost: 9,185.499 s admitted wall and 4,238.707 s CPU, 2.14749 GB cgroup
peak. Both segments total 34,380.343 s admitted wall and 16,166.923 s CPU; these
are sums of actual execution receipts, excluding queue waits and separate audits.
[Endpoint result](../artifacts/repertoire/imitation-optimization-20261108/segment2/result.json).

Historical segment 1 deadline: service inactive/success and AIRAexit0/normal. Checkpoint hash,
optimizer counters, RNG presence, finite tensors, completeddiagnostics, source/
pause/split identities and both retainedpins verified. Parent checkpoint SHA
`6ba39e4f5d7af2ca3d6877174d7a3da57b72ddaa015e1122fd0cc657cc226daa`.
Its verified continuation completed the same endpoint in segment 2; no model selection or physical promotion.
[Exit verification](../artifacts/runtime/imitation-optimization-20261108/exit-verified.json).
Parent cost:25,194.844s admittedwall,11,928.215CPU seconds,2.14749GB cgrouppeak.
Checkpoint audit:2.444s CPU-only execution,406MBpeak,zero inference/optimizer/physics.

Saved-loss reporting now supports disjoint continuation output directories via
repeated `--input` arguments. Three synthetic CPU tests passed: exact provenance
without copying, missing/duplicate refusal, and changed-identity/count refusal.
No continuation, loss evaluation, plotting or GPU work was launched by these tests.
The fixed fit is now complete; it must not be extended or resumed.
[Reporting checks](../artifacts/verification/imitation-summary-segments-20261108/report.json).

Both segment alarms are satisfied by fixed-endpoint completion. No segment 3.
Preserve both output trees and the normal-deadline provenance from segment 1.

Five new CPU synthetic collector-boundary checks passed: capture actual next-state
values before reset, preserve timeout bootstrap, zero true-terminal bootstrap,
clear only reset worlds' memory, and propagate invalid/partial reset failures.
These CPU checks did not qualify a GPU backend. The9November small resident GPU
collector/reset checks above now pass; the recurrent critic remains unfinished.
No physics, model inference or optimizer work occurred in these CPU checks.
[Evidence](../artifacts/verification/batched-transition-20261108/report.json).

The rollout collector now composes those boundaries with policy-time snapshots,
per-world episode/memory state, GAE and an explicit retained-buffer memory budget.
Five synthetic CPU checks passed (2.924s,305MB peak): alias safety, chunk continuity,
terminal/timeout returns, pre-step memory refusal and failure propagation. No new
physics, learned inference, optimizer or GPU work in those CPU tests. The GPU
backend later passed the small9November check above; recurrent critic, sequence
optimizer and full simulator/RNG disk restore remain pending.
[Collector evidence](../artifacts/verification/batched-collector-20261108/report.json).
The CPU tests alone granted no GPU admission; later GPU evidence is listed above.

Resident selective-reset bookkeeping now has four passing synthetic CPU checks:
selected template snapshots, shared contact count/owner preservation (including
world-zero resets), invalid-input refusal, and partial failure without retry.
Execution2.719s,406MB peak, normal AIRA/outer exit0. The installed Warp reset source
was inspected; at that stage actual Warp isolation was pending. The9November
resident reset check above subsequently passed. Daytime GPU pacing remains
unqualified for the new path. No physics, inference or optimizer work in these CPU tests.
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
adapter subsequently passed the9November feature check above. These engineering
results do not establish recovery.

The fresh imitation baseline now has an audited source-family split: 1,279,500
training rows from 24 archived trajectories and 320,500 validation rows from six.
All four collection conditions occur in both partitions. Full packed-array and
archived-source hashes matched. The new normalizer uses training rows only;
14 episodes in the historical normalizer belong to this validation partition.
Three split/leakage tests passed. This is prospective validation for a fresh fit,
not a held-out score for historical models or evidence of improved balance.
[Data and audit](../artifacts/analysis/imitation-split-20261108/verified.json).
That split audit used no optimizer or GPU and ended with empty ownership. Subsequent
preparation and the completed diagnostic are described above. The split-aware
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

Next: diagnose monitoring under sustained actual workloads while preserving memory
caps and freshness. The small GPU feature/reset/collector checks now pass, but a
complete sustained collector/PPO update loop still needs implementation and
measurement before selecting a budget. A smaller/PD body remains a labeled fallback.

## Other concrete progress

Batched physical tensor features in `human_fly/warp_observations.py` passed three
CPU checks against saved native states: parity within 2e-5, unchanged inputs and
exact commands, no world mixing, and refusal of the old body. Cost: 5.404 seconds,
778 MB peak; zero physics, inference or GPU use in those CPU checks. Subsequent
small GPU feature and collector checks are recorded above. [Verification](../artifacts/verification/batched-observation-20261108/verified.json).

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
