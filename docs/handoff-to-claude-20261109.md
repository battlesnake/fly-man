# Human Fly handoff to Claude — 9 November 2026

Prepared at the user's request at approximately 14:01 Europe/Tallinn. Start here,
then read `AGENTS.md`, `docs/status.md`, and `docs/gpu-baseline-plan-20261108.md`.
This document consolidates current evidence and remaining implementation work;
it does not authorize repeating completed experiments or opening final tests.

## Ownership and immediate state

- The user is handing the project to Claude. **Codex autonomous continuations are
  on hold until the user explicitly returns ownership.** Stale scheduled alarms
  must not launch competing work. This is an agent-ownership hold, not a ban on
  Claude carrying out the already authorized project work.
- At 14:01, BOTH host AIRA running scopes and queued requests were empty for
  Human Fly. The 9 November overnight batch closed at 08:16 with no GPU compute
  processes or running owned services. Nothing needs checkpointing or stopping.
- No new work completed between the 02:05 implementation commit, the 08:16
  administrative closeout and the 13:57 status update. Do not infer continuous
  research/training from elapsed time or scheduled messages.
- The working tree was clean before preparing this handoff. No experiment is
  being launched as part of the handoff. Existing work is committed locally;
  no push or publication is implied.

## What the user wants

The main objective is a feedback controller that remains stable and pursues motion
goals under unpredictable disturbances, eventually usable in a game. Walking,
stopping, forward/backward/lateral motion, several speeds and transitions matter.
Teacher resemblance is secondary to actual motion, balance and recovery. Main
learned muscle commands must pass through the fly graph. MLP/GRU policies are
explicit diagnostic controls, not a replacement silently presented as graph control.

The user requested more connections and recurrent loops on 7 November, then supplied
Claude's 8 November critique and approved preparing and launching its approaches
when ready. The active direction is therefore **establish a learnable batched GPU
baseline before more architecture claims**, then compare recurrent graph and null
controls. Behavior-cloning initialization from the existing bank is now allowed
for newly declared arms with explicit provenance. The earlier ban on inherited
weights applied to specific fresh runs; do not turn it into a project-wide ban.
Failed, interrupted or engineering actors still cannot be silently reused.

No robust controller has been established. More graph connections alone have not
demonstrated a gain. Most recent progress is infrastructure, not acquired skills.

## Measured learning and physical results

### Completed long imitation diagnostic

One fresh CPU MLP, seed 81108011, completed its fixed 262,144 updates and 31,478,817
target frames. It used a prospective source-trajectory split:1,279,500 training
rows from 24 trajectories and 320,500 validation rows from 6 trajectories. Validation
source seeds are 12,13,14,15,25,37. These are all within one expert/reference domain,
not held-out movement styles. Historical models already saw these rows.

| Updates | Full train loss | Full validation loss |
| ---: | ---: | ---: |
| 0 | 0.7352632 | 0.7357793 |
| 16,384 | 0.0120645 | 0.0119014 |
| 65,536 | 0.0067760 | 0.0068801 |
| 131,072 | 0.0056394 | 0.0058417 |
| 262,144 | 0.0046021 | 0.0048881 |

Validation improved 58.9% versus 16,384 updates and 16.3% versus halfway; all six
held-out sources and four collection conditions improved. This supports the
optimization-budget concern. It does not establish convergence, a data-dose
effect, better physical control, or an automatic reason to extend this endpoint.
There has been no physical evaluation of this diagnostic MLP.

- Config: `artifacts/repertoire/imitation-optimization-20261108/config.json`.
- Outputs: `segment1` and `segment2` beneath that directory. Segment 1 ended
  normally at 188,574 updates and restored exact optimizer/RNG/diagnostic cursor
  into segment 2; no new initialization or intermediate selection.
- Final checkpoint: `segment2/checkpoint.pt`, SHA256
  `5d58c0fe3df89d2327d8975319bfe16f5fed8e35c40fcd93b2bf5512f3fe84aa`.
- Final exit/checkpoint audit:
  `artifacts/runtime/imitation-optimization-segment2-20261108/exit-verified.json`.
- Split, training-only normalizer and packed-data identities:
  `artifacts/analysis/imitation-split-20261108/`.
- Full saved-loss analysis/visually inspected plot:
  `artifacts/analysis/imitation-losses-20261108/through-262144/`.
- Total two-segment admitted wall 34,380.343 s; CPU16,166.923 s; one thread/2 GiB.
  These exclude queue waits and separate audits. No segment 3 or automatic extension.

The loss is the existing weighted 700-muscle command plus excitation squared loss,
not an unweighted 138-output MSE. The fit uses `CommonStudent` MLP widths 1024/256,
138 output groups, batch 4 windows of 32 targets, learning rate 3 e-5. Exact settings
and method hashes are in the config, rather than inferred from this summary.

### Closed physical experiments

- 27 matched graph/MLP/GRU fits across 16 k/160 k/1.6 M data, three seeds:
  **13,500 native trials, zero 30-second survivors**, zero reported numerical
  invalids. Fixed 16,384 updates/approximately 1.97 M target frames per fit was a
  fixed-compute comparison, not proof that more data cannot help. They logged
  minibatch errors but no held-out imitation losses. Summary:
  `artifacts/repertoire/common-students-20261106/comparisons/all-27/`.
- Privileged teacher 500-case baseline survivors: calm 82/100, wind 0/100,
  lateral 17/100, back 11/100, mixed 0/100. It has explicit reference access and is
  not a fair phase-free architecture arm. These failures do not mathematically
  upper-bound every possible student. Report:
  `artifacts/review/common-teacher-20261106-recovered-1/report.json`.
  Original output-summary failure and 58 recovered immutable cases remain preserved;
  do not replay the teacher baseline.
- Full recurrent CPU PPO used 138,639 nodes/15,091,983 edges, persistent neural
  state,64-step credit windows and 16-step burn-in. It was **truncated by decision
  after verified segment 10**, at 14,592 learning transitions/901 optimizer windows.
  Total 34,167 physical decisions included 19,575 excluded fall-tail decisions.
  All 261 completed episodes fell: mean 1.1157 s, median 1.08 s, range 0.68–2.74 s.
  No observed survival improvement; movement-transition stage was not reached.
  No segment 11/12 or 600-case evaluation. This does not prove absent gradients or
  disprove recurrence. Graph, recurrence, learner and initialization changed together.
- Shallow mobility campaign stopped after verified segment 14; never start 15.
  Older 100 k task baseline remains unfinished/preserved. Predictors and teacher
  collection are closed. The 1.92 M teacher-row collection and 1.6 M packing are done.
- Original large-dose graph seed 61106112 was interrupted and excluded. The later
  completed replacement lives under `large-dose/fresh-retry-1`; archived summaries
  route to it. Never pick the excluded original checkpoint.
- Null/shuffled-graph controls, new MLP/GRU PPO, perturbation-trained teacher,
  nearest-phase relabeling and actual student-state DAgger have **not** been run.

## GPU work: what passes and what still fails

### Current-body scaling results from 8 November

These use the quaternion-root 700-muscle body. Older benchmark numbers used another
root representation. Resident dummy inputs omit real observation/reward/reset/PPO.

| Worlds | CPU-built observations, decisions/s | Resident dummy inputs, decisions/s |
| ---: | ---: | ---: |
| 16 | 458 | 684 |
| 64 | 1,132 | 2,054 |
| 256 | 1,452 (partial job) | 3,801 |
| 1,024 | 1,809 (partial) | 9,092 (partial) |
| 4,096 | Not attempted | Not attempted |

All four attempts ultimately ended in telemetry supervision failure. At 1,024
worlds, CPU observation construction took 5.47/6.79 s. Recorded physical work was
648,016 GPU substeps, plus up to 184,320 unflushed/incomplete substeps with unknown
exact count. Do not fabricate a precise total or blindly rerun finished points.
See `artifacts/verification/mjwarp-scaling-summary-20261108.json`.

Three Linux CLI telemetry attempts and one persistent NVML attempt exceeded the
three-second memory-query deadline under Warp. A45 s dense-MLP load passed but did
not generalize. The user warned against Windows-host process calls under WSL;
the old executable/library were verified Linux ELF. Driver/scheduling cause is
unproven. Never solve this by stale counters, relaxed freshness/caps or unchanged
blind retries. Both monitors fail closed.

On 9 November, optional exclusive NVML ABI tracing was added without extra polling.
A1,024-world cache-only workload passed 32 cycles:87 memory calls, maximum 31.65 ms,
maximum sample gap 0.304 s, device peak 2.270 GB. This is not sustained integration
telemetry admission. `HUMAN_FLY_NVML_TRACE` must name a new exclusive file.

### Precision failure and explicit new contract

Original GPU feature check on three saved engineering states/four worlds failed
at 2 e-5 normalized absolute/relative tolerance:58/9,216 entries, all actuator
lengths, maximum normalized 4.84288 e-5. Preserve that failure. Native inputfloat32
rounding alone did not remove it. Raw tendon attribution then found 0.975 micrometre
maximum error; native tendon arithmetic with GPU geometry reduced RMS0.171 to
0.051 micrometres. Residual wrapping/arithmetic differences remain. No upstream
physics fix or solver relaxation was applied.

A **separate predeclared contract** permits raw length absolute error<=10 micrometres
AND normalized error<=0.0005. All other feature/mechanics tolerances stayed 2 e-5;
commands/integration state must be exact. This is an engineering approximation
budget, not a proven controller-insensitivity bound.28 distinct archived fitting
poses from seven TRAIN_IDS clips passed; raw max 0.785 micrometres. Eight entries
would still fail the old strict gate. No physics, inference or optimizer ran.

Original failure/audit: `artifacts/verification/warp-observation-parity-20261109/`.
Attribution: `artifacts/verification/warp-tendon-attribution-20261109/review.json`.
New contract: `ops/warp-feature-precision-20261109.md`, result under matching
`artifacts/verification/.../verified.json`. Do not retroactively call this exact
native/GPU equivalence or use reference kinematics as acquired movement evidence.

### Resident collector now implemented

- ResidentResetBank passed actual four-world reset isolation:150 world fields
  restored exactly;12 untouched contacts across 15 payload fields preserved;
  contact rebuild valid. Eight GPU substeps, no native integration/learning.
- WarpTaskBackend/BatchedFalls passed seven new CPU tests. Three affected fall
  regressions were rerun after fixing invalid occupied-contact owner refusal.
- Actual collector integration passed four worlds/three decisions each/120 GPU
  substeps, constant 0.1 muscle excitations, horizons 1/2/3/4. Resets were
  `[0]`, `[0,1]`, `[0,2]`; final ticks `[0,1,0,3]`, IDs `[3,1,1,0]`.
  Actual-next values were captured before reset; untouched/restored physical
  fields were exact. No unexpected fall, overflow, clock or numerical fault.
- Collector portion 1.65956 s for 12 world-decisions; full admitted job 12.05947 s,
  host peak 2.175 GB/device peak 0.785 GB. This tiny, reset-heavy check is **not**
  sustained throughput. It ran no learned policy, teacher or optimizer.
- Evidence: `artifacts/verification/warp-task-backend-20261109/gpu/verified.json`.
  The six 9 November GPU jobs totaled 83.231617 s admitted wall/49.757233 s CPU and
 128 GPU world-substeps. Separate CPU tests/audits and queue waits are excluded.
  GPU console scope integrity was reported unverified while containment was
  enforced; receipts retain both facts. Do not upgrade that claim.

## Code map and implementation traps

| Area | Main code |
| --- | --- |
| Resident simulation backend | `human_fly/warp_task_backend.py` |
| Fall rules | `human_fly/batched_falls.py`, reference `disturbances.FallMonitor` |
| Rollout storage/orchestration | `human_fly/batched_collector.py` |
| Actual-next/reset/timeout bootstrap | `human_fly/batched_transition.py` |
| Existing task reward and GAE | `human_fly/batched_task.py` |
| Resident reset bookkeeping/adapter | `human_fly/batched_reset.py`, `warp_resident_reset.py` |
| GPU observations/centroidal measurements | `human_fly/warp_observations.py`, `batched_mechanics.py` |
| GPU supervision/telemetry | `human_fly/runtime.py`, `nvml_telemetry.py` |
| Split, BC diagnostic, resumable full-loss passes | `imitation_split.py`, `imitation_baseline.py`, `imitation_loss_pass.py` |
| Existing model/fit definitions | `common_students.py`, `common_fit.py` |
| Full recurrent implementation (closed run) | `recurrent_connectome.py`, `recurrent_ppo.py` |
| Benchmark/installed Warp loader | `scripts/benchmark_mjwarp.py`, `scripts/mjwarp_tools.py` |

1. **Avoid double normalization.** Current engineering backend emits historical
   normalized features. BC CommonStudent expects raw 2304 inputs, then normalizes
   its 2289 physical features with train-only mean and
   `sqrt(variance.clamp_min(1e-4))`. The historical fixture uses
   `sqrt(variance+1e-8)`. Choose raw inputs or an exactly matched adapter and
   check BC outputs. The old normalizer overlaps 14 validation episodes.
2. **Keep likelihoods in 138 independent action groups.** Backend accepts 700
   executed excitations, not group policy outputs. Retain sampled pre-transform
   Gaussian actions and behavior likelihoods; explicitly map groups/squash/
   excitation. Do not treat duplicated muscles as independent samples or invert
   saturated executed controls to reconstruct policy samples. Reference group
   map: `configs/fullbody-muscle-groups.json`. Verify the environment's actual
   excitation transform; do not guess it from a policy's final tanh.
3. Backend currently supports calm, fixed commands and caller-selected templates.
   It checks initial forces, but calm template-bank forces also need explicit
   validation before general use. There is no disturbance RNG/schedule or
   imitation/reference reward yet. Task reward alone is the prior native objective.
4. Collector carries recurrent **actor** memory, but its bootstrap critic is
   stateless. Recurrent critic bootstrap, sequence minibatching and a complete
   simulator/program/optimizer/RNG checkpoint are unfinished. CPU driver resume
   qualifications for other learners do not qualify this backend's resume.
5. Cross-library synchronization is deliberately conservative, including every
   physics substep. It favors honest partial-work accounting over throughput.
   Optimize only with timing and stream/ownership correctness preserved. Tensor
   storage estimates omit temporary/model/allocator memory; monitor whole device.
6. Contacts are shared across worlds. Use schema-declared world axes, not a
   coincidental leading dimension. Resetting world 0 clears upstream nacon;
   preserve unaffected contacts and mark removed owners=-1 until rebuild.
7. Refresh kinematics/COM measurements at actual state. Solver contact forces
   are lagged by 2 ms; do not relabel them as current-state force measurements.
   Fall sampling is every 20 ms, with 12 intervals of low/tilted dwell, plus existing
   task pelvis-height/contact rules. Numerical invalids are errors, not falls.
8. Legacy `scripts.mjwarp_tools.fixture()` performs a native step. Do not use it
   in a diagnostic claimed to have zero native integration.

## Recommended next work, without restarting old campaigns

1. Fix the normalization/action interfaces and calm-template force validation.
   Reuse the completed tests; test changed boundaries rather than replaying
   qualifications unchanged.
2. Measure sustained **real resident collector** work and telemetry at affordable
   world counts. Include observations/reward/falls/resets, setup and steady-state
   phases, capacities, memory and synchronized timing. Investigate any NVML stall
   with the new call trace and Linux proc/cgroup diagnostics. Dummy-input rates
   are not enough to select a production budget.
3. Add explicit reference-state initialization, imitation-plus-task reward,
   randomized perturbations, a diagnostic MLP/GRU PPO learner and complete
   checkpointing. Verify the changed method once, then use one bounded driver
   with periodic saves rather than per 15-minute experiment scaffolding.
4. Compare fresh versus BC-initialized controls with matched budgets. Choose
   30 M/100 M-or-larger budgets from measured complete-loop cost, not published
   throughput or a presumed universal sample count. Native development evaluation
   must include full falls, real speed/contact outcomes and uncertainty.
5. Only after a learnable baseline, port/checkpoint the full sparse recurrent graph
   on GPU and compare GRU/MLP/degree-preserving shuffled wiring at matched exposure.
   Record memory for stored recurrent rollout states as well as BPTT activations.
   Paired survival curves/restricted mean time with source-family uncertainty are
   preferable to selecting a controller from a handful of gates.
6. Teacher perturbation retraining and student-state DAgger remain later work.
   Nearest-phase relabeling is a hypothesis: require velocity/contact agreement,
   temporal continuity and ambiguity handling, not nearest pose alone.

The source review in `gpu-baseline-plan-20261108.md` reports MuscleMimic 15.87 B
steps/8192 environments on H10080 GB with 416 muscles; KINESIS's inspected text did
not establish a total step count. Local teacher metadata reports 45 M completed,
50 M planned. These are context, not transferable performance guarantees. The
original Claude plan is copied byte-for-byte to
`docs/archive/claude-gpu-baseline-plan-20261108.md`; the adapted plan remains active.
There has not been an ongoing Claude consultation in the background.

## Separate game slice

`web/game/index.html` and `web/game/README.md` now contain a manual kinematic
stand-in: keyboard movement, solid glass/open exit,64 x 64 RGB sensor, mouse swatter,
visible placeholder full fall, deterministic replay/export. It is not muscle
control or learned navigation. Four deterministic tests passed; corrected
cutaway screenshots and six software-browser checks were accepted 8 November 10:50.
Earlier WebGL2 startup stalls/visual failures remain preserved.

The 10 Hz perception/controller interface and command-to-render latency acceptance
are unfinished. The RGB view is displayed, not used to steer. Build instructions
use pinned `web/viewer` dependencies (`npm run build:game` under bounded AIRA).
Ordinary manual browser use is distinct from launching a new GPU research job.
See `docs/game-slice.md` for the remaining acceptance target.

## Local execution, artifacts and constraints

- Repo `/home/mark/claude/human-fly`; CPU interpreter `.venv/bin/python`.
  GPU interpreter `/home/mark/tmp/human-fly/venv-cuda/bin/python`.
  Pinned Warp package/cache root `/home/mark/tmp/human-fly/mjwarp-20261102`:
  MuJoCo 3.17.0, mujoco-warp 3.17.0, warp-lang 1.18.0. Use the loader rather than
  accidentally importing another installation. CUDA loader prefix `/usr/lib/wsl/lib`.
- Current body `artifacts/verification/free-root-20261104/model.mjb`,86 qpos/
  85 DoF/700 muscles; SHA256
  `66068bdc0ef98c2cd774b307ff3c124c78d40ca18b16b5597c5223b568fcb106`.
  The converter normally floors solver tolerance to 1 e-6; `put_pinned_model`
  explicitly preserves this body's native 1 e-8 setting. Do not silently alter it.
- Heavy work uses bounded `aira confine`, owner human-fly, task scratch beneath
  `/home/mark/tmp/human-fly`. No loose scratch files or `/tmp`. Check **both**
  scopes and queued from `aira confine --list --json`, explicitly filtering owner.
  Queue admission is not a completed result; no priority stealing/unrelated stops.
- Night unpaced GPU window 00:30–08:30 Europe/Tallinn; stop launches 08:15,
  jobs 08:25/report 08:30. Whole-project cap 8,000,000,000 bytes, target/watchdog 7 GB.
  Check local time, not a hard-coded UTC offset. Current night batch is closed.
- Modest CPU/light GPU/rendering is permitted by day. Heavy daytime work needs
  a separately verified 5 ms work/10 ms **synchronized** pause path and aggregate
  project VRAM<10 GB, target 9 GB. A cold CUDA MLP probe failed after one discarded
  update at 1.208 s synchronized host wall time; that is not device occupancy and
  grants no new daytime learner admission. No paid/other GPUs or agents.
- GPU runtime must own allocator limits, aggregate monitoring and project-only
  cleanup. `--gpu --gpu-telemetry nvml` is an experimental night path; do not
  treat a small check as long-run telemetry admission. Old default CLI behavior
  is unchanged. A runtime finish with worker returncode 1 is a failure even if
  the finish reason says completed. Preserve partial work and actual costs.
- Both retained pins must stay intact: `configs/retained-controller.json`
  checkpoint SHA `2e3f9dc68d23872a007b1f1be45061e4e64423119ae47c887bbb4712e11b07d0`;
  `configs/readout-recovery-candidate.json` checkpoint SHA
  `80bfffd9b69023f1169a429ea2a0fc16479a027704fd51be7cc359a5fa675b18`.
  They are limited development candidates, not a robust-controller/final-test claim.
- `artifacts/`, environments, dependencies and generated builds are gitignored.
  They remain on this machine; **a git clone alone does not contain the evidence,
  datasets or checkpoints**. The accompanying tracked evidence index hashes key
  receipts without adding large binaries to Git. No bulk artifact deletion/move.
- Current sources are committed through `ff7a156`; overnight closeout `7460a9e`;
  optional NVML trace/reset/first precision failure `41a2149`; completed diagnostic
  summary `e8c6526`. This handoff commit follows them.
- Historical large progress/status snapshots and hash receipts are in
  `docs/archive/`; old ops provenance remains accessible through
  `ops/archive-index-20261108.md`. Read current status first: older paragraphs
  describe earlier stages and may predate subsequently passed checks.

No learned improvement should be inferred from the latest GPU engineering passes.
The most valuable next result is a measured, learning-capable baseline, not another
large matrix of undertrained graph variants or more unchanged qualification runs.
