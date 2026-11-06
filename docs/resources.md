# Resources and estimation assumptions

The measurements below come from this repository's local CPU and GPU experiments.
Later tables preserve **planning estimates** from the design conversation;
they are not measurements or a promise of the finished system's cost.

## Common teacher sequence collection, 6 November

Current quaternion-body teacher benchmark: serial 104.44 control decisions/s,
four threads 83.72/s, four spawned processes **227.31/s**. All eight cases match
exactly across schedules; no actor updates. Four-process scope peak **5.82 GiB**,
setup 9.84 s and collection 3.52 s. This does not establish 16-worker scaling.

The subsequent persistent-worker pilot collected **31,981 physical decisions**
in **109.896 s**, including streamed records/setup (about291 decisions/s).
All five schedule/resume tests and saved-data audit completed in **120.697 s**
for the AIRA scope, peak **6,794,548 KiB (6.48 GiB)** host memory under an8GiB cap.
Its128 episodes occupy **277,043,403 bytes**;31,250 rows are admitted as labels.
Teacher results:32/32 calm,29/32 wind,32/32 single jab,32/32 paired jab;zero
numerical/chart failures. These are teacher data, not student/recovery gains.
Root `artifacts/teaching/common-sequences-20261106`, pilot/audit/review receipts.

The completed campaign closed at a normal segment boundary after **7,927 episodes,
1,989,126 physical decisions and 1,920,250 admitted rows**. The balanced 1.6M-row
pack contains 6,400 episodes, 1,600 per stratum. The maximum 8,000-episode schedule
was not exhausted. No new graph skill or DAgger result follows from these counts.
Final collection scope: **1,530.512 s**, peak at its **11 GiB** accounting cap.
A live sample recorded 5.77 GB anonymous / 3.22 GB file memory and zero OOM/kill
counters; this does not explain the historical peak or establish headroom.

Balanced packing and declaration took **157.281 s**, peak at its **4 GiB** cap.
The raw input file is 14,745,600,128 bytes and group-label file 883,200,128 bytes;
read-only memory maps supply sampled windows, rather than loading the full bank
into CUDA. Complete pack/source hashes are in the saved pack and campaign reports.

The first 18 GPU fits completed normally, with peak whole-device VRAM
**1,325,400,064 bytes**. The fresh 1.6M extension is running unpaced overnight
under the same 3 GB allocator and whole-device 7 GB watchdog / 8 GB limit.
Its first observed whole-device peak is also 1,325,400,064 bytes. Host accounting
reached its 6 GiB cap; a snapshot recorded 1.42 GB anonymous / 4.95 GB file pages,
zero OOM/kill events. Do not claim host-memory headroom. Actual endpoint/runtime
costs will be recorded after completion; label loss is not motor performance.

The initial eager eight-world construction hit its 4 GiB cap before physics and
is preserved; the worker-pool implementation fixed that allocation error without
rerunning completed physics. Four-process measurements do not imply 16-core
scaling or dedicated machine capacity.

## Native collection, 3 November

The separate **384-proposal offline teaching search** completed in **3,417.58 s**
of worker time / **57m1.06s** for its bounded AIRA scope, peak **1,428,352 KiB**
host RSS under a 4 GiB cap, zero project VRAM. It recorded **148,387 attempted
control transitions**, of which **148,386 were valid**; one proposal ended in a
rejected numerical transition. This is approximately **43.42 valid decisions/s**
including search/inference/reset work, not RL update throughput. Proposal batches
slowed considerably during shared-machine operation; no single cause was isolated.
Three selected moderate-push teaching plans passed the search criterion, but
independent replay and controller distillation have not run. See
`artifacts/teaching/local-search-20261103/report.json` and the shutdown progress.

The four-world CPU probe measured 135.37 serial / **195.54 two-thread control
decisions per second**, including action inference, observation, physics and
reward; 749 decisions per mode. It excludes initialization, recording and PPO
optimization. Serial/threaded states and actions match bitwise. Runtime took
18.485 s, peak 2,391,288 KiB host RSS, zero VRAM. See
`artifacts/verification/native-batch-20261102/report.json` (prepared 2 November,
actually run 3 November). The subsequent full 262k native continuation is
measured below. Engineering
jobs are bounded at 4 GiB host memory with two environment/two Torch threads.

The first two full training rollouts collected 8,192 decisions in 212.83 s,
approximately **38.49 decisions/s**, substantially below the short probe.
They took 231.69 s including setup/optimization/checkpoint intervals, with zero
GPU allocation. This is a live shared-machine, stochastic-training measurement;
it does not isolate CPU contention from extra physical/contact workload. Budget
the full endpoint from its measured training rate, not the earlier probe alone.

The fixed **262,144-decision** endpoint completed across two CPU segments in
**3,941.53 s of training-worker time**, or **66.51 optimized decisions/s**. It
returned 265,176 valid transitions; 3,032 belonged to an unoptimized partial
rollout at the first time limit. The complete admitted scopes took 36m45.05s
(including prerequisite work) and 30m47.76s. Peak host RSS was respectively
2,368,140 / 2,754,344 KiB, with **zero GPU allocation**. Summed native collector
step wall time was 1,612.67s; that narrower timer excludes inference, resets,
optimization, preservation checks and checkpoints. Shared-machine load varies.
This is measured learning throughput, not evidence of improved recovery;
physical endpoint evaluation is recorded separately in progress.

## Viewer and simulator preparation, 2 November

Additional 2 November measurement: the 27-run recovery viewer exports 17,533
frames into 156.6 MB standalone HTML in 23.43 s. Metadata repair, browser checks,
native physics fixture and initial CPU Warp conversion together took 54.40 s and
2,413,200 KiB peak host RSS with zero project VRAM. The exact native fixed-input
fixture achieved 1,389 physics steps/s including recording/assertions; that is
not end-to-end RL throughput. CPU Warp array estimates are 15.51 MB for one world
and 24.33 MB for sixteen, excluding GPU contexts, compiler and allocator overhead.
The native 1e-8 solver tolerance is explicitly restored after conversion; the
backend's 1e-6 default would change the comparison. The completed fixed-input GPU
probe reached **527 / 2,008 / 7,321 aggregate physics steps/s** at 1 / 4 / 16 worlds,
or **48.4 / 184.9 / 683.3 control intervals/s** including input transfers and
validation copies. Cold first-step compilation took 100.49 s; peak whole-device
VRAM was **748,683,264 bytes**. This is cloned-world physics throughput, not RL
throughput. Fixed-input poses diverged substantially from native by 2 s, despite
small first-step errors; live-feedback compatibility remains to be checked.
The successful CPU-review/GPU scope took 2m22.81s and 1,921,380 KiB peak host RSS.

## Daytime pacing, 1 November

The **1 November evening live pacing test** is recorded separately in
[progress](progress.md). Three 1 ms-pause attempts stopped on GPU telemetry
timeouts despite staying below 0.87 GB VRAM; extra host RAM and a selective query
did not resolve those failures. The **5 ms work / 10 ms synchronized pause**
test then completed **20,000 batch-32 updates plus validation in 533.90 s**,
with **18,390 yields / 193.59 s measured sleep**, **0.862 GB peak whole-device
VRAM**, and **3,407,284 KiB peak host RSS (3.49 GB)**. The admitted scope lasted
9m23.90s and ended normally at 21:49:39. The user reported: “all fine, didn't even
notice.” Shared CPU contention varied substantially, so these timings are not a
controlled estimate of pause overhead. The test checkpoint was not physically
evaluated or promoted. Evidence:
`artifacts/verification/paced-responsiveness-20261101/completed-10ms.json`.

The user's subsequent **20 ms work / 5 ms pause** test stopped on a telemetry
timeout after **2,000 saved updates in 25.87 s of the learning loop**. The entire
admitted scope lasted 1m6.93s including loading/cleanup, with **3,353,384 KiB peak
host RSS (3.43 GB)** and the same **0.862 GB VRAM peak**. It recorded 777 synchronized
yields / 4.097 s measured sleep by that checkpoint. This is a monitoring failure,
not evidence of subjective desktop lag or a completed throughput benchmark.
See `artifacts/verification/paced-responsiveness-20261101/result-20ms-5ms.json`.

## Frozen exploration and contact audit, 1 November

The 96-trial command-noise probe recorded **66,023 valid control intervals**
across calm/tiny/gentle sequences. Its first bounded CPU scope ended at the
declared timeout after 85 completed trials: 58,728 intervals in 1,740.84 s,
or **33.74 recorded control steps/s**, including setup and shared-machine
contention. This is recording throughput, not GPU training throughput. The
episode-boundary continuation and all validations took another 160.08 s after
admission. Peak host RSS was 2.10 GB and 2.63 GB respectively; both scopes observed
zero owned GPU allocation. Queue waits are additional and are not model runtime.
All saved actions were independently reproduced from the frozen checkpoint and
seeded noise. See `artifacts/fullbody/exploration-probe-20261101`.

The native contact-clearance audit of two recorded 16-second runs took **7.56 s**
and 1.09 GB peak RSS on CPU. It restores collision geometry and reads recorded
solver forces; it does not resimulate dynamics or train a policy. The episodic
readout-search preflight took 7.47 s and 0.96 GB peak RSS. The complete episodic search then ran 252,071 valid control steps in 4,428.43 s
(**56.92 steps/s**). Its training plus 12-trial development/validation scope took
1 h 17 m 2.70 s after admission and peaked at 2.10 GB RSS, with zero owned VRAM.
The candidate failed calm development gates; these costs do not establish how
much compute will learn robust recovery. See `docs/progress.md`.

The smaller centred-direction follow-up simulated **99,249 new control intervals
in 1,396.22 s (71.08/s)**, reusing 15,320 verified parent intervals without counting
them as new work. Training plus the first development screen took **25m36.65s**,
peak 1.88 GB host RSS, zero owned VRAM. Its separate 50-trial expansion and plotting
took **4m7.18s**, peak 2.14 GB, zero VRAM. It passed the first screen but failed the
broader gentle-sequence gate; a cheap successful screen was insufficient evidence.

The fixed **300k→350k imitation continuation** on unchanged data took **157.84 s**
for 50,000 batch-32 updates plus validation, excluding load/admission. Live GPU
preflight, training, and twelve physical development trials together took
**4m51.74s after admission**. The scope reached its 5 GiB host cap without failing.
The trainer's allocator cap was 2,000,000,000 bytes; the measured conservative
whole-device VRAM peak was **861,929,472 bytes (0.862 GB)**. This is neural training
on recorded trajectories, with CPU physics, not GPU simulation throughput.
Validation imitation MSE improved 2.48%, but physical screening failed. More
unchanged-data updates are therefore not an established route to better recovery.

The final 12-run viewer/six-video build and browser verification took **4m24.72s**
after admission, peak **1.66 GB** host RSS and zero owned VRAM, using software
rendering. Six 640×480 native clips took 10.89–49.23 s each depending on duration
and host contention. The 7,120-frame standalone viewer exported in 9.11 s and is
38.0 MB. These are recorded-state replay costs, without live policy execution.

## Full-body CUDA measurement, 30 October

The afternoon **paced daytime integration check** used the 10 GB allowance with
a below-9 GB watchdog target and a 2 GB PyTorch allocator cap. Two tiny trainer
runs (32 imitation updates and 256 PPO decisions) completed in a **58.58 s admitted
scope**, peaking at **866,123,776 bytes whole-device VRAM** and the **4 GiB host RAM
cap**. They performed 58 and 173 synchronized yields, respectively. Their longest
measured blocks were about 1.01 s and 0.89 s including host/startup work: the 5 ms
work target is cooperative, not a latency guarantee. This validates execution
and yielding, not a new policy or training-throughput estimate. Evidence:
`artifacts/verification/paced-trainers-20261030/report.json` and runtime
`20261030T172210-3663865.jsonl`.

The first 700-muscle graph imitation run completed **10,000 batch-32 updates plus
validation in 57.57 s**, excluding load/admission time. CUDA physics is not used:
this measures neural training on recorded CPU teacher trajectories. AIRA admission
added about 3m15s; the admitted scope lasted 1m16s and peaked at 3,989,168 KiB RAM,
close to its 4 GiB cap. The GPU watchdog's conservative whole-device memory upper
bound peaked at **857,735,168 bytes**. The framework allocator was capped at 2 GB.
These costs apply to the exact compiled two-round graph and 3,601→700 interface,
not a biological whole-brain simulator. See
`artifacts/imitation/fullbody-graph-10k` and runtime
`20261030T023339-1039683.jsonl`.

The full-body CPU batch of 40 physical teacher diagnostics and 50 eight-second
teacher-data episodes took **8m44s** after admission and peaked near **3.15 GB**
scope RAM with zero monitored VRAM. It produced 16,000 training and 4,000
development-validation action labels. At that stage full-body RL throughput and
recovery remained unmeasured; offline imitation speed is not RL speed.

The first completed full-body PPO smoke run then measured **2,048 environment
steps and four learning updates in 16.47 s** (about **124 steps/s**, excluding
environment/model initialization). It used one CPU MuJoCo environment and CUDA
for the actor/critic. This was only a short startup pilot: all exploratory
episodes fell, and paired deterministic development tests also all fell. Its
larger comparison/query batch peaked at a **903,872,512-byte** conservative
whole-device GPU bound. It does not establish the time required to learn recovery.

The subsequent grouped-controller PPO run completed **50,000 environment steps
in 468.37 s** (about **106.75 steps/s**, excluding initialization), with one CPU
environment and CUDA actor/critic updates. Its complete training and 80-trial
comparison batch took **12m52s** after admission, peaked at **3,594,316 KiB scope
RAM**, and stayed below a **889,192,448-byte** conservative whole-device VRAM
bound. Three of 28 gentle-push development trials reached the finite horizon;
this does not establish the compute required for reliable recovery.

The final conservative pilot completed **50,000 decisions in 340.21 s** (about
**147 decisions/s**): 49,999 valid physics transitions and one numerical-failure
terminal. Its full training/72-trial evaluation scope lasted **9m18s**, peaked at
**3,974,988 KiB RAM** and a **889,192,448-byte** conservative whole-device GPU
bound. It regressed on calm/back-shove tests. The current limitation is learning
quality and physical robustness, not reaching the 8 GB VRAM ceiling. These small
pilots do not estimate how much compute will solve the task.

The first articulated Three.js export measured **6.29 s** for **5,847 frames**
across 15 runs, yielding a **30.2 MB** standalone page with tendon graphics omitted.
All recorded actuation remains in the physics. Three skeletal native replays
(11.70, 12.10 and 5.34 s) took **19.21, 19.84 and 8.56 s** to render/encode,
respectively, at 640×480 / 25 FPS. The complete CPU presentation scope, including
software browser checks, peaked at **1,967,012 KiB RAM**, used zero monitored VRAM,
and took 1m15s after admission. These measurements include the fix to avoid
decompressing complete NPZ arrays on every replay frame.

The expanded final export contains **20,708 frames across 35 runs**, takes
**20.26 s** to export and occupies **97.8 MB** as a standalone page. Five new
software MP4 replays took **6.81–58.68 s** each for recordings of 4.42–35.88 s.
The complete presentation scope (including 36 tests, 80 native validation trials,
export, renders and an initially failing browser test) lasted **4m03s**, peaked
at **2,150,092 KiB RAM**, and used **zero monitored VRAM**. A 20-second follow-up
fixed the long-run camera fog and verified actual user-click video playback,
peaking at **1,037,012 KiB RAM** with zero monitored VRAM. Native motion was not
rerun or modified by that UI refresh.

## Measurements from the first overnight session

The CPU-only prototype now supplies initial evidence (2026-10-29). These numbers
apply to the pinned 100-muscle legs model and short reference-tracking episodes.

| Component | Observed cost | Scope |
| --- | --- | --- |
| Teacher + physical environment + trace capture | 575 control steps/s | Ten deterministic seeds; excludes startup and final compression |
| Environment stepping alone | 916 control steps/s | Same teacher evaluation |
| Software video capture | 24–48 s per 3.52 s episode | OSMesa 640×480 at 25 FPS; no GPU |
| Fly graph | 121 MB incoming CSR; about 0.90 GB peak process RAM in benchmark | 138,639 nodes, 15,091,983 edges; scalar activity, two rounds |
| Graph forward, batch 1 | 25 ms median | Short CPU synthetic benchmark, two threads |
| Graph optimizer update, batch 8 | 98 ms median | Same short benchmark |
| Compiled graph forward, batch 1 | 1.06 ms median | Same controller, verified dependency reduction |
| Graph continuation | 329.6 s for 33,000 additional updates and validation | Batch eight; reached 5/10 validation completions |
| Long-walk graph refinement | 588.8 s for 30,000 additional updates and validation | Batch eight; selected 100k checkpoint later completed 14/20 fresh-seed 11.70 s walks |
| Additional refinement | 125.0 s for 20,000 updates and validation | Regressed on development long walks; checkpoint not selected |
| Detailed-body software replay, viewport-sized buffer | 178 ms median/frame | Fast preset, 640×480, ten frames; excludes encoding and simulation |
| Room-only semantic image | 1.87 ms median/frame | 256×256, five frames; no human mesh or physical stepping |
| First graph imitation | 68 s for 1,000 updates plus validation | Batch eight; did not produce stable walking |
| MLP imitation baseline | 7.63 s for 5,000 updates plus validation | Batch 64; completed 6/10 held-out episodes |

Daytime disturbance work added a measured **112.93 s** to collect 11,002 perturbed
teacher-query labels and **172.47 s** for 5,000 batch-eight updates plus validation.
The complete collection/refinement/paired-evaluation job took **11m10s** under
shared-machine load, peaked at approximately **1.85 GB resident RAM**, and used
**zero monitored VRAM**. These are CPU imitation costs, not RL estimates. Different
loads and execution settings materially change throughput; two policy threads
are pinned for comparisons with the selected graph checkpoint.

All measured jobs used **zero intentional GPU allocation**. The largest observed
software-rendered teacher job used about **1.92 GB RAM**. AIRA admission waits are
additional shared-machine latency and are excluded from the compute timings.
These measurements do not establish RL throughput, larger neural-state memory,
full-body control cost, or interactive rendering latency. See
[reproduction](stage0-reproduction.md), [graph pilot](graph-pilot.md), and
[progress](progress.md) for provenance and limitations.

## Full-body preparation measurement

Evening preparation also reproduced the **700-muscle full-body teacher** with
3,601 observation values and 85 joint coordinates. One 176-step / 3.52 s calm
walk took **1.96 s** inside the rollout loop: **89.8 control steps/s** including
teacher inference/capture, **198.9 steps/s** for physics alone. Inference took
0.992 s and physics 0.885 s. This short trial is an initial measurement under
shared-machine load, not an RL throughput benchmark or robust gait evaluation.
The combined 24-test/teacher-smoke scope peaked at approximately **2.33 GB RAM**
within a 3 GiB cap, with **zero VRAM**. The earlier 512 MiB native-rig audit was
OOM-killed at its own cap; its 2 GiB retry succeeded at about 0.88 GB peak RAM.
Full-body assets add a 223,978,082-byte teacher archive. See the
[full-body result](../artifacts/fullbody/teacher-smoke-20261029/result.json).

At that evening preparation milestone, CUDA installation/device checks and
full-body fly learning were still pending. They subsequently completed; use the
30 October measurements above. Do not extrapolate CPU legs costs to full-body RL.

## Units and accounting

- A **GPU-hour** means one allocated GPU for one wall-clock hour. Four GPUs running
  for ten hours consume forty GPU-hours. GPU-hours on different hardware are not
  equivalent amounts of work.
- An **environment step** means one action/observation decision for one simulated
  body. It may contain several physics substeps and many neural updates.
- Aggregate steps across a batch are different from iterations of the training
  loop.
- **Development time** includes integration, debugging, and evaluation. It is not
  uninterrupted training time.
- A **single attempt** is different from a project budget covering several seeds,
  model variants, and failed configurations.

CPU physics, rendering, or neural computation may limit throughput while a GPU is
allocated. Track utilization and component timings rather than inferring speed
from the GPU model alone.

## Historical experiment estimates

These were early estimates for selected circuits or simplified neural models,
reusing existing movement controllers when possible. Allow **1–3 weeks of shared
setup** before the additional development times in this table.

| Idea | Steps per substantial attempt | GPU-hours per attempt | Additional development |
| --- | --- | --- | --- |
| Taste-to-hand | 0–2M if grasp adaptation is needed | 0–20; CPU may suffice for small tests | 3–7 days |
| Grooming | 5–30M | 20–150 | 2–4 weeks |
| Odor-guided navigation | 10–100M | 50–400 | 3–6 weeks |
| Evasive/dodgeball movement | 20–200M | 100–800 | 4–8 weeks |
| Cup-choice learning, arm reused | 1–10M | 10–100 | 2–4 weeks |
| Body adaptation | 20–200M per variant | 100–1,000 per variant | 4–10 weeks after a working task |
| Direct muscle control, ambitious scope | 100M–1B+ | 1,000–10,000+ | 3–6+ months, possibly two researchers |

The early visual-hand estimate was **20–150 GPU-hours and 2–4 weeks** for four to
six cues, rising to **50–300 GPU-hours total and 3–6 weeks total** for richer
transitions and varied moving cues. The standalone hand is no longer the first
milestone.

An early room estimate was **200–1,500 GPU-hours and 5–10 weeks**, with roughly
30–200M environment steps, assuming substantial reuse of a capable locomotion
controller. That estimate must not be treated as a guarantee for the selected
project's more demanding fly-network motor-learning goal.

For multi-seed research comparisons and several baselines, the earlier allowance
was **3–10 times** a pilot's compute. This is a budgeting heuristic, not a fixed
multiplier. Decide the experiment matrix after initial measurements.

## Current project's budgeting approach

Teacher reproduction and an initial graph walking attempt were achieved in the
first overnight session on CPU. Stable sustained walking, controllable motion,
RL throughput and combined visual control remain unmeasured. Use the next nights
to narrow those costs before fixing the entire project's compute allocation.
The original **1–2 week** feasibility allowance was a planning envelope, not time
that must be spent after a milestone has already been reached.

An illustrative allocation for the chosen curriculum is below. These are proposed
work-package envelopes for a small number of attempts, not additional promises on
top of the historical table. They assume a working differentiable model and a
usable teacher; a full-graph implementation may exceed them.

| Package | Indicative allocated GPU-hours | Main uncertainty |
| --- | --- | --- |
| Baseline reproduction and profiling | 5–30 | Checkpoint/model compatibility and environment setup |
| First fly-policy walking skill | 50–500 | Graph trainability, decoder, imitation quality |
| Run/turn/stop/transition repertoire | 100–1,000 | Motion coverage and balance during transitions |
| Visual room navigation and avoidance | 100–1,000 | Rendering throughput, exploration, preserving motor skills |
| Impact recovery | 50–300 | Contact dynamics and disturbance curriculum |
| Post-impact gestures | 20–200 | Hand reachability and combined balance |

The approximate sum is **325–3,030 GPU-hours**, before broad sweeps or an extended
reimplementation/research detour. It is an order-of-magnitude planning envelope,
not a runtime prediction. A preliminary calendar allowance of **roughly 2–4
months for one experienced developer/researcher** is conditional on passing the
first motor-learning gate. A difficult whole-brain or spiking implementation can
push the project beyond that range.

The method precedent found later in the conversation makes teacher-guided
initialization more concrete. It does not establish a numerical speedup for our
body, hardware, or task. Do not discount compute by an invented factor.

## Hardware tiers

**Current local authorization (updated 2026-10-30):** unthrottled RTX 5080 compute
uses 00:30–08:30 Europe/Tallinn and at most 8 GB aggregate project VRAM. Paced heavy
daytime training is also permitted below 10 GB, with frequent synchronized GPU
yields; modest CPU/light GPU work and rendering remain allowed. The larger
hardware options below remain planning estimates, not available or authorized
resources. See [overnight operation](overnight-operation.md) for alarms, shutdown,
and monitoring requirements. Begin with CPU or small workloads that fit this limit.

| Scope | Proposed hardware to assess |
| --- | --- |
| Data inspection, reference playback, small circuit tests | Modern CPU, 32–64 GB RAM; GPU useful for rendering/training |
| Reduced graph and first motor/control prototypes | One NVIDIA GPU with 24–48 GB VRAM, 16–32 CPU cores, 64–128 GB RAM |
| Full graph with substantial training state | Start evaluation with access to an 80 GB GPU; scale only after measuring |
| Several experiments concurrently | Multiple suitable GPUs, enough CPU workers and RAM for each job |

The full-graph precedent reports using A100 80 GB hardware. This is evidence about
that implementation, not a minimum hardware specification for ours.
[FlyGM implementation details](https://arxiv.org/html/2602.17997v3#A1)

A 24 GB GPU is a reasonable development option for reduced models. It has not
been established as sufficient for full-connectome recurrent training. More GPUs
also do not automatically solve per-device memory limits.

Begin with about **100 GB free SSD space** for code, model assets, processed data,
checkpoints, and limited recordings. Expand according to actual replay/log usage.
Avoid recording every neural state or every video frame by default.

## Visualization and recording allowance

The [visualization plan](visualization-plan.md) introduces review during the first
motor experiments. A rough development allowance is **3–7 days** for a basic
recorder, selected-episode videos, and review index; **another 1–2 weeks** for a
synchronized replay inspector and local interactive controls; a remote/browser
demo may require **another 1–3 weeks** depending on rendering and latency needs.
These are provisional implementation estimates, distinct from RL training time,
and some work can proceed alongside the training stages.

Budget evaluation and audience rendering separately from required actor-image
generation. On shared hardware, initially target no more than roughly **5–10%**
extra training wall time for routine review jobs, then adjust from measurements.
Use a bounded evaluation queue and render selected episodes, with high-quality
exports generated on demand.

Storage examples for one minute (uncompressed tensors and encoded video):

- 64×64 RGB at 20 observations/s is about **14.7 MB** at uint8 or **59 MB** at
  float32. Preserve the actual tensor dtype when an exact input record is needed.
- A 5 Mbps audience video is about **37.5 MB**. This is an illustrative bitrate,
  not a quality guarantee.
- Body/action traces scale with state size and recording rate. Full neural-state
  histories can be much larger; save selected summaries and occasional snapshots.

Propose a bounded **10–20 GB initial review-artifact allowance** within available
storage, then measure usage. Retain manifests and compact metrics broadly; keep
large exact-input/replay records for selected failures, comparisons, and bookmarks.
Do not automatically delete bookmarked runs or their required checkpoint/assets.

A real-time demo needs a separate single-character latency benchmark. High batched
training throughput does not guarantee responsive swatter interaction.

## Memory intuition

These are arithmetic illustrations, not implementation measurements:

- A dense float32 matrix for 166,000 neurons is about
  `166000 × 166000 × 4 ≈ 110 GB`. Use sparse connectivity.
- One float32 state value per neuron over 64 environments and 1,000 saved time
  steps takes `166000 × 64 × 1000 × 4 ≈ 42.5 GB`.
- A graph model with multiple channels per neuron needs correspondingly more
  state. Gradients, intermediate values, optimizer state, physics, and rendering
  consume additional memory.
- Connectivity can be shared between environments, while dynamic state must be
  maintained separately. Verify whether an implementation actually shares it.

Inference memory and recurrent training memory are different budgets. Candidate
optimizations include shorter training sequences, fewer channels, smaller batches,
recomputation/checkpointing, and selected circuits. Each change may affect learning
and needs a measured reason.

## Throughput intuition

### Measured 31 October continuation

The grouped articulated actor completed **50,000 additional imitation updates**
(batch 32, 52,189 CPU-resident training frames) in **192.25 s** on the guarded
RTX 5080. This is repeated supervised minibatch work, not 1.6 million new physical
transitions. Its combined training, CPU development evaluation and viewer scope
took **14m37.30s after AIRA admission**, reached its 4 GiB host-memory cap, and
peaked at **861,929,472 bytes** conservative whole-device VRAM. Framework allocation
remained limited to 2 GB. See the runtime record and exact artifacts in progress.md.

The three rejected physical PPO pilots used 16,384 / 16,384 / 32,768 decisions;
their trainer walls were **146.94 / 152.05 / 326.45 s**. The associated scope peaks
were **916,455,424** and **828,375,040 bytes** whole-device VRAM. These measurements
demonstrate execution cost, not successful RL recovery. CPU MuJoCo still performs
physics; GPU use accelerates neural operations only. A separate CPU teacher
postprocessing job was killed at its 3 GiB host cap and was repaired by running
one model-heavy worker at a time. Shared AIRA admission waits are additional.

### Measured biomechanics pilots, 1 November evening

Both runs used synchronized **5 ms work / 10 ms pause** daytime pacing, a
2 GB framework allocator cap and the aggregate-device watchdog. Peak VRAM below
is the conservative whole-device bound, including driver/other allocations.

| Fixed endpoint | Actual learning workload | Trainer time | Admitted scope | Peak host RSS | Peak VRAM |
| --- | --- | --- | --- | --- | --- |
| Centroidal critic/objective PPO | 24,576 decisions, 24,575 valid transitions; 24 rollout updates, 61 actor minibatches | 504.99 s | 8m47.86s | 3,549,008 KiB | 933,232,640 bytes |
| Impulse-data imitation 300k→310k | 10,000 minibatch updates, batch 32; 60,989 available data rows | 501.44 s including validation | 8m53.91s | 4,017,616 KiB | 882,900,992 bytes |

The PPO rate is about **48.7 decisions/s**, including learning and pacing, with
native CPU physics and aligned balance sampling. Its one invalid transition was
rejected and recorded. AIRA queue waits are additional. These are execution costs,
not evidence of recovery: **both endpoints failed their complete retention gates**
and the 300k parent remains selected. The 40-trial physical teacher data collection took
517.15 s in its loop, yielding 11 qualified episodes / 8,800 rows. The teacher's
strong lateral failures limit what this data branch can teach.

The two initial physical screens plus expanded candidate comparison produced
**74 new development recordings**, reusing checksum/state/force-verified parent
recordings. The first CPU scope stopped on a post-fall diagnostic error after
11m54.06s (2,774,352 KiB host RSS); the repair/remaining-trials/review scope finished
in 2m30.75s (3,033,040 KiB). The final 16-run viewer export/browser check took
24.18s (1,829,104 KiB). All three supervised CPU scopes recorded zero project
VRAM. The incomplete diagnostic attempt is retained separately and is not another
completed trial or a recovery success.

### Conditional scaling

For an aggregate end-to-end throughput of `S` environment decisions per second:

`wall-clock hours ≈ total environment decisions / S / 3600`

Examples for 100M decisions:

| Aggregate throughput | Approximate elapsed time |
| --- | --- |
| 100 decisions/s | 11.6 days |
| 1,000 decisions/s | 27.8 hours |
| 10,000 decisions/s | 2.8 hours |

These examples apply when the measured throughput includes the relevant neural,
physics, and learner work. If measured during rollout alone, add training time.

At a hypothetical 50 Hz action rate, 1M decisions represents about 5.6 hours of
aggregate simulated experience. This does not specify the required physics or
neural timestep. Several clocks may need to be synchronized explicitly.

## Benchmark before scaling

Record the following for each candidate implementation:

1. Exact body/model/data versions and neural architecture.
2. CPU/GPU model, RAM/VRAM, numeric precision, and process/thread counts.
3. Physics timestep, action interval, neural updates, and visual update rate.
4. Number of parallel environments and policy training sequence length.
5. Physics-only throughput.
6. Neural forward-pass and training-update time, including state handling.
7. Actor-image generation and preprocessing time.
8. Combined training throughput, peak memory, compilation/setup overhead.
9. Real-time factor for one interactive demo, separately from training throughput.
10. Learning progress on the same small walking task.

Batching may improve training throughput while leaving single-character latency
poor. An offline video is a separate deliverable from an interactive demo.

## Main risks to the estimate

- Missing or incompatible running/turning/transition assets.
- FlyGM implementation unavailable and requiring reproduction.
- Graph state or sparse operations dominating training cost.
- CPU physics limiting a nominally GPU-based learner.
- Recurrent-policy integration and unstable optimization.
- Rendering the policy view in every environment.
- Full-body contacts and arm gestures requiring more balance training.
- Learning new tasks degrading previously acquired motor skills.

A successful first walking gate narrows several of these risks. A failed gate is
useful evidence: inspect the teacher, data, observations, optimization, and
throughput before expanding the scene or purchasing more compute.

## Workspace execution convention

When implementation begins on the current machine, follow the user's workspace
instructions:

- Prefix potentially heavy commands with `aira confine --`.
- Put temporary work in a task-specific subdirectory under `/home/mark/tmp`.
- Do not use `/tmp` for task files.

Sandbox write restrictions may still apply to that temporary location. Use the
normal tool approval mechanism if access is required. The documentation work did
not create temporary files or run heavy jobs.
## 2 November: explicit balance-input pilot

The new actor adds 35 measured values and **35,840** trainable sensory-projection
weights while freezing the existing actor. It retains the compiled fixed graph
and 138 independent commands expanded to 700 physical muscle channels. This is
not a resource estimate for a recurrent or spiking simulation of the entire fly.

| Measured scope | Wall time | Peak host RSS | Peak project/whole-device VRAM |
| --- | --- | --- | --- |
| CPU tests, native parity, preservation archive and optimizer smoke | 5m31.41s | 2,095,332 KiB | 0 project bytes |
| Fixed 65,536-decision unpaced GPU pilot | 15m59.12s admitted; 942.32s learning loop | 3,205,284 KiB | 847,249,408 bytes, conservative whole-device bound |

The GPU pilot used a 5 GiB AIRA host cap, 2 GB framework allocator cap and the
overnight aggregate watchdog/cutoff. Its measured end-to-end learning rate was
69.55 control decisions/s, including native simulation and optimization. At that
rate one million decisions would take about four hours, **if throughput stayed
similar**; this is an extrapolation, not authorization or a demonstrated route to
robust recovery. Physical evaluation cost and outcomes are recorded separately
in progress. Low VRAM use does not establish that longer training will succeed.

The subsequent correction-data pilot required **6m43.50s CPU** to collect 48
training diagnostics. After the GPU fit was stopped by a telemetry timeout,
the 6,000-update CPU continuation took **489.35s** in the training loop, about
**12.26 updates/s**, plus data-loading and resume checks. The full CPU continuation
job took **9m25.68s**, peaked at **2,218,696 KiB** host RSS and used zero GPU memory.
Its fixed endpoint failed wider physical gates, despite lower label error.
The interrupted GPU attempt peaked at **884,998,144 bytes** whole-device usage;
unavailable telemetry caused a stop rather than allowing unmonitored work.

The [Warp feasibility check](../ops/mjwarp-feasibility-20261102.md) and eight
one-world live-feedback comparisons are complete. Isolated, hashed package
installation took **16.72s**, **434,508 KiB** host RSS. Cold first-step compilation
took **100.49s**. Warm fixed-input throughput at 1/4/16 cloned worlds was
**527/2,008/7,321 aggregate physics steps/s**, or **48.4/184.9/683.3 control
intervals/s** with transfers and checks. The 16-world model/data arrays occupy
24.33 MB; measured whole-device peak was **748,683,264 bytes**, including desktop
and driver overhead. This is not end-to-end learning throughput.

The separate eight-case live-feedback scope took **2m00.21s**, peaked at
**1,811,112 KiB** host RSS and the same **748,683,264-byte** whole-device bound.
Its controller inference and copying remain serial. Calm examples complete, but
push outcomes differ across backends; native acceptance has not been replaced.
See [GPU simulation](gpu-simulation.md) for compatibility limits, full costs,
reset/measurement prerequisites and the subsequently verified daytime path.

The frozen-gait supervised balance fit also failed its physical gate. Its GPU
attempt stopped on unavailable telemetry at update 512, peaking at
**754,974,720 bytes** whole-device VRAM. A verified optimizer/RNG continuation
finished the declared 4,096 endpoint on CPU: **72.72s** for the remaining fit
and reload, **3m55.71s** including physical screening, **2,103,872 KiB** peak host
RSS and zero GPU allocation. These small jobs fit comfortably in memory; their
failed calm gates show that memory capacity is not the current learning obstacle.

## 2 November: paced independent GPU worlds

The four/sixteen-world feedback and isolated-reset diagnostics passed with actual
5 ms work targets and synchronized 10 ms pauses. Their complete AIRA scopes took
**44.04 / 55.00 s**, with **1,657,152 / 2,061,564 KiB** peak host RSS. Both peaked
at **778,043,392 bytes** whole-device VRAM. Recorded loops achieved **52.70 /
124.05 aggregate control decisions/s**, including CPU batched graph inference,
transfers, contact sampling and recording. These are neither optimizer-inclusive
training rates nor a speedup measurement against a matched native trainer.

The preceding corrected CPU-bank/pacing preparation scope took 39.64 s and
1,494,796 KiB RSS. It produced twenty independent initial states, exact observation
comparisons and real CUDA timing/sleep evidence. The sixteen-world physics step
measured 2.217 ms median, 2.450 ms p95 and 2.721 ms maximum using CUDA events;
minimum observed pause was 10.021 ms. Host block times include scheduling and
compilation and are recorded separately. See [GPU simulation](gpu-simulation.md)
and [progress](progress.md) for limitations and preserved failed preparations.

## 2 November evening: completed fitting and paced PPO measurements

The independent force-cued teacher fit completed 4,096 CPU updates in **80.52s**.
Its fitting, 62 native evaluation trials, analysis, two standalone viewers and
browser checks occupied one **22m37.4s** bounded scope, with zero GPU allocation.
Host peak reached the 3 GiB scope cap during browser/export work without an OOM
exit. The fit's separate recovery gates pass; this is a modest development gain,
not robust large-impulse control. See the complete comparison in progress.

The next fresh vector-PPO segment optimized **81,920 decisions in 28m54.1s**
admitted wall, with **2,004,100 KiB** peak host RSS and **809,500,672 B** peak
whole-device VRAM. It returned 85,856 valid physical decisions; the final 3,936
were collected but not optimized before the time budget. Thus this segment
delivered approximately **47 optimized decisions/s**, distinct from the faster
record-only benchmark. All original actor weights remained frozen; it is an
incomplete 131,072 target and must not be evaluated as a selected endpoint.

The 5/10 ms daytime pacing produced 29,041 synchronized pauses totaling 310.52s,
minimum 10.018 ms; CUDA physics steps peaked at 2.80 ms. Initialization/host-block
times can exceed the work target and are reported separately. Its continuation
adds timing-only instrumentation: an early 4,096-decision update spent about
40.74s collecting transitions, 0.52s fitting the critic and 17.93s on actor updates
and preservation checks. These are observations under current machine load,
not guarantees or extrapolations of unpaced overnight throughput.

## Later 2 November measurements

The completed input-adapter PPO's final native review, selected upper-body
interventions and two viewers take **12m52.55s CPU**, peak **3,724,048 KiB** host
RSS under 4 GiB, zero GPU. The new graph-readout qualification takes **6m2.87s**
including eight native parity episodes and actual optimizer/RNG continuation;
peak **1,523,528 KiB**, zero GPU. Its full 4,096-update fit takes **59.33s**, and
the endpoint, 62 native trials and 17-run viewer take **14m21.66s** combined,
peak **3,143,872 KiB**, zero GPU. Detailed results and limits are in progress.

The readout/coordinated-exploration GPU prerequisite batch takes **3m10.79s**,
peak **2,536,532 KiB** host RSS and **775,946,240 B** whole-device VRAM. It includes
1,216 GPU observation/reset-check decisions plus two independent 768-decision
optimizer/continuation smokes. These are engineering checks, not learning
benchmarks or candidate recovery scores. Pacing remains 5 ms work targets and
synchronized 10 ms pauses; measured physics blocks remain below 2.5 ms.

The first covariance smoke includes cProfile overhead. Its 33.0s process profile
identifies 6.0s sleeping, 5.85s in eight preservation checks, 6.50s cumulative
policy calls and substantial startup/import time; these categories overlap.
It cannot be extrapolated directly to long sixteen-world throughput. The new
262,144-decision readout continuation will record actual collection, critic,
actor/preservation, pacing and VRAM measurements per bounded segment.

## 3 November evening: native recovery and delayed-fall diagnostics

All measurements below are completed CPU scopes, with **zero GPU allocation**.
They include helper startup and review overhead where applicable; they are not
matched simulator-throughput benchmarks.

| Work | Admitted wall time | Peak host RSS |
| --- | ---: | ---: |
| Fixed 4,096-update teaching fit, admission, native screening and 22-run viewer | 5m21.13s | 3,991,816 KiB |
| Four-case reproduction of the fitted training examples | 48.81s | 1,258,444 KiB |
| Saved-state toe/heel audit, 14 recordings | 18.06s | 1,168,664 KiB |
| Delayed action/impact-cue attribution for 111/114 | 14.16s | 514,664 KiB |
| Forty 30-second native endurance runs | 15m52.88s | 2,617,124 KiB |
| Endurance force/contact review and nine-run browser-checked viewer | 1m15.39s | 2,920,812 KiB |
| Twelve recovery-start states, full replay and repeated-state verification | 41.88s | 1,100,484 KiB |
| Actual spatial-covariance PPO 512→768 update/resume qualification | 1m22.41s | 2,183,616 KiB |

The teaching endpoint failed physical gates despite its short fitting time.
Longer observations also reveal falls hidden by a 16-second horizon. These costs
therefore bought diagnostic evidence, not a new robust controller. The fresh
262,144-decision recovery-start experiment is still active under a 4 GiB CPU cap;
its final throughput, physical outcomes and total cost remain unmeasured.

The first recovery-start segment subsequently reached its ordinary deadline:
**155,648 optimized decisions / 5,105.38 s**, about **30.5 optimized decisions/s**,
with 159,384 returned learner transitions and 27,220 separately counted replay
initialization decisions. Total admitted scope **1h25m27.01s**, peak
**2,092,992 KiB** host RSS, zero VRAM. The full 262,144 endpoint did not fit in the
initial estimate; its valid optimizer/RNG continuation is active. No final
learning or recovery outcome has been measured yet. CPU contention and changed
episode/reset costs are possible contributors to rate variation; these numbers
do not establish a causal performance diagnosis.

The continuation completed the remaining **106,496 optimized decisions in
1,132.89 s** (about 94.0/s), admitted scope **19m7.29s**, peak **2,865,268 KiB**,
zero VRAM. Across both segments: **262,144 optimized / 265,880 returned learner
decisions**, plus **44,790 initialization replay decisions**, zero training
numerical terminals, **1h43m58.27s** summed trainer time (about 42.0 optimized/s).
The large segment-rate difference is measured; its cause was not isolated.
The completed initial physical review, analysis, export and 22-run browser check
took **2m21.59s** after memory admission, peak **3,325,276 KiB**, zero VRAM.
This endpoint failed validity after a calm collapse, so none of these costs
establish a newly qualified controller.

The following frozen credit diagnostic collects **8,192 decisions in 93.98 s**
(plus 1,470 replay initialization decisions), with no optimization or GPU work.
Its full collection scope takes **1m41.99s**, peak **1,444,924 KiB**. A JSON index
serialization error occurs after all physics/arrays are saved; analysis is
repaired from those arrays without additional simulation. The subsequent
plot/browser review takes **37.68s**, peak **1,548,368 KiB**. The separately queued
NumPy-only JSON repair is small enough for a 256 MiB cap. These are diagnosis
costs, not a learning throughput or recovery improvement measurement.

The lambda=1 engineering qualification passes 152 tests and actual 512→768
updates in **1m44.41s**, peak **2,278,856 KiB**, zero VRAM. Its 1,680 initialization
decisions are additional to the 768 optimized learner decisions. The actual
discounted-return, artificial-truncation, collapse, checkpoint and RNG checks
qualify implementation only; the separate fresh 262,144 learning endpoint is
now active and has no physical outcome yet.


## Longer-credit partial training segment, 3 November

The lambda=1 recovery-prefix segment reached **131,072 optimized decisions** in
**5,086.24 s** (25.77/s), ending normally at its deadline. It returned 135,168
valid decisions, with 4,096 discarded before optimization at shutdown, plus
22,680 separately counted replay initialization decisions. Zero numerical
terminals. The full admitted CPU scope took **1h24m58.71s**, peaked at
**2,103,972 KiB** host RSS under a 4 GiB cap, and observed zero project VRAM.
This is a partial endpoint under varying shared-machine load; it does not isolate
the effect of lambda or establish physical improvement. Continuation is bounded
separately. Evidence: `artifacts/recovery/prefix-long-credit-20261103/training-restart-1/result.json`
and runtime `20261103T221223-3456436.jsonl`.


### 4 November native recovery iteration measurements

These are observed local CPU jobs with zero project VRAM, not GPU projections.
Admission waiting is additional to the admitted runtimes below. Host contention,
episode composition and reset overhead differ, so these timings do not isolate
the effect of a learning setting.

| Completed work | Measured cost | Result |
| --- | --- | --- |
| Lambda=1 prefix endpoint, 262,144 optimized decisions | 9,739.52 s summed trainer time across two valid segments (~26.9 optimized decisions/s); continuation scope peak 2,593,888 KiB | Rejected native calm/tiny gates |
| Native endpoint screen + 22-run replay/browser export | 250.10 s; peak 3,017,952 KiB | Twelve new physical recordings, baseline replays reused |
| Foot-feature diagnostic on eight saved training recordings, corrected v3 | 6.40 s admitted scope; peak 411,280 KiB | No new simulation, optimizer or controller |
| Larger actor-batch 3,072→4,096 engineering qualification | 146.36 s; peak 2,359,800 KiB | Actual updates/resume, 159 tests and target checks pass; engineering actors unselectable |

The larger-batch endpoint subsequently completed: 262,144 optimized decisions in
3,109.61 trainer seconds (~84.3/s), admitted scope 3,118.86 s, peak 2,799,656 KiB,
zero project VRAM. Its native gates failed. Review and 24-run export cost 212.21 s,
peak 3,055,220 KiB. Candidate-specific saved fall capture cost 5.84 s, 683,884 KiB.

The new eight-coordinate actor's native zero-conversion qualification cost
39.30 s admitted / 35.65 s script time, peak 1,354,336 KiB, zero VRAM. Four new
zero-actor recordings matched saved baseline states/actions exactly (2,302
control decisions). No baseline physics was repeated. Its basis projects .02
coefficient noise to per-command standard deviations .00733–.01942 before
clipping; this is not the old full-rank covariance. Actual optimizer qualification
and learning costs remain pending. Keep four native worlds, two environment
workers/Torch threads and 4 GiB cap. No paid compute or other GPU is assumed.

Eight-coordinate native optimizer qualification subsequently passed all 165 tests
and actual 3,072→4,096 updates/resume: **161.58s** admitted scope, peak
**2,403,732KiB**, zero VRAM. Its extra action audit replays saved policy outputs
without more physics and verifies the sampled 8-D log probabilities and clipped
138-command/700-muscle transform. The initial test-only invocation failure had
no actor/physics and is preserved. Production runtime is not yet measured.

### 4 November telemetry interruption and fresh restart

The first coordinate segment stopped on a three-second full-XML monitoring
query timeout after40,960 optimized decisions, despite zero numerical terminals.
Its checkpoint counters retain43,724 returned decisions (2,764 unoptimized).
Admitted scope495.07s, peak2,429,404KiB; no endpoint performance measurement.
All70 archived files have exact relocation hashes. Audit cost3.02s,605,224KiB.

The repaired selective CPU monitor and runtime-exit alarm passed176 tests and
real process-group timeout cleanup. Sixteen empty-owned-process queries took
0.091–0.208s; this small sample does not guarantee future reliability. The live
16MiB CUDA tensor probe used a128MiB framework cap and0.717GB maximum observed
whole-device VRAM including driver/other usage; scope8.93s,459,664KiB. WDDM does
not expose per-process bytes, so both selective and XML modes correctly refused
unknown owned memory. The GPU probe exited and CPU-owned accounting returned
zero. No numerical/physical gate or monitoring timeout was relaxed. The same
learning experiment restarted fresh under4GiB CPU supervision; its full cost
and physical outcome remain pending.


### 4 November coordinate endpoint and temporal preparation

The fresh coordinate endpoint completed262144 decisions in4981.38 trainer seconds
(~52.6 optimized decisions/s), admitted1h23m10.40s, peak2,975,784KiB, zero project
VRAM. It failed physical gates. Native review plus24-run browser export cost171.41s,
peak2,932,980KiB; selected fall inspection7.49s,840,084KiB. Admission waiting was
additional. No conditional expanded/endurance simulation was run after rejection.

Eight new frozen8-D exploration recordings and exact saved-action checks cost
71.23s admitted, peak1,418,552KiB, zero project VRAM. Temporal correlation changed
as intended but survival worsened on these training starts. This is a diagnostic,
not an improvement or evidence about learned exploration outcomes. Conditional
coordinate PPO optimizer/resume qualification is running; its cost and physical
learning results are not yet known. Four native worlds, two workers/Torch threads,
4GiB cap and existing runtime bounds continue to apply.

Conditional eight-coordinate optimizer qualification passed in330.57s admitted,
peak2,705,268KiB, zero project VRAM. This includes178 tests,4096 optimized engineering
decisions and replay of saved densities/actions/history/bootstrap inputs.2090 prefix
initialization decisions are additional. It establishes implementation, not recovery;
production throughput remains unmeasured for the new conditional method.

The eight-run frozen-probe export took12.59s and1,611,988KiB peak host RSS. Its first
browser assertion expected old command-noise metadata; the distinct coordinate
noise label is now verified. The corrected browser-only check took14.77s and
728,228KiB, zero VRAM. All original simulation recordings were reused, and the
original failed assertion/log were preserved. The fresh conditional training run
is active; its completed-endpoint throughput and physical outcome remain unknown.


### 4 November conditional-coordinate endpoint

The fixed262144-decision endpoint completed in3887.90 trainer seconds (~67.4/s),
admitted scope3900.93s, peak3,531,360KiB, zero project VRAM.45,070 initialization
decisions were additional to learner decisions. It failed native admission;
changing exploration persistence did not qualify an improved controller.
Review plus24-run browser export cost165.47s, peak3,010,988KiB. A selected complete
fall capture cost5.39s, peak712,272KiB. No expanded or endurance gates were opened.
A separately bounded frozen local-action audit is complete; no new learning run.

Its 205 branches cost 296.29 s in the script, 299.91 s admitted, peak 1,223,968 KiB,
zero GPU. 34,270 prefix initialization decisions are separate from 4,100 diagnostic
continuation decisions; none are learner experience. All states and one zero
repeat matched exactly, with no falls or invalid physics over the short windows.
Response plots cost 5.99 s / 357,972 KiB. Saved-trace contact analysis cost 13.00 s /
337,004 KiB with no additional physics. Software browser checks cost 4.98 s /
293,216 KiB. These costs do not estimate recovery learning throughput or establish
an improved controller.


### 4 November measured mechanical feedback preparation

All work below used CPU and zero project GPU allocations. Peak values are host RSS.

| Work | Admitted seconds | Peak KiB | Scope |
| --- | ---: | ---: | --- |
| Fixed graph-history audit | 195.43 | 557,088 | Saved recordings; no physics |
| Additive foot transmission | 76.72 | 487,680 | Admission wait additional |
| Separate mechanical graph pass | 62.44 | 461,436 | Supplied-signal transmission |
| Reusable sensing/graph qualification | 8.81 | 1,148,280 | 48 saved native states |
| Native zero mechanical actor | 45.24 | 1,567,564 | 2,302 recorded decisions +40 parity steps; no learning |
| Combined diagnostic plot | 5.11 | 563,792 | Saved reports only |
| Combined software-browser check | 3.92 | 304,644 | No simulation; queue time additional |
| Measured preservation archive | 243.31 | 1,998,924 | 4,006 saved rows; no dynamics or learning |

The new actor computes the graph twice, sharing weights. Its learning throughput
is not yet measured; do not reuse old PPO throughput as a measured estimate for
this architecture. The old passing physics with a zero head is implementation
compatibility, not a stronger controller. The measured anchor is complete; real
collector/optimizer qualification remains. The initial 4 GiB anchor reservation
was cancelled after 438 seconds queued, before work started. The 2 GiB retry
completed but used about 95% of its cap; reserve additional headroom for larger
learning preparation. Its 239.54 script seconds are included in the admitted time.

## 5 November CPU feedback coverage

The fixed16,384-update CPU coverage fit took1,897.233 learner seconds across
two normal-deadline segments; peak RSS703,572/785,668KiB under2GiB caps.
This is supervised fitting, not2.1million new physical transitions. Native
review recorded2,434 decisions in24.051s scope time, peak1,803,684KiB under3GiB.
The result is4/8 short calm passes, below6/8 admission. Frozen audit/gallery
32.557s,peak730,480KiB; selected browser end checks7.075s,peak478,304KiB.
No CUDA use in these paths; their supervisors do not measure project VRAM.

The separate intrinsic-neuron method qualified48 actual engineering updates in
15.231s, scope21.356s,peak1,370,740KiB. Launch/resume checks18.251s scope,
peak867,304KiB. Its2,708,392 trainable parameters include fixed-wiring graph
gains/biases; production cost/outcome remains pending.
