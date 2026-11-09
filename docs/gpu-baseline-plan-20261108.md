# GPU baseline before architecture claims — 8 November

The user's supplied review changes the active experiment. The full recurrent CPU
endpoint is **truncated by decision** at verified segment 10, with all checkpoints,
failures and costs preserved. Its 600-case evaluation is cancelled. This does not
reject recurrence as an idea; the run supplied no observed survival improvement.

Claude's original plan is preserved at
`/home/mark/tmp/review-20261108/gpu-baseline-plan.md`. The implementation sequence
below accepts its priorities while distinguishing measurements from estimates.

## 0. Measure the actual body and compute budget

Extend `scripts/benchmark_mjwarp.py`, retaining its historical entry point. Use the
current quaternion-root 700-muscle body and one saved fitting engineering state.
The old benchmark used a different root representation. Run 16, 64, 256, 1024,
4096 worlds only when allocations fit: Warp 3.5 GB, Torch 0.5 GB, expansion guard
6.5 GB, external whole-device watchdog 7 GB and hard project limit 8 GB. Contact
and constraint capacities are explicit; overflow stops expansion.

Measure cold setup, 10-substep physics, isolated actuation, CPU observation build,
host/device transfers, GPU dummy MLP, resets, validation and total wall time. Use
the actual phase-free observation builder on CPU, and separately a resident random
2304-vector stub. The latter is an optimistic compute ceiling, not a collector.
Identical initial clones receive fixed excitations; dummy outputs are discarded.
No native integration, teacher inference, production learning or new labels.

The suggested 500/2000 aggregate decisions/s thresholds are feasibility screens.
At 2000/s, 100M decisions alone take 13.9 h; optimizer, diverse contacts, observation,
reward, termination, initialization and evaluation costs must still be added.
Do not launch a 100M-step run based only on raw physics or stub performance.
Memory estimates from the old 0.59 MB/world array count excluded CUDA overhead,
temporary buffers and learner state. They are not a 4096-world admission result.

Actual first measurements are now in [current status](status.md). The serial host
observation bottleneck is measured, but both CLI and experimental persistentNVML
monitoring timed out under Warp. A45s denseMLP monitor test passed and did not
generalize. Resolve actual-workload telemetry before a long GPU run; preserve all
partial points and use no stale counters or relaxed caps.4096 was not attempted.

## 1. Build a real batched environment

Move observations, reward, termination and selective resets onto GPU. Check the
new observation/measurement timing against saved native states, including the
2 ms solver-cache offset; preserve termination versus truncation and invalid-state
handling. Verify independent resets and recurrent-state masks once. Reference-state
initialization and perturbation sampling must vary across environments. Measure
the complete collector and PPO update loop before selecting a fixed budget.

The tensor components now cover observations, current-state COM measurements,
task terms, terminal/timeout masks and GAE, with CPU evidence. The new
`batched_collector` composes action-time snapshots, actual-next-state bootstrap,
selective resets and per-world actor memory into a bounded rollout. Its five synthetic
CPU checks passed; this is not an admitted GPU collector. Its memory preflight
counts returned rollout tensors and the final frontier, including retained neural
states; simulator, model, temporary and allocator memory need separate accounting.

The remaining backend work is concrete: replace the serial `HostBatch` paths and
host-copy reset loop with measured resident operations, preserve shared-contact
ownership across selective resets, and validate observation/measurement refresh
after integration. The historical `ResetBank` restores the shared contact count
and marks reset entries invalid; a new implementation must preserve unaffected
worlds and rebuild contacts before consuming them. Recurrent actor memory is
supported by the collector interface, but its critic is stateless; recurrent
critic bootstrap and sequence minibatching require their own implementation.

`batched_reset.restore_worlds` now prepares the resident template-copy portion:
validate the declared world-field schema and destination/template indices, gather
all selected template rows before mutation, call upstream reset, then restore
selected fields and shared contact ownership/count. Existing holes stay invalid;
untouched worlds retain their owner entries even when world zero resets. This
follows the installed Warp3.17 reset semantics, which clear `nacon` on world-zero
reset and write owner zero into cleared slots. Four synthetic CPU checks passed (2.719s,406MB peak; zero physics).
At that stage the Warp adapter and GPU isolation were unqualified; the subsequent
9November result below supersedes that status. A callback failure is partial work requiring audit, never an
automatic retry. The payload budget excludes operator workspaces and does not
replace aggregate GPU monitoring.

On9November the actual Warp reset adapter passed a four-world isolation check:
150 world fields restored exactly, untouched contacts preserved, eight GPU substeps
including rebuild. The new opt-in NVML call trace also completed a1024-world
cache-only workload. Neither establishes sustained full-physics scaling reliability.
Actual GPU observation parity then failed the original normalized tolerance in58
actuator-length entries. That failure remains preserved. A subsequent cache
attribution localized much of the discrepancy to GPU geometry coordinates, with
residual wrapping/arithmetic differences. A separately declared physical precision
contract passed28 new archived fitting poses: raw length error <=10micrometres
AND normalized length error <=0.0005; other fields retain2e-5abs/relative. Actual
raw maximum0.785micrometres. This explicit approximation does not establish policy
insensitivity or physical feasibility. See ops/warp-feature-precision-20261109.md.

The resident calm task backend now composes observations, mechanics, existing
reward, native fall semantics and selective resets with the bounded collector.
Seven new CPU tests passed. Its four-world,120substep actual integration check passed with independent resets
and actual-next bootstrap values;1.660s collector portion is not a sustained
throughput estimate. Both owned scopes/queue are empty after normal exit. No
production or daytime admission.
Remaining work includes sustained telemetry/throughput, disturbances, reference
reward, complete disk restore and a batched optimizer. Preserve the original
feature and full-physics telemetry failures instead of retrospectively passing them.

## 2. Establish learnability with diagnostic controls

Run MLP/GRU PPO with imitation plus task reward, reference-state initialization,
early termination and perturbations. Declare fresh and behavior-cloning initialized
arms separately. **BC initialization from the existing sequence bank is allowed**;
it is not permission to resume failed actors. Verify sequence identities, masks,
normalization and action grouping. Keep teacher phase unavailable to phase-free
actors unless explicitly declaring a privileged diagnostic arm.

Start with a bounded integration/throughput pilot, then choose an affordable fixed
30M/100M-or-larger budget from actual measurements. Track training and held-out
imitation loss separately. Native development evaluations must measure calm and
disturbed survival, speed/heading, contact mechanics and time-to-fall. Graph motor
control remains the main deliverable; successful non-graph models are controls.

Before connecting the new resident backend to BC/PPO, resolve two concrete
interfaces found during implementation review. The engineering backend currently
returns historically normalized observations; the completed BC student expects raw
features and applies its **train-only** mean/scale internally. Its scale is
`sqrt(variance.clamp_min(1e-4))`, whereas the historical fixture uses
`sqrt(variance+1e-8)`. Feeding one into the other would normalize twice. Explicitly
choose raw inputs or an exactly matched train-only normalization adapter and verify
BC outputs before collecting training data; the historical precision fixture does
not authorize using its overlapping normalization for a new held-out study.

Likewise, the engineering backend accepts700 executed muscle excitations. PPO
must retain the sampled138-dimensional group action (preferably its pre-transform
Gaussian sample), behavior likelihood, and the declared deterministic expansion/
squash/excitation mapping. Do not compute importance ratios on700 duplicated
muscles or reconstruct saturated latent samples from executed controls. This
interface and the optimizer still need implementation. Calm reset templates must
also be checked for zero external forces before treating the backend as calm;
perturbation-enabled resets need their own explicit force schedule/state.

## 3. Scale recurrence, then isolate wiring

Implement batched sparse recurrent operations with recomputed/checkpointed BPTT.
Measure CPU/GPU output and gradient agreement on fixed sequences, real peak memory,
and update throughput. Scalar hidden state alone costs 554,556 bytes/environment;
saved activations, sparse matrices, optimizer and physics add to this. Rollout and
gradient minibatch sizes need not match. Account for recurrent states retained at
rollout/window boundaries as well as gradient activations: checkpointing BPTT does
not make the rollout's history storage free. Do not assert a 2 ms graph cost unmeasured.

Compare full graph, GRU and sign-aware degree-preserving shuffled graphs, followed
by random-sparse/no-graph controls, at matched exposure and explicit compute costs.
Use multiple training and shuffle seeds. Paired survival curves and restricted
mean survival with source-family uncertainty replace small pass-count comparisons.

## 4. Improve data and teacher only with a measured need

The current teacher fails severe disturbances; copying its labels is not a recovery
solution. This does not establish a mathematical upper bound on every student.
Train a perturbation-randomized teacher only after the batched learner works.
Nearest-phase labeling is a hypothesis requiring a velocity/contact-aware distance,
local temporal continuity and ambiguity handling. A nearest pose can select the
wrong support phase; do not silently replace clock labels throughout the bank.
Then test DAgger on actual student states with assistance and label failures logged.

The original data-dose result is a valid fixed-update/exposure comparison. It does
not establish convergence or that data cannot help. A longer MLP fit should report
train/held-out curves, unique sequences and target exposure before another large
architecture matrix. Do not commit millions of updates without a convergence/cost
screen. A smaller or PD body is an explicitly labeled method-development fallback,
not evidence that the original 700-muscle controller has improved.
Declare whole-episode/source-family train/validation splits before the longer fit;
a subset already used by a completed model cannot retrospectively become held-out.
Keep unopened final tests separate. Saved teacher development traces may support a
separate diagnostic only with valid-label and post-fall-hold masks made explicit.

The prospective split is now materialized in
`artifacts/analysis/imitation-split-20261108/report.json`. Fixed salted SHA ranking
holds out six of thirty archived source trajectories (seeds12,13,14,15,25,37),
keeping every derived episode and neighboring frame together: 1,279,500 train and
320,500 validation rows. It references the existing verified packed arrays without
copying them. Fresh train-only physical normalization is stored beside the manifest;
the historical normalizer overlaps14 validation episodes and is unsuitable here.
These trajectories still share one expert/reference domain; this is not a test of
unseen movement styles, recovery, or the historical models that trained on all rows.

Before fitting, wire the manifest into sampling and report deterministic full-pass
train/validation action and excitation losses, plus per-source and per-condition
values. Keep the optimizer sampler's RNG independent of diagnostics. Log target
exposure and measured time alongside update counts. If comparing data doses again,
select nested training-only subsets and use the same held-out trajectories and
normalizer; label a shared train-pool normalizer explicitly. A longer fit on the
present partition uses1.2795M training rows, not1.6M. Validation may diagnose
overfitting but must not silently select a checkpoint for physical promotion.
The budget was subsequently declared after the bounded measured cost screen below.

At12:07 a fresh CPU diagnostic was submitted after that screen:262,144 updates,
seed81108011, with full passes at0/16,384/65,536/131,072/262,144. It uses one bounded
process and minute-spaced checkpoints, including partially completed diagnostic
cursors. The32-update CPU probe took2.450s (about5.6h extrapolated before other
costs); the worker has7h with an8h absolute service bound including queue. At12:08
it was queued; at12:11 it was admitted and writing checkpoints during the initial
full-loss pass. The separate GPU pacing probe failed after one cold update, so
this fit is CPU-only. See current status/config; no full losses or motor gain yet.
By13:08 the fit reached32,768 logged updates. Full16,384-update losses are
train0.0120645 andvalidation0.0119014; current status records the full-pass evidence.
The fixed endpoint remains unchanged. No physical/motor improvement follows from
imitation loss alone.

A saved-log audit of all 27 complete endpoints confirmed that training minibatch
errors exist but no held-out imitation losses were logged. For first-seed MLP,
mean action MSE over the last 16 logged batches was .00535/.00713/.00782 for
16k/160k/1.6M rows. Target-frame/dataset-size ratios were 122.95/12.29/1.23, not
counts of independent full epochs under the random-window sampler. These are
different training minibatches, not a common held-out score or convergence proof.
[Audit with source hashes](../artifacts/analysis/common-fit-log-audit-20261108/report.json).

At the fresh diagnostic's65,536-update full evaluation, train/validation loss is
0.0067760/0.0068801, versus0.0120645/0.0119014 at16,384. Every held-out source and
condition improves. The within-run comparison supports spending more optimization
budget before declaring convergence; it does not establish a data-size benefit or
physical stability. The fixed262,144-update run continues without selection.
[Saved analysis](../artifacts/analysis/imitation-losses-20261108/through-65536/report.json).
The131,072-update passes further reduce train/validation to0.0056394/0.0058417
(16.8%/15.1% below65,536), again across all six held-out sources and four conditions.
The fixed endpoint is unchanged; no closed-loop controller claim follows.
[Updated saved analysis](../artifacts/analysis/imitation-losses-20261108/through-131072/report.json).


The fixed262,144-update diagnostic is now complete and verified. Full train/
validation loss is0.00460205/0.00488807:61.9%/58.9% below16,384updates and18.4%/16.3%
below131,072. All six held-out trajectories and four collection conditions improve.
The final plot has been inspected. This establishes continuing optimization gains
within one fresh fit and fixed source partition; it does not isolate data dose,
establish convergence, or demonstrate physical control. Do not extend this completed
endpoint automatically. Preserve its checkpoint as diagnostic evidence; any BC
initialization of a new PPO arm requires an explicit declaration of provenance and
compatible normalization/action mapping. Next priority stays the resident batched
backend, reliable workload telemetry, native/GPU parity and measured full-loop
throughput before selecting a PPO budget.
[Verified final analysis](../artifacts/analysis/imitation-losses-20261108/through-262144/report.json).


## Primary-source checks

MuscleMimic reports 8192 environments on an H100 80 GB and 15.87 billion full-body
pretraining steps. Its body has 416 muscles. It also reports instability with extra
PPO epochs in that setup. This supports investigating scale and update stability,
not importing its throughput or hyperparameters unchanged.
[Paper, throughput and Table 8](https://arxiv.org/html/2603.25544v1).

KINESIS v2 describes an A100 with 128 CPU threads/environments and 51,200 collected
steps per PPO iteration. The inspected main text does not establish the claimed
total training-step count.
[Paper, implementation details](https://arxiv.org/html/2503.14637v2).

The local released teacher's saved SB3 JSON metadata reports **45M timesteps**,
50M planned total, 702,968 updates and 64 environments. This is stronger evidence
than its config alone, though it is not an independent training-history audit.
It is about343 times the abandoned131,072-transition budget; algorithms and prior
tasks differ, so the ratio is not a sample-complexity lower bound. The serialized
callable was not decoded and no weights were loaded.
[Saved metadata audit](../artifacts/analysis/common-fit-log-audit-20261108/teacher-training-metadata.json).

MuJoCo Warp is designed for aggregate throughput, and its documentation cautions
about single connected mechanisms beyond roughly 60 DoF. Contact capacity is
aggregate across worlds, while the constraint limit applies per world. Our 85-DoF
body needs measurement and overflow checks, not a linear extrapolation.
[Version 3.17 documentation](https://mujoco.readthedocs.io/en/3.17.0/mjwarp/index.html).

## Delivery and operations

Use one bounded driver/config and periodic atomic checkpoints for a training run.
Test exact resume once per changed method; inspect each actual exit without repeating
qualification. Right-size AIRA from measured memory. No queue priority changes.
`status.md` is the single current view; old progress and ops evidence remain archived.

Separately timebox a labeled stand-in game slice to 1–2 days: room, controllable
walker, 64×64 visual input, swatter, deterministic replay and visible failure states.
It must remain playable independently of motor-research progress and visibly identify
assisted/stand-in control. No learned skill is inferred from it.
