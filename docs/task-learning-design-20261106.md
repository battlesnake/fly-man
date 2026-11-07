# Task learning after the movement-acquisition screens

Status as of7 November01:46: the first fixed fresh CPU task learner is active;
see [the declared run](../ops/native-task-run-20261107.md). The
reference-speed screen and its viewer are complete; all eight edits failed
controlled-braking acquisition. The earlier offset search also supplied no
admitted new skill. Neither result warrants training on failed actions as if
they were successful demonstrations. No closed endpoint is resumed here.

## Method choice for the next implementation

Prepare a small graph-actor SAC implementation with conventional twin critics
and target critics. This is a local engineering choice to test experience reuse,
not evidence that SAC will solve our muscle body. Retain the current qualified
quaternion body and physical observations. Do not simultaneously change the body,
action grouping, graph wiring, reward, exploration controller and optimizer.
The task objective and fresh initialization must be declared before production.
SAC is an off-policy maximum-entropy actor-critic; its later formulation includes
automatic temperature adjustment. Its reported results do not establish useful
exploration in our 138 independent muscle commands.
[Original paper](https://arxiv.org/abs/1801.01290),
[algorithms and applications](https://arxiv.org/abs/1812.05905).

I checked CrossQ's actual author code rather than treating it as "SAC plus
BatchNorm." Its critic evaluates current and next observation/action pairs in one
concatenated training batch, stops gradients through the bootstrapped target,
and updates normalization statistics in that joint pass. The released CrossQ
configuration uses two 2048-wide critic layers, update-to-data ratio1, actor delay3,
and no separate target-network lag. A smaller PyTorch port would need its own
numerical and normalization checks; it would not inherit the paper's performance.
Defer that extra normalization change until the basic native task interface and
replay learner are sound.
[Critic implementation](https://raw.githubusercontent.com/adityab/CrossQ/main/sbx/sac/sac.py),
[author experiment configuration](https://raw.githubusercontent.com/adityab/CrossQ/main/train.py).

DEP-RL's author implementation can fill replay with DEP actions or switch between
DEP and the RL actor. Installing that exploration controller unchanged would put
some actions outside our graph actor. Its demonstrations and trained models use
different environments; their availability is not compatibility with this body.
Keep it as a separately scoped exploration hypothesis, not a hidden component of
the first graph learner.
[Controller switching code](https://raw.githubusercontent.com/martius-lab/depRL/main/deprl/custom_agents.py),
[environment documentation](https://github.com/martius-lab/depRL).

The [7 November exploration analysis](task-exploration-analysis-20261107.md)
checks Lattice's author implementation against the new graph/SAC interface.
It identifies a possible spatial-only comparison and the entropy mismatch that
remains even when marginal action variance is matched. This is a future-method
analysis, not a change to the active CPU baseline or a repeat of the older fixed
teacher-residual covariance experiments.

The [observation and memory analysis](task-observability-analysis-20261107.md)
checks which physical and historical fields the task actor actually sees.
Muscle activation is already present; hidden disturbance/termination state and
clipping prevent an unsupported complete-Markov-state claim. A future recurrent
comparison needs sequence replay and actor/critic history semantics, not just a
new layer. No active observation or learning method changes.

## Concrete local interfaces

The current CommonStudent already accepts2289 physical values plus15 command
values. The existing bank fixes those commands to walk-forward, velocity(1,0),
rate1. Qualify changed commands explicitly; do not infer learned command authority
from those unused degrees of freedom. Freeze the existing training-only physical
normalization initially and report clipping. Neither actor nor critic needs a
teacher reference or realized future push schedule for the proposed task.

The stochastic actor needs138 pre-squash means and log standard deviations,
both derived from graph readout. The local graph's base_commands already applies
tanh to decoder logits. Do not take a clipped inverse tanh of saved actions to
pretend to recover those logits, and do not apply a second tanh accidentally.
Add a separate, versioned stochastic interface while preserving old qualified
sources. Score samples and entropy in138-dimensional command space, then use the
existing exact expansion to700 muscles. The expanded copies are not700 independent
actions. A direct observation-to-mean or observation-to-variance bypass would
violate the intended graph path. Standard exploratory sampling is not evidence
of physically coordinated exploration; log saturation and actual outcomes.

Use the current-body native world and complete restoration machinery, not the
older scalar-root PPO collector. The latter retains cyclic references and pose
reward, and has a different resume contract. Task-only continuation must have
zero teacher/action-anchor/style losses, no reference queries for observations
or reward, and explicit current commands. Teacher-derived physical reset states
can be used with disclosed provenance without online teacher actions. Initial
weights must be fresh or admitted; none of the27 rejected endpoints can seed it.

The first objective should address commanded velocity and physical walking with
falls and sustained return, using aligned whole-body COM and body measurements.
Read biomechanics-recovery.md. Do not substitute pelvis velocity for COM velocity,
count an unloaded reaching foot as braking, force whole-body angular momentum to
zero at every instant, or reward arm motion by itself. Coefficients and discount
must be declared and checked on fitting data before a fixed learning endpoint.
The30s task outcomes remain the assessment; increased reward is not admission.

## Completed replay-boundary audit

New code `human_fly/task_replay_boundaries.py` classifies structural candidates;
it does not export RL data or fabricate rewards. Six synthetic tests passed.
The fixed saved-data check read only11 old fitting-pilot episodes: the first two
admitted per stratum plus all three rejected pilot episodes. Source/shard hashes
and original imitation masks were checked, with no physics, inference or optimizer.

Of2731 recorded physical decisions,2570 have ordinary interior successors and2
are observed physical-fall terminal transitions.150 full-fall-tail decisions are
excluded from a fall-terminated learning episode. Nine remaining boundary rows
have no saved next input. These counts partition this subset only; no full-bank
audit or learning admission is claimed. The unfavourable non-fall episode keeps
its valid interior evidence but its entire imitation mask remains false.

The legacy recorder writes N pre-action inputs but N+1 qpos/display frames.
The final qpos is not the final physical input: velocity and muscle activation
are also needed. Do not duplicate the last input, connect to another episode or
mark a time limit as a physical terminal to conceal the omission. Valid failures
can teach a value learner about failure without becoming successful imitation
targets. In this subset, the two terminal successors exist because full fall tails
were saved. The boundary classifier discards an unavailable final successor even
if it coincides with a fall; a future collector should save it correctly.

For a continuing task stopped by an external recording limit, bootstrap from the
actual final state. A physical fall terminates and removes bootstrapping. If a
task instead has an intrinsic finite horizon, that is a different formulation
requiring the relevant remaining-time information. This proposal uses the
continuing-task interpretation, not an unobserved countdown.
[Gymnasium time-limit semantics](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).

The bank has no standalone aligned whole-body COM-velocity/angular-momentum
columns or the recorder's upright metric. Some measurements could potentially be
reconstructed from sufficient interior state with a separately checked method;
this audit did not do so. Its result says reward-ready=false, not that all interior
information is irretrievably lost. The immediate route is a correct new online
transition recorder, rather than quietly assigning approximate rewards to the
old bank. Existing teacher controls also give narrow action coverage; structural
successors are not proof of reliable offline value estimation.

Report: `artifacts/verification/task-replay-boundaries-20261106/report.json`.
All six tests and audit exited normally in.952s, peak52,813,824bytes under512MiB.
No source data changed and no training rows were exported.

## Next implementation and bounds

Implement the native task transition record before the optimizer: current and
actual next physical input, command before/after,138 sampled/executed commands,
reward components, aligned mechanics, terminal and truncation separately, source
identity and full state restoration metadata. Capture next observation before
reset, including at ordinary limits. Numerical faults must retain evidence and
refuse automatic reuse; full fall recordings remain separate from learning tails.

Then qualify the new stochastic graph interface, gradients, optimizer/RNG replay
and the real paced GPU path. Reuse prior body and graph equivalence evidence;
do not repeat unrelated qualifications. Measure actual native plus update
throughput, host replay storage and aggregate GPU use before declaring production
budgets. A naive float32 observation pair plus138 commands is18,984bytes per
transition:50k rows use949.2MB before rewards/metadata/copies, and1M rows18.984GB.
Replay belongs on bounded host memory, not an assumed GPU buffer.

Choose a fixed new endpoint and useful initialization only after these engineering
measurements. Preserve all training costs and failures; no successful-checkpoint
search or extension of rejected models. A later algorithm comparison must match
initialization, task objective, physical decisions and evaluation, with update
and wall-time costs disclosed. First establish a competent task baseline; a
diversity-transfer study can then test whether admitted movements help recovery.
No GPU work, production learner or further physics was launched by this design.

## 7 November implementation evidence

The native task recorder, stochastic graph interface and CPU SAC numerical path
are now implemented in separate versioned modules. Existing qualified sources
remain unchanged. Declarations and evidence are in ops/native-task-recorder-
20261107.md, ops/task-graph-interface-20261107.md and ops/task-sac-engineering-
20261107.md, with corresponding artifacts/verification roots and verified.json.

Fifteen new tests passed.151 engineering native decisions checked actual next
inputs, physical terminal/truncation semantics, exact integration/monitor/force
restore and invalid-state refusal.52 non-tail original engineering transitions
then supported12 CPU SAC updates, with exact4-to8 actor/critic/target/temperature/
optimizer and explicit RNG continuation. The real graph's two distribution heads
score138 commands before700-muscle expansion; no inverse tanh or direct input
bypass. No old weights, online teacher query, new physics for the learner, GPU
work or production checkpoint admission. All engineering state is excluded.

The first objective implementation uses the earlier centroidal physical scales
without pose/style or action-rate terms. A 10kg m²/s net angular momentum envelope
allows transient counter-rotation; this threshold is not yet physically validated.
The engineering discount.99 per20ms is a numerical test setting, not a selected
production horizon. Reward-scale/discount analysis and native/update/storage
throughput must inform the production declaration. The new CPU snapshot API
restores numerical state, not operational permission: the eventual runner needs
source/data identity, normal-deadline and failed-job refusal checks. The existing
GPU paced-module allowlist has no new SAC entry; qualification and integration
remain required. No CPU test should be reported as actual GPU pacing evidence.

## 7 November replay and integrated cost evidence

The bounded host replay now passes exact disk/RNG continuation, ring overwrite,
input continuity, boundary and corruption checks. It stores19,014 bytes per row;
50k rows require950.7MB for arrays alone. Source/array hashes bind numerical
restore; the future runner must separately reject failed/signalled checkpoints.
All52 saved engineering rows used for this check remain outside production.

A separate fresh CPU loop completed128 new learning transitions and8 SAC updates,
with150 excluded fall-tail steps. It restored native state, learner/optimizers,
behavior RNG and replay together after64 transitions, then continued once. Mean
CPU inference13.51ms, native recorder6.89ms and batch16 update183.54ms were measured
in this small shared-machine probe. These do not predict large-run convergence
or throughput. Two early falls were recorded; no skill improvement is claimed.

GPU numerical restoration and CPU inference parity are also complete. Original
metadata/parser failures remain preserved. The cold wall-time pacing check failed;
a separately analyzed trace distinguishes long host overhead from less than.8ms
of device activity per phase. That evidence needs an explicit operational pacing
assessment before production admission. Do not silently turn the old failed
check into a pass or repeat its completed numerical updates. See the current
progress/handoff for report identities, costs and the next bounded runner work.

## 7 November fixed CPU baseline

The completed numerical and integration evidence supports one fresh CPU task run
with100k new learning transitions and99,488 updates, batch16 after512 graph-action
warmup transitions. It learns from current physical outcomes, not teacher action
labels. Stop/slow/forward commands cross calm and mild pushes; teacher-derived
physical resets use fitting sources only. The run is not a diversity-transfer
comparison and has not established a new skill. Its500k total physical-cost cap,
50k bounded replay, immutable source/spec and verified-deadline continuation are
declared before launch. No failed or engineering tensors initialize it.

Eight new operational/evaluation tests and two zero-work CLI invocations passed
without native integration or optimizer work. The future complete endpoint has
700 declared30s cases:500 unchanged walk/push cases and200 calm stop/slow probes,
with explicit task command rate0 and correctly targeted COM-velocity metrics.
No intermediate actor is eligible. Actual physics and visual review remain pending.
The separate GPU pacing issue is unresolved; CPU execution does not waive it.
