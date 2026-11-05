# Teacher-initialized, reference-free task control with a movement repertoire

The user's 4 November proposals are the preferred direction to investigate:
teach locomotion and other useful movements first, then train the fly controller
to make task progress and withstand disturbances without following a teacher
clock. A richer repertoire may provide useful starting skills; it does not by
itself establish recovery, safe transitions or combinations. Growing phase error
is a plausible failure mechanism, not an established diagnosis of existing falls.

This supersedes a learned reference clock as the preferred design direction.
The fixed-clock mechanical-input pilot and a phase adapter remain separately
labelled alternatives, not automatic next production launches. Preserve completed
actor/measurement preparation, every rejected endpoint and both retained pins.

## Input and action requirements

Removing the imitation reward is insufficient. The deployed actor and preferably
its critic must omit reference pose/future poses, target-body reference geometry,
clip phase, reference-position error, teacher-cycle coordinate wrapping and any
online teacher output. Use actual physical state, contact/foot feedback and a
desired velocity or target-relative command. Preserve physical integration time
for the simulator and force schedule, but do not supply it as a gait metronome.
Physical joint configuration and contact history can convey gait state naturally.

The existing tracker cannot simply lose its reference columns at deployment.
Train/distill a distinct version whose inputs never require them. Transfer
compatible weights where useful; fit a new input normalizer and interfaces.
Do not preserve the old frozen reference-conditioned gait as an online branch
and call the resulting policy reference-free. Eight bounded correction modes
around that gait are not an adequate architectural assumption for a whole
movement repertoire. Learn the full grouped command output, with every motor
command still passing through the fly graph. Output dimension/unfreezing and any
history must be declared and qualified before learning, not silently changed.

## Teacher use and task-only continuation

1. Use demonstrations or a physically qualified tracking teacher to initialize
   a student that sees only physical state and commands (optionally a skill code).
   Coverage must include both sides, different contact states and transitions;
   one state can require different actions under different intended tasks.
2. Verify that the reference-free student actually walks in native physics.
   Lower action error alone cannot qualify it. Retain complete falls and compare
   calm endurance before attributing later failures to disturbance learning.
3. Fine-tune for bounded commanded velocity/heading or target progress, sustained
   upright locomotion, fall avoidance and modest effort/control regularization.
   End teacher action/pose losses by a declared point. No phase-error or
   catch-up objective. Initialize episodes from physically valid states, then
   include ordinary and perturbed on-policy states; initial demonstration states
   do not constitute an online teacher dependency.
4. Increase perturbation strength/duration/direction and command changes through
   a declared curriculum. Survival alone must not reward standing still; target
   progress alone must not reward diving or falling toward the target. Do not
   penalize every temporary velocity/heading error, COM support exit, or useful
   arm/trunk counter-rotation so strongly that recovery becomes impossible.

The first controlled task can retain the current straight 1 m/s command and
physical gates to isolate reference removal. General speed/heading commands and
target-relative navigation require a separately qualified input/reward extension.
Do not claim the current fixed-X mechanics features already implement arbitrary
targets. Disturbance timing and commanded velocity must stay independent of gait.

## Movement repertoire and IK

Start with a deliberately small proposed set of roughly 8–12 movement families:
walk at varied speeds; start/stop; short backward and lateral steps; crossover
steps; quick swing-foot lifts; forward/side lunges; pivots; squat/rise and weight
shifts; coordinated arm/trunk counter-motion. Dance and martial-arts clips can
supply examples of these. Add demanding kicks, jumps and spins only after the
retargeted body can physically execute the simpler repertoire. This ordering is
an engineering hypothesis, not a claim that more clips guarantee robustness.

IK fits joint poses to hands/feet/body targets under joint limits. Retarget with
contact constraints, toe/heel clearance, temporal smoothness and plausible root
motion. IK does not determine dynamically feasible muscle excitations, account
for activation delay, or guarantee contact/friction/momentum feasibility. Follow
retargeting with a muscle-driven physical tracking/learning stage; keep all body
parts dynamic. No kinematic pose setting during learner-controlled execution.

Include transitions and perturbations across the repertoire, not only isolated
clean clips. Either a command-conditioned policy or a compact learned skill
representation can transfer these skills into task learning. A skill selector
must respond frequently enough to disturbances; do not require a long clip to
finish before changing action. Latent interpolation is not a guarantee of a
physically valid blend. Permit action adaptation outside familiar motions when
needed to recover, and judge it in physics.

## Relevant research and limits

[AMP](https://arxiv.org/abs/2104.02180) separates a task objective from a learned
motion-style reward without explicit clip selection/sequencing.
[ASE](https://arxiv.org/abs/2205.01906) learns reusable skill embeddings and uses
them for downstream task control. [CALM](https://arxiv.org/abs/2305.02195) learns
a controllable motion representation suitable for higher-level tasks. These are
primary-source precedents for the repertoire proposal, not implementations on
our 700-muscle body or fly graph.

First test a small reference-free task learner. AMP/ASE/CALM are optional designs,
not prerequisites or an excuse to recreate their large training budgets. A
learned style prior, if later used, must be distinguished from task-only training
and must not recreate rigid timing or prevent novel recovery. It uses offline
motion data rather than a live teacher, but is still demonstration-based guidance.
Existing native throughput cannot estimate a new multi-skill learner accurately;
benchmark its actual implementation before declaring time/resource expectations.

## Bounded preparation now

`scripts.audit_reference_free_inputs` restores 12 saved states from the four
already qualified native recordings. It inspects raw field sizes and constructs
a draft whitelist of physical fields, removing horizontal root position and all
reference fields. The draft omits acceleration/actuator-force blocks pending
their timing audit. It is world-frame, unnormalized and not yet command-aware.

At fixed physical configurations it separately shifts the reference/physics
clocks, poisons reference arrays, and offsets reference targets. The draft input
must remain exactly identical and finite in all 36 checks. Restore integration
state and reference caches after every intervention. No dynamics, graph actor,
optimizer or evaluation selection. Existing preprocessing is not reused because
`CycleFrame` explicitly wraps coordinates using teacher phase. This qualifies
only independence of the draft physical fields, not a deployable actor.

CPU-only AIRA scope, 2 GiB, 150-second runtime / 210-second outer bound; use the
existing task scratch. Preserve any failure. Check active jobs first. Record
source/trace hashes and actual results, without reopening final tests.
