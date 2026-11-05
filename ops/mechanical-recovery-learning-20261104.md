# Next bounded method: mechanical feedback through a separate fly-graph pass

**Deferred as the default next production experiment after 4 November steering.**
The user proposes teacher-free task learning following skill pretraining, with
a broader movement repertoire. Read `ops/reference-free-repertoire-20261104.md`.
This prospective fixed-clock method is preserved as an optional comparison; no
production run started. Its qualified sensors/archive remain reusable, but a
reference-free actor requires a distinct interface and learning qualification.

This is the next implementation specification, not a launched learning run.
First inspect latest progress and the mechanical anchor result. The completed
native actor qualification must not be repeated. No production start is allowed
until the additional implementation/actual optimizer qualifications below pass.

**4 November user clarification:** recovery must be free to change step timing
and remain out of phase with the teacher. Read
`ops/adaptive-step-timing-20261104.md` before proceeding. This mechanical-input
pilot still retains the fixed reference clock and small pose bonus; it is an
input/feedback experiment, not a phase-adaptive solution. A timing-capable branch
requires the separately versioned objective and coherent phase/root handling
described there, with qualification before a fresh declared learning endpoint.
Do not silently mix that method into this specification or claim clearer sensors
alone remove the original gait's temporal bias.

## Hypothesis and fixed endpoint

The earlier fixed gait representation weakly exposes recovering-foot motion;
its sensory logits are often saturated. The new actor makes current mechanical
state available through a separate computation using the same frozen fly graph.
Test whether this lets a small learned correction stabilize disturbed walking
without regressing the qualified initializer. The existing physical authority
audit shows some foot/whole-body response but does not establish that the basis
can supply sufficient corrections. Good sensory transmission is not recovery.

Fresh initializer is only the zero mechanical actor e3ae00e9ad3a6ff4f9c1cf19023123184e154ae29b41cafb94615679e987caa7
at `artifacts/verification/mechanical-actor-20261104/initializer.pt`, after its
hash and parent pins are verified. One fixed **262,144 optimized-decision**
endpoint, proposed root `artifacts/recovery/mechanical-feedback-20261104`.
Never initialize from a failed actor, diagnostic regression or engineering
optimizer checkpoint. An ordinary bounded deadline may continue the same endpoint
with exact optimizer/RNG restoration and fresh physical episodes; failure cannot.

Use native float64 physics, four worlds, two native/Torch workers, rollout1024,
actor batch512 / critic128, three epochs, two critic warmups, seed2711,16s global
horizon, gamma.995, lambda1. Raw **independent** eight-coordinate Gaussian std.02;
score unclipped coefficients and retain the exact.03 KL stop. Keep current
±.08 coefficient /±.1 offset post-tanh physical bounds, spatial basis, physical
reward and soft per-command prior. No AR noise or temporal critic history in
this method. Actor lr3e-6, critic3e-4, reward scale.02. Freeze original gait,
impact, graph, projection and basis; train only the4096-weight correction head.
Keep half nominal /half qualified recovery-prefix resets, early-collapse training
terminals, strict overflow/numerical refusal and at most three numerical events.

Use the newly measured4,006-row calm preservation archive once it passes. These
are the existing training600–615 states with real current mechanical features;
the earlier coordinate experiments used3,606 states from220–235. This state-prior
change is a confound alongside the new sensory/critic inputs. Disclose it; do not
call the trial a pure sensory-channel ablation. All original states/actions and
both retained checkpoint manifests remain preserved.

## Required implementation before learning

Add a distinct native-only trainer/configuration, e.g.
`native-prefix-mechanical-coordinate-ppo-v1`. Actor inputs are3645: original3601,
impact cue, then43 measured/scaled features. Keep the critic's old3637 fields
(body3601, centroidal35, cue1) and append the eight scaled foot quantities, giving
3645 critic fields in a **different order** from actor inputs. Preserve the old
critic feature scales; do not silently substitute the actor's more strongly
clipped35-field copy. Bind these layouts in checkpoints and reject incompatible
resumes. Keep GPU collection closed until separately qualified.

The native vector collector needs real3645 actor/critic arrays. A recovery-prefix
reset must reproduce all old integration/control fields and the first3602 actor /
3637 critic fields exactly, then attach independently checked current foot data.
During prefix replay only, the old planner receives its original3602 observations,
never the enlarged vector. No planner acts during learner steps. Initialization
decisions, past pulses, physical time, returned learner decisions and numerical
terminals remain separate. Normal/reset/terminal observations must carry the
right current features; never read invalid live states after a synthetic terminal.

Load the measured3645-input archive directly, with its checkpoint/feature/source
hashes and original700 actions. No automatic zero-padding of mechanical features.
Use the original grouping to get138 command targets. Preserve exact zero-head
parity before optimizer work and verify only-head changes afterward. The existing
standalone recorder now supports the actor; cached baseline/physical review must
recognize its version and input provenance without changing scoring thresholds.

## Actual qualification and evaluation

Run the relevant full test suite, native prefix/reset/terminal tests, observation
parity and actual **3,072→4,096** optimized engineering decisions with raw-action
likelihood/transform/target snapshots. Verify nonzero head updates, frozen old
weights, input/anchor layouts, critic targets, source binding and exact Adam/RNG/
counter continuation. Fresh physical episodes after resume are intentional;
do not require bitwise independent GPU trajectories or save engineering actors
as selectable candidates. Preserve any engineering failure before repair.

Only after qualification, launch the fresh fixed endpoint with source snapshots,
checkpointing, runtime-bound completion notification and a bounded AIRA CPU scope.
Measure throughput before choosing segment duration; a second graph computation
changes cost. Use at most4GiB host cap initially. Bound jobs to the authorized batch
cutoff and stop new experiments at08:15; no paid or other-GPU work is implied.

At the fixed endpoint, use the shared native stability review against both300k
and the qualified80bff readout, with the qualified readout as the admission baseline.
Require initial, expanded and nearby-state physical gates and then the already
declared30s calm/back-shove endurance gates before qualification/promotion.
Do not open later gates after an earlier failure, loosen thresholds, choose an
intermediate or use final-test seeds. Preserve successes, regressions, force/
contact evidence and full falls. No survival-only or supplied-signal decoding
result may be described as sustained physical recovery or a learned quick step.
