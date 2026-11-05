# Native stability correction: declared bounded experiment

The user's priority is stable task feedback under unforeseen disturbances. The
native sensitivity diagnostic separates that from GPU repeat differences:
identical shams repeat exactly, but the controller still fails some calm and
nearby perturbed states. A force-gated correction cannot change any zero-cue
action and becomes weak as its trace fades. Preserving that identity also
preserves known instability. This is evidence for a new hypothesis, not proof
that teacher overfitting is the only cause.

## Actor and qualification

Use `graph-stability-readout-v1`: the qualified supervised force-readout
initializer, plus a zero-initialized bias-free 512→138 graph-output decoder.
All previous parameters, including the learned force-readout, remain frozen.
Commands are `tanh(original_decoder(h) + force_trace * impact_decoder(h) +
stability_decoder(h))`, where `h` is the fixed fly graph's output activity.
There is no direct mechanical-input-to-motor bypass. The additional 70,656
parameters can respond to body-state error even when the force trace is zero.
The actor retains 3,602 inputs and the critic 3,637; the force trace remains
explicit privileged information, not visual perception or a biological claim.

Before learning, verify full/compiled gradients and serialization, zero-branch
action identity at varied batch sizes and native calm/pushed trajectory identity.
Verify nonzero corrections can change zero-cue actions, and silencing the graph
removes both added corrections. Then qualify actual 512→768 native PPO updates
and checkpoint continuation, with the original weights frozen. Engineering
actors are never recovery candidates. Native collector qualification and its
separate collapse/resumption smoke must also pass.

## Learning endpoint

One fresh **262,144 optimized decisions**, four native float64 CPU worlds,
two environment threads and two Torch threads, 1,024-step rollouts, batch 128,
three epochs, two critic-only warmup updates, seed 2711, horizon 16 s.
Initialize only from the qualified zero-branch conversion of the supervised
readout pin, not an aborted/rejected PPO actor. The qualified spatial command
covariance (marginal std .02), learning rate 3e-6, PPO clipping and per-minibatch
mean-shift KL threshold .03 remain. Gamma .995, lambda .98, reward scale .02,
critic learning rate 3e-4. Keep the centroidal physical/task reward and soft pose
term .02. No extra arm-motion bonus or exact gait objective.

Use the existing 64 native reset seeds 700–763 and training distribution:
50% calm; otherwise three randomized pulses, 2–12 Ns, 100 N cap, random XY
directions/upper-body locations, with small wind. No new reset perturbation
distribution in this endpoint. Low/tilted training-collapse termination and
maximum three finite held numerical terminals remain; invalid clocks abort.
Native evaluation keeps original physical-fall criteria and complete aftermath.

For this version only, replace the joint-summed calm imitation penalty with
`.01 * mean(((command - archived_command)/.05)**2)`. This is a weak, per-command
action prior. Preserve and report the historical archive KL metrics, including
their original pass/fail verdicts, but do not roll back this version solely for
violating exact-action preservation. Physical calm gates remain mandatory.
Checkpoint configuration must name the changed rule and reject incompatible
resumes. Existing actor versions retain all their old hard preservation rules.

Run bounded CPU segments under AIRA (4 GiB host cap), checkpoint every completed
update and preserve optimizer/RNG/counters across segments; physical episodes
restart as explicitly documented. No intermediate development model selection.
No GPU is required. Stop this overnight batch by 08:25 Tallinn at the latest.

## Selection and evidence

At the single completed endpoint, evaluate matched native development starts
100–105 for calm and tiny sequences first. Admit expansion only with no invalid
physics, at least 5/6 calm survivors, mean calm pre-fall time at least 95% of
the supervised initializer and mean stable fraction no more than .05 lower.
Allow different successful poses/trajectories. If failed, preserve the endpoint
and reject it; do not select intermediate checkpoints.
Also require no lost tiny-sequence survivor count and mean forward speed in
[.75, 1.25] m/s in calm and tiny sequences, so survival cannot replace the task.

If admitted, run existing 50-trial development expansion (110–119, calm/tiny/
gentle/shoulder/back) against the same supervised initializer. Require calm
survival ≥9/10, mean calm pre-fall time ≥95%, mean stable fraction degradation
≤.05; tiny/gentle/back survival counts must not drop. Require either one additional
established back recovery with increased back survival, or at least two shoulder
survivors with established recovery. Report individual regressions and original
legacy gates separately; don't reinterpret old failed gates as passed.

Add a declared nearby-state diagnostic on development starts 120–125, graph
initializer versus endpoint: sham, +1e-6 and ±.05 m/s world-Y COM velocity
interventions at 1.4 s, 16 s horizon, complete fall aftermath. These are state
interventions with no invented force cue. Run only after the physical screens;
require no invalid transitions and no lower survival count in each condition,
with mean pre-fall time ≥95% and stable fraction degradation ≤.05 overall.
This is a limited local diagnostic, not proof of global control stability.

Preserve untouched final tests. Produce selected successes and failures, actual
force/contact/momentum diagnostics, and complete falls. Never infer a quick
recovery step from force magnitude or survival alone. If the bounded endpoint
fails, investigate measured credit assignment, exploration, state coverage and
interface capacity before declaring another experiment; do not run indefinitely
or promote a visually pleasing but physically regressed actor.
