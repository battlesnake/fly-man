# Next bounded learning experiment: explicit balance input through the fly graph

Status at 2 November 01:04 Tallinn: **implemented and verified; fixed
65,536-decision endpoint completed and rejected**. Calm survival fell 5/6→4/6,
tiny-sequence survival 4/6→3/6; all three initial gates failed. No expanded test
or intermediate-checkpoint selection. Retain 300k and do not resume this actor.
Read progress for the measured resources and follow-up diagnostic. The 1 November centroidal
critic/objective PPO and 310k impulse-data continuation both failed their complete
physical gates. Continue from the retained 300k manifest, never either rejected
actor. Read the final progress entry before executing this specification.

## Hypothesis and implementation

The previous experiment gave explicit COM/contact/segment-momentum features only
to the critic. Test whether exposing those measured features to the actor through
a small learned sensory interface improves feedback while preserving the existing
gait interface. This is a hypothesis, not an established explanation of the failures.
The readout audit found selective directions but substantial held-out calm outliers;
do not treat a low-variance covariance direction as a safe null space.

Add an opt-in, versioned balance input to the connectome encoder. Keep the original
3,601-value normalized observation and its encoder unchanged. Append the existing
35 fixed-scale measured balance features, and add a **zero-initialized linear
projection into the same input neurons before their activation**. All subsequent
computation must traverse the existing signed graph and muscle readout. No direct
balance-to-muscle controller, force-onset oracle, or teacher takeover at evaluation.
Contact features retain the explicit solver timestamp. Undefined below-floor
pendulum targets remain unavailable, with the tested finite terminal-state feature
handling; never invent a capture point by clamping height.

Freeze all old actor parameters in the first experiment; train only the new
sensory projection. Every one of the 138 independent muscle commands, including
legs, torso and arms, can still respond through the graph. Record the actual
trainable parameter count. Keep the physical command at world-X 1 m/s for this
isolated test; arbitrary turning/speed commands require a later observation and
reference transformation.

Update checkpoint loading, physical recording, training observations and behavior
archives consistently. The 35 features must be sampled before the action, recorded
alongside the actual policy observation, and supplied identically during evaluation.
Do not accidentally give the critic duplicate copies or normalize these fixed-scale
features with the old teacher's 3,601-dimensional statistics. Reject incompatible
checkpoint/feature versions on resume. Old checkpoints must retain their old path.

## Required verification before GPU learning

- Verify the retained checkpoint hash and archive the converted initializer's
  provenance. Zero new weights must reproduce parent actions; old parameters
  must remain bit-identical after an adapter optimizer step.
- Test graph routing and gradients, dimensions, checkpoint round-trip and legacy
  loading. Sensory signals must not bypass the connectome.
- On matched **training** starts 600 and 601, compare the unchanged parent against
  the zero-initialized conversion under calm and gentle forces. Check native
  qpos/qvel/act and actor inputs, not only mean action error. Keep separate data
  sampling so live MuJoCo caches are unchanged.
- Collect a new initializer-action preservation archive on training starts
  600–615, using the existing stable-state/before-fall rule, with the complete
  augmented observations and converted-checkpoint hash. Original actions are
  behavior targets, not teacher labels. Verify reproduction on the complete
  archive and report per-state and maximum command drift as well as average MSE.
- Run the complete CPU suite and a short actual PPO update smoke. No final-test
  starts; no promotion of conversion/smoke checkpoints.

## Fixed learning endpoint and decision

Provided verification passes, run **one 65,536-decision endpoint** from the converted
300k parent, using the aligned centroidal reward/critic, only the new sensory
projection trainable, lr **1e-6**, rollout 1,024, batch 64, three epochs, eight
critic-only warmup updates, std .01, behavior KL weight 1 at std .01, no offline
teacher-action anchor, calm probability .5, gamma .995, GAE .98, reward scale .02,
KL limit .03, horizon 16 s, seed 912, maximum three rejected numerical transitions
and the existing generalized-speed envelope 1,000. Use the existing gentle
multi-push training configuration. Save safety checkpoints, but evaluate only the
declared endpoint; an interrupted shorter run is not the completed experiment.

Use an AIRA host cap appropriate to the verified footprint (previous PPO needed
5 GiB), the 2 GB framework allocator, aggregate VRAM monitor and project-only
shutdown. Bound GPU worker/supervisor/outer scope to approximately 1,800/1,900/1,960
seconds, shortened to the actual nighttime cutoff. Daytime remains 5/10 ms paced;
00:30–08:30 Tallinn permits unpaced work under the 8 GB aggregate budget. New
night experiments stop at 08:15, compute by 08:25, report by 08:30.

Apply the **unchanged** twelve-trial screen against 300k, then the complete
50-trial expanded comparison only if the screen passes. Preserve complete falls,
invalid physics and all regressions. If fully qualified, use the existing 30-second
multi-push stress/upper-feedback/contact diagnostics plus matched short-strong and
long-weaker impulses. Neither a changed action, a longer fall time nor a single
early contact establishes recovered balance or an extra recovery step.

If it fails, retain 300k and investigate the recorded failure. Do not simply extend
this actor or run more unchanged-data imitation. A separate next data hypothesis
is qualified teacher correction **from retained-fly-reached disturbed states**,
with earlier, explicitly labelled training-only interventions; clean teacher
trajectories did not transfer general recovery. Qualification must include full
physical survival and sustained final stability, and such intervention episodes
must never be presented as pure-fly success.

After recovery materially improves, the next full-game dependency is a body-relative
speed/heading interface, then walk/run/stop/turn transitions, then room exits and
swatter avoidance with the small blurred/noisy color observation. Gestures remain
last. See the established training and visualization plans; the room fixture alone
does not mean navigation has been learned.
