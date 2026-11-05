# Articulated recovery experiment

The full-body path uses all **700 muscle actions** and the released teacher's
frozen **3,601-value observation normalization**. Shoulder, elbow and spine
actuation is available during locomotion; it is not deferred to gesture training.
The signed connectome remains fixed. The learned encoder, neuron gains/biases and
readout provide the body interface. This is a stateless graph controller with two
message-passing rounds, not a spiking simulation of the complete fly brain.

**Current initializer (31 October):** read
[retained-controller.json](../configs/retained-controller.json) and verify its
checkpoint checksum. The qualified-data 300k imitation continuation passed the
physical screen and expanded development comparison. The original 250k model is
preserved as a comparison; all later PPO branches tested so far remain rejected.
The improvement is a result of supervised continuation with additional qualified
examples; extra training time and data changes were not isolated experimentally.

**2 November evening:** the independent 4,096-update force-cued input fit now
passes its separate recovery gates while preserving all calm trajectories.
Back-shove recovery improves 4/10→6/10; lateral jabs remain 0/10. The promising
candidate is hash-pinned separately from retained 300k. Its two newly recovered
cases settle slowly (7.38/11.96s after force end), so fast robust corrections
remain open. The current fresh numerical-terminal PPO target is still in flight.
Selected arm/torso feedback interventions are prepared; correlated-exploration
qualification and a gated-readout hypothesis are separate next-method preparations,
not changes to that active endpoint. Follow progress for actual completion.

**1 November:** the retained initializer is unchanged. The original episodic
readout search regressed on calm development. Its centred-direction follow-up
preserved calm completion and improved tiny-push completion from 6/10 to 9/10 in
the expansion, but gentle completion fell 4/10→3/10 and back-shove completion
5/10→4/10. Both branches are rejected for general recovery. A separately declared
300k→350k continuation on exactly the same training data lowered imitation error
but regressed on calm physical screening, so it is rejected too. Do not resume
these actors or choose an intermediate 310k–340k checkpoint post hoc.

The centred result makes calm-preserving exploration worth investigating, but
does not prove its mechanism or generality. A next bounded method audit should
measure readout-feature variation on matched training calm/perturbed states and
whether directions can preserve calm actions while changing unstable-state
feedback. Check rank and conditioning before assuming such a subspace exists.
Keep explicit physical returns, broader training starts, unchanged development
gates and the retained parent. Contact channels or phase adaptation are separate
interface experiments, not established explanations for these failures. Avoid
another unchanged-data continuation or larger PPO run without a new, testable
reason to expect a different result. See the full decisions in progress.md.

### Training-state feature audit, 1 November late evening

The [offline audit](../artifacts/verification/recovery-feature-audit-v2-20261102/report.json)
now measures this question using the retained 300k actor. It fits on saved training
starts 501–503 and checks separate training starts 504–507, pairing the same elapsed
frames in calm and gentle-force traces before either terminal minus 0.5 s. Start
500 has too few valid post-onset frames and is explicitly excluded; the first
audit aborted on that condition, with its log retained. No development/final-test
states entered the fit.

The 512 readout features have **291** calm covariance directions above 1e-6 of
the maximum eigenvalue. Generalized covariance directions can affect forced states
much more than calm states. However, at the strongest tested regularization,
0.001 fit-calm command RMS becomes **0.00324–0.00384** on held-out calm states,
with individual command deviations as large as **0.119**. Weaker regularization
produces much worse outliers, up to near full-range action changes. The audit
reports all nine directions and verifies that the policy is unchanged.

This supports further study of state-dependent correction, but **does not justify
calling these directions a calm null space or using them unbounded in physics**.
Broader calm-state coverage and per-state/per-command drift checks are needed
before a projected readout experiment. Keep the physical calm gate. The successful
audit took 6.60 s admitted, 755,228 KiB peak host RSS, with CUDA disabled.

## Initialization and task

The user's **1 November evening** steering adds a more specific objective path:
[biomechanics-guided recovery](biomechanics-recovery.md), including momentum-aware
support/step targets and shoulder/arm/trunk coordination. The existing velocity
term already represents linear-momentum tracking up to mass scaling; the pelvis
angular-speed term does not measure whole-body angular momentum. The decomposition,
separate current-state sampler and contact-wrench measurements are now verified.
The versioned centroidal reward/critic and explicit balance sensory interface
have been tested in two declared PPO pilots; both lost calm performance. The two
subsequent impulse/correction-data imitation pilots also failed broader physical
gates. Retain 300k and keep their implementations and failure evidence for method
development; do not resume a rejected endpoint. Selected teacher-intervention
controls now measure farther foot placement into the shove and small touchdown-
time changes. These remain teacher responses, not a new fly skill. See the latest
progress and biomechanics guide for the bounded physics-throughput and reference-
timing investigations.

`human_fly.imitation` fits the full-body teacher's raw action and transformed
muscle-control targets. The initial dataset has 16,000 physical frames from training
seeds 10–49 and 4,000 frames from development validation seeds 100–109. All use
CycleFrame(1). Full-body checkpoints live separately from the older 100-action
checkpoints. Further teacher queries on student-reached states are available
through `human_fly.dagger --body full` if distribution drift prevents walking.

The 31 October correction dataset includes 14 complete teacher walks under calm
or gentle forces plus one causally triggered teacher takeover that rescued a
failed fly trajectory. All 15 are training-only, without falls/invalid transitions
and with a final physical stability dwell of at least one second. Takeover labels
remain separate from pure-fly evaluation. Retaining the original data gives
52,189 total rows. The 275k intermediate actor failed physical gates, even though
its imitation error decreased; the 300k actor passed. This is why imitation loss
alone cannot select the motor controller.

`human_fly.ppo` then refines a full-body checkpoint using `RecoveryEnv`. The first
task commands **1 m/s along world X**, with the cyclic gait reference still in
the observation. It is not yet a general speed/heading controller. Arbitrary
steering needs a body-relative observation/command interface and reference
transformation; changing the reward alone would leave contradictory targets.

The physical reward prioritizes forward velocity, uprightness, pelvis height
and surviving without a fall. Smaller costs discourage muscle effort, rapid
control changes and excessive pelvis angular speed. Pose imitation contributes
at most 0.05 per step versus 1.5 for the principal physical terms. A small offline
action-imitation anchor preserves useful calm behavior; there is no strict arm
pose requirement on disturbed states. No reward is given merely for waving arms.
The initial coefficients are experimental and are recorded with source snapshots.
The legacy metric name `activation_mse` denotes error after the sigmoid command
mapping. It compares transformed muscle control inputs; it is not an error
measurement on MuJoCo's separately recorded internal `act` state.

Original pose-tracking failures remain diagnostics. Training terminates on the
physical fall detector or the configured time horizon. Invalid/non-finite
transitions and simulator clock resets abort the experiment by default. The
later opt-in numerical-failure handling is described below. The asset has no enabled arm/hand collision surfaces, so it can
use arm momentum but cannot learn a hand-supported catch with this geometry.

## PPO details that affect interpretation

The implementation follows the clipped policy objective in the
[PPO paper](https://arxiv.org/abs/1707.06347). It uses a separate value network,
generalized advantage estimates and a fixed small Gaussian exploration scale.
The raw Gaussian command sample is saved and scored before fixed muscle expansion,
clipping to [-1, 1] and the upstream sigmoid muscle mapping. Likelihoods of clipped actions
would be incorrect. Exact Gaussian KL checks limit repeated minibatch updates;
this is an early-stop heuristic, not a mathematical trust-region guarantee.
After the initial smoke run, critic fitting was separated from actor updates so
an actor KL stop does not also stop value learning. Logs count actor and critic
minibatch updates separately; the critic uses all configured passes unless the
job's stop/deadline fires.

`--reward-scale` optionally rescales rewards used by the critic and GAE, leaving
the physical task and logged episode rewards unchanged. It defaults to 1. A
common positive scale cancels when actor advantages are standardized if values
are scaled consistently; the finite critic's optimization and gradient clipping
can still behave differently. Checkpoints record these units and reject resumes
with a different scale. Logs include value/GAE target means, target spread and
explained variance. A smaller squared loss after rescaling is **not** evidence
of a better critic; compare dimensionless fit diagnostics and physical results.

Time limits bootstrap the final state's value; physical falls do not. Advantage
recursion stops at every episode boundary, including a truncation, as required
by [Gymnasium's time-limit treatment](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).
Tests exercise these distinctions. Checkpoints include policy, critic and
optimizer state. Resuming starts new physical episodes and does not claim exact
simulator/RNG continuation. Checkpoint step counts are environment steps in that
particular PPO run, not imitation updates or lifetime training steps.

Physics remains CPU MuJoCo. CUDA accelerates network learning/inference only.
The runtime serializes project experiments, enforces the actual Tallinn work
window and job deadline, and monitors a conservative whole-device VRAM bound.
The framework allocator is capped separately; it cannot account for all driver
or graphics memory. See runtime logs for measured peaks and failures.

## Development evidence

`scripts.evaluate_fullbody` records deterministic calm/wind/push trials with the
same physical starts and a 1.5-second fall aftermath. `scripts.analyze_fullbody`
checks matched pre-push prefixes, physical impulse, upper/leg control differences
and selected articulated joint changes. Those changes establish feedback, not
that the feedback helped. A controlled teacher intervention now replays matched
calm torso/arm commands while retaining the leg feedback law. It changes left-side
jab and back-shove results from 0/4 falls to 4/4 falls in each scenario. This is
a net closed-loop teacher effect, not isolated arm causality. The later 250k fly
controller also has its own matched intervention: replaying calm torso/arm commands
makes all three tested back-shove starts fall within 3.66 s, while full feedback
keeps two upright through 11.70 s. A separate shoulder/arm-only intervention also
degrades outcomes. See [measured comparisons](experiment-results.md#articulated-700-muscle-results-30-october).

Recovery requires velocity within **0.35 m/s** of [1, 0], trunk upright cosine
at least **0.85**, pelvis height at least **0.75 m**, and roll/pitch angular speed
at most **2.5 rad/s**, sustained for **1 s** after the push. These are fixed
development diagnostic bands. Maintaining the band is separate from leaving
and regaining it. A later fall or invalid simulation rejects a recovery label.
The reported recovery latency uses the start of the final qualifying stable
interval; an earlier temporary return is reported separately. A horizon ending
within a stable interval does not establish indefinite robustness.
Band departure/return can occur well after the force pulse; inspect the timestamps
and matched calm trajectory before calling it an immediate push response. The
first short-horizon fly recovery examples all fell when observed longer.

Use only development seeds for checkpoint selection. The already opened legacy
final-test seeds 1000–1019 are not a new holdout for this work. Freeze a candidate
before opening fresh final-test seeds. Actual runs, artifacts and limitations are
recorded in [progress](progress.md); implementation alone is not a learning result.

## Initializer-behavior preservation experiment, 31 October

The previous offline teacher-action anchor did not protect the learned fly's
calm gait. A new optional `--behavior-data` archive contains the initializer's
own deterministic actions on stable states it physically visited. The first
archive has 2,327 rows from separate training seeds 200–215, sampled every third
control frame in the existing physical stability band and before fall minus
0.5 s. These are student behavior targets, not teacher demonstrations. Dataset
and checkpoint hashes are checked when loading; development seeds are excluded.

The penalty is equal-variance Gaussian KL in **138 independent command
dimensions**, with a separately recorded scale (initially 0.01). It is zero at
the initializer up to numerical precision. It constrains changes on those calm
training states rather than imposing teacher poses on pushed states; successful
physical recovery still has to be measured. Training can mix an independently
seeded fraction of calm episodes and fit the critic for a few updates before
altering the actor. Discount/GAE coefficients are explicit CLI parameters.

`--actor-scope decoder` optionally adapts only the existing graph readout. The
encoder and neuron gains/biases stay fixed, while all 138 whole-body command
outputs remain trainable. Every motor feature still passes through the fly graph;
there is no parallel feedback controller. Default `all` retains full adaptation.
Actual parameter deltas and initializer-state command drift are measured after
training. A reduced parameter scope or small action drift does not guarantee gait
preservation, so physical calm and repeated-push development gates remain required.

Training episode logs now report valid applied pulse counts/durations/impulses.
Rejected numerical transitions do not enter that force ledger. Checkpoints from
the new experiments are kept separate from the retained 250k baseline; see
`ops/overnight-20261031.md` and progress for their eventual measured outcomes.

## Muscle grouping experiment

The pinned DynSyn teacher configuration defines **138 muscle groups**, covering
all 700 actuators: **44 leg groups and 94 upper-body groups**. The upstream
`DynSynLayer` can apply state-dependent adjustments within a group, but the teacher
as loaded in these experiments emits identical commands within each group.
`scripts/group_fullbody_policy.py` checks that equality in all collected training,
teacher-query and development-validation labels before accepting a grouped actor.
The grouping is pinned in `configs/fullbody-muscle-groups.json`.

This provides a smaller, explicit muscle interface for comparison: the fly graph
commands 138 values that a fixed index mapping expands to 700 muscle controls.
Torso and arm groups remain independently controllable; their joints are not
frozen. The grouping constrains variation between muscles in the same group and
must be disclosed. It is not an added human feedback policy or a graph bypass.

Initialization averages the existing 700-channel decoder weights/biases within
each group, preserves the encoder and graph parameters, and resets Adam's state
because the decoder shape changes. The update counter retains the parent's
100k pretraining updates. Grouped imitation gives equal weight to each of the
138 independently commanded groups. Unweighted 700-muscle validation errors
remain comparable. A separate optional `--leg-loss-share .5` experiment divides
initialization loss equally between the 100 leg and 600 upper-body channels;
its default remains unchanged for existing checkpoints.

For grouped PPO, Gaussian samples, likelihoods and KL use **138 command values**.
The fixed expansion happens afterward. Scoring 700 repeated coordinates as
independent samples would be incorrect. The body, normalizer and physical reward
are unchanged. Physical comparison, rather than lower offline error alone,
determines whether either initialization is useful.

## Explicit numerical failure handling

The longer PPO run stopped after 41,298 collected steps because MuJoCo reset its
clock during unstable dynamics; only 40,960 steps had reached completed updates.
That regressed candidate is preserved and is not promoted. Exact failure capture
now saves pre-step integration state, action/excitation, generalized velocities
and accelerations, seed, and clock evidence. A known development failure was
reproduced with its complete prefix unchanged in both handling modes.

`--invalid-dynamics terminal` is an explicit alternative to the default abort.
It rejects the invalid/reset observation and returns the last finite observation
as an **absorbing failure terminal**, with reward **-20**, no value bootstrap and
no GAE propagation into the reset episode. This terminal is a modeling decision,
not a valid simulated physical transition. Logs/checkpoints distinguish such
terminals, valid physical steps and physical falls. More than the configured
three failures aborts the run; exact fault snapshots remain available.

The optional `--max-generalized-speed 1000` numerical envelope also rejects
exploding finite states before the simulator's clock-reset check. This generous
threshold uses native qvel units and is not a biological speed limit. It does
not change the evaluation fall detector or the pinned body timestep. Candidate
evaluations continue to count invalid simulations as failures.

The conservative follow-up also tries a larger calm imitation anchor, evaluated
in independent command space (`--anchor-space commands`) so large muscle groups
do not dominate by duplication. This is separate from the soft pose term in the
physical task reward; exact torso/arm poses are not enforced on disturbed states.

That follow-up completed 50,000 decisions (49,999 valid physical transitions and
one numerical-failure terminal) in 340.21 s. It also regressed in deterministic
calm and back-shove tests, so the 250k imitation initialization remains the
baseline. This is a functioning bounded learning path, not evidence that the
current PPO objective and initialization reliably improve recovery. The next
experiment should constrain changes on the initializer's own state distribution,
retain physical calm tests as a gate, and investigate numerical failures before
scaling the same run. Fresh final-test seeds remain unopened.


## Episodic readout search, 1 November

`human_fly.parameter_search` implements a second physical-reward learning path.
A deterministic candidate keeps its weights fixed throughout each 16-second
simulation. Paired positive/negative parameter directions estimate a full-episode
return direction without a critic or per-step action noise. Only decoder weights
and biases change; all 138 independent commands, including the 94 upper-body
groups, participate. The graph and encoder remain unchanged. Commands still pass
through the graph and retain closed-loop body feedback.

The radius is calibrated after tanh on the retained actor's saved training-state
features. It is not a guarantee of physical stability. Acceptance additionally
requires paired calm preservation, no new numerical failures, bounded forward
speed, stability fractions and improved forced-trial return on both training
and separate acceptance starts. Those acceptance starts are reused training data,
not an unbiased test set. Checkpoints preserve the immutable parent identity and
separate imitation-update count from search simulation steps.

The fixed two-iteration pilot and its radius ladder/fallback were declared in
[`ops/overnight-20261101.md`](../ops/overnight-20261101.md) before execution.
The first iteration accepted no update. The second accepted one proposal on
training/acceptance starts, but it subsequently failed the unchanged development
screen: tiny-push completion improved 4/6→6/6 while calm completion fell 5/6→4/6
and calm stability worsened. It is rejected for promotion. The 300k imitation
initializer remains retained. Full results, individual failures and resources
are recorded in [progress](progress.md).
A training proposal must never replace the retained manifest without development
comparison. No final-test seeds are opened by the pilot.

## 2 November: vector training and exploration alternatives

The [bounded vector pilot](../ops/vector-recovery-20261102.md) uses sixteen GPU
worlds, independent resets, actual GPU contact forces, aligned biomechanics and
a complete-archive preservation bound. Its outcome belongs in progress and the
unchanged native development gates; throughput and low action drift are not
evidence of better balance. A separate
[timing diagnostic](../ops/reference-timing-probe-20261102.md) tests the retained
tracker's response to a small, coherent reference-rate change, with exact neutral
controls and unchanged physical time. Neither adds a learned phase adapter yet.

[Lattice](https://arxiv.org/html/2305.20065) is a relevant alternative to independent
muscle noise: latent perturbations induce actuator correlations, and its PPO
implementation accounts for the resulting full Gaussian covariance. The authors
report that longer temporal correlations can hurt their MyoSuite PPO tasks; this
is not evidence that arbitrarily persistent noise will help walking. The
[official implementation](https://github.com/amathislab/lattice) uses an older
SB3 stack and is a reference to inspect, not a dependency upgrade for this repo.

A possible controlled follow-up is spatially correlated noise from the retained
decoder, first without temporal persistence. Our decoder ends in tanh: its output
is not the paper's linear Gaussian output. A valid experiment would sample and
score the Gaussian before tanh, use the same transform for every sample, compare
with an independent pre-tanh control, and calibrate both on training-only states
to comparable command perturbations. Verify covariance, log probabilities,
gradients and checkpoint identity before physics. The current pilot remains
unchanged. This is an unimplemented hypothesis, not a Lattice reproduction or a
newly demonstrated recovery capability.


### Further primary-method checks, 2 November afternoon

[MuscleMimic (2026)](https://arxiv.org/html/2603.25544v1) uses a different,
416-muscle full body with GPU simulation and a conventional learned policy.
Its experiments emphasize data diversity and report improved long-run stability
with fewer optimization epochs per rollout. Its ablations use two billion
simulation steps, far beyond our short adapter pilots. Those results motivate
separate tests of coverage and update size; they do not establish a directly
transferable checkpoint, training budget, or recovery result for MS-Human-700.
We retain this project's pinned body and fly-graph motor path.

[Reflex-informed neuromuscular RL (2026)](https://arxiv.org/html/2609.11733v1)
reports recovery from brief backward pushes by adapting four reflex parameters.
Its model is sagittal-plane, 18-muscle, with a rigid torso, so it does not solve
our lateral or articulated-upper-body problem. It supports investigating useful
low-dimensional coordination rather than importing its gains or bypassing the
fly graph with a hand-coded motor controller.

The [PLOS balance study](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0320211)
now has an accessible primary page. It tests standing recovery, terminating on
foot lift or sliding beyond 1 cm; its training takes about forty hours. Random
zero-velocity initialization outperformed its tested curriculum. Thus neither
its stepping restrictions nor a generic assumption that curriculum always helps
should be copied into our walking task. These papers are method context, not
new measurements of this project.

The immediate separate supervised hypothesis is declared in
[impact-supervised-20261102](../ops/impact-supervised-20261102.md): keep the new
causal force gate, broaden qualified supervision to four fitting starts across
two sources, and freeze the original gait weights. It remains unrun at declaration.
