# Recovery learning gaps, 2 November evening

**3 November update:** the native sensitivity diagnostic now establishes a
controller weakness in two training starts even with exact repeated native
shams. The force-gated correction is exactly silent in those unforced runs.
The next declared experiment is an always-active graph-output correction with
a weak action prior and physical calm gates, in
[native stability learning](../ops/native-stability-learning-20261103.md).
This supersedes the earlier idea below that every future correction must remain
inactive on never-disturbed episodes. Exact calm identity preserves known
failures too; the user's objective is stable task feedback. The GPU collapse
pilot has not started and is deferred for native CPU learning qualification.

The qualified supervised graph readout improves back-shove survival to 7/10
and established recovery to 6/10, but every tested strong lateral jab still
falls. Those development results motivate investigation; they do not justify
tuning thresholds against fresh final tests. The first readout PPO continuation
aborted on numerical divergence before its declared endpoint.

## Demonstration coverage

The pinned fitting archive has 1,126 rows on four starts. Only **102 rows from
one right-jab teacher correction** are lateral. The remaining 1,024 are fore/aft
corrections or teacher impulses. The separate label-check set has one 100-row
leftward sustained example but no lateral-jab correction. Do not move held-out
rows into training to conceal this gap. These counts come from the immutable
manifest in `artifacts/imitation/impact-corrections-v2-20261102-data`.

The earlier pure-teacher probe had no successful right jab or right sustained
trial; an early takeover from a fly-reached state rescued one right jab. Thus
querying this teacher is not an unlimited source of good lateral responses.
Future data collection should sample both directions and gait phases, include
moderate impulses before large ones, and retain failed attempts in the ledger.
Only physically qualified corrections should become demonstration targets.
The current random-direction RL distribution already includes lateral forces;
limited teacher coverage is a hypothesis about learning difficulty, not proof
that RL never sees sideways pushes.

## Finishing a recovery

The current load trace has a 0.5 s decay constant. After a force ends its value
falls to about 1.8% of the end value in 2 s and 0.034% in 4 s, absent another
load. Several observed successful back-shove trials take substantially longer
to remain in the stability band. These facts motivate testing a recovery state
that persists until stability is regained; they do not prove the current trace
caused a late failure. During windy training the cue can also be refreshed.

A later version could latch a real past impact and use current momentum,
uprightness and contact state to decide when to release the recovery controller.
It must remain exactly inactive on never-disturbed calm episodes, use causal
observations, and avoid teaching the actor to prolong the latch for reward.
Changing the gate changes the actor's effective policy, so it needs new native
parity/data handling and a separately declared endpoint. Do not alter a running
experiment's gate or reinterpret old checkpoints under new semantics.

## Research that informs the next experiments

DeepMimic shows why starting from different phases of a demonstration can make
difficult motion stages learnable, and uses early termination after failure.
Our inference is to consider verified post-impact recovery states as training
resets, not only ordinary gait phases. Such resets need muscle activation,
reference phase, solver state and causal-cue provenance; a copied pose alone is
insufficient. This would be a new experiment, not a reproduction of DeepMimic.
[Peng et al., 2018](https://xbpeng.github.io/projects/DeepMimic/DeepMimic_2018.pdf).

A musculoskeletal curriculum study combines changing morphology with staged
balance/walk/run tasks and reports substantial differences between curricula.
Its runs use tens of millions of steps, so a few hundred thousand decisions here
should be treated as a bounded continuation test, not an ample from-scratch
budget. We will keep this rig fixed; the applicable hypothesis is staged task
difficulty and broader useful experience, rather than scaling its anatomy.
[Badie et al., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12181307/).

Work on robot push recovery jointly adapts step timing and feasible footstep
regions, including cross-over steps. Its QP planner and inverse-dynamics
controller are different from our graph-to-muscle controller. The transferable
lesson is to measure actual landing timing and placement, and permit several
steps/cross-over strategies instead of prescribing an always-faster gait or a
fixed side-step. It does not establish a suitable muscle action for this model.
[Egle et al., 2024](https://arxiv.org/html/2411.01000v1).

The immediate implementation addresses the saved numerical failures with an
explicit, training-only collapse termination, before another fixed RL endpoint.
See [the declared correction](../ops/training-collapse-20261102.md). Native
evaluation and full selected fall recordings remain unchanged. Broader lateral
data and persistent recovery gating are next hypotheses, contingent on the
measured outcome rather than simultaneous untracked changes.

## 3 November: feedback fragility and the next evidence to collect

Small trajectory differences alone do not identify overfitting. Our native
diagnostic now supplies stronger evidence: the repeated sham is identical while
some nearby perturbed states fail, and the teacher handles several of those
states better. DAgger explains why imitation can perform well on demonstration
states yet fail after its own actions take it elsewhere; it trains on states
visited by the learner. This supports collecting physically verified corrections
from learner-reached states, but does not prove that distribution shift is our
only problem. Our teacher also has recovery limits.
[Ross, Gordon and Bagnell, 2011](https://proceedings.mlr.press/v15/ross11a.html).

The current continuation uses a fixed spatial command covariance and samples
fresh noise every control step. It is not a reproduction of Lattice, whose
state-dependent latent/action noise is correlated across actuators and time.
Their muscle experiments concern pose, reaching and manipulation; improvements
are task-dependent. If our continuation fails, measure how exploration changes
foot placement, upper-body momentum and visited states before merely increasing
noise. Any temporally correlated replacement needs correct likelihood, reset,
RNG and checkpoint handling and a separately declared experiment.
[Chiappa et al., 2023](https://arxiv.org/html/2305.20065).

DEP-RL provides another primary example of exploration tailored to overactuated
musculoskeletal systems, reporting reaching and locomotion gains. Its additional
self-organizing exploration controller is not our fly-graph actor. The useful
hypothesis here is to assess state-space coverage and effective physical changes
per action perturbation; adding a separate motor controller would change the
project architecture and is not part of the running endpoint.
[Schumacher et al., 2023](https://arxiv.org/html/2206.00484v2).

For the always-active native pilot, inspect critic explained variance, accepted
actor minibatches, calm versus disturbed episode durations, sampled impulse
distribution and numerical/collapse counts. Training reward and survival under
exploration are diagnostic only; promotion still requires deterministic native
physical gates and matched selected replays. Do not change the current training
distribution or select intermediate actors in response to these logs.

Native collection is a diagnostic and learning alternative, not evidence that
GPU physics is intrinsically unsuitable. Bitwise repeated trajectories are not
the control objective; bounded task errors and recovery are. The native pilot
removes one backend difference while testing the always-active correction.
If useful learning is established, revisit the qualified GPU backend for scale,
using physical task/force/contact agreement and disturbance robustness rather
than demanding identical long-horizon trajectories. Its early-collapse guard
already addresses a documented class of fallen-state failures. This is a future
backend qualification, not authorization to reinterpret existing checkpoints or
change the active native endpoint.

### A concrete temporal-exploration hypothesis

Autoregressive policies explicitly condition Gaussian actions on earlier
states/actions, enabling temporally coherent exploration with a tractable
likelihood. The paper also discusses episode initialization and policy-update
boundaries. Its results are not evidence for our muscle controller.
[Korenkevych et al., 2019](https://arxiv.org/html/1903.11524).

Our possible fixed-covariance, first-order adaptation would use conditional mean
`mu(s_t) + rho * (raw_action_(t-1) - mu(s_(t-1)))` and covariance
`(1-rho²) * C` on ordinary steps. Recompute **both** means under the proposed
parameters when scoring PPO likelihoods; reusing a stored old residual would
define a different update. Keep raw commands before environment clipping.

This needs explicit per-world history/reset flags, correct initial covariance,
critic access to relevant history/noise state, and declared handling at optimizer
boundaries. Before learning, verify rho=0 equivalence, stationary covariance,
lag correlation, conditional likelihoods/gradients, isolated resets and
checkpoint/RNG behavior. Deterministic evaluation must reduce to the graph mean.
The independent-noise native endpoint has completed and was rejected. These rules now define a separate prospective conditional-PPO endpoint, not a reinterpretation of that actor.

The frozen 24-run physical probe and selected replays are complete. They do not
establish a frozen-performance advantage for temporal noise. The conditional
PPO integration passes 140 tests and a real 512→768 native continuation, including
likelihood/history/bootstrap/reset audits. The separate 262,144-decision learning
endpoint is active; physical improvement is unknown. See
[temporal exploration qualification](../ops/temporal-exploration-probe-20261103.md)
and [the declared learning endpoint](../ops/temporal-stability-learning-20261103.md).

### Mechanics-based shaping needs a specific learning diagnosis

A possible future potential is a bounded negative measure of horizontal
momentum error, excess whole-body angular momentum and trunk tilt. Applying
`gamma * Phi(next_state) - Phi(state)` can supply a transition-level signal
without changing the ideal discounted optimal policy under the theorem's
assumptions. An arbitrary bonus for placing a foot or swinging an arm has no
such guarantee. Terminal potential and horizon bootstrapping must be consistent;
invalid physics cannot supply a fabricated mechanical next state.
[Ng, Harada and Russell, 1999](https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf).

This is not automatically a better policy-gradient signal. Our algebraic check:
if `V_shaped = V - Phi`, then
`r_shaped + gamma*V_shaped(next) - V_shaped(current)` equals the original TD
residual exactly, with consistent terminal handling. Thus GAE also stays equal
when the value transformation is exact. The practical hypothesis would concern
initialization or value approximation, not adding information that an exact
critic lacked. Related equivalence results connect potential shaping with
Q-value initialization; they do not establish a benefit for this neural PPO
implementation. [Wiewiora, 2003](https://arxiv.org/abs/1106.5267).

Before such a pilot, inspect value errors around impacts and recovery, rather
than treating high explained variance on bootstrapped GAE targets as evidence
of accurate long-horizon recovery values. This remains research, not a change
to the active physical reward. Desired momentum, actual ground reaction,
feasible landing position/timing and sustained recovery remain the mechanical
quantities of interest; no standalone arm-motion or foot-box bonus is added.

### A possible source of recovery examples beyond the released teacher

If lateral recovery remains absent, short-horizon trajectory search could try
to generate additional training demonstrations from saved learner-reached
states. iCEM is a primary example of sampling-based planning with temporally
correlated candidates and reuse of good trajectories. Its reported gains are
on other control tasks, not this 700-muscle body.
[Pinneri et al., 2020](https://martius-lab.github.io/iCEM/) ·
[official implementation](https://github.com/martius-lab/iCEM).

Our prospective diagnostic would search bounded, smooth command adjustments
in a small coordination basis around the frozen graph's feedback. Keep the
unchanged actor as an explicit candidate, verify saved-state restoration, and
score actual momentum/task errors with a long unassisted continuation. A plan
that only postpones a fall cannot become a successful demonstration. First
test native physics on a few training states, with strict search/compute caps;
GPU-selected trajectories would need independent native replay qualification.

This would be a **planner-assisted teaching intervention**, not learned fly
recovery. Any useful examples would subsequently be distilled through the graph
and subjected to independent physical gates. The bounded prototype in `scripts/local_recovery_search.py` is implemented
and passed native qualification. Its fixed search completed on 3 November:
three of four selected plans meet the survival/stable-tail criterion; independent
recording review is the active next step. Its scope is declared
in `ops/local-recovery-search-20261103.md`; the temporal PPO endpoint was rejected.
This differs from the previously rejected global decoder search:
it asks whether locally useful recovery trajectories can be found, not whether
one global parameter perturbation generalizes to the entire walking task.


### Retaining useful experience, rather than repeating unsuccessful rollouts

Self-Imitation Learning reuses the agent's past good decisions and reports gains
with PPO on MuJoCo benchmarks. AWR uses value regression and advantage-weighted
action regression to learn from off-policy experience. These are primary
examples of alternatives to discarding trajectories after an on-policy update;
neither establishes success on this graph/muscle interface.
[Oh et al., 2018](https://proceedings.mlr.press/v80/oh18b.html) ·
[Peng et al., 2019](https://xbpeng.github.io/projects/AWR/index.html).

Our immediate inference is narrower: preserve complete successful corrections
from learner-reached states, with their failures, force provenance and long
unassisted continuation. A lucky noisy survivor is not automatically a reliable
target, and fitting one gait phase can recreate the current generalization gap.
Any later demonstration set needs both lateral directions, several phases and
separate physical evaluation. Conditional-exploration trajectories also carry
history; treating their raw commands as independent PPO samples would be wrong.
No SIL/AWR implementation is active. A separately declared, conditional teaching
fit is prepared in `ops/planner-distillation-20261103.md`; it has not yet run.


### Frozen graph representation: measured, limited evidence

The [read-only diagnostic](../artifacts/verification/frozen-features-20261103-v2/report.json)
fits a fixed ridge decoder to graph output features on training starts 760–761
and evaluates starts 762–763. Mean-action reconstruction is exact. Held-out
horizontal velocity R² is .717/.874; net angular-momentum components range
.371–.841. Uprightness and heading cosine are worse than constant prediction.
The [plot](../artifacts/verification/frozen-features-20261103-v2/decodability.png)
shows all quantities; physical-unit errors are in the report.

This establishes some linearly available mechanical information on these
recordings. It does not establish which features a motor correction needs,
that missing linear predictability means absent nonlinear information, or that
representation is the main cause of failure. Only four starts are represented,
including states approaching falls, and the recorded original probe used
unclipped exploration. Future sensory adaptation should address a measured
failure and preserve physical task performance; do not add inputs or unfreeze
the active controller merely because a diagnostic decoder is imperfect.

### 3 November evening: making searched trajectories teachable

Constrained guided policy search alternates trajectory optimization and policy
fitting while enforcing agreement. Its authors show that fitting isolated good
trajectories can fail through accumulating state errors; their bipedal push
recovery evaluation also distinguishes learning one response from combining
several responses across gait phases. Their torque-driven walker and algorithm
differ from our muscle rig and bounded search.
[Levine and Koltun, 2014](https://proceedings.mlr.press/v32/levine14.pdf).

Our inference: assess three separate questions—whether a useful trajectory
exists, whether the graph can reproduce it in closed loop, and whether that
feedback generalizes. The pending fixed fit tests the middle question only
indirectly through the existing development gates. If it fails, record its
behavior on the original training cases and compare command error before and
after state divergence. This can distinguish fitting limitations from missing
state coverage. Any later expansion should search around states the learned
feedback actually visits, retain calm examples, and cover multiple phases and
directions. No guided-policy-search algorithm is implemented by this note, and
it does not change the pending fit's budget, targets or physical gates.

### 3 November evening: failed teaching fit and architecture diagnostic

The fixed 4,096-update fit is now rejected (calm 5/6→3/6). On the three admitted
training cases, two survive 16 s without the required stable final interval and
one falls. The lower action loss did not transfer the searched recoveries.
The unselectable ridge diagnostic in
`artifacts/verification/planner-representation-20261103/report.json` finds that
bounded post-tanh additive correction can fit the admitted intervention commands
more closely (MSE .00002879 versus .00007964 for the completed fit), but changes
calm actions more (.00001139 versus .000008039). Excluding the second starting
seed makes its intervention error .0002330, worse than the unchanged .0001759.
Therefore neither removing output saturation nor fitting one start more exactly
is established as sufficient. The inverse-tanh regression used a different loss
and performed poorly; it is not a controlled optimizer comparison. No diagnostic
matrix was saved as a policy or physically selected.

The #111 audit also establishes that its impact correction is exactly zero from
7.96 s, whereas the fall occurs at 9.60 s. Original graph feedback remains active.
This is measured command attribution, not proof that cue decay caused the fall.
Longer matched endurance evaluation is now testing whether other 16 s apparent
recoveries fail later. Learning must address the states actually reached during
ongoing recovery, including missed/low-clearance landings, rather than only the
initial impulse or a successful nominal trajectory.

A larger alternative is a motion prior without a fixed reference clock. AMP
learns a style reward from motion transitions while optimizing a separate task;
its policy does not require reference phase or target poses. Its original bodies
use joint PD targets, not 700 muscle activations. The paper reports 100–300
million samples and 30–140 hours on 16 CPU cores for its own experiments.
[Peng et al., 2021](https://xbpeng.github.io/projects/AMP/AMP_2021.pdf).
Our inference: this is relevant to the user's preference for task stability over
pose imitation, but it is a substantial new method, not an overnight guaranteed
fix. At our measured native 66.5–107.3 optimized decisions/s, even 100 million
would be about 10.8–17.4 days of continuous work before new algorithm overhead;
that extrapolation is not an AMP benchmark or a GPU estimate. First improve
state coverage and feedback on a bounded recovery task. No AMP implementation
or full retraining is active.

### Delayed falls and the value estimate

GAE trades variance against bias through an exponentially weighted sequence of
TD residuals; its use of an approximate value function matters to that tradeoff.
The original paper's results use other bodies/controllers and do not establish
appropriate settings for this muscle graph.
[Schulman et al., 2015/2018](https://arxiv.org/abs/1506.02438).

In our actual code, gamma .995 and lambda .98 at 50 Hz give a direct residual
weight of .08034 at 2 s, .006454 at 4 s, and .00003672 at 8.10 s. Reward discount
alone at 8.10 s is .13133. These calculated weights do **not** show that training
ignores delayed falls: earlier value predictions can carry that information.
They motivate checking the critic against realized terminal returns, rather
than inferring good long-horizon prediction from high explained variance on
its own bootstrapped targets. The fixed prefix pilot's last eight updates have
mean reported explained variance .906; that remains a training statistic.

The conditional [frozen credit audit](../ops/recovery-credit-audit-20261103.md)
declares independent stochastic collection with the completed actor/critic,
separate true-terminal and horizon-truncated returns, and no optimization or
model selection. Lambda=1 targets are a diagnostic comparison, not an automatic
replacement. No change to the running physical review or reward has been made.

That diagnostic is now complete: 8,192 frozen stochastic decisions, ten observed
terminal episodes and five horizon truncations. In the terminal-conditioned
sample, GAE target-minus-realized-return means are .424 at 2–4 s and .218 at
4–8 s before termination. The corresponding target changes alter the sign of
148/987 and 235/912 unnormalized advantage pairs above a .01 magnitude threshold.
Samples are correlated and selected by eventual failure; neither these errors
nor sign differences establish systematic value bias or identify a better action.
The analysis has no optimizer and did not select a model. Its JSON-write repair
reuses all original arrays; no failed trajectory was discarded or resimulated.

The separately declared [lambda=1 pilot](../ops/prefix-long-credit-learning-20261103.md)
therefore tests a hypothesis, not a proven correction. It starts fresh from the
qualified initializer, changes only GAE lambda and associated critic targets,
and keeps the same finite endpoint and physical gates. More observed reward
influence also means greater sampling variance; qualification and deterministic
recovery evaluation remain necessary. No additional toe/arm reward is bundled
with this change.

### 4 November: actual actor-update coverage

The [completed-log audit](../artifacts/verification/optimizer-exposure-20261104/report.json)
verifies all segment configurations, contiguous updates and endpoint hashes for
three rejected 262,144-decision runs. Every one of their 62 post-warmup actor
updates stopped early. Independent-noise native/prefix runs used medians of
eight actor minibatches (128 rows each), directly updating on **23.34% / 23.99%**
of eligible rollout rows. The temporal branch used median thirteen, **39.11%**.
All stops occurred before a complete first pass, so these row counts are unique
within each rollout. Critic fitting still used every row for three epochs.
The [standalone plot](../artifacts/verification/optimizer-exposure-20261104/optimizer-coverage.png)
has been inspected. No new simulation, actor fitting or selection was performed.

The source already computes analytic fixed-covariance mean-shift KL and stops
at .03; it does not rely on the sampled approximate KL for this decision. The
configured three actor epochs are a maximum, not actual achieved data reuse.
PPO permits multiple minibatch passes, but that does not imply more passes are
always better. [Schulman et al., 2017](https://arxiv.org/abs/1707.06347).
A separate graph-policy study investigates trust-region scaling across action
dimensions on Swimmer. Its morphology-transfer setting and actions differ from
our fixed muscle interface, so it does not justify scaling our KL threshold.
[Gallien, 2025](https://arxiv.org/html/2508.14102v1).

Our inference is to test gradient reliability before changing update size. Low
coverage could mean noisy directions from small batches, or a correctly active
guard against harmful changes; this audit cannot distinguish them. A prospective
frozen-rollout diagnostic could compare disjoint minibatch gradients with the
full-rollout gradient and assess surrogate/analytic-KL changes on disjoint rows.
It would require its own declaration and must not select a rejected checkpoint
for deployment. No KL increase, new optimizer or extension of a failed endpoint
has been made; the active lambda=1 test remains unchanged.

### Recent muscle-control work and a possible smaller correction space

A September 2026 preprint learns four parameters that adjust an existing reflex
controller. It reports 25-second survival after individual 75/100 N backward
torso pushes lasting .1 s, and survival under repeated 75 N pushes; repeated
100 N pushes still fail at 20.1 s. Its manually structured reflex controller
differs from our fly-to-muscle path. This supports examining coordinated,
state-dependent corrections, not importing its motor controller or claiming
comparable recovery. [Zhou et al., 2026](https://arxiv.org/html/2609.11733v1).

A March 2026 preprint uses ten muscle synergies per leg plus ten independent
torso/pelvic commands in a 90-muscle model. It trains each SAC seed for 75 million
steps, using an experimentally derived synergy basis. Its reported gait results
support investigating action representations; they do not establish our
teacher-residual basis or predict overnight sample efficiency.
[Park et al., 2026](https://arxiv.org/html/2603.10474v1).

Our own evidence is more directly relevant: an eight-mode, bounded offline
correction found three qualified moderate lateral recoveries, but fitting its
commands into the full 138-command readout did not reproduce qualified recovery.
A possible later graph-output head could predict a small set of coordination
coefficients, with their fixed expansion still driven entirely by graph activity.
It must retain the graph's ordinary feedback, permit continuing corrections,
and be qualified under real muscle dynamics. The existing 138-dimensional
covariance only correlates exploration; it does not restrict the learned mean
to those eight modes. Smaller correction dimension is a new architecture and
learning hypothesis, with possible lost control authority, not an interpretation
of the current experiment. No such policy is implemented or launched here.


The larger actor-batch hypothesis is now conditionally declared in
[its fixed protocol](../ops/wide-actor-batch-learning-20261104.md), with actor
batch 512, critic batch still 128, and the same KL bound. It cannot start unless
the active lambda=1 endpoint fails its physical review. A study of PPO gradients
finds heavy-tailed behavior associated with advantages and likelihood ratios;
this reinforces retaining clipping/step guards while investigating estimation
noise, but does not diagnose our controller.
[Garg et al., 2021](https://proceedings.mlr.press/v139/garg21b.html).
A PPG study on Procgen also finds that regularization and data diversity matter
more than simply maximizing reuse in that setting. More actor rows are therefore
a measured implementation difference to test, not a success metric.
[Wang et al., 2023](https://proceedings.mlr.press/v202/wang23aw.html).


### 4 November: foot-feature diagnostic completed

The read-only audit now passes exact recorded-mean reproduction and frozen-
tensor checks on all eight saved local-search recordings. Diagnostic ridge fit:
964 frames from training start 761; evaluation: 699 frames from training start
762, including all searched/unchanged cases and valid pre-fall failure prefixes.
No development/final-test data, new physics, optimizer, motor weights or
controller selection were used. Two failed engineering attempts remain saved.

Held-out pooled R², right/left: heel clearance **.889/.873**, toe forward speed
**.850/.915**, toe clearance **−.096/.356**, toe vertical speed **−.137/.085**.
Toe-clearance RMSE is **1.55/1.88 cm**; vertical-speed RMSE **.412/.436 m/s**.
The successful searched held-out recording predicts all eight targets reasonably
well (.662–.978); the failed held-out recordings have negative vertical-speed
R² for both feet. The figures and per-record scores were inspected.
Evidence: `artifacts/verification/foot-features-20261104-v3/report.json`,
`foot-decodability.png/svg`, and `diagnostic-predictions.npz`.

Interpretation is limited to a fixed linear decoder and one held-out training
start. Failure-conditioned distribution shift, nonlinear information and the
small number of starts remain plausible explanations. A low score does not
prove the graph lacks information or caused a fall; a high score does not prove
that a muscle readout uses it. This motivates a future explicitly declared
sensory/representation experiment, separate from the already declared larger-
actor-batch test. Do not bundle a sensory/reward change into that optimizer test.

### 4 November: coverage failure and coordinated correction hypothesis

The larger actor batch achieved96.57% unique eligible-row coverage, versus22.48%
in the previous lambda=1 experiment, while retaining the exact.03 KL stop. Its
fixed262144 endpoint still failed native admission: calm/tiny survivors4/6,
sustainedtiny3/6 (initializer5/6,5/6,4/6). Better coverage alone did not preserve
walking; the observation does not identify a single cause or justify loosening
physical thresholds.

The next prospectively declared test uses eight graph-output coefficients in the
same fixed command modes that supported offline teaching examples. It keeps the
qualified base frozen but applies bounded post-tanh corrections, so it changes
both dimension and correction authority. The observed basis projects independent
.02 coefficient noise to.00733–.01942 per-command std before clipping; it is not
the previous138-dimensional exploration distribution. An unclipped8-D Gaussian
likelihood and exact KL are used before the physical transform. This can still
fail: the modes may omit needed foot/arm actions, the graph features may not encode
required feedback reliably, or the training distribution/credit may remain poor.
The completed linear foot diagnostic is a reason to keep those alternatives open,
not proof that any particular new input is necessary.

See `ops/coordinate-recovery-learning-20261104.md` for the fixed method and gates.
Zero conversion is native-exact on four saved training comparisons; optimizer
qualification and physical learning results are separate. The goal remains stable
feedback and task motion across several recovery steps, including toe clearance,
not imitation error or an isolated survival gain.


### 4 November: complete coverage still failed; persistent coordinate exploration

The independent8-D coordinate endpoint7be51440… is rejected: calm5/6 unchanged,
tiny5/6→3/6, sustainedtiny4/6→1/6. All eligible actor samples were used across all
three epochs, with no KL early stops. Low minibatch coverage therefore cannot
explain this endpoint's failure. It does not rule out noisy gradients, deficient
sensory information, objectives, insufficient data or a restrictive action basis.
No final tests or conditional stronger/endurance gates were opened.

The next declared experiment uses conditional AR rho.9 in the same8-D coefficient
space, with independent stationary marginals. The physical projection/bounds,
initialization, reward, prior, curriculum and fixed262144 endpoint remain unchanged.
Because exploration history is now relevant to future returns, the critic gets
8 residuals plus fresh/remaining context (3647 inputs); this is not a pure change
in correlation. The old138-command pre-tanh temporal pilot already failed and
cannot serve as evidence of recovery for this method. Correct joint conditional
scoring requires recomputing both current and previous means under proposed actor
weights, rather than scoring correlated draws as independent Gaussian actions.
The existing autoregressive-policy research above motivates this implementation.

Eight prospectively specified frozen training probes confirmed lag correlation
about.894 and reduced coefficient differences between successive actions; they
produced no recovery advantage (calm2/2→1/2, both lateral0/2 with earlier falls).
This shows that sustained exploration can also destabilize the body. Do not tune
rho or amplitude against this probe or describe it as a learned improvement.
The decision to test one fixed learning endpoint remains an uncertain hypothesis.
See `ops/coordinate-temporal-learning-20261104.md`, the actual prefix/history
qualification report when complete, and progress for launch status.


### 4 November: persistent coordinate exploration also failed

The fixed endpoint0bdd3bd1… is rejected. Compared with the qualified supervised
initializer: calm survivors5/6 unchanged, tiny survivors5/6→4/6, sustainedtiny4/6→3/6.
All eligible actor rows were used in all three epochs, with no KL early stops.
Zero numerical failures; no conditional stronger or endurance tests opened.
The training plot was inspected: reward fluctuates without a clear sustained rise,
while critic explained variance generally increases. Neither statistic establishes
physical recovery. The legacy screen passes against original300k, but the stronger
qualified-initializer admission fails; the baseline distinction matters.

Before another optimizer variation, the prospectively declared
`ops/coordinate-authority-audit-20261104.md` tests finite individual corrections
from all12 qualified training states. A fixed±.04 mode held for.4s can reveal local
foot clearance/placement and momentum effects under the actual muscle dynamics.
This is an intervention on available commands, with the base graph still providing
feedback; it cannot prove that a linear readout can choose the appropriate mode
or that safe combined corrections are reachable. Both action authority and sensory
representation remain open hypotheses. No fitting or new learning run is launched.

### 4 November morning: measured sensory saturation and a separate graph pass

The physical authority audit completed 205 short branches with exact matched
starts, frozen weights, no falls and no invalid physics. Corrections can change
feet and momentum, but their finite effects depend strongly on state/time and
are asymmetric. This does not establish sufficient authority for strong recovery.
The contact analysis and all response plots are preserved; do not repeat them.

Three subsequent saved-recording diagnostics use the same 964 fit761 / 699 check762
frames. Fixed 20/80ms graph history worsened vertical toe-velocity error. A weak
additive foot input only modestly helped. The existing encoder logits have RMS
9.57 and 62.88% exceed magnitude3 before tanh; additive foot signals have RMS.146.
This supports a sensory-saturation hypothesis, not a causal diagnosis of falls.

A separate pass through the same frozen graph, driven by 43 explicit foot/balance
quantities, transmits the supplied eight foot quantities accurately (R² .9991–.9998;
vertical-velocity RMSE .00553/.01344m/s). Those quantities are inputs as well as
targets: this is transmission engineering, not independent prediction or learned
control. It changes both the sensory representation and information supplied.
All records, failures and scores remain visible in the
[diagnostic review](../artifacts/verification/foot-feedback-diagnostics-20261104/index.html).

The reusable sampler/shared-graph computation passed 48 saved native-state checks,
both graph-backend tests and recorded-feature equivalence. The new native-only
`graph-mechanical-coordinate-v1` actor uses 3,645 observations and a zero 512→8
correction head. Its original gait/impact weights, graph, fixed projection and
command basis remain frozen. The correction can stay active after a force cue
decays; its motor means still come through the graph. This is two computations
through shared wiring, not biological recurrence. All 185 tests and four native
calm/jab/back comparisons pass with exact original trajectories/actions.
Initializer: `artifacts/verification/mechanical-actor-20261104/initializer.pt`,
SHA e3ae00e9ad3a6ff4f9c1cf19023123184e154ae29b41cafb94615679e987caa7.

This actor is not ready for production PPO. Preserve its interface qualification;
the real mechanical preservation archive is now verified on all 4,006 rows, with
unchanged source actions and no zero-filled sensors. Next qualify native
vector/critic dimensions, exact old-prefix fields with separately measured new
features, old planner input slicing, and actual optimizer/RNG/counter restoration.
The vector collector deliberately refuses this version until that work is done.
The next fixed endpoint and prerequisites are specified in
`ops/mechanical-recovery-learning-20261104.md`; it has not launched.
Keep initial/expanded/nearby/30s physical gates and both retained pins unchanged;
do not choose a failed endpoint or turn diagnostic ridge weights into motor weights.


### 4 November evening: remove the teacher clock after skill initialization

The user's next hypothesis is to pretrain a useful movement repertoire, then
learn stable task-directed locomotion without online teacher conditioning.
This takes priority over merely adapting the old reference clock. In addition
to removing the pose reward, the implementation must remove reference poses,
future targets, reference-relative body geometry and teacher-cycle position
wrapping. A new state-and-command actor needs training/normalization; dropping
columns from the existing tracker at inference is not a valid conversion.
The physical state can represent gait progress without an externally imposed
phase. Short history or recurrence may help but must be specified and qualified.

Useful candidate movements include varied walking, starts/stops, lateral/backward
and crossover steps, quick foot lifts, lunges, pivots, weight shifts and coordinated
arm/trunk actions. Broader motion data does not guarantee disturbance recovery.
IK handles pose retargeting; feasible contacts, muscle activation and transitions
need physical learning. Keep enough motor authority to adapt beyond the existing
eight bounded correction directions. Test a compact reference-free learner before
committing to large-scale adversarial pretraining.

Primary precedents: [AMP](https://arxiv.org/abs/2104.02180) for a task objective
plus a learned unsequenced motion prior; [ASE](https://arxiv.org/abs/2205.01906)
for reusable skill embeddings; [CALM](https://arxiv.org/abs/2305.02195) for a
controllable motion representation and downstream task training. None is yet
implemented for this fly graph and muscle body. A retained learned style prior
is still demonstration guidance, distinct from the user's proposed task-only
fine-tuning. See `ops/reference-free-repertoire-20261104.md` for concrete scope
and the bounded observation-independence audit.
