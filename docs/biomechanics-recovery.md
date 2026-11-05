# Biomechanics-guided recovery

User direction, **1 November 2026**: use human balance mechanics to design the
fly controller's objectives, including momentum-aware foot placement, shoulder
swings, arm extension and torso correction. Useful recovery takes precedence
over matching a walking pose. This specifies the next objective design; the
retained 300k controller and deployed reward have **not** changed.

## What the feet and upper body need to accomplish

The user's directional intuition is useful: if the body has excess leftward
momentum, move support leftward enough to brake it, putting the COM to the right
of that support. Forward stumbling similarly calls for support farther forward.
Placement depends on speed, time until landing, contact forces, available reach
and which foot can move. An early step or several steps may be needed; a fixed
displacement relative to the present feet is insufficient.

COM position alone is not a falling criterion during walking. Velocity matters,
and the current support can be left behind while the next step is developing.
Use actual load-bearing contact patches, not a bounding box spanning both foot
origins: the airborne foot cannot support the body. The extrapolated COM adds a
velocity-dependent term under inverted-pendulum assumptions.
[Hof, Gazendam & Sinke, 2005](https://pubmed.ncbi.nlm.nih.gov/15519333/).

Human responses provide a strategy prior, not a prescribed animation. Research
on perturbed walking finds contributions from foot placement, ankle adjustments,
push-off and trunk motion. Their importance depends on perturbation direction
and gait phase; step placement and angular momentum are coupled. These studies
do not establish the correct policy for this muscle model or every shoulder jab.
[Karabin et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10843714/),
[Leestma et al., 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10112983/).

| Situation | Available response to encourage through outcomes |
| --- | --- |
| Small disturbance with usable stance support | Shift pressure under the stance foot and adjust ankle/hip forces |
| Trunk beginning to rotate | Coordinate shoulders, arms and trunk; allow temporary segment counter-rotation |
| Momentum exceeds current support's braking capacity | Change swing-foot placement and landing time; permit a quick extra step |
| Large disturbance or poor gait phase | Permit multiple recovery steps and substantial upper-body motion |
| Recovery completed | Return to commanded motion and a sustainable posture, ready for another push |

## Shoulders, arms and hands

Arm swing transfers angular momentum between the arms and the rest of the body.
An arm can rotate one way while the torso counter-rotates; requiring both to be
motionless removes this option. Extending arms changes whole-body inertia and
COM position relative to the feet/trunk. Greater inertia can reduce rotational
speed for a given angular momentum, without removing that angular momentum.
The useful direction of an arm swing depends on the axis and current motion;
do not prescribe the same gesture for every push.

Internal muscle forces cannot cancel the whole body's linear momentum. In free
flight, moving the arms does not change the ballistic path of the whole-body
COM. While supported, coordinated arm/trunk/leg motion can change ground reaction
forces and moments, which can brake the body. A hand contacting a wall would
provide another external force, but the present rig has **no enabled arm/hand
floor collision geometry**. Free-air arm balance is available; hand-supported
catches require a separately verified contact-model change.

For total mass `m`, whole-body COM `c`, and COM velocity `v`:

```text
p = m v
e_p = m (v_xy − v_command)
L_COM = Σ [ I_i ω_i + (r_i − c) × m_i (v_i − v) ]

dp/dt = m g + Σ external contact forces + applied push forces
dL_COM/dt = Σ external moments about COM
```

Uniform gravity has no net moment about the whole-body COM. Every segment's
contribution to `L_COM` must use that **same origin**. MuJoCo's angular momentum
for an arm subtree is about that arm subtree's own COM; summing it with other
subtrees omits orbital terms. The new diagnostic includes those terms.
[MuJoCo data definitions](https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html).

Small net angular momentum can coexist with substantial, cancelling segment
momenta in human walking. The training goal should allow useful transients and
then regain a bounded motion envelope, rather than force every limb's momentum
or the whole-body momentum to zero at every instant. Whole-body `L` also differs
from pelvis angular velocity. A posture can be unsafe with small `L`, and a
shoulder impact can change `L` promptly; a slow monotonic increase before falling
is not a universal sequence.
[Herr & Popović, 2008](https://aspirin.media.mit.edu/biomechatronics/wp-content/uploads/sites/8/2013/07/Herr-2008_Angular-momentum-in-human-walking.pdf).

## A concrete directional target, with explicit assumptions

Use the constant-height inverted pendulum as a diagnostic and initial shaping
prior, not a proof that the articulated body can recover. With COM height `h`
above level ground and `ω = sqrt(g/h)`, its **stopping** capture point is:

```text
ξ_stop = c_xy + v_xy / ω
```

This asks where support could stop the simplified body, not where the foot should
land while maintaining a 1 m/s walk. Angular momentum, foot geometry and stepping
change the available recovery options.
[Pratt et al., 2006](https://www.cs.cmu.edu/~cga/legs/Pratt_Goswami_Humanoids2006.pdf).

For the current walking command, our proposed diagnostic instead requests a
braking acceleration and corresponding ground-force reference point:

```text
e_v = v_xy − v_command
a_requested = a_command − k_v e_v
r_requested = c_xy − a_requested / ω²

If a_command = 0 and k_v = ω:
r_requested − c_xy = e_v / ω
```

Thus excess leftward velocity puts the requested support-force reference left
of the COM, matching the user's proposed braking direction. For illustration,
`h = 1 m` and `e_v = 0.5 m/s` give about `0.16 m` offset. These are assumed
numbers, not a measured successful foot placement.

`r_requested` is an instantaneous **centroidal moment pivot (CMP)** target. It
coincides with a centre-of-pressure target only when the required COM angular
momentum rate is negligible. It is **not** an exact reachable foot-landing target.
A future landing target needs prediction through the remaining swing time,
feasible foot placement, friction, unilateral contacts and possible further
steps. Arms/torso can change angular momentum while the feet provide support;
do not penalize useful upper-body motion merely because the simple model omits it.

## Objective and observation changes to implement next

The existing reward already tracks COM velocity toward world-X 1 m/s. For fixed
mass, adding a scaled linear-momentum error would duplicate that signal. Its
angular-speed cost uses **pelvis angular velocity**, not whole-body angular
momentum. The useful additions are anticipatory support/step objectives and
proper whole-body momentum measurements, together with a learning method that
preserves calm walking.

1. **Track the requested motion.** Keep horizontal velocity/momentum error as
   one objective. Retain a useful gradient for substantial errors; calibrate
   scales on training data. Eventually accept speed and heading commands through
   consistent observations and references, rather than changing the reward alone.
2. **Reward feasible braking and timely support.** Measure pressure/contact
   impulses, COM motion and actual load-bearing landings. Shape toward reachable
   future support that reduces unwanted momentum. Do not reward extending an
   unloaded foot, dragging it, or placing it at an unreachable instantaneous CMP.
3. **Permit coordinated upper-body correction.** Make shoulder/elbow/spine freedom
   available and keep imitation soft during recovery. Track arms, legs and trunk
   momentum about one COM. Penalize sustained excessive body rotation and unsafe
   posture while allowing brief counter-swings and arm extension. Do not give a
   reward merely for arm motion or require each segment's `L` to vanish.
4. **Finish the recovery.** Require sustained commanded velocity, uprightness,
   feasible support and bounded residual rotation after a pulse. Allow more than
   one step. Record later relapse and censor recovery interrupted by another
   pulse. Standing still must not satisfy a walking command.
5. **Preserve physical feasibility.** Account for friction/slip, joint limits,
   muscle effort and falls. Keep smoothness penalties soft enough to permit a
   quick corrective action. Avoid progress bonuses that can be exploited by
   repeatedly creating errors or deliberately oscillating.

Use command/gait-phase-dependent envelopes rather than demanding identical
instantaneous momentum throughout the gait. Normalize reward quantities with
fixed reference scales, so changing height or posture cannot improve the score
merely by changing its denominator. Turning can require nonzero angular momentum.
Targets and weights are hypotheses until matched physical trials pass.

Simulator-derived COM, momentum, contacts and feasible-step estimates can guide
the reward, critic and auxiliary training targets. Any new actor observations
must use a versioned interface with tested normalization and initialization that
preserves the retained actor's original actions. Motor actions must still pass
through the fly graph; do not introduce an undisclosed hand-coded recovery motor
controller. A conventional biomechanics controller is a useful labelled baseline.

## Implemented measurement foundation: 1 November evening

[`human_fly/centroidal.py`](../human_fly/centroidal.py) implements the reduced-model
targets and rigid-segment momentum decomposition. Seven CPU tests verify braking
direction, command versus stopping targets, rotation/translation equivariance,
mass scaling, invalid parameters, orbital momentum and segment cancellation.
[`scripts/analyze_centroidal.py`](../scripts/analyze_centroidal.py) restores saved
integration states and recomputes kinematics and velocities without physics
stepping, policy inference or contact-force recomputation.

The [audit report](../artifacts/biomechanics/centroidal-20261101/report.json) covers
**2,546 pre-fall frames in five selected recordings**, all existing seed 111
development cases. Model/asset versions and source hashes are checked. Independent
segment sums agree with native MuJoCo whole-body COM, linear momentum and angular
momentum to within **1.8e-13 in their respective units**. Model mass is 60.2193 kg.
This validates the decomposition, not the recovery objective or the body model.

- [Matched momentum plot](../artifacts/biomechanics/centroidal-20261101/matched-momentum.png):
  full feedback completes the selected 16 s gentle-push trial. Replaying calm
  upper-body or arm commands produces falls at 7.04 s and 9.72 s, with substantial
  momentum growth. These are existing physical runs, not new learning results.
- [Segment contribution plot](../artifacts/biomechanics/centroidal-20261101/segment-momentum.png):
  in this full-feedback walk, arm angular-momentum RMS about world X/Y/Z is
  approximately **0.327/0.240/0.547 kg m²/s**, compared with whole-body
  **1.263/4.218/0.494 kg m²/s**. The arms contribute visibly to yaw cancellation;
  this does not establish a learned large roll/pitch recovery swing. RMS magnitudes
  do not add, and these selected cases are not a population estimate.

The audit also finds a discrepancy between saved legacy telemetry and freshly
derived values at the saved integration states: maximum component differences
across these cases are **6.35 mm COM, 0.293 m/s COM velocity and 1.668 kg m²/s
angular momentum**. Existing `sample_balance` calls `mj_subtreeVel` without
refreshing position/velocity stages after integration. Stale native derived
fields are a likely explanation; this audit does not isolate every contribution.
The discrepancy must be resolved before deploying new momentum rewards or
claiming precise recovery timing from these fields. Preserve old traces/scores;
version corrected diagnostics and reassess threshold-dependent conclusions.

The new plot curves use recomputed, time-consistent kinematics. Any legacy foot
loads in the accompanying JSON remain explicitly labelled as recorded loads;
they were not refreshed or validated here. Heel origins, including swing feet,
are plotted only as geometry, never as a load-bearing support polygon. Curves
stop before recorded falls; existing replay videos retain the full aftermath.

## Next bounded implementation sequence

1. Resolve sampling alignment on a separate measurement data object so diagnostic
   recomputation cannot change policy inputs, warm starts or solver state.
   Verify no change to native trajectories. Record contact positions, frames,
   forces, moments and impulses at explicit substep times; validate COM momentum
   changes against external impulses, including push torque and gravity.
2. Add actual support geometry and CoP with validity/contact-mode labels. Compare
   stopping capture, commanded braking targets, foot reach and measured landing
   times on existing calm/push recordings. Qualify contact by clearance and
   sustained load, retaining the stricter 1 November step audit.
3. Introduce an opt-in, versioned objective/observation experiment. Calibrate on
   training starts, retain the 300k parent and calm gate, and evaluate matched
   pulse trials. Change one mechanism at a time. The previously proposed
   calm-preserving readout-feature audit remains useful as a learning-method
   investigation alongside this new objective design.
4. Promote only after unchanged development gates and the wider pulse comparison
   pass. Preserve final-test separation. Report action changes, survival, regained
   balance and verified earlier/additional load-bearing steps separately.

For the viewer, add a synchronized top-down COM/support view, momentum-error
arrows, actual CoP, separately labelled stopping and commanded-braking markers,
foot landing events, hand reach, and arm/trunk momentum traces. Prediction and
measurement must be visually distinct. The two static audit plots exist now;
these new 3D overlays are still to implement. The objective pilot below is now
implemented but has not passed physical learning gates.

## Aligned native measurements and learning pilot, 1 November late evening

The [new verification](../artifacts/biomechanics/aligned-measurements-20261101/report.json)
isolates the lag on a training start: legacy COM velocity and angular momentum
match the state immediately before the final 2 ms physics substep. Current
integration state is later. `AlignedBalanceSampler` copies native `MjData`, keeps
last-solver contacts with their timestamp, then refreshes only kinematics and
velocities on the copy. Across 1,500 native steps, integration state and actor
caches remained bit-identical to an uninstrumented twin. Mean sampling cost was
1.46 ms per 20 ms control frame. Three tests cover support hulls, flight, contact
force frame/sign and pressure location under friction.

This verifies timing and isolation, not exact finite-step impulse accounting.
The replay-with-push probe measured a maximum 0.499 N·s residual between current
COM momentum change and last-solver external force times dt. Integration geometry,
joint rotor inertia and discretization need further accounting before using that
quantity quantitatively. It is not a reward. Contact loads are not recomputed
from saved integration state and falsely labelled as original solver loads.

The opt-in `centroidal-recovery-v1` experiment uses aligned velocity error with a
Huber cost, a soft excess-net-L cost above a fixed 10 kg m²/s envelope, and weak
style/effort/action-rate terms. It never penalizes each arm's or trunk's momentum
separately. A 35-feature privileged critic adds relative COM/feet, velocity,
whole-body and regional momentum, loads, CoP validity and commanded-braking
offset. The actor interface stays unchanged. These scales are pilot hypotheses;
support distance is information for the critic, not an imposed static balance
constraint. Tests and unchanged development gates decide whether it is useful.
See the [declared pilot](../ops/biomechanical-pilot-20261101.md).

Three relevant primary research directions informed this experiment:

- Poddar and colleagues provide COM, capture and momentum variables to a
  privileged critic and use balance-based rewards for humanoid recovery.
  Their standing/get-up robot task, contact model and training scale differ
  substantially from this walking muscle model. We adapt the critic idea;
  a stopping capture objective is inappropriate for our commanded walk.
  [Poddar et al., 2026](https://arxiv.org/html/2603.08619v1).
- Lee and colleagues study coordinated arm/leg learning with centroidal momentum
  objectives and separate limb policies. This supports evaluating whole-body
  outcomes while allowing arm motion, rather than rewarding an arbitrary swing.
  Their joint-position actuators and parallel simulation are not a drop-in
  muscle-control method. We retain one fly motor network in this first pilot.
  [Lee et al., 2025](https://arxiv.org/html/2507.04140v1).
- Schumacher and colleagues obtain robust muscle-driven walking using task,
  effort and mechanical-cost objectives with structured DEP-RL exploration.
  Their models have fewer muscles and no articulated arm task; the paper does
  not establish strong-shove recovery here. It motivates investigating useful
  muscle exploration and avoiding excessive early effort penalties, if the
  bounded objective/critic pilot still fails.
  [Schumacher et al., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12002607/).

These are research leads, not evidence that the present fly controller is robust.

Their training scale also matters. The muscle-walking study reports **100 million
environment interactions per policy**; the arm/leg robot study uses **4,096 parallel
environments**. Those are substantially different workloads from this local native
700-muscle simulation. Overnight robustness is an aim, not a credible guarantee
derived from the papers. Our bounded continuation starts from a working gait and
measures physical gains before increasing compute.
[Muscle-study training details](https://pmc.ncbi.nlm.nih.gov/articles/PMC12002607/),
[arm/leg study setup](https://arxiv.org/html/2507.04140v1).

Two follow-up implementation leads, pending the current pilots:

- **Structured exploration:** the official DEP-RL implementation alternates
  exploration-controller and learned-policy intervals and fills an off-policy
  replay buffer. It is not independent Gaussian action noise. Integrating it
  into this project would require a compatible learning/data path; scoring DEP
  takeover actions as samples from the current PPO Gaussian would be incorrect.
  A DEP takeover would also need explicit labelling and must not be presented
  as fly control at evaluation. [Official configuration documentation](https://github.com/martius-lab/depRL/blob/main/docs/source/config_files.rst),
  [original paper](https://arxiv.org/abs/2206.00484).
- **Faster full-body simulation and broader motion data:** MuscleMimic provides
  GPU MuJoCo Warp training, a 416-muscle full-body model, retargeting and pretrained
  motion policies. It reports 1,263 training steps/s at 128 environments and
  6,105 at 1,024 on an **H100 80 GB**, not this RTX 5080 under an 8 GB budget.
  Its 416-muscle checkpoint cannot directly drive our 700-muscle rig. A useful
  future experiment is a separately pinned small-batch Warp compatibility and
  native-physics comparison, preserving this body and fly graph; retargeting may
  also help later speed/turn/gesture work. No migration, performance equivalence
  or local memory fit is established. [MuscleMimic paper](https://arxiv.org/html/2603.25544v1),
  [official code and assets](https://github.com/amathislab/musclemimic).

## Candidate human recovery recordings

The new teacher fails every tested 10 N·s right-shoulder trial. An additional
reference source may help explore strategies outside that teacher's repertoire:

| Source | Relevant contents | Current access status |
| --- | --- | --- |
| [Twente upper-body perturbations](https://research.utwente.nl/en/datasets/upper-body-perturbations-dataset/) | Ten participants; motion capture, EMG and forces for pelvis/upper-body perturbations | Catalog inspected; linked README returned 403 in the browsing tool, so schema/license not verified |
| [Leestma et al. data](https://doi.org/10.35090/gatech/70293) | Public data accompanying the multi-direction/timing perturbed-walking study | Availability confirmed in the [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10112983/); repository redirect inaccessible to the browsing tool |
| [Berkelmans et al. dataset](https://zenodo.org/records/17962789) | Mediolateral perturbations targeting linear/angular momentum; marker CSVs, force data, gait events, OpenSim models and analysis scripts | Public API metadata directly inspected: CC BY 4.0, archive 980,312,928 bytes, published MD5 `ee49c349369588ba0d15a56cb795960d`. ZIP catalog and README inspected via 479,172 bytes of bounded range reads; no full archive downloaded |

These are kinematic/force references, not 700-muscle action labels. Start with a
small inspected subset, check coordinate systems, timing and reuse terms, retarget
to the pinned body, and verify muscle-actuated physical feasibility. Human EMG
cannot be substituted directly for this model's 700 excitations. Candidate uses
are a soft recovery-motion prior or a separately trained physical teacher, while
keeping task momentum/support objectives and the fly motor pathway. Never count
kinematic playback or an external teacher takeover as learned fly recovery.
The inspected Zenodo metadata is saved in
`artifacts/research/recovery-datasets-20261101/zenodo17962789-metadata.json`.
Its archive has **3,405 entries**. The inspected README describes marker/force
CSV folders, heel-strike/toe-off event folders and participant-specific OpenSim
models/settings. The processing window is three seconds before and five after
perturbation. Raw CSV columns, coordinate/force conventions and usable upper-limb
marker coverage still need checking. The README's ZIP CRC was checked, but the
published whole-archive MD5 was not verified by the partial read. Catalog,
README and read-budget evidence are saved alongside the metadata; no downloaded
analysis code was executed.

The associated study is now a published 2026 paper. In ten adults, perturbations
at heel strike produced rapid angular-momentum correction during stance;
subsequent lateral foot placement was explained mainly by COM position/velocity.
The authors caution that later perturbations may leave less time for this early
correction. [Berkelmans et al., Journal of Biomechanics](https://www.sciencedirect.com/science/article/pii/S0021929026001673).

Our inference for training and diagnostics: measure stance-foot force redirection
and net angular-momentum recovery **before** the next loaded touchdown as well as
changes in swing-foot placement/timing. An extra step is not the only useful
response, and an angular-momentum disturbance need not wait for that step to
improve. Test pulse timing across gait phases and permit arm/trunk counter-motion;
do not infer an arm-specific mechanism from whole-body momentum alone. This
human result does not establish that the present simulated controller can do it.

Two new plots use the native, aligned recordings directly:
[equal-impulse lateral pulses](../artifacts/biomechanics/impulse-mechanics-20261101/lateral-equal-impulse.png)
and [short/sustained back pushes](../artifacts/biomechanics/impulse-mechanics-20261101/back-short-and-sustained.png).
They show applied force, current COM velocity, net/regional angular momentum,
last-solver foot loads and orientation/height. The lateral examples both fall;
the back examples are qualified teacher recoveries. These are explicitly human
teacher traces, not evidence that the fly learned the same response. All regional
momentum sums and matched initial states were checked. Full-fall playback remains
available in the selected review viewer.
## 2 November: learner-state correction and inspectable momentum

The explicit balance-input experiment is implemented and physically parity-tested;
see [its fixed pilot specification](../ops/biomechanical-actor-pilot-20261102.md)
and the latest progress for the actual learning outcome. The added inputs remain
inside the fly graph's sensory path, with old actor weights frozen in that pilot.

A separate diagnostic now specifies earlier teacher corrections on states reached
by the retained fly controller under a real push. Expert-only demonstrations can
miss states produced by the learner's own errors; querying the expert on learner
states is the motivation of [DAgger](https://proceedings.mlr.press/v15/ross11a.html).
This motivates our investigation, but does not establish that our teacher can
recover those states, or that fitting successful interventions will generalize.
Our full-survival/final-stability filter is a project heuristic, not a theoretical
guarantee. See [the early-correction probe](../ops/early-correction-probe-20261102.md).

The viewer source now supports aligned horizontal momentum error, whole-body
angular momentum, and signed arm/trunk/leg contributions for each world axis.
These contributions are computed about the same whole-body COM and include both
spin and orbital momentum. The signed sum provides an inspectable check on
counter-rotation; it does not show that internal arm motion removes whole-body
linear momentum. Rendering/browser validation and exported artifact locations
are recorded in progress once complete.

### Additional primary biomechanics evidence checked on 2 November

- [Mohseni et al., PLOS ONE, 2024](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0315414)
  applied frontal-plane upper-body moments to ten participants during walking.
  Hip ab/adduction moments and subsequent foot placement changed substantially;
  knee/ankle contributions were less prominent for this particular perturbation.
  Timing and direction changed the response. This supports measuring stance-hip
  correction alongside swing-foot placement, rather than rewarding only a landing
  location. A future torque-only diagnostic could help separate angular from linear
  disturbance response; it has not been implemented or run here. Their backpack
  apparatus and human task differ from our force-driven muscle simulation.
- [Balance strategies for recovery from perturbed overground walking](https://pubmed.ncbi.nlm.nih.gov/38070294/)
  studied 15 healthy adults with medial/lateral foot perturbations. Foot placement
  dominated, but ankle inversion/eversion, push-off and trunk adjustments also
  contributed. Project implication: preserve multiple recovery strategies; do not
  require one particular step or arm action as the only successful outcome.
- [Gholizadeh, Hill and Nantel, 2020](https://www.sciencedirect.com/science/article/pii/S0966636219317631)
  compared arm conditions during moderate anterior-posterior trip perturbations
  in 15 young adults. Recovery remained possible with restricted arms. This does
  not settle strong lateral shoves, but cautions against treating visible arm
  movement as proof of necessary or effective correction. Keep our matched arm-
  feedback interventions and whole-body physical outcomes as the evidence.

These are experimental human findings, not evidence that the current fly actor
has acquired those responses. The 40/200 ms teacher switching times are diagnostic
choices, not claims about human neural reaction latencies. Current training reward
coefficients and the fixed PPO endpoint remain unchanged by this literature review.

## Reference timing as a separate testable limitation

Our actor still receives the released walk's fixed-clock reference. A soft pose
reward permits deviations, but does not itself teach the actor how to use a
different stepping rhythm. This is a possible bottleneck, not a measured cause
of the current failures. The new matched-calm correction diagnostic checks
strict touchdown timing before asserting that an expert example contains the
desired faster recovery step.

[AdaMimic](https://arxiv.org/html/2510.14454v1) jointly learns a phase-speed adapter
and a tracking-action adapter after initializing a motion tracker. Its Unitree
G1 demonstrations support investigating flexible timing, not transferring its
joint-actuation result directly to a 700-muscle body. The earlier
[Lee et al. method](https://mrl.snu.ac.kr/research/ProjectParameterizedMotion/ParameterizedMotion.html)
also explores temporal as well as spatial variation of a reference clip.

A possible later experiment would change only the reference-conditioning clock,
with zero-initialization preserving native gait and every motor output still
passing through the fly graph. Physical integration time and applied-force times
must remain unchanged. It would need consistent current/future reference poses,
velocity targets, normalization and action-state recording; simply changing a
phase scalar can create incoherent observations. First test bounded teacher
feasibility and record actual contact timing before training such an adapter.
No phase-adaptive controller is implemented or evaluated yet.

**4 November clarification:** the user explicitly prioritizes variable step
periods during recovery. The source audit confirms fixed-clock conditioning and
a small fixed-clock pose bonus remain, even with the new mechanical sensory
pass. The completed scripted timing probe did not jointly learn motor adaptation.
The next timing-capable branch must permit a persistent phase offset, combine
clearance/placement with timing, and keep force time and commanded speed separate
from the reference clock. It must not reward catching up to the old schedule.
See [the audit and design requirements](../ops/adaptive-step-timing-20261104.md).
No timing adaptation or reward change has been implemented by this documentation.

### Selected correction timing measured on 2 November

The matched-control reports under
`artifacts/biomechanics/correction-mechanics-20261102/` compare the same timed
teacher intervention with and without a push. All common prefixes through 1.4 s
are bit-identical. Strict touchdown requires prior collision clearance, flight
duration and sustained load; merely touching/scuffing the floor does not count.

- Lateral jab, training start 640, early teacher takeover: left touchdown occurs
  at 1.62 rather than 1.64 s (one 20 ms sample earlier). Its lateral foot-minus-COM
  displacement is 0.176 rather than 0.113 m, **6.27 cm farther into the shove**.
  The following right landing is 40 ms later, so this is not an extra quick step.
- Sustained forward shove, training start 643, late teacher takeover: the first
  right touchdown is unchanged. The following left touchdown is 2.10 rather than
  2.14 s, with forward foot-minus-COM displacement 0.327 rather than 0.257 m,
  **6.99 cm farther forward**.

These selected interventions illustrate useful foot-placement targets, not a
learned fly skill or a causal benefit from arms. The calm counterpart of the
early lateral rescue falls at 12.26 s despite its pushed counterpart completing
16 s. Teacher switching itself is not a general robust controller. Full/zoom
plots show applied force, momentum error, whole-body and regional angular
momentum, foot loads and qualified landings; temporary segment counter-rotation
must be interpreted alongside total momentum and external contact forces.

### Selected learned-controller interventions, 2 November evening

The force-cued supervised input fit gains two established back-shove recoveries
on the existing development comparison. In three selected matched native cases,
replaying calm arm commands causes falls in new recoveries 113/119 (11.88/13.18 s),
while shared success 110 still recovers. Replaying calm torso/arm commands makes
all three fall (2.58/3.34/3.30 s). Other muscles continue receiving live graph
feedback, so changing upper-body motion also changes later leg feedback. These
are closed-loop interventions, not an isolated measure of arm angular momentum.
See the [complete mechanics review](../artifacts/impact-mechanics-review-20261102/index.html).

The first qualified post-push landing at start 113 is 20 ms earlier than its
matched calm landing and its foot-minus-COM forward placement is 3.30 cm farther
forward. At shared-success start 110 the first landing is also 20 ms earlier and
4.27 cm farther forward. Start 119's first landing time is unchanged. These
selected descriptive differences are not proof of an extra step or a learned
timing improvement over the original controller. The two new recoveries take
7.38/11.96 s after force end to stay in the diagnostic stability band. The graphs
show substantial continuing gait oscillations; do not require zero instantaneous
whole-body or segment angular momentum.

### Learning-method research behind the next tests

**3 November user observation:** some recovery feet appear to advance into the
floor toe-first instead of lifting enough; delayed falls in 114 and 111 may show
uncorrected errors over several steps. Diagnose toe/heel capsule clearance,
vertical and forward swing velocity, recorded tangential contact force and
stepwise momentum before assigning a cause. A foot origin or bounding box alone
misses toe orientation and collision geometry. The independent saved-state
audit is specified in `ops/toe-clearance-audit-20261103.md`.

Human trip experiments distinguish elevating the obstructed swing limb from
lowering it promptly and recovering with another step. Strategy depends on
timing and body state; hip/knee flexion and ankle orientation need to cooperate
with the stance leg. These findings concern obstacle trips, not proof that our
flat-floor failure has the same cause. They argue against an unconditional
reward for lifting every foot higher.
[Eng et al., 1994](https://pubmed.ncbi.nlm.nih.gov/7705511/) ·
[Shirota et al., 2014](https://pubmed.ncbi.nlm.nih.gov/24894024/).

For this project, a future objective should encourage a collision-free swing
path when a relocating foot is needed, then a feasible, timely loaded landing.
Preserve support-foot contact and allow lowering/another step when time is short.
Sustained task velocity and balance remain the success criteria; toe clearance
or additional survival alone is not recovery. Delayed failure is consistent
with weak feedback but does not prove teacher overfitting: inspect whether
errors grow across successive steps, recur after apparent settling, or follow
a later contact. No reward or frozen learning specification changed yet.

[Residual RL](https://arxiv.org/html/1812.03201v2) learns corrections alongside
an existing controller in robotic contact tasks. This motivates preserving the
working gait while learning a restricted correction, but its block-assembly
results do not establish human-muscle recovery. Our new readout proposal differs:
the correction is load-gated and depends on fly graph output features; its first
fit is supervised, with no independent body-to-muscle controller.

[Lattice](https://arxiv.org/html/2305.20065) motivates coordinated exploration in
muscle control. Its gains vary by task, and longer temporal correlation harmed
some PPO results. Our prepared trial changes only spatial covariance and keeps
the same per-command variance. It does not reproduce Lattice's learned temporal
distribution. Both proposals require physical tests; paper results are not
resource or success guarantees for this 700-muscle body.


### 3 November evening: measured delayed feedback and continued recovery

Saved-state action replay for #111 verifies a shove ending at 1.50 s and a fall
at 9.60 s. Its additional impact readout decays to exactly zero at 7.96 s; on
all zero-cue frames, current commands exactly equal the original 300k controller
on that same state. The original graph still reacts to body observations, so
this is not open-loop playback. It also does not prove that keeping the impact
adapter active would rescue the run. The diagnostic plot is
`artifacts/verification/delayed-recovery-gate-20261103/late-feedback.png`.

Design consequences for the next experiments: current balance state and foot
support must govern continuing correction, independently of time since a shove.
A brief return to a coarse stability band does not demonstrate a stable gait;
keep evaluating across several steps and beyond the old endpoint. Build
collision-free swing with coordinated hip/knee/ankle motion, then loaded support,
without treating every normal toe-first contact as failure. Late error need not
grow monotonically; #111 has several apparent settling intervals.

A recovery-state curriculum is being prepared in
`ops/recovery-prefix-curriculum-20261103.md`: start some training episodes from
verified, recoverable states reached partway through the searched corrections.
This gives feedback learning direct exposure to recovery continuation; it is a
hypothesis about training coverage, not an implemented recovery improvement.
All source starts remain training-only. It does not label development case 111
as training data, use an offline plan during evaluation, or revive a failed actor.


### 4 November: toe clearance must allow more than one recovery strategy

Human stumbling experiments distinguish lifting the obstructed swing foot over
an obstacle, placing it down and recovering with the next step, and an initial
lift followed by lowering. Eveld et al. analyze seven participants and find that
measured body/limb dynamics predict this choice better than swing percentage
alone. Their inputs include knee velocity, COM vertical velocity and foot-to-COM
geometry. These are associations in human stumble data, not a validated control
law for this model. [Primary study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8086400/).

Our inference: keep both lift-and-reach and prompt replacement of support
available to the policy. A fixed phase-conditioned demand to lift a particular
foot could obstruct a useful early landing after a shove. Judge clearance in
context of the current support, foot trajectory, and continued COM/momentum
correction. The current read-only graph-feature audit checks whether toe/heel
clearance and toe velocity are linearly available at the motor readout; it is
not itself a new controller or an identification of the cause of a fall.

A quadruped precedent penalizes squared foot-height error weighted by the square
root of horizontal foot speed, with a separate contact-weighted slip penalty.
Its clearance term is weak for a stationary stance foot and larger during swing.
That paper uses a 6 cm target for Solo12; neither its target nor its reward weights
transfer automatically to our musculoskeletal human. [Solo12 method, foot
clearance subsection](https://pmc.ncbi.nlm.nih.gov/articles/PMC10366154/).

For a possible later shaping experiment, first replay a proposed term over the
already saved successful recoveries, normal steps, intentional early landings
and toe catches. A velocity-only clearance penalty can disappear once a toe
has already stuck; it cannot supply the whole sustained-recovery objective.
Loaded support and a useful touchdown must not be penalized as low swing feet.
Use actual collision geometry (toe and heel capsules), contact/load evidence and
causal state/history. Preserve current-state versus previous-solver-contact
alignment. Indefinitely rewarding extra clearance, forcing the arms still, or demanding
that COM always lie inside the current support hull would be inappropriate
shortcuts. No such reward change is implemented or bundled into the pending
larger-minibatch hypothesis; the physical recovery gates remain unchanged.

### 4 November: continuous swing correction and actual action authority

Faraji, Razavi and Ijspeert use both pelvis and swing-foot tracking errors to
adjust the next step continuously, with foot-lift strategies for ground
clearance. Their robot uses inverse kinematics, position tracking and series
elastic actuators; this supports considering swing dynamics, not transplanting
their controller into our muscle model. [Primary paper](https://arxiv.org/abs/1801.02151).
Griffin et al. combine swing speed-up, footstep relocation and a whole-body
momentum controller on Atlas. That supports assessing when support arrives
alongside where, rather than evaluating foot position alone.
[Primary paper](https://arxiv.org/abs/1703.00477).

Our finite-action audit now provides separate local evidence: all twelve
qualified training prefix states received each signed correction coefficient
at ±.04 for .40 seconds, plus matched zero corrections. All 205 branches,
including an independent exact zero repeat, completed with no falls or invalid
states. The corrections change toe clearance, relative placement and whole-body
momentum. Their signs and magnitudes depend on state and elapsed time; a toe
raised at .20 s can be lower at .40 s. A near-zero endpoint height difference can
also occur after both feet have landed. See the [response plots](../artifacts/verification/coordinate-authority-20261104/index.html)
and [complete short traces](../artifacts/verification/coordinate-authority-20261104/contact-review/index.html).

At the existing 10%-body-weight / 80 ms sustained-load threshold, 112 intervention/
zero pairs have a first loading bout observed in both short windows. Eight begin
one 20 ms sample earlier; 104 begin at the same sample. Other cases are explicitly
censored because the foot is already loaded or a later bout is unobserved. These
are load-bout observations, not qualified extra steps: preceding flight and later
support can extend beyond this diagnostic. No learned fast-step or recovery claim.

Finite opposite-sign responses are substantially asymmetric: among toe-position
pairs with at least 2 mm summed response, the median norm of the summed signed
responses divided by their summed norms is .647/.760/.719 at .10/.20/.40 s.
This includes nonlinear contact and ordinary graph feedback; it does not isolate
their causes or prove infinitesimal uncontrollability. Do not invert these finite
responses as a trustworthy linear dynamics model without independent validation.
The next read-only test asks whether 20/80 ms of causal graph history improves the
previously weak held-out toe-motion decoding. Neither that diagnostic nor these
local response plots change the actor, reward, or physical acceptance gates.
