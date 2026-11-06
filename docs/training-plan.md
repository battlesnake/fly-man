# Training and implementation plan

**6 November current direction:** the predictor series is stopped. The common
teacher sequence bank has reached its target and collection is closed. All 18
matched fresh MLP/GRU/graph fits at 16k/160k rows are complete; their 500-case
physical reviews continue. A separate nine-fit 1.6M-row extension is training.
No new controller has passed sustained walking or recovery. Student-state
aggregation and null-wiring controls remain distinct next stages.
Read [current status](status.md), [the revised campaign](design-review-20261106.md)
and [the handoff](../ops/next-review-request.md). Historical active-job notes below
are superseded; retain their evidence and old gate decisions.

**5 November update:** reference-free quaternion-body graph actors have now been
trained and physically reviewed. The latest broader-data fit passes4/8 six-second
calm walks, below its6/8 gate; it is rejected. The requested multi-skill motions
remain kinematic references rather than learned skills. A fresh intrinsic-neuron
fit is being qualified under `ops/intrinsic-graph-fit-20261105.md`; it keeps wiring,
data and dose fixed. Read latest progress before starting any job. Historical
statements below that no reference-free training exists are superseded.

**4 November evening direction:** investigate teacher-initialized, reference-free
task control, with a compact repertoire of useful movements. The user proposes
ending teacher dependence after pretraining so recovery can change its rhythm.
Read `ops/reference-free-repertoire-20261104.md`. Remove reference/clock inputs
and cycle-based coordinate preprocessing as well as teacher losses; qualify a
distinct state-and-command actor rather than deleting columns at deployment.
The earlier mechanical-input pilot remains fixed-clock and is not the default
next production launch. Its measured features and qualified assets remain useful.
No reference-free policy or multi-skill learner has yet been trained.

**4 November morning:** all five recent prefix/coordinate endpoints are complete
and rejected; older active notes below are historical. The new mechanical sensory
actor passes native zero-trajectory qualification and185 tests, but has not learned
recovery. Read `ops/mechanical-feedback-actor-20261104.md` and latest progress.
The measured 4,006-row preservation archive is complete. Next: collector/critic/
prefix handling and actual optimizer/resume qualification, then the fresh fixed
endpoint specified in `ops/mechanical-recovery-learning-20261104.md`.
The generic native/GPU collectors still refuse this unqualified new learning path.
No failed actor, diagnostic ridge weights or zero-filled sensor anchor may seed it.

**4 November overnight update:** teaching search/replay, the fixed teaching fit,
toe/heel audits, the forty-run 30-second endurance comparison and recovery-state
reset qualification are complete. The teaching fit and first recovery-prefix
PPO endpoint failed physical gates and are rejected. The frozen value/credit
diagnostic is complete; a fresh, qualified lambda=1 continuation is training to
its single 262,144-decision endpoint. Follow the actual active segment in
[progress](progress.md) and [the handoff](../ops/next-review-request.md) before
launching any work. Do not repeat the historical preparation below. A read-only
optimizer-coverage audit of completed failures is also saved; it changes no
actor or method. Existing physical and conditional 30-second gates still apply.

**3 November shutdown update:** both fixed 262,144-decision native stability
endpoints completed and failed physical admission. They are rejected, not
continuation points. The four-case offline teaching search completed its fixed
384 proposals; three objective-selected plans meet its survival/stable-tail
criterion, while the fourth still falls. This does not establish learned
recovery. Next, independently reproduce all matched runs with full falls and
contact diagnostics, then conditionally qualify and run the single teaching
endpoint in [the distillation specification](../ops/planner-distillation-20261103.md).
No teaching fit has started. The actual status and artifact locations are in
[progress](progress.md); historical prospective instructions below are superseded.

**3 November direction:** after the user resumed, native float64 tests confirmed
fragile feedback in some calm/nearby states, separately from GPU repeat
sensitivity. The next declared experiment adds an always-active graph-output
correction to the qualified supervised force-readout, with a weak per-command
prior and physical stability/task gates. It can intentionally change calm
actions; exact teacher trajectory identity is secondary. Native collector,
checkpoint and actor parity qualification precede its single 262,144-decision
endpoint. See [the experiment](../ops/native-stability-learning-20261103.md)
and [measured progress](progress.md). Existing retained and supervised pins stay
unchanged until actual evaluation; the prior prepared GPU pilot is deferred.

## What is established and what remains experimental

Most desired behaviours have established imitation/RL recipes. The main uncertain
component is whether our chosen fly-network implementation can learn human muscle
control with acceptable stability and throughput.

| Work item | Reusable foundation | Custom work |
| --- | --- | --- |
| Walking | Reference tracking, existing environment and teacher candidate | Fly actor, observation/action mappings, closed-loop validation |
| Running | Demonstrated task and source-motion reference | Obtain/retarget data and reproduce a controller |
| Turning/stopping/transitions | Command-conditioned locomotion and motion imitation | Motion coverage, curriculum, task and reward changes |
| Room navigation | Visual RL with simulator-defined rewards | Room generation, RGB pipeline, observations, curriculum |
| Swatter avoidance | Moving-obstacle avoidance and locomotion | Threat trajectories, contact modeling, reward calibration |
| Impact recovery | Perturbation training | Collision conditions and recovery expectations |
| Gestures | Pose/trajectory imitation | Gesture references, post-impact context, balance coordination |
| Fly graph learning | Published graph-control precedent | Implementation availability, neural dynamics, memory, optimization |

See [research](research.md) for source-supported capabilities and gaps. Stage 0
is reproduced and measured; Stage 1 whole-body learning experiments are active.
[Progress](progress.md) records actual results. The later stages remain a plan.

**2 November evening update:** a new force-activated graph-input fit passed its
separately declared native recovery gates: back-shove recovery 4/10→6/10 and exact
calm trajectories. Ten out of ten strong lateral jabs still fall, individual
repeated-push regressions remain, and the newly gained recoveries settle slowly.
It is pinned in [recovery-candidate.json](../configs/recovery-candidate.json)
without replacing the retained initializer. A fresh paced vector-PPO endpoint is
in progress after explicit numerical-failure qualification; evaluate only its
completed 131,072 target. The new [learning review](../artifacts/impact-learning-review-20261102/index.html)
and [timing diagnostic](../artifacts/timing-review-20261102/index.html) have verified
replays and support/momentum displays. Historical decisions below remain evidence;
the latest progress entry records subsequent outcomes.

As of 1 November, correction-data imitation produced the retained 300k actor;
the subsequent PPO attempts did not pass physical development gates. A frozen
96-trial command-noise study and a bounded episodic readout search are complete.
The search candidate improved tiny-push development completion from 4/6 to 6/6,
but lost calm performance (5/6 to 4/6), so it was rejected. The search uses full physical returns, a small soft-pose reward,
and paired calm/perturbed acceptance trials. Its parameter directions change all
138 independent muscle-group commands, including torso and arms, while keeping
the graph and encoder fixed. Neither noisy successes nor training-set acceptance
constitute a qualified controller. See the predeclared protocol in
[`ops/overnight-20261101.md`](../ops/overnight-20261101.md).

The smaller centred-direction pilot subsequently passed that initial screen but
failed the 50-trial expansion: calm survivors stayed 9/10, tiny sequences improved
6/10→9/10, gentle sequences regressed 4/10→3/10 and back shoves 5/10→4/10. A fixed
300k→350k continuation on unchanged correction data also failed physical screening
despite lower imitation error. Both are rejected; 300k remains retained. See
[recovery learning](recovery-learning.md) for the next bounded investigation into
preserving calm actions while exploring feedback on perturbed training states.
Strong-shove recovery, verified quick recovery steps, and speed/heading control
remain unachieved. No new final-test starts were used for these decisions.

## Proposed controller

**1 November evening steering:** the next objective design follows
[biomechanics-guided recovery](biomechanics-recovery.md): momentum-aware support
and step timing, with shoulder/arm counter-rotation and extension available.
The diagnostic verifies whole-body and segment momentum about one COM. The
2 ms measurement lag is now resolved by a separate current-state sampler that
preserves the native controller's observation caches. The centroidal reward/critic
and explicit zero-initialized balance sensory interface are implemented and
verified, but their declared PPO endpoints failed physical development gates.
Two new impulse/correction-data imitation fits also failed wider recovery gates
despite initial gains. Retain 300k; do not repeat those jobs or select intermediate
checkpoints. The 2 November selected teacher-intervention controls measure farther
foot placement into pushes, with small timing changes. They do not establish a
learned extra quick recovery step. See latest progress for bounded simulator
throughput and reference-timing investigations before choosing a new experiment.

```mermaid
flowchart LR
    V[Small RGB image] --> E[Input encoder]
    P[Current body and contact signals] --> E
    E --> B[Fly-connectome neural computation]
    B --> D[Small muscle or synergy readout]
    D --> H[MS-Human physics]
    H --> V
    H --> P
```

Start with a differentiable graph or rate model. Preserve the anatomical
connectivity while fitting neural-update and interface parameters. This is a
proposed engineering choice, not a decision to emulate every cellular mechanism.
The first pilot now uses the validated Shiu/FlyWire v783 graph, with fixed signed
wiring, learned input/output interfaces and node gains/biases, and two stateless
propagation rounds. See [graph pilot](graph-pilot.md). Recurrent/spiking dynamics
and anatomical interface selection remain future experiments.

The intended deployed motor path ends in muscle actions. A teacher may guide
training without remaining in the runtime control loop. A high-level fly policy
steering a separate walker is a useful baseline, explicitly labeled as such.

### Inputs and outputs

- Keep current body feedback available during training and deployment.
- Map visual and body observations into explicit neural input populations or a
  documented learned projection.
- Read motor output from a documented neural population.
- Begin with a small decoder. Compare direct muscle outputs against a limited
  number of muscle-group commands if exploration is difficult.
- Respect actuator ranges and activation dynamics. A motor command is not a
  kinematic assignment of joint position.
- Track decoder capacity so that it does not silently become an independent
  controller doing all the work attributed to the fly network.

### Learning mechanism

Use controller imitation for initialization, then RL against reference motion and
task rewards. Standard policy-gradient learning does not require differentiating
through the physics simulator. The neural actor itself needs a workable gradient
path; a spiking model would require an additional strategy such as surrogate
gradients or training only its interfaces.

For temporal neural state, handle episode resets, sequence minibatches, hidden-state
reconstruction/burn-in, and gradient truncation explicitly. A feed-forward training
script cannot be assumed to manage a stateful actor correctly.

## Stage 0: reproduce and measure the components

Tasks:

1. Pin model, environment, neural-data, and framework revisions.
2. Load the chosen body and replay the reference only to inspect its contents.
3. Run a released teacher checkpoint under actual physics, if compatible.
4. Verify action scaling, observation normalization, model variant, and checkpoint
   dependencies together.
5. Validate connectome IDs, filtered neuron set, edge orientation, and annotation
   joins. Reproduce a small known neural input/output experiment if using a
   mechanistic model; a graph implementation should pass its own numerical checks.
6. Measure physics, neural inference, learning, and rendering separately, then
   measure the complete loop.
7. Record a selected teacher episode and publish the first local review entry,
   following the [visualization plan](visualization-plan.md). Add synchronized
   student comparison as soon as its first rollout exists.

Suggested acceptance evidence:

- A deterministic or reproducibly seeded teacher rollout.
- Correct reference timing and dimensions, sensible contacts, and joint limits.
- A recorded distinction between pose playback and muscle-driven control.
- Memory/throughput numbers for the proposed batch sizes.

If a teacher checkpoint cannot be reproduced, solve that baseline issue before
interpreting failures as a property of fly connectivity.

## Stage 1: one walking skill through the fly network

**Updated user priority, 2026-10-29 evening:** the leg-only pilot below is already
implemented, but its fixed upper body is unsuitable for the requested recovery
and steering. Move next to [whole-body control](whole-body-control.md), including
the articulated full-body teacher, torso/arm actuation and recovery-oriented RL.
Human-looking motion is a soft preference; useful balance and command response
take priority. Do not defer upper-body control until the gesture stage.

Use the 100-muscle locomotion variant as a proposed first experiment. Confirm the
matching motion and teacher rather than mixing variants.

1. Collect teacher observations and muscle-action targets over walking phases and
   several initial states.
2. Fit the fly actor to those actions or action distributions.
3. Run the student in closed loop. Evaluate movement, not only action-prediction
   error on teacher data.
4. Query the teacher on states encountered by the student where feasible, so that
   training includes the student's errors and recovery states.
5. Refine with RL using pose, body orientation, contact, and movement objectives.
6. Introduce small physical perturbations after basic stepping works. The first
   [implemented curriculum](balance-disturbances.md) uses horizontal wind capped
   at 5 N and sampled 3 N·s shoulder/back/chest pushes of different duration and
   timing. Preserve calm samples in the training mix. Keep a clean calm benchmark,
   paired wind tests, and stronger point-push diagnostics separate. Increase
   intensity only after checking retained calm performance and measured recovery.
   The 105k teacher-query pilot is saved alongside the original 100k checkpoint;
   Later whole-body physical-reward learning and numerical-failure handling are
   implemented, but PPO has not yet improved the retained articulated controller.

The reference tells us what good motion looks like. It does not uniquely determine
muscle commands. Teacher actions and physical RL address that inverse-control
problem from different directions.

Suggested first gate: repeated continuous walking, no systematic joint-limit or
activation saturation, and survival of small disturbances. Set numerical targets
relative to the reproduced teacher and report several seeds. The first **1–2
weeks** should establish feasibility and throughput, not promise a finished room
agent.

## Stage 2: controllable locomotion

Extend the repertoire to speed and yaw-rate commands, standing, starting,
stopping, running, and transitions.

### Motion coverage

- Obtain and retarget a run clip.
- Add turning and transition examples where available.
- Validate reference timing, coordinate conventions, foot placement, joint limits,
  and orientation/velocity conversion.
- Rotating a complete straight-walk clip changes its heading but does not provide
  the footwork of turning during a step.
- Allow RL to adjust motion where a reference alone does not cover a command.

### Environment changes

Adapt the existing reference-tracking task to free movement:

- Use actual stability/contact conditions for failure checks rather than ending
  every departure from a single reference pose.
- Make imitation terms compatible with the current heading and commanded motion.
- Replace fixed-world trajectory progress with appropriate command/task objectives.
- Expand reset conditions beyond one narrow reference trajectory.
- Include modest disturbances and contacts in a controlled curriculum.

### Resolve reference dependence

The preferred route to investigate after the user's 4 November clarification is
the second route below. Preserve the first as a labelled alternative:

1. A command-driven reference generator remains part of the motor input. It supplies
   a desired movement trajectory while the fly actor generates muscle actions.
2. A policy is trained/distilled to operate from current body state and movement
   commands. Demonstrations/teacher labels initialize its skills; subsequent task
   training ends teacher losses and uses no reference clock or target poses.

Do not simply remove future-reference features from a checkpoint that relies on
them. An external phase/reference generator also needs to be acknowledged when
describing where gait timing comes from.

A phase-independent learned motion prior or skill embedding is an optional
refinement for a larger repertoire. The first reference-free task learner need
not implement AMP/ASE/CALM. Clearly distinguish an ongoing learned style reward
from task-only fine-tuning; neither may silently reintroduce clock tracking.

Suggested acceptance evidence: changes in speed and heading, stable starts/stops,
walk/run transitions, and performance under modest perturbations. Expand to the
full body before expecting arbitrary upper-body gestures.

## Stage 3: RGB observations and room escape

Implement and validate the [visual pipeline](fly-man-design.md#actor-vision-small-rgb-image).
The final actor gets RGB plus body/contact feedback. Labels and geometry may help
calculate training rewards and train a critic, but must not leak into the visual
actor's runtime observation.

Curriculum:

1. Empty room with a wide, obvious open exit.
2. Vary starting position and heading.
3. Vary opening position and width.
4. Add closed panes and visually similar outdoor views.
5. Add limited clutter and optional poster distractions.
6. Evaluate on room layouts and appearances withheld from training.

A staged training scaffold may initially provide target direction to isolate
navigation/control integration. Replace that privileged actor input deliberately
when introducing vision; demonstrate that the final policy uses its permitted
observations.

The navigation objective may be learned through internal movement commands or
jointly through the graph's muscle outputs. Preserve and rehearse motor skills
while adapting navigation. The chosen implementation must identify which learned
module supplies each command.

Suggested evidence: exit rate, time to exit, path length, time stuck at panes,
doorframe contacts, falls, and differences under controlled visual degradation.
Report entire episodes and distributions as well as entertaining clips.

## Stage 4: swatter avoidance and impact recovery

First introduce slow, visible threats, then vary speed, angle, timing, and approach
path. The threat should become predictable enough from the RGB sequence for the
policy to learn useful avoidance.

Train acceleration and turning away using the existing motor repertoire. We do
not need a reference clip specifically depicting a person fleeing a swatter.
Reference locomotion supplies movement style and mechanics; task reward supplies
the reason and direction to flee.

Actual collisions should generate appropriate contact feedback and physical
disturbance. Train continued balance/recovery with progressively harder impacts.
Protect core locomotion through rehearsal, imitation terms, or limited fine-tuning.

Suggested evidence:

- Fewer hits than a matched policy with no threat response.
- Changed speed/heading following an approaching swatter.
- Response latency and closest approach.
- Recovery duration, fall rate, and ability to resume navigation after contact.
- No dependence on hidden swatter coordinates at deployment.

## Stage 5: gestures after hits

Only start this after movement and threat response are useful.

1. Author a small set of feasible arm/hand reference sequences.
2. Learn them while standing with balance constraints.
3. Condition the response on actual recent contact, initially using a decaying
   event signal if useful.
4. Practice after controlled impacts and recovery.
5. Combine with walking; allow interruption when escape is more urgent.

During a gesture, adjust the relevant upper-body imitation target while preserving
lower-body control and stability. A gesture's recognition, timing, and direction
should be evaluated separately from general locomotion quality.

Keep impact costs in the task. Check that the agent does not seek swatter hits to
obtain a gesture reward. Evaluate gesture timing after actual hits, false gestures
without hits, and falls caused by arm movement.

## Reward and supervision design

These are proposed components, not fixed equations or tuned weights:

| Component | Intended effect | Failure mode to check |
| --- | --- | --- |
| Pose/velocity/body tracking | Learn useful motion | Prevents turning or recovery if overly rigid |
| Command tracking | Controllable speed and heading | Ignores stability or creates unnatural motion |
| Stability and valid contacts | Maintain balance | Standing still becomes the easiest strategy |
| Muscle effort/smoothness | Reduce saturation and chatter | Suppresses needed running/recovery |
| Exit completion/progress | Leave the room | Repeated reward collection at a boundary or chasing an unreachable pane |
| Swatter contact/proximity cost | Avoid threats | Freezing, pathological hiding, or unsafe acceleration |
| Recovery objective | Resume useful movement after impact | Learns only the training impact direction |
| Post-hit gesture matching | Produce readable gestures | Seeks hits, gestures continuously, or loses balance |

Use suitable orientation distances and coordinate frames rather than blindly
comparing arbitrary pose-vector components. Reward actual exit completion with a
clearly defined episode boundary. If using distance-based shaping, account for
walls so that the easiest reward direction is not permanently through glass.

Training data, reward signals, and actor observations are distinct interfaces.
Simulator ground truth can supervise learning without being supplied as an answer
to the runtime actor.

## Core experiments and controls

Keep verification focused on questions that change implementation decisions:

1. Reproduce an ordinary controller on the same human task.
2. Compare the fly policy's closed-loop performance and runtime.
3. Silence or hold the neural readout constant to check causal involvement.
4. When assessing the value of wiring, compare with a graph whose connections are
   randomized while preserving relevant statistics and with a conventional policy.
5. Compare clean versus degraded RGB under identical rooms and seeds.
6. Evaluate on unseen rooms, threat paths, and motion-command sequences.

Preserve failures as evidence. No single funny episode establishes robustness or
fly-like biology.

At each stage, evaluate pinned checkpoints on comparable scenarios and publish
selected successful, typical, and failed episodes with full-batch metrics. Preserve
the actor's actual observations, timestamps, and actions for selected failures.
The [review and replay workflow](visualization-plan.md) defines capture, selection,
diagnostic views, and interactive evaluation. Keep user-intervened demo sessions
separate from fixed regression results.

## Implementation work packages

1. Asset manifest, version pins, data import, teacher reproduction.
2. Body environment wrappers, benchmark harness, and first episode recorder/review.
3. Neural graph, observation mapping, action readout, sequence-aware training.
4. Motion conversion and command-conditioned locomotion task.
5. Room generation, actor/audience appearance separation, RGB processing.
6. Threat physics, contact events, avoidance and recovery curriculum.
7. Gesture references and combined-task fine-tuning.
8. Expanded evaluation, replay inspector, checkpoint comparison, and interactive
   audience presentation.

Each package should produce an inspectable rollout or measurement. Advance when
the relevant stage is sufficiently verified; do not build every extension before
establishing the motor-learning path.
