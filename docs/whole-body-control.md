# Whole-body balance and steering

On 2026-10-29 the user clarified that the walk need not look exactly human, but
the upper body must participate in balance recovery, speed changes and turns.
This moves articulated torso/arm control ahead of further leg-only optimization.
Hand gestures remain later; upper-body balance does not.

On **1 November**, the user further prioritized biomechanical objectives based
on COM momentum, support placement and shoulder-driven arm swing/extension.
Read [biomechanics recovery](biomechanics-recovery.md) for the research, explicit
mechanics, completed saved-state audit and next implementation sequence. Temporary
segment counter-rotation is useful; a blanket zero-angular-momentum objective is
inappropriate. The current momentum audit precedes new reward training.

## What the current videos establish

The selected 100k and 105k policies produce 100 leg-muscle controls from measured
body state plus externally supplied gait references. Physics integrates the
result; the simulation does not set joint poses to the reference. The viewer
then plays recorded physical states. However, an action change after a push is
not evidence that the change is a useful correction.

The 100-muscle rig has a rigid torso and arms. Its shoulder push is an external
force at an offset point on that rigid upper body; there is no active shoulder
joint to respond. No amount of additional training on that rig can teach arm
counter-swings or independent torso corrections. The previous training optimizes
teacher-action imitation, including a small disturbed-state pilot. No recovery
RL has run. Longer survival and tracking-threshold completion are insufficient
evidence of recovery.

Force arrows have illustrative lengths. The old pelvis test was only 2 N·s;
new diagnostic jabs/shoves are 10 N·s, with a 20 N·s long shove. The body mass is
about 60.2 kg. A finite force first changes acceleration/velocity; a visible pose
jump is not expected at force onset. Ground reactions and muscle forces alter
the result. Use measured response traces, not arrow size, to judge the push.

`scripts/audit_control.py` compares saved pushed and calm trajectories, checks
bit-identical pre-push states/actions and identical reference targets, and reports
position, velocity and control differences at 20/100/500/1000 ms. It also compiles
both pinned rigs and records their joint and actuator inventories. These checks
distinguish physical forcing and state feedback from evidence of stabilization.

The [completed audit](../artifacts/verification/control-audit-20261029-2g/report.json)
checked 16 matched push/calm pairs. For seed 102's 20 N right-shoulder shove,
pelvis displacement from the calm trajectory was 1.08 mm at 0.1 s, 8.56 cm at
0.5 s and 24.98 cm at 1 s. Muscle commands already differed at 0.02 s. This
confirms feedback response while also illustrating growing error. Native model
compilation reports 36 coordinates/100 muscles for the old rig and 85
coordinates/700 muscles for the full rig, both 60.2193 kg. The full rig has 42
equality constraints; those 85 coordinates are not 85 independent controls.

## Next experiment sequence

1. Reproduce the **full-body** MS-Human-700 teacher with its matching checkpoint,
   saved normalizer, action wrapper and full-body motion. The official
   [DynSyn-SAC release](https://github.com/LNSGroup/msgym/releases/tag/Checkpoints)
   supplies `LocomotionFull.zip`; its release digest and size are pinned in
   `configs/assets.json`. Keep the existing legs assets/checkpoints unchanged.
   Measure actual observation/action dimensions, model constraints, RAM and CPU
   simulation/inference throughput. Record gravity and kinematic mode explicitly.
2. Verify that shoulder/elbow/spine joints move under physical muscle actuation.
   Save a full-body teacher trace and matched calm/push trials. Audit upper-body
   collision geometry before making any claim about hands catching a fall.
   Existing point-push locations must be checked against the articulated rig;
   torso-offset pushes are not automatically direct humerus/scapula impacts.
3. Create a separate fly actor with the full observation/action dimensions.
   Preserve fixed connectome wiring and train the required input/output mapping.
   The 100-action checkpoint cannot be loaded as a 700-action controller.
   Prefer full-body teacher initialization; a transferred leg prior is an
   explicitly measured alternative, not assumed compatible normalization.
4. Implement bounded recovery RL. End training episodes on physical falls,
   invalid dynamics or time limits, while retaining the old tracking score only
   as a diagnostic. Use gravity direction, angular velocity, body-relative
   velocity, joint state, contacts and a speed/yaw command. Audit observation
   scaling and remove/reference-transform fixed-world targets before arbitrary
   steering. A phase/reference input may remain initially and must be disclosed.
5. Reward staying upright, executing the requested motion and regaining control
   after a disturbance. Keep energy, joint limits, excessive oscillation and
   action-rate costs. Use gait/teacher imitation as a soft, annealed aid, with
   no strict arm-pose target during recovery. Do not reward arm movement for its
   own sake: free arms and torso to contribute when they help.
6. Start with standing/slow stepping and modest randomized pushes. Add walking,
   larger pushes, speed ramps and turns once the previous stage is reliable.
   Balance reward alone must not make standing still the solution to a walk
   command. Fingers need no separate task yet; any reduced hand/arm synergy or
   actuator grouping must be explicit and preserve shoulder/elbow/spine freedom.

## Evidence that counts as progress

For a fixed development scenario/seed set, report fall rate, time to regain
commanded velocity/uprightness after the push, residual drift, and continued
stable motion. Define and freeze recovery bands and the sustained dwell time
after measuring teacher baselines; never label a longer fall delay as recovery.
Record foot placement, torso orientation/angular velocity, arm joint motion,
muscle controls and whole-body/segment momentum where practical. Report calm
regressions and command tracking separately. Use new test seeds only after
selection is frozen.

Show synchronized calm and pushed runs with close front/side views and a
slower interval around impact. Include failure aftermath. A useful causal
comparison replays the calm upper-body action sequence in the same articulated
physics while the other trial uses feedback upper-body actions. This is more
informative than simply showing arms moving; it still requires matched leg
control and initial conditions and careful interpretation of coupled dynamics.
The teacher is a control baseline, not the fly actor.

## Compute and tonight's priorities

The current implementation runs CPU MuJoCo; moving a neural network to CUDA
does not move physics to the GPU. Full-body throughput and GPU learning speed
are unmeasured. Start with short CPU reproduction and small training batches.
Do not instantiate the upstream 64-environment, million-transition training
configuration unchanged. Size CPU replay/rollout buffers from measured observation
dimensions and cap both RAM and GPU memory before expanding.

Prioritize whole-body recovery over further leg-only imitation. The CUDA path
and full-body teacher have been verified. Unthrottled GPU learning uses
00:30–08:30 Europe/Tallinn, with 08:15/08:25 shutdown margins and an aggregate
8,000,000,000-byte ceiling. On 30 October the user also authorized paced heavy
daytime training below 10,000,000,000 bytes, with frequent synchronized GPU yields.
Use the explicit supervised mode described in [operation](overnight-operation.md).
Modest CPU/light GPU work and rendering remain permitted; preserve desktop
responsiveness. The new [repeated-push curriculum](multi-push-recovery.md) seeks
adaptive recovery steps without requiring exact teacher gait rhythm.

Expected near-term deliverables are an inspectable articulated-body baseline,
paired push evidence, and a tested learning loop. Robust fly-driven whole-body
recovery is an experimental target, not a promised one-night outcome.

## Completed preparation on 29 October

The full-body archive is downloaded and matches the pinned release checksum.
`scripts/prepare_fullbody.py` reproduced one physical teacher walk (seed 100):
**3.52 s / 3.40 m**, reaching the original horizon without a tracking failure or
recorded fall. The model takes **3,601 observations and 700 actions**. Its spine,
shoulders and elbows move; elbow flexion spans about 32–33 degrees and lumbar
rotation about 28 degrees during this short trial. Of 600 upper-body actuator
channels, 527 change control by more than 1e-4 during the trial. This is active
muscle-driven physics under gravity, not kinematic reference playback.

The saved trace and [joint/actuator report](../artifacts/fullbody/teacher-smoke-20261029/result.json)
are in `artifacts/fullbody/teacher-smoke-20261029`. This is a human teacher baseline,
not a newly trained fly controller and not a recovery result. The existing
imitation collector/learner can now use full-body dimensions in separate outputs;
no full-body fly learning has run yet. Source tests cover preserving CPU resume
behaviour and loading checkpoints with different body dimensions.

The [short teacher video](../artifacts/fullbody/teacher-skeleton-preview-20261029/audience.mp4)
shows this articulated baseline with tendon graphics hidden for clarity and CPU
rendering speed. Muscle controls and physics are unchanged. All 89 frames include
the final state and match native qpos/qvel/activation/time with zero replay error.
The existing Three.js balance viewer still contains the earlier leg-only runs;
its full-body export must be adapted and verified before adding mixed-body runs.

## 30 October implementation

The articulated teacher now has 40 saved calm/wind/push diagnostics. Native
actuation and matched pre-force states are verified. The independent
[whole-body viewer](../artifacts/three-viewer-fullbody-v2/index.html) and
[comparison videos](../artifacts/fullbody-review/index.html) include torso/arm
feedback interventions and actual fly-controller failures, with full fall tails.

Removing the teacher's upper-body feedback by replaying calm upper-body commands
changed left-upper-arm jab and back-shove results from **0/4 falls to 4/4 falls**
in each scenario, with the same leg feedback law. This is evidence for the net
benefit of upper-body feedback in this teacher, not isolated arm causality and
not by itself a learned fly recovery result. The model has no enabled arm/hand floor
collision geometry, so hand-supported catches remain unavailable.

The learned fly controller now also has matched feedback interventions. Its
250k grouped imitation baseline survives two of three selected back-shove starts
through 11.70 s. Replaying the matched calm torso/arm commands instead makes all
three fall by 3.66 s. Replaying only shoulder/arm commands also degrades the
outcomes. This is evidence of a net benefit from the fly controller's upper-body
feedback; it does not isolate a particular momentum strategy. The longer full
feedback versions still eventually fall. Exact comparisons and selection criteria
are in [measured results](experiment-results.md#articulated-700-muscle-results-30-october).

The bounded PPO path completed two 50k-step/decision pilots; another requested
100k run stopped early on invalid dynamics. The later RL candidates regressed
on calm and back-shove tests, so the 250k imitation baseline is retained. It
reaches 11.70 s without a physical fall in 6/10 calm and 6/10 back-shove development
starts, with three back-shove recoveries through that finite horizon. It fails
all ten strong right upper-arm jabs. Robust recovery remains unachieved.

The task currently retains a straight-walk reference and fixed 1 m/s command.
See [recovery learning](recovery-learning.md) for action distributions, soft pose
reward, physical objectives, numerical-failure handling and recovery criteria.
Arbitrary speed/heading commands remain unimplemented; their observation and
reference-frame handling need verification before training those skills.

## 31 October continuation

The retained initializer is now the qualified-data **300k imitation** checkpoint
in [retained-controller.json](../configs/retained-controller.json). On ten new
matched 16-second development starts it improves calm survival from 3/10 to 9/10,
four gentle pulses with wind from 1/10 to 4/10, and back-shove survival from 1/10
to 5/10. Only one of those gentle-sequence survivors establishes the full per-pulse
stability criteria. Strong shoulder jabs still produce 10/10 falls. Three small
PPO branches failed their calm-preservation gates and remain rejected.

In that selected successful four-pulse case (seed 111), replaying the matched
calm **600 torso/arm commands** causes a fall at **7.04 s**; replaying just the
**122 shoulder/arm commands** causes a fall at **9.72 s**, versus no fall through
16 s with full graph feedback. Both matched calm intervention controls reproduce
the original calm state/action trajectory exactly. The remaining muscles retain
the same feedback law, but their commands can change as body state diverges.
This supports a net benefit from upper-body feedback in the **new** controller;
it does not identify an isolated arm-momentum mechanism.

The same four-pulse comparison has a right-foot touchdown **140 ms earlier** than
its matched calm event, with identical external reference targets. This is a real
contact-time difference at 20 ms sampling, not evidence of an extra recovery step
after a strong shove. A separate six-pulse gentle trial survives through 30 s,
but its final sustained return to the physical band is slow. Strong/very-strong
80–250 N shoves defeat all four tested development starts in each tier. The next
learning objective remains timely recovery under stronger loads while protecting
calm walking, followed by explicitly commanded speed/heading changes.


## 1 November observation audit

The pinned upstream `msgym/envs/locomotionFull_v1.py::_get_obs` supplies joint
position, velocity and acceleration; muscle activation, force, length and
velocity; body-relative key positions; and current/future reference poses.
The current 3,601-input fly actor receives this layout with the frozen teacher
normalizer and cyclic translation adjustment. Explicit foot-floor normal loads,
whole-body momentum and the separate `sample_balance` measurements are recorded
for reward/review; they are **not extra actor inputs**. Acceleration and muscle
forces already provide indirect physical/contact feedback. This is a code audit,
not evidence that missing explicit contacts cause the observed failures.

A possible later experiment is a versioned contact/body-state input extension
through the fly graph's encoder, initialized so that the original policy outputs
are preserved exactly. Such a change needs verified frame alignment, normalization,
checkpoint/anchor migration, and paired physical evaluation before attributing a
benefit to contact feedback. It must not create a conventional motor bypass or
silently change the retained controller's observation schema. The current bounded
readout search leaves the established input layout unchanged.
