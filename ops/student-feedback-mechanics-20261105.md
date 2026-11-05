# Saved-state mechanics of the completed student-state fit

Read-only analysis of the sixteen already completed calm/mild development trials.
No new physics, actor, teacher, optimizer, reward or admission gate. The rejected
endpoint stays rejected. Reconstruct current COM velocity, whole-body angular
momentum, additive arm/leg/trunk contributions, and foot collision clearance from
the recorded quaternion-body integration states. Stop each curve before its first
detected fall. Compare each pushed trial with its same-seed calm recording.

Load only the pinned quaternion model, not the original scalar-root body. Check
restored qpos/qvel/activation exactly against saved arrays. Check the rigid-segment
COM and summed linear/angular momentum against native subtree measurements at
every frame. Verify all matched integration-state prefixes through the first
force application are identical. Arms use angular momentum about the whole-body
COM, including orbital terms. Use enabled collision capsule minima for clearance,
not marker/ankle heights. No contact-force reconstruction: these recordings do
not retain the exact last-solver contact forces. Clearance alone cannot establish
a loaded recovery step or prove a toe collision caused a fall.

Measure action differences only over the common pre-fall observation interval.
Changed commands, an arm momentum change and six-second survival are distinct
from causally effective feedback or sustained recovery. Report time coverage
and truncated cases, especially seed41 falling at the scheduled pulse start.
Do not impose a zero-angular-momentum objective or infer teacher overfitting.

Entry scripts.analyze_student_feedback; root
artifacts/verification/student-feedback-mechanics-20261105. CPU512MiB,
runtime/outer/AIRA180/210/240s,one BLAS thread,no CUDA. This independent saved-data
analysis may run while the software gallery awaits admission; no learner exists.
Inspect generated plots and record actual resource cost and findings.
