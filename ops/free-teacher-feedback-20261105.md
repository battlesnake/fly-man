# Closed-loop teacher adapter for the quaternion body

The broad mocap endpoint and the eight open-loop teacher continuations are
complete and rejected. This is a new feedback control, not a resume, another
PPO dose or admission of failed teaching states. Preserve their evidence, both
retained pins and closed final tests. No sub-agents. CPU only, including before
the gaming hold expires at 01:00 Tallinn.

Implement a separate reverse-coordinate teacher adapter. Actual physics remains
the pinned quaternion body. A scalar-coordinate shadow is used only to construct
the released teacher's observation; it never writes a live body's poses or adds
forces. Root velocity and acceleration require a coordinate transformation,
including the derivative of the angular-velocity Jacobian. Child coordinates
are unchanged. Refuse a near-singular scalar chart rather than inventing values.

Preserve the teacher's mixed measurement convention: current qpos/qvel/activation,
but acceleration, muscle force/length/velocity and relative body positions from
before the last 2 ms substep. Capture that substep's qpos/qvel separately. Use
actual quaternion dynamics, not a scalar shadow acceleration solve, for the
teacher's acceleration input. Teacher reference lookahead remains privileged
pretraining information; a deployed graph actor must remain reference/clock free.
The stepping/cache distinction follows the [MuJoCo simulation implementation](https://github.com/google-deepmind/mujoco/blob/main/doc/programming/simulation.rst).

Qualification uses only saved training seeds 14/15 at indices 40/120/220/300:
eight current-state and eight last-substep observations. Verify reverse pose and
velocity, the acceleration mapping with a central kinematic derivative, the full
teacher observation and normalized deterministic teacher actions. At most 80
original native substeps (eight control intervals); no quaternion trajectory,
optimizer, new labels or repeated previous continuation. Required tolerances:
reverse qpos/qvel 2e-9, acceleration derivative 2e-5 absolute/relative; full raw
observation 1e-4 absolute/1e-5 relative; normalized observation 2e-4 absolute;
teacher actions 2e-5 absolute. Record actual maxima and refuse singular charts
(root Jacobian condition >100). Check input source hashes and unchanged live
integration state around observation construction. A failed engineering check
must be explained and corrected before physical trials; do not relax tolerances.

Only after qualification passes, run eight quaternion closed-loop continuations
from the prior seeds 10–13 and starts 100/200, with eight matched scalar teacher
controls. Initial observation is explicitly refreshed, equally for both bodies;
subsequent observations preserve native measurement timing. Feed actual feedback
to the fixed released teacher every 20 ms. Do not replay its saved commands.
Evaluate the same two-second progress/height/error gates as the completed open-
loop control, saving up to 1.5 seconds of complete fall aftermath (maximum 175
decisions/case, 2,800 total). Six of eight quaternion cases must pass and scalar
control must also reach six of eight before considering new teaching data.
Report all paired cases, any chart refusal, numerical invalids and action changes.
If the chart refuses after a fall, hold the last valid command only for its tail
and label that interval; a pre-fall refusal fails the trial. No root assistance,
live pose writes or adaptive selection of starts. This is teacher feasibility,
not learned graph behavior, a mocap repertoire or push recovery.

Qualification: AIRA CPU 2 GiB, one math thread, 240/270/300-second bounds.
Physical control: separate AIRA CPU 2 GiB, 240/270/300-second bounds. Both jobs
must finish before this batch's cutoff. No CUDA or hardware rendering is needed.
Artifacts: `artifacts/verification/free-teacher-feedback-20261105` (qualification)
and `artifacts/verification/free-teacher-closed-loop-20261105` (conditional physics).

## Qualification failure and isolated dynamics question, 00:43

The first qualification failed at training seed 14/index 40 before any physical
step: old versus mapped new native acceleration differs by .31504, normalized
input by .005045 and teacher action by .00077462. Preserve that failed report
and source snapshots. No threshold was relaxed and no physical control launched.

The independent derivative agrees with the adapter at 3.22e-10; native Jacobian
derivative spatial accelerations also agree. Mass, actuator and covariantly
transformed bias terms match at roughly 1e-13 or better. The discrepancy is in
constraint forces (.26733 generalized-force maximum), with matching impedance
and reference accelerations but different constraint right-hand sides (.18629).
This is evidence of native dynamics differences, not an adapter math failure.

Before changing the qualification, a diagnostic-only eight-state calculation
will test the specific hypothesis that `J*qacc` in the constraint objective is
coordinate dependent under this nonlinear root change. With `v_old=T*v_free`,
`a_old=T*a_free+c`, the predicted right-hand-side difference is `J_old*c`.
Compare it with the actual difference; separately disable constraints in both
models to check unconstrained equivalence. Finally shift only the free data's
constraint reference acceleration by `-J_old*c` and re-solve constraints, checking
whether it restores acceleration agreement. These are counterfactual diagnostic
calculations, with zero integration, teacher calls or optimization. Never save
or deploy the shifted fields/model as a teacher, graph controller or physical
training environment. Use the same eight declared training states. CPU 1280 MiB,
70/90-second outer/AIRA bounds. `scripts.audit_free_constraint_covariance` saves
`constraint-covariance-audit.json` alongside the preserved failure.

The local hypothesis follows the documented [MuJoCo constraint objective and
reference acceleration](https://mujoco.readthedocs.io/en/latest/computation.html).
It must be checked numerically rather than inferred from a forum discussion.

## Separate interface qualification v2, declared after the diagnostic

The eight-state diagnostic completed. The predicted constraint shift, the shifted
solve and the unconstrained solve agree to better than 1e-7 in every case. Native
acceleration equivalence is therefore the wrong premise for the interface gate.
The original gate remains FAILED and its source/report are preserved. Do not
deploy the diagnostic constraint shift or change the pinned quaternion model.

V2 tests actual sensing: derive the quaternion acceleration's scalar-coordinate
equivalent independently with native `mj_jacDot` and body Jacobians, and compare
the adapter against that oracle. The full upstream observation template uses
that actual acceleration; separately report its difference from the old native
acceleration. All pose, raw/normalized observation and action tolerances above
remain unchanged. Check the existing cycle-frame translation before teacher
inference. No scalar acceleration solve substitutes for actual quaternion data.

Keep the eight training states / sixteen observation checks. Add one actual
quaternion 20 ms capture versus an independent batched native interval (20
substeps total), exact integration-state parity and measured cache-position
checks; explicitly refuse a singular Euler chart. Total qualification budget is
100 native engineering substeps, no walking trial, labels, fit or graph update.
Output `artifacts/verification/free-teacher-feedback-v2-20261105`. Reserve 3 GiB
CPU after the first teacher process reached its 2 GiB cap. Preserve 240/270/300 s
runtime bounds. Only this separate qualification may admit the unchanged matched
physical teacher control. Its two-second physical gates have not changed.

V2 qualification passed all sixteen observation/action checks and the actual
native capture/chart-refusal checks (100 substeps). Use 3 GiB for the conditional
physical teacher control too: the successful qualification measured 1,980,460 KiB
peak, so the original 2 GiB reservation leaves too little headroom. Its physical
method, starts, thresholds and 240/270/300-second bounds remain unchanged.
