# Draft next experiment: physical response to reference speed

Status: proposed after the completed research discussion and passed routing
qualification. No screen runner, native trials or learner is launched by this
document. Implement and seal the runner before execution; do not treat this
draft as evidence of acquisition. User authorization for continued work persists.

Question: does the unchanged privileged teacher produce controlled slowing when
its reference progression slows, or merely a changed action, gait disruption or
fall? Its frozen-state response is already nonzero; do not repeat that check.
Read docs/repertoire-research-20261106.md for literature and competing hypotheses.

Proposed fixed design: four fitting starts, source/index20/183,21/209,22/233,23/257;
no development40–49 or final starts. At each start, an unedited control and rates
.8 and.6 using the qualified SpeedTransition, default onset/ramp/hold. All12
trials use the actual muscle body for3.2s and retain1.5s after every fall. The
reference phase lag persists; do not jump the plant/reference back afterward.
No root assistance, muscle offsets, pose writes, optimizer or labels. The teacher
may use its reference; a later student must not receive that reference.

Use the already qualified mechanics and restoration. A new recorder route needs
only its own short zero-edit native comparison, proposed8+8 decisions on fitting
source24/index221, not repetition of old teacher/native qualification. Maximum
cost:12×235+16=2836 attempted control intervals. Count all failed branches and
qualification costs. New output only; never overwrite/recollect partial cases.
Numerical invalids stop the screen for audit. Physical falls remain outcomes.

Report every assigned start/rate, including failed unedited controls. Save COM
velocity/momentum, displacement, uprightness/height, foot clearance and solver
loads with the existing2ms lag, actual actions/controls and complete state traces.
Use simple non-object marker-name metadata; do not reproduce the older viewer
metadata bug. Plot the commanded progression and measured velocity together,
with fall times and actual contact events. A normal-load scalar is not horizontal
braking impulse. Inspect saved traces/full falls before accepting postprocessing.

Diagnostic outcomes are paired speed changes, stability and rate-response order.
Do not infer acquisition from slowing during a fall. Keep the earlier acquisition
criteria if reporting acquisition: at least.2m/s speed reduction in the declared
.4–1.4s interval, achieved speed .4–.8m/s, a confirmed loaded step and the original
stable final-second criteria. A smaller finite response is a diagnostic result,
not a lowered admission threshold. Preserve the existing30s recovery gates.

No automatic larger search follows failure. If neither edit produces useful
stable slowing, record that this reference-warp route failed and reconsider a
task-trained or native-search generator. If it works on these fitting starts,
separate independent-start confirmation and lateral movement generation precede
any student repertoire experiment. No selection of favorable starts or new
teacher labels from falls. A successful teacher movement is not graph recovery.

Suggested execution envelope for the runner: one Torch/BLAS thread, CPU3GiB,
180s worker/210s AIRA with bounded admission, CUDA hidden. Check actual time,
latest pauses and BOTH owned AIRA sections. Preserve pins, finals and all closed
campaigns. Bind any queued continuation to its actual owned PID/start ticks.
