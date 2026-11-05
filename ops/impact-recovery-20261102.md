# Recovery input activated by measured external force

The vector decoder pilot failed calm walking despite mean command MSE 3.31e-8
on 3,606 saved calm states. Tiny-sequence survivors improved 4/6 to 5/6, but calm
survivors fell 5/6 to 3/6. It is rejected. A small archive error is insufficient
protection for long closed-loop trajectories. Preserve original retained 300k.

Next hypothesis: freeze every original parameter and learn only a zero-initialized
35-to-1,024 balance sensory encoder feeding the existing fly input neurons.
Multiply these measured balance features by a causal external-load trace. The
trace is zero at reset, updates **after a valid physical interval** from forces
actually applied in that interval, and otherwise decays with 0.5 s time constant:
`g_next = max(g * exp(-dt/.5), min(1, max_body_force_norm/50 N))`.
Set values below 1e-6 to zero. No scheduled future force or future fall label is
visible. On completely unforced episodes, input to the bias-free new encoder is
identically zero for any learned weights. Verify native identity before learning.

This deliberately adds privileged **applied external force** sensing, analogous
to a contact/load cue; it is not a purely visual or proprioceptive controller.
The feature version must expose that distinction in checkpoints and recordings.
The gate is an engineering hypothesis, not a biological fly circuit or a learned
impact detector. COM, momentum, body/feet state and graph processing determine
the learned response; no foot trajectory, muscle correction or teacher takeover
is prescribed. The critic receives ungated mechanics and the current causal trace
(3,637 values), so its value estimate can account for that short sensory memory.
Calm physical falls of the
original controller are still possible, and unchanged gait is not robust gait.

Prerequisites: tests of decay/reset/causality and exact zero-input graph behavior;
native zero-initializer parity with and without force; arbitrary nonzero new
encoder weights must preserve unforced trajectories; recorder/learning inputs
and GPU force-derived features must agree. Prove full original-weight equality,
compatible checkpoint reload and zero-extended behavior anchors. Keep the native
measurement-version check; do not silently relabel GPU measurements as native.

Declared endpoint after qualification: **131,072 control decisions**, sixteen
worlds, 16 s horizon, original 64 training starts and force distribution, rollout
256/world, batch 128, three epochs, two critic-only warmups. Train only the new
balance encoder at 3e-5, Gaussian independent-command std .02; retain gamma .995,
lambda .98 and the same centroidal reward. All motor commands still pass through
the graph. Keep exploratory action noise during training explicitly separate
from deterministic unforced parity. Use the same bounded segment/resume protocol
and hard archive check; the main protection is frozen original weights and zero
unforced sensory input, not that numerical check alone.

Run and preserve the unchanged initial native screen. **Before training**, add an
explicit admission rule for this force-cued branch: unforced recorded trajectories
must be exactly identical to the cached original actor, and calm and motion gates must
pass, tiny-sequence survival must not decrease, and its mean pre-fall duration
must not decrease by more than .25 s, with zero invalid trials. This permits
testing stronger recovery when tiny forces leave the original behavior unchanged;
it does not rewrite the legacy requirement for a tiny-force improvement. Store
this separate decision in `impact-admission.json`, never by changing `report.json`.

If admitted, run the same fifty cached-parent development comparisons. Require
no invalidity, no survivor-count loss and no mean pre-fall loss beyond .25 s in
**any** scenario, plus the existing speed/stability bounds. At least one strong
condition (100 N shoulder jab or 20 N sustained back shove) must gain a survivor,
gain mean pre-fall duration, and gain a `recovered_through_observation_horizon`
classification. Save a separate `impact-review.json`; preserve the legacy review
too. This declaration precedes any impact-adapter optimizer update and responds
to the user's strong-impulse priority. The already rejected decoder still fails
the calm gate under either rule. No final-test starts are opened.

No automatic promotion, intermediate selection, strong-shove or quick-step claim
without physical evidence. Preserve failures and complete selected fall recordings. The
spatial-noise idea remains a separate later hypothesis; do not change this pilot
to correlated noise midway or resume any rejected decoder actor.
# Status, 2 November 18:30

The original main PPO job stopped on one non-finite GPU world after 65,296
returned decisions, with 61,440 decisions optimized. No declared endpoint or
native review exists. Preserve this incomplete branch and do not silently resume
it under changed failure semantics. See `vector-invalid-terminals-20261102.md`
for a separately declared fresh experiment and required fault-injection checks.

