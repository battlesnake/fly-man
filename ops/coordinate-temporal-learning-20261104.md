# Temporally coherent eight-coordinate recovery experiment

Declared 4 November after coordinate endpoint 7be51440… completed and failed its
physical gate. Calm survival stayed 5/6; tiny survival fell 5/6→3/6 and sustained
tiny stability 4/6→1/6. All eligible actor rows were used in all three epochs,
with no KL early stop. This rules out low row coverage for this run; it does not
identify why feedback failed. Keep this failed actor unselectable and both pins.

The next hypothesis is that a coordinated correction must persist long enough
to change limb motion and muscle activation. Redrawing independent coefficients
every 20ms may produce poor exploration of sustained corrective actions. Test
rho=.9 conditional AR(1) noise in the same eight-coordinate interface. This is
uncertain: the older 138-command, pre-tanh temporal pilot also failed. That older
trial does not establish success for this action interface or curriculum.
The necessary critic-history change means this is not a correlation-only ablation.
The prior autoregressive likelihood research/design and unit implementation are
already documented; do not repeat the old physical probes or qualifications.

## New measured preparation

Before learning, freeze c8c81fc2… and compare eight new training-only recordings:
rho0 and rho.9, calm and a -50N right-upper-arm jab at1.4–1.52s, seeds761/762.
Use the existing exact coordinate transform (clip8 coefficients±.08; fixed basis;
clip138 offsets±.1; add to post-tanh base; clip[-1,1]; expand700 muscles).
Record matched initial states, raw coefficient/noise correlation, command offsets,
activation changes, physical motion and full available falls. Reproduce saved
random draws/actions exactly and verify frozen weights. These are exploration
diagnostics, not learned recovery or model selection; no optimizer. Do not choose
rho or amplitude by survival in this probe. Engineering failures require diagnosis.

Then qualify actual3,072→4,096 native PPO decisions using this eight-dimensional
conditional distribution with the prefix curriculum. Keep positive actor updates,
frozen basis/base, actual discounted targets, labeled collapse/truncation and exact
optimizer/RNG/counter continuation. Verify every raw-action likelihood and physical
transform, shuffled current/previous means, critic histories and next-value inputs
at episode, initialization and rollout boundaries. Engineering actors unselectable.
No repeat of native zero conversion or the earlier independent-noise qualification.

## Fixed method

Fresh c8c81fc25867a315d82fef21901643d1932c782ecf78c3663301208acf96afd2
zero coordinate initializer, never failed7be… . Same frozen graph/base/basis,
4096 trainable weights, original observation3602, deterministic evaluation unchanged.
Raw actions are eight coefficients. On continuing steps their conditional mean is
mu(s_t)+.9*(raw_(t-1)-mu(s_(t-1))) and covariance .02²*(1-.9²)*I8.
At fresh episode/rollout history, sample N(mu(s_t),.02²I8). Score raw coefficients
before clipping; recompute both current and previous means under proposed weights.
Use exact conditional KL≤.03 and the existing gradient clipping.

Critic input3637+8+2=3647: retain current physical features, add previous raw-minus-
mean divided by.02, fresh-history flag and rollout-remaining fraction. Bootstrap
with actual terminal-state context before reset; reset history only at the declared
episode/rollout boundaries. Prefix replay remains initialization only, excluded
from learner experience, with no planner during learner-controlled steps.

One fixed **262144 optimized-decision** endpoint under
`artifacts/recovery/prefix-coordinate-temporal-20261104`; distinct trainer and
configuration, reject incompatible resumes. Four native worlds, two environment
and Torch threads, rollout1024, actor512/critic128, three epochs, two critic warmups,
16s horizon, seed2711. Actor lr3e-6, critic3e-4, gamma.995, lambda1, rewardscale.02,
same physical reward and soft physical-command prior. Same qualified50/50 prefix
reset curriculum, force distribution, early-collapse rule, strict invalid/overflow
refusal and three-event limit. No new sensory inputs, teacher labels, reward terms,
amplitude schedule, evaluation filter or old-weight unfreezing.

## Resources and decision

All work uses bounded AIRA CPU supervision,4GiB maximum, qualified selective CPU
GPU accounting, overnight cutoff08:25 and no new experiments after08:15. Per-
segment trainer/runtime/outer maxima5100/5160/5220s, shortened to the remaining
window. Ordinary deadlines alone can resume this same endpoint with exact
optimizer/RNG restoration and fresh episodes/history. An incomplete actor is not
selectable. Bind the completion watcher to the actual runtime log for early exits.

Unchanged12-trial admission, conditional50-trial expansion, nearby-state checks,
then mandatory conditional20 recordings at30s. Reuse verified reference results.
Preserve calm/task performance and require actual strong recovery gain over80bff…;
no exact calm identity requirement for a learned continuous correction. No final
tests, intermediate selection or automatic promotion. Inspect successes and
failures with full available falls. Neither correlated noise nor longer survival
is evidence of a learned recovery step.
