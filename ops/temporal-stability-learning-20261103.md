# Declared conditional-exploration stability pilot

This is one prospective bounded learning endpoint, contingent on the completed
frozen physical audit and actual conditional PPO qualification. It has not
started at declaration. The preceding independent-noise 262k endpoint remains
rejected; do not resume it or choose one of its intermediate actors.

## Evidence and hypothesis

The continuous graph correction can improve calm walking (5/6→6/6 in the prior
screen), but that endpoint lost a tiny-disturbance survivor (5/6→4/6). Its
training plots show no clear reward/duration trend. The frozen exploration probe
confirms matched marginal noise near .02 and the intended temporal correlation
near .9. It does **not** show superior frozen performance: independent noise
has 4/4 calm and 2/4 moderate-jab survivors, temporal noise 3/4 and 1/4.

The narrower learning hypothesis is that correctly scored coherent perturbations
let the optimizer discover sustained corrective commands more effectively than
fresh independent noise every 20 ms. It is uncertain and must be decided by the
same deterministic physical gates, not by counting noisy probe survivors as
learning. Necessary critic-history changes prevent calling this an isolated
temporal-correlation-only ablation.

## Fixed endpoint and interfaces

- Fresh **262,144 optimized decisions**, seed 2711, four native float64 worlds,
  two environment threads/two Torch threads, rollout 1,024, batch 128, three
  epochs and two critic-only warmup updates; horizon 16 s.
- Initialize `graph-stability-readout-v1` from the verified **zero branch**
  checkpoint SHA256
  `c666d941117e0392bc22216900f81b82dd0a70694be67fb34ab3e06bedfc5d43`.
  Freeze all prior weights. Train only the 70,656 always-active graph-readout
  weights. Every deterministic muscle command continues through the fly graph.
- Use the existing spatial covariance, marginal std .02, **rho=.9**, and the
  conditional Gaussian/history/critic/boundary rules in
  [the integration design](temporal-ppo-design-20261103.md). Critic size 3,777;
  previous raw commands and previous observations are retained for scoring.
  Recompute both actor means under proposed parameters. No evaluation filter.
- Keep the previous lr 3e-6, exact conditional-mean KL threshold .03, gradient
  clip .5, gamma .995, lambda .98, reward scale .02 and critic lr 3e-4. Keep the
  weak per-command action prior; archive metrics remain reported without their
  historical hard rollback. Keep the existing centroidal physical reward.
- Keep the same 64 training phase seeds and force distribution: 50% calm,
  otherwise three random-location/direction pulses, 2–12 Ns subject to 100 N
  cap, durations .08/.12/.3/.6 s, plus small wind. No new reset jitter or data.
  Keep the existing training-collapse rule and three-event numerical-terminal
  maximum; invalid clocks abort. Native evaluation/fall criteria are unchanged.

## Prerequisites and review

Require the frozen probe's unchanged weights, matched starts/actions, actual
force/fall audit and selected replay export. Require the complete test suite,
actual 512→768 native conditional PPO continuation, injected-collapse accounting,
shuffled-action likelihood checks, actual next-value contexts at all boundaries,
frozen weights and optimizer/RNG restoration. The qualification actors are not
recovery candidates. Full learning refuses the engineering snapshot flag.

Use the **same physical admission, expanded recovery and nearby-state criteria**
declared in [the native stability experiment](native-stability-learning-20261103.md),
relative to the qualified supervised initializer. Do not open intermediate
development tests or final-test seeds. Show successes and failures with complete
falls, compare the already-qualified initializer separately from original 300k,
and make no quick-step claim without qualified contact/placement/recovery evidence.

Run under bounded AIRA CPU supervisors (4 GiB host cap), with zero GPU allocation
verified. Use normal time-bounded checkpoint continuations with exact config,
optimizer/RNG and counters; episodes/history restart as declared. Stop this
overnight batch by 08:25 Tallinn, with wind-down at 08:15. If rejected, preserve
the endpoint and investigate the failure before declaring another method.
