# Recovery rhythm: source audit and design requirement

**Later user steering:** investigate removing the online reference entirely after
pretraining, with additional movements available as learned skills. This is now
the preferred direction in `ops/reference-free-repertoire-20261104.md`; a learned
reference-phase adapter below is an alternative, not the default next launch.
The physical timing/clearance and assessment requirements remain applicable.

The user's 4 November observation is a control requirement: recovery may need
shorter or longer swing/stance periods, extra steps, and a lasting phase offset
from the original demonstration. Restoring balance must not require catching
up to the teacher's old schedule. This is not a declaration of a completed
phase-adaptive implementation or a newly launched experiment.

## What the current implementation actually does

- `human_fly/observations.py:CycleFrame.transform` defaults reference time to
  `init_time + data.time + dt` after reset. The main actor receives current and
  future reference poses, not just actual body state.
- `human_fly/recovery.py:RecoveryEnv.step` computes pose error against the
  reference. The centroidal reward in `human_fly/biomechanics.py` includes a
  fixed-clock `soft_pose` bonus of at most 0.02 per decision. The non-centroidal
  older reward uses 0.05. Neither is an explicit touchdown-period constraint,
  but both can prefer the original phase.
- The recovery environment records upstream tracking failure without using it
  as physical termination. Physical fall, invalid dynamics and time limits are
  separate. Do not claim that every reference mismatch terminates a rollout.
- The new mechanical actor leaves the original reference-conditioned motor
  pathway frozen and adds bounded eight-coordinate corrections. Its explicit
  foot/balance inputs do not alter the reference clock. That architecture can
  still have to counteract actions associated with an inconvenient gait phase.
  Whether its correction authority suffices has not been established.
- `soft_command_prior` acts on separately sampled calm states, not on the
  teacher's action at every disturbed timestep. It can indirectly constrain
  adaptation through shared parameters, but is not a per-step timing target.
- Physical stability gates use velocity, uprightness, height and angular speed;
  they do not demand matching the teacher's step period. The same-foot contact
  matcher has a 0.2-second window: an unmatched event is not automatically a
  mistake or an extra step, especially after a lasting phase shift.

## What has already been tried

The 2 November diagnostic is complete: 20 native recordings, including twelve
pushed cases, with scripted reference rates 0.75/1/1.25 during 1.4–1.8 seconds.
Every pushed case fell. One faster reference delayed a fall but also destabilized
one calm start. These runs altered conditioning on a frozen controller; they
did not jointly learn timing and corrective motor actions. Global reference
translation also moved with phase. This neither validates a timing solution nor
rules out learned rhythm adaptation. Preserve the results; do not repeat them.
See `artifacts/biomechanics/reference-timing-v2-20261102/` and
`ops/reference-timing-probe-20261102.md`.

## Requirement for the next timing-capable recovery branch

1. Use actual contact/support state, foot clearance and velocity, COM/momentum
   error and upper-body state to choose corrective actions and timing. A toe
   scrape must not be treated as a successful weight-bearing touchdown.
2. Remove fixed-clock pose reward from that separately versioned branch. Any
   retained style guidance must tolerate phase changes. Preserve the old reward
   and completed comparisons; do not silently reinterpret their results.
3. If retaining a reference, maintain a separate adaptive phase with a bounded,
   causal rate driven through graph features. Jointly learn its motor response;
   a faster clock alone need not produce a safe faster step. Actual contacts can
   inform the phase estimate, but should not force a brittle phase jump.
   Permit a lasting phase offset; do not add a return-to-original-clock cost.
4. Keep simulation time, force arrival/duration, episode limits and the commanded
   world velocity independent of reference phase. Regenerate all reference
   fields coherently, including future targets and cyclic translation. Decouple
   root progression from cadence: speeding the leg cycle must not silently
   change the requested forward speed or create a root-position chase target.
5. Preserve the possibility of extra corrective steps. A cyclic phase adapter
   alone may not express repeated same-foot placements or atypical support
   sequences; correction authority and any style restriction also need review.
6. Judge sustained physical recovery and commanded progress across several
   subsequent contacts. Record liftoff, swing duration, loaded touchdown, stance
   duration, toe/heel clearance and foot placement in physical time. Compare
   event intervals as well as matched-calm times; explicitly label censored and
   unmatched events. Do not reward merely taking more or faster steps.

The new mechanical sensory actor and its verified archive are reusable
preparation. The already specified mechanical-input pilot is not phase-adaptive;
do not present it as resolving this requirement. Before a timing-capable learning
run, declare its version, initializer, bounds, conditioning/root treatment,
objective and fixed endpoint, then qualify physical-clock independence,
observations, reset/resume and actual optimizer behavior. Existing retained
controllers, unopened final tests and physical/endurance acceptance gates stay.

## Research supporting the hypothesis

[Griffin et al., 2017](https://arxiv.org/abs/1703.00477) combine swing speed-up,
footstep-location adjustment and whole-body momentum control on Atlas.
[AdaMimic, 2025](https://arxiv.org/abs/2510.14454) learns tracking-speed and
low-level action adapters together. Both support testing coupled timing and
motor adaptation; neither demonstrates this method on our muscle-driven body.
The proposed design above is our inference, not a transferred performance claim.

This audit changed documentation only. No physics, optimizer or GPU job ran.
