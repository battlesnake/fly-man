# Native CPU collector qualification

The four-world probe measured 135.4 serial / 195.5 two-thread decisions per
second and bitwise matching native states/actions. This is sufficient to test
native collection for learning, avoiding the known Warp/native physics gap.
No GPU model or simulator allocation is needed. The prepared GPU collapse pilot
has not started and is deferred while this alternative is qualified.

Implement four independent `RecoveryEnv` instances and at most two environment
threads. Reuse only the sixty-four declared training reset seeds 700–763; native
reset retains float64 state, without loading the quantized Warp reset arrays.
Preserve independent episode seeds, random-force/wind distribution, 16 s horizon,
body/critic/cue versions, actual impulse accounting and readout graph actions.
Use the existing opt-in training-collapse rule and numerical-failure limit of
three. Invalid native clocks still abort globally; finite excessive-speed or
non-finite numerical terminals retain the last finite observations and -20
reward. True terminal transitions never bootstrap. Native evaluation is unchanged.

Before learning, compare collector transitions against independent native
environments receiving exactly the same starts, forces and actions; check actor
and critic inputs, rewards, time-limit versus physical terminals, asynchronous
and simultaneous resets and unchanged untouched worlds. Exercise held numerical
terminals with an explicitly lowered test-only speed envelope, count persistence
and fourth-failure/default-abort refusal. Verify ordinary and collapse terminals
separately. Engineering thresholds are not training settings.

Then run a fixed 512→768-decision PPO continuation smoke with one injected
training-collapse terminal, preserving optimizer/RNG and cumulative counts.
Checkpoint manifests must explicitly distinguish native CPU and GPU backends,
and refuse cross-backend resumes. Four worlds, 64-step smoke rollouts, batch 64,
one epoch, no critic warmup; smoke actors are never recovery candidates.

Native collection and actor inference use CPU. Bound engineering jobs to ten
minutes, 4 GiB host memory, two Torch threads/two environment threads, under
AIRA plus the CPU/overnight supervisor. Verify zero owned VRAM. Choose a full
learning endpoint only after these checks and the native sensitivity diagnostic.
