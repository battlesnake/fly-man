# Continuing recovery research and training, 2 November afternoon

The user explicitly requested sustained research, iteration and training rather
than stopping after another infrastructure milestone. Daytime jobs use 5 ms work
targets / 10 ms synchronized Warp pauses, bounded runtime and aggregate VRAM
monitoring. Torch inference/optimization remain CPU in the first vector trainer,
so the verified Warp drain covers all project CUDA work. Preserve the 300k
controller and unopened final tests. Do not resume any rejected actor.

## Evidence and alternatives

[DeepMimic](https://xbpeng.github.io/projects/DeepMimic/DeepMimic_2018.pdf) uses
reference-state initialization and physical fall termination to focus learning
on useful motion states. We already have phase-randomized starts and should
preserve them while verifying per-world truncation bootstrapping. Its torque/PD
characters and training results do not establish muscle-controller transfer.

[RuN](https://arxiv.org/html/2509.20696v1) separates a frozen motion prior from
learned corrections. This motivates protecting the existing gait while learning
recovery, but its residual joint-target controller cannot be copied directly into
this 700-muscle graph. Our actor commands must still traverse the fly graph.

[Gait-frequency adaptation](https://arxiv.org/abs/2409.14342) explicitly considers
timing adaptation for push recovery. A phase-adjustable reference is a plausible
next hypothesis if bounded muscle adaptation fails, not a skill already learned.
The current phase-driven actor may resist out-of-rhythm steps; test this rather
than assume it explains every fall. A broader push-recovery search also found
Push-and-Step (CVPR 2026), but direct PDF access returned 403; do not treat its
search excerpt as an implemented method or verified reproduction.

The [AdaMimic method](https://arxiv.org/html/2510.14454v1) provides a more
specific timing hypothesis: it learns both a phase-interval change and an action
correction conditioned on that change. Its correction vanishes when the phase
change is zero. This suggests that changing our reference clock alone may be
insufficient; first measure whether our retained tracker tolerates a coherent
bounded timing adjustment before allocating a larger adapter experiment. The
paper's PD-controlled G1 tasks and locked waist pitch/roll at deployment differ
from our articulated muscle task. This is a diagnostic lead, not a new outcome.

## First experiment: vector PPO with a hard preservation bound

Implement a four/sixteen-world episodic collector using the verified physics and
reset interfaces. Keep the native centroidal reward and 35-value critic features,
original 3,601-value actor input, fixed 1 m/s forward command and graph-routed
muscle outputs. Current mechanics are computed from copied GPU states; contact
forces must come from the GPU solver. Explicitly mark reset states that have no
new solved GPU contacts. No below-floor capture targets or impulse-residual reward.

CPU tests and a short physical smoke must verify vector GAE against independently
computed single-world results, terminal versus truncated bootstrap, simultaneous
and repeated resets, observation/reward alignment, native/GPU measurement version
handling, checkpoint reload and a real optimizer step. Keep physical termination
distinct from numerical failure; abort on invalid physics in this first pilot.

Create 64 training-only initial templates, seeds 700–763. Sample episode-specific
force schedules with half calm and half pushes: three pulses at varied times and
locations, random horizontal direction, 2–12 N s nominal impulse, duration
0.08–0.6 s. Cap force at 100 N initially; actual clipped impulse is recorded.
This spans weaker sustained shoves and short jabs without assuming every sampled
case is recoverable. Preserve the gentle-sequence development gate separately.

Declared initial endpoint: 65,536 valid control decisions from the retained
300k actor, 16 worlds, 16 s horizons, rollout 256 per world, minibatch 128,
three epochs, std .01, lr 1e-6, decoder-only adaptation, two critic-only warmup
updates, gamma .995, lambda .98, reward scale .02. Use the original 300k behavior
archive, KL penalty 1 at std .01. Also apply a post-update hard preservation
check on the complete archive: mean KL <= .1, p95 <= .3, maximum <= 2 (std .02).
Rollback both actor and optimizer if the bound is exceeded; log the rejected
update instead of silently accepting or selecting an intermediate model.
These limits are hypotheses, not guarantees of calm survival.

Checkpoint after every completed rollout/update with RNG/optimizer state. A
bounded worker may continue the same endpoint from completed updates, using new
declared training episodes; explicitly distinguish this from bit-exact physics
continuation. Native physical evaluation uses the unchanged twelve-trial screen,
then the full fifty-trial gate only if it passes. Only the declared endpoint is
a candidate. Record full selected falls and do not call increased duration a
recovery or quick-step success.

After the gate, inspect the actual failure mechanism or improvement, research
the next hypothesis and continue authorized work. A failed gate does not justify
more of the same rejected fit, changing acceptance tests, or ending all work.
