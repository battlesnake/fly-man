# Recovery batch, 31 October 2026

Start checked at 00:30 Europe/Tallinn. End new experiments at 08:15, all batch
compute by 08:25 and final report by 08:30. Existing AIRA/runtime guards remain:
8,000,000,000 bytes maximum aggregate RTX 5080 VRAM; conservative 7 GB stop target,
2 GB PyTorch allocator, project-only process-group cleanup. No other GPU or paid
compute, no sub-agents. This protocol does not extend daytime authorization.

## Starting point and evaluation separation

Use `artifacts/imitation/fullbody-grouped-round2-250k/checkpoint-250000.pt`.
Previous PPO and pacing-check checkpoints are not promoted. Preserve them.
Calibrate 16-second calm and four-pulse trials on development seeds 100–105.
Use stable calm states from **training seeds 200–215** for a frozen-initializer
behavior constraint; these are student actions, never teacher-labelled data.
Keep legacy final seeds 1000–1019 out of selection. No fresh final-test opening
is planned before a candidate has passed development checks and been frozen.

## Changed experiment, not a repeat of the regressed PPO run

- Scale repeated disturbances down from the prepared gentle configuration and
  measure actual pulses, falls, finite-horizon stability and invalid dynamics.
- Mix calm and disturbed training episodes using a seed-specific independent draw.
- Penalize independent-command Gaussian KL from the initializer on its own stable
  visited training states. Unlike teacher-action targets, this penalty starts at
  zero for the initializer. It does not impose a reference pose on pushed states.
- Fit the critic for a few rollouts before changing the actor. Record warmup,
  actor/value updates, command drift, fall rates and actual applied impulses.
- Compare small full-actor and readout-only updates if needed. Readout-only means
  the existing 512-neuron graph readout learns 138 whole-body group commands;
  encoder/gains/biases are frozen, not bypassed. All torso/arm command outputs
  remain trainable. There is no added conventional feedback controller.

Pilot sizes and strength will follow calibration. Use short branches and inspect
their calm behavior before extending. A branch must retain at least the baseline
calm completion count and mean pre-fall time within 0.25 s on the six common
16-second starts, plus improve repeated-push completion or mean pre-fall time by
at least 0.5 s, before broader development comparison. Also require average
pre-fall forward speed of 0.75–1.25 m/s and physical stability-band occupancy no
more than five percentage points below the matched baseline in either condition;
standing still must not pass by survival alone. These are engineering
screening gates, not statistical claims. Expand a passing branch to more starts
and the original single-push conditions before promoting it.

A passing pilot triggers a matched baseline/candidate comparison on development
starts **110–119**, using 16-second calm, 0.10× and 1.0× four-pulse sequences,
the original right-shoulder jab and back shove. These are explicitly development
starts, separate from training and legacy final-test seeds. Record paired
durations, valid no-fall counts, invalid transitions and per-pulse recovery;
this expansion does not automatically promote a model. It runs inside the same
bounded batch job if time remains.

After both initial branches failed (01:26), allow one new 32,768-decision
readout-only pilot from the original initialization, with learning rate 2e-7,
behavior weight 10 and critic reward scale 0.02. This tests stronger preservation
and value conditioning together; it is not an isolated attribution experiment.
Keep the same gates, exploration scale, disturbances and warmup. Do not extend
failed actors or open the expanded development suite unless this screen passes.

Record failures as well as successes. Strong/very-strong pushes remain diagnostics
even if the initial curriculum cannot survive them. A quick touchdown during a
fall does not establish a recovery step; compare foot placement, phase, torso/arm
motion, stability and matched calm behavior. Preserve native states and full fall
aftermath in the selected viewer/video exports.
