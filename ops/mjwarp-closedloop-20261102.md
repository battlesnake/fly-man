# Bounded live-feedback simulator compatibility diagnostic

**Completed, 2 November:** CPU field/observation/action/reference prerequisites
pass and all eight GPU cases are valid. Calm teacher/fly runs finish on both
backends; teacher jab completion changes 2/2→1/2 and fly jab completion remains
0/2. Full falls, actual/logical clocks and physical inputs are saved. Peak
whole-device VRAM is 748,683,264 bytes. This establishes one-world live feedback,
not batched training, robust recovery or native transfer. See
[GPU simulation](../docs/gpu-simulation.md) and progress before further work.

The fixed-input GPU probe executes and scales to sixteen clones below 0.75 GB,
but its motion diverges from native physics by two seconds. Test live feedback
before considering accelerated learning. This is a simulator experiment, not a
new learned actor or native transfer claim.

Use only training starts **650 and 651**, the released full-body teacher and the
unchanged retained 300k fly controller. Test calm motion and a right-upper-arm
100 N world-Y jab lasting 0.1 s at 1.4 s. Record the matched native eight-second
runs first, including 1.5 seconds after a fall where valid. Do not fit or select
using these examples. No development/final starts are involved.

Use one GPU world, the pinned model/options and existing WSL loader/UUID guards.
Allow 128 contacts and 512 constraints, audited on CPU below 100 MB arrays; total
whole-device use remains bounded by 3 GB for this probe and the 7 GB watchdog.
Keep controller inference on CPU to isolate the physics/observation change.
Every fly muscle command traverses the retained graph; teacher cases are explicit.

Copy the GPU solver-cache fields read by the released observation builder to a
host mirror. The mirror is never stepped and is never copied back into GPU state.
Keep the original normalization and CycleFrame(1). Before GPU execution, verify
that CPU Warp conversion round-trips all those fields exactly to their float32
native counterparts and reproduces the corresponding observation, both actors'
actions, and complete native reference clocks/targets. Report float32 versus
native initial observation/action differences; reject initial action differences
above 0.001. Do not silently substitute missing GPU fields with native dynamics.

Logical 50 Hz control/reference/force times follow the native accumulated clock,
independently of float32 GPU clock accumulation. Save both clocks and reject
deviation beyond one 2 ms physics interval, any nonfinite state, |qvel|>1000 or
buffer overflow. Preserve invalid transitions as censored failures. Use the same
pelvis/sacrum/skull floor-contact IDs or sustained low-and-tilted criterion on
the GPU's solver-cache positions/contacts, explicitly labelled as GPU diagnostics.
Record applied forces, points, body wrenches, raw/normalized observations, muscle
commands, physical states and complete falls where the solver remains valid.

Run CPU preparation under a 600 s supervisor, then at most 600 s GPU time in a
separate bounded AIRA scope. Save first-action parity, trajectories, contact/fall
outcomes, clocks, memory and elapsed time. No broader batches or RL port follows
automatically; first inspect compatibility and numerical differences. The current
native evaluation gates and retained manifest remain authoritative.
