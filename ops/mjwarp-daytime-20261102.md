# Daytime paced GPU continuation

User authorization on 2 November: continue work outside the night window using
the existing 5 ms work / 10 ms synchronized pause profile. Aggregate project VRAM
must stay below 10 GB; the supervisor stops at a conservative 9 GB whole-device
bound. These prototype jobs additionally stop expanding at 3 GB. No model is
promoted, no final starts are opened and no unbounded jobs are left running.

First verify a Warp device synchronization callback with CPU ordering tests and
a four-world, 200-physics-step real GPU check. Capture only one 2 ms physics step
per submission. Measure individual physics steps with CUDA events and actual
sleep durations. Reject a single-step GPU duration over 20 ms before expanding;
the 5 ms target is cooperative and host/compiler delays are recorded separately.
All current inference remains CPU, so no Torch CUDA stream is left unpaced.

After that check, test four then sixteen independently seeded training worlds
with the unchanged retained graph, short/long pushes and per-world control clocks.
Compare batched observations/actions against the existing single-world bridge
on identical states. Record genuine GPU contacts, valid trajectories and timing.
Do not interpret backend drift or a surviving diagnostic as learned recovery.

Audit isolated resets from normal completion, a fallen state and deliberately
invalid state before learning. Include solver warm starts, muscle activation,
force state, reference phase and independent disturbance RNG. The pinned Warp
reset implementation uses a shared contact pool: resetting world zero also
clears its global count. Preserve unaffected-world contact provenance and verify
untouched world state before and after stepping. Compare numerical differences
with a same-batch repeat control; do not silently call nondeterminism exact parity.
Immediate untouched-world arrays/contact entries must match exactly. Declared
one-step absolute tolerances are 3e-5 for qpos, 1e-3 for qvel and 1e-6 for muscle
activation; the same-batch repeat control must also stay within those bounds.
Reset worlds must match their initial templates exactly and their next transition
must agree with an independently constructed fresh one-world case within those
same tolerances. These tolerances are simulator diagnostics, not recovery gates.

Record actual GPU contact-local and world-space force/torque samples after each
control interval, with packed contact IDs, geometry and timestamps. Check the
frame rotation independently. At the final state, copy two worlds' solved GPU
constraint forces into private native data and compare mj_contactForce decoding
without any native forward solve or integration (absolute 0.005 plus relative
1e-5 tolerance). This verifies contact extraction, not centroidal timing/dynamics.

All heavy work runs under AIRA and bounded project runtime supervision. Initial
GPU pacing check: at most 180 seconds; further jobs at most 600 seconds each.
Evidence is written incrementally. Preserve failed attempts and their actual
failure reasons. Read progress before repeating a completed stage.

References: [official Warp batching and capacity documentation](https://mujoco.readthedocs.io/en/latest/mjwarp/index.html)
and pinned local `mujoco_warp/_src/io.py` / `warp/_src/context.py` implementation.
