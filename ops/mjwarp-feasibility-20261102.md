# Bounded same-body batched-physics feasibility check

**Completed, 2 November:** v3 executes 1/4/16 worlds with no overflow or invalid
transition, at approximately 527/2,008/7,321 aggregate physics steps/s and below
0.75 GB whole-device VRAM. Fixed-input motion nevertheless drifts markedly from
native within two seconds. This verifies bounded execution/throughput only.
Do not repeat setup or claim a working batched walker. Continue with the separate
[live-feedback compatibility diagnostic](mjwarp-closedloop-20261102.md), after its
CPU bridge/native-reference prerequisites. See progress for evidence and failures.

This is a separate simulator-compatibility/resource experiment, not another
controller candidate, a model replacement or a claim of faster end-to-end RL.
Finish the fixed 308k physical decision and its review regardless of this result.

Native training samples approximately 70 control decisions/s in the measured
65k PPO pilot. MuJoCo Warp's official documentation supports muscle actuation and
tendon wrapping, but warns about float32 arithmetic, GPU nondeterminism and
lower efficiency for one large connected mechanism. This body has 85 velocities.
No fit or speedup within our memory cap is yet demonstrated.

Pin official wheels **mujoco-warp 3.17.0** and **warp-lang 1.18.0**, using the
published SHA256 values saved with package metadata. Install only these two wheels
into a task-specific isolated target under `/home/mark/tmp/human-fly`; reuse the
unchanged native environment's already-satisfied dependencies, including MuJoCo
3.17.0. Do not alter the native virtual environment, XML, solver or checkpoints.
CPU package preparation has no GPU initialization and an absolute overnight gate.

Before a GPU launch, audit the pinned model's features, observed contact/constraint
counts, and exact native replay of the first two seconds of training start 640's
right-arm jab. Preserve initial integration state, applied muscle excitations and
external body wrenches. A replay must match its saved native trajectory before it
can be used as a cross-backend fixture. This includes the jab at 1.4 seconds.

Then use only the authorized GPU, the existing aggregate watchdog, and a bounded
small allocation: initially one world, explicit contact/constraint capacities,
no renderer, no graph policy or learner. Fail on unsupported features or overflow;
do not silently change the physical model to obtain a result. Save conversion,
compile/first-step and warm-step times and actual array/aggregate memory use.
Compare identical input excitations/wrenches on native and Warp physics, recording
first-step and control-step errors for qpos, qvel and activation, finite-state
status, contacts and body height. Float32 is not expected to be bit-identical.

Only proceed to batches of four and sixteen if one-world execution is finite and
the observed whole-device bound remains below 3 GB. Keep data-array allocations
below 1 GB and total device use below the existing 7 GB watchdog, within the
8,000,000,000-byte budget. Reuse small fixtures, check overflow, and report aggregate
physics steps/s separately from 50 Hz controller decisions/s; exclude JIT time
from warm throughput but report it. A small fixed-input probe cannot establish
closed-loop walking, learning speed, sensor compatibility or native transfer.

Limit the initial GPU job to 900 s inside a 960 s AIRA scope, and stop on telemetry
failure. Any further run requires its preceding measurements, a new bounded
scope and the actual overnight time check. If this cannot run safely, retain the
CPU implementation and record the concrete failure. No final-test starts or
other GPUs/paid compute are involved.

CPU inspection found `put_model` automatically relaxes native solver tolerance
from 1e-8 to 1e-6 for float32 efficiency. Preserve the original setting, rounded
to float32, explicitly in the converted model and recheck it on CPU before GPU
execution. Keep the automatic and restored values in the audit. This may be
slower than the backend default; report that limitation rather than changing
the native setting to improve the benchmark. No native XML or options change.

The initial GPU attempt stopped at Warp initialization: its `dlopen("libcuda.so")`
resolved to the installed Linux 580.178.04 driver rather than this host's WSL
driver. A loader-only inspection verified that path without initializing CUDA.
For the follow-up only, start the worker with `LD_LIBRARY_PATH=/usr/lib/wsl/lib`.
Retain the authorized UUID mask and verify Warp's returned UUID and mapped driver
path before converting/stepping. Do not change global loader settings or the
working Torch environment. Preserve the failed attempt under its original path.

Sources: [official documentation](https://mujoco.readthedocs.io/en/latest/mjwarp/index.html),
[package code and compatibility notes](https://github.com/google-deepmind/mujoco_warp).
