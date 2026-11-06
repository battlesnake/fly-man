# Paced SAC engineering admission and CUDA qualification

The completed CPU recorder/distribution/SAC checks are reused. No production
learner, physical collection or engineering-weight admission. This separately
tests the new SAC CUDA path under the user's current duty-cycle permission.
The original runtime and qualified learning sources remain unchanged.

First run `scripts.check_task_sac_pacing` CPU-only: three focused checks, including
two tiny fixture updates comparing unchanged SAC to five explicit pacing phases,
sync-before-pause on an exception, and fixed qualification routing/refusal. Require
exact complete numerical state equality. Receipt seals all new and reused sources,
pause/hold markers and original runtime. CPU2GiB,120worker/150AIRA/600total seconds.
No CUDA permission is inferred from mock timing; this only admits the actual check.

`scripts.task_sac_gpu_runtime` accepts NO arbitrary command or production module.
Only after the verified CPU routing receipt, it temporarily registers the sealed
`scripts.qualify_task_sac_cuda` engineering entrypoint in the existing supervisor's
in-process paced registry. It calls unchanged runtime with --gpu-daytime semantics,
5ms work/10ms synchronized pauses AND overnight gates. It does not edit the global
allowlist or old runtime source. Existing compute lock, whole-device monitoring,
7GB watchdog/8GB night cap, project-only process-group cleanup and deadline remain.
The temporary registration is qualification-only, not production admission.

CUDA check: pinned Torch2.10.0+cu128, deterministic algorithms, CUBLAS_WORKSPACE_CONFIG
=:4096:8, TF32 off; 3GB allocator, host6GiB/VRAM4GiB AIRA reservation. Real fixed
graph, fresh actor71107021/critic71107022, same52 engineering rows, batch16. The
saved reward-scale audit motivates checking gamma.999 and initialalpha.001 rather
than carrying numerical defaults into production. Physical reward unchanged;
targetentropy-138, critics256/256, Adam3e-4,tau.005. These remain engineering settings.

Check new head CPU/CUDA outputs (max1e-4) and gradients (atol2e-5,rtol1e-3), then
8actualGPUupdates plus disk-restore-from4 and4more: exactly12, no intermediates or
old weights. Exact full actor/critic/target/temperature/3optimizer/sampling and
minibatch RNG continuation; localize discrepancies, never loosen equality. Check
trained deterministic actions through the pinned CPU-only wheel (max1e-4) without
native integration. Every GPU operation group uses the existing CudaPacer, whose
actual synchronization and stream-drained-before-sleep events are recorded.

Separate mathematical pass from pacing admission. Require all pauses at least
10ms, nonzero actual yields, target5ms and every update-phase block <=20ms (a
cooperative operational bound, not GPU preemption). Report initialization,
checkpoint and inference blocks too; never hide the longest work block. If the
new path exceeds the declared update bound, retain evidence and withhold pacing
admission; no blind retry or production launch. All engineering tensors excluded.

Output artifacts/verification/task-sac-cuda-20261107, refuses overwrite. Runtime240,
outer270,AIRA300 seconds,600includingqueue. Task scratch under
/home/mark/tmp/human-fly/task-sac-cuda-20261107; existing supervisor scratch reused.
Check both owned AIRA sections and actual window/hold before launch. Attach the
existing generic watcher if pending. Require worker report AND actual normal
runtime/scope exit, source/pin/telemetry checks. No final-test or retained-pin change.
