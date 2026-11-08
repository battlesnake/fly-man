# Warp telemetry fault attribution — 9 November

The prior scaling jobs failed a three-second NVML/CLI response deadline. No
unchanged benchmark retry or production learner is authorized by this diagnostic.
The newly instrumented helper records each NVML ABI call's begin/end/error in an
exclusive JSONL file, alongside the existing Linux proc/cgroup timeout evidence.
Default behavior and the three-second fail-closed deadline remain unchanged.

Two new CPU tracing tests and four affected reader regressions must pass before
launch. These regressions cover changed helper code; old physics qualifications,
model fits and completed benchmark points are not repeated.

Run one night-only diagnostic using `scripts.probe_warp_telemetry`: current
700-muscle model and saved fitting engineering state, 1024 cloned worlds, 32
position/velocity cache-refresh cycles, zero native/GPU integration steps,
teacher queries, learned inference or optimizer updates. Record phase boundaries
for allocation, cache kernels, synchronization, Torch interop copies and release.
Verify qpos/qvel/activation/time remain unchanged. This isolates allocation/cache
work from integration and cannot qualify monitoring under a full physics workload.

Use the unchanged `human_fly.runtime --gpu --gpu-telemetry nvml` supervisor with
`HUMAN_FLY_NVML_TRACE` pointing at the new runtime trace file. Warp allocator cap
3.5GB, Torch0.5GB, child expansion guard6.5GB, whole-device watchdog7GB/hard8GB.
No other GPU, Windows process, priority change or unrelated process cleanup.
CPU4GiB/VRAM4GiB AIRA reservation; runtime180s/AIRA210s/600s absolute including
queue. Runtime owns project-process cleanup and night08:15/08:25 deadlines.
Do not use this worker with the daytime path or relax limits after a failure.

Outputs: artifacts/verification/warp-telemetry-trace-20261109/probe;
runtime: artifacts/runtime/warp-telemetry-trace-20261109. Preserve every phase,
trace, report/failure and actual scope/runtime exit. A pass only supports the
measured cache workload. A timeout should identify the outstanding ABI call and
worker phase; it is not evidence of model failure or a reason for blind retry.
After exit inspect actual telemetry gaps, device peak, CPU cost and cleanup.
Pins/finals and all completed diagnostics remain unchanged.
