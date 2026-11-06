# Saved profiler-category repair and remaining frozen inference

The timing probe ran its two fresh engineering updates and saved a3.9MB trace,
then FAILED in analysis: it counted `gpu_user_annotation` mirrors along with the
ten CPU `user_annotation` phase ranges. CUDA kernel events exist (1834); this is
not missing CUDA capture. Preserve original report/source/console/scope/trace.
No optimizer or profiling rerun. Original GPU qualification still remains failed.

`scripts.analyze_task_sac_profile` reads only this saved trace and groups kernels,
copies and memsets by the ten CPU ranges. Distinguish union GPU activity from CPU
wall time including pauses. Save actual CUDA API durations without inferring the
precise cause of earlier delays. Plot wall versus device-active time, inspect it.
CPU512MiB,90worker/120AIRA/600includingqueue, no model inference/physics/optimizer.

Then one separate fixed `scripts.task_sac_frozen_runtime` uses the unchanged
runtime and existing argument builder, a sealed request and only the new
`scripts.check_task_sac_frozen_actions` module. No arbitrary command or production
entrypoint. This last check reads the original frozen engineering package and
metadata-audited CPU actions. Exactly four deterministic GPU inputs, zero optimizer
construction or updates, zero CPU inference/physics. Save GPU outputs before
report comparison. These discarded weights remain excluded from production.
No completed update, profile or CPU inference is repeated.

GPU inference bounds: runtime60/outer90/AIRA120/600includingqueue,host4GiB/VRAM3GiB,
3GB allocator, unchanged7GB whole-device watchdog/8GB cap, synchronized5/10ms
pacing, overnight gates and project-only cleanup. Task scratch under/home/mark/tmp.
Require actual report AND normal runtime/scope exit, hashes and release. A passed
four-frame comparison completes one missing numerical check; it does NOT erase
the failed20ms update-phase pacing gate or authorize a production learner.
